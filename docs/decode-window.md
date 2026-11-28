# The KV window decode blob — rung 3 decode

**LANDED (2026-11-28).** The rung-3 increment of the LLM ladder
(docs/llm-npu-gap.md §2.1/§2.2/§3.3, §4): the static-shape blob with
host-round-tripped KV buffers that makes multi-token generation possible
— the decode-side plumbing of a transformer, deliberately WITHOUT the
attention math (rung 4). `src/workload_decode.rs` + the `zeolite decode`
host loop.

## 1. The window mechanism, as implemented

The gap doc's model of the real system (§2): the NPU compiler DELETES
ReadValue/Assign before codegen (extra network inputs/outputs), the KV
tensors are host-owned DDR buffers round-tripped as graph IO every step,
and a decode step at position t is ONE static-shape blob compiled for a
MAX window with an in-graph causal mask zeroing the not-yet-written
slots. Our increment implements the round-trip and the static window
exactly, with ONE documented divergence:

| mechanism | the real system | rung 3 | divergence |
|---|---|---|---|
| KV state | deleted to graph IO (ReadValue→input, Assign→output) | kv_history graph INPUT (JIT-relocated DDR, DMA'd into a CMX window region every step), new_kv graph OUTPUT the host copies back | none — the same stateless-blob design |
| sequence growth | the in-graph causal mask (Range/LessEqual/BitwiseAnd/Select) over position_ids + attention_mask | the HOST loop feeds only the live prefix [0..t] and appends at slot t — no mask ops (rung 4's vocabulary: the mask subgraph exists precisely to let the fixed window fake growth; until attention exists there is nothing to mask) | **documented divergence** — the mechanism is host-side until rung 4 needs the in-graph mask |
| the KV append | in-graph Concat(state, new_k/v) → Assign, OR write-in-place + mask | host-side `DecodeWindowSpec::kv_append` on copy-back (the gap doc's own "eliminating the Concat entirely" option) | none — one of the two sanctioned designs |
| window size | MAX_PROMPT_LEN + MIN_RESPONSE_LEN compile options (1024+128) | `max_seq` in `DecodeWindowSpec` (gate: 8) | parameter instead of a plugin option |
| decode loop | the OV GenAI pipeline, host-owned KV buffers, per-step IO binding | `run_decode_blob`: ONE Graph initialized, ONE blob, a fresh VpuInferenceExecute per step over the SAME JIT-bound IO BOs (only the contents advance) | none in shape; our per-step command allocation is the conservative form |

**The IO contract** (the census shape, §1.1: [2 KV heads, seq, 128] f16
per layer): for the first blob ONE kv pair at `max_seq=8`, hidden = 2
heads x 128 = 256 channels as the GEMM K. Divergence from the mission
brief's "new_kv [heads, 1, 128]": the host append needs BOTH the K and
the V of the pair, so the output carries the PAIR — `new_kv` is
[kinds=2 (K,V)][heads][head_dim] = 512 f16 (the K projection followed
contiguously by the V projection, ONE output DMA), and `kv_history` is
[kinds=2][heads][max_seq][head_dim] = 4096 f16. A second divergence,
same reason: both are **kinds-major** so a (kind, head, seq) slot is one
contiguous 128-element row.

**The in-blob compute** (rung-3-simple by design): the token embedding
x [1,256] f16 feeds a BRANCH —
`K = x·Wk` and `V = x·Wv` (two rung-1 z=K MatMul DPU work items, hidden
→ 256 each) and `rms = RMSNorm(x)` (the rung-2 prebuilt SHAVE kernel,
pinned model). The kv_history is DMA'd in every step (the round-trip
read) but not yet consumed by compute — rung 4's QK^T/PV reads it. The
branch is the new topology: three consumers of one input barrier (two
DPU work items + one SHV invocation), which the FFN chain emitter's
linear `act_regions` stack could not express; `build_decode_blob` emits
it with one managed barrier per branch output (b_k, b_v, b_rms) and a
terminal b_final with TWO producers (the two output DMAs).

**Numerics** (bit-exact by construction): integer tokens in [-4,4) x
dyadic GEMM weights — order-independent exact f32 accumulation, one PPE
f16 round per projection; the rms row is an exact integer sum of squares
+ eps — the domain where the kernel model is hardware-pinned.

## 2. Two hardware findings

1. **A multi-descriptor DMA list needs its link chain.** The output list
   (`task.dma.0.1`) carries two descriptors (new_kv, rms_out); without
   `.rlt.task.dma.0.1` chaining descriptor 0's link_word to descriptor
   1, the engine never executes past the first descriptor, b_final's
   second producer never fires, and the firmware ABORTS the job (status
   256 = DRM_IVPU_JOB_STATUS_ABORTED). Every prior blob's list 0.1 was
   single-descriptor, so no emitter had ever needed the chain — the
   FFN/matmul emitters chain only list 0.0. Any future multi-output blob
   (56 KV pairs in the real layer) must chain every list it fills.
2. **The rms_norm multiply order** (a rung-2 model correction, pinned by
   the rms@256 probe): the kernel computes `f16(f16(x·ir)·gamma)` — the
   x-reciprocal product is rounded to f16 BEFORE the gamma multiply.
   The previously pinned model `f16(x·gamma·ir)` coincided with it on
   the 1536-wide gate's dataset but diverges on ~12% of a 256-wide row
   (32/256 mismatches on the probe; 0/256 after; rms@1536 re-verified
   PASS under the new order — the orders coincide there).
   `workload_shave_act::rms_reference` carries the corrected pin;
   docs/shave-act-decode.md §3 updated.

## 3. The gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| `zeolite decode --steps 8` (max_seq=8) | **PASS** — 8/8 steps job status 0; per step new_kv 512 values + rms 256 values ALL BIT-EXACT vs `decode_reference`; final kv_history (4096 x f16) MATCHES the CPU reference append; ~0.43-0.5 ms/step steady-state, ~33 ms total (debug build) |
| `exec-shave-act rms@256` | PASS, 256/256 bit-exact (the probe that pinned the order) |
| `exec-shave-act rms@1536` | PASS, 1536/1536 (the rung-2 gate re-verified under the corrected model) |
| no-regression | exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm (single + the 1536x192,192x1536 pair) / exec-shave / exec-shave-act (default gate a + the N=416 rung gate) / copy / copy2 / copy3 PASS; all 14 compile fixtures PASS (+ mnist_full --npu-head); `zeolite blob` sha256 unchanged (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96); 346 tests green; fmt clean |

Structure tests added (10): the multi-IO metadata parse through the REAL
`deserialize_network_metadata` (2 inputs / 2 outputs, window shapes,
order = the symtab order), the IO symtab sizes, the round-trip DMA
layout (widths, CMX destinations, barrier masks), the `.rlt.inputs` /
`.rlt.outputs` patch offsets, the barrier-graph well-formedness (b_final
two producers), the branch topology (all three consumers wait only b1),
the reference hand-checks + rung-1 matmul-reference equivalence, the
append order + out-of-window rejection, the spec rejections.

## 4. What rung 4 (attention over the window) needs

- **The window regions exist and are stable**: `kv_hist` (the CMX copy
  of the DDR history) and `act0` (the token) are plain bump-allocated
  regions in the same workspace as the projections — QK^T's activation
  source is exactly the kv_hist region's K kind-major rows (one
  128-element row per (head, seq); a QKV GEMV over the live prefix
  needs either the mask (in-graph, the real system's design) or a
  per-step region crop (host-side, our current divergence)).
- **The multi-IO machinery**: `build_network_metadata_multi` +
  multi-symbol `.symtab.inputs`/`.symtab.outputs` + per-input JIT relocs
  are now proven on hardware — the real layer's 56 KV in/out pairs are
  the same mechanism scaled (plus the list-0.x link chains per finding
  1, and the descriptor-count checks the gap doc §3.3 flagged).
- **The branch topology**: independent consumers of one barrier
  (b1) posting their own barriers, merged at a multi-producer terminal —
  the shape attention's Q/K/V/O fan-out needs.
- **The append**: `kv_append` is the single definition of the slot
  layout; attention must read K/V at the same `kv_index(kind, head, seq)`
  the host writes.
- **Still missing for rung 4** (rung 2's recorded follow-ups): the RoPE
  and Softmax SHAVE kernels (params ABI decode + probes; softmax's
  masked form needs the mask pointer input), and the QK^T/PV GEMMs at
  [1,seq]x[seq,heads] shapes over the window region — the z=K form
  handles the reduction; the seq-parallel M dimension is the new shape.
