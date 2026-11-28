# The transformer layer — rung 5 (the ladder's top)

**LANDED (2026-11-28).** The final rung of the LLM ladder
(docs/llm-npu-gap.md §4): ONE FULL Qwen-class decoder layer — RMSNorm
→ Q/K/V projections → RoPE → GQA attention over the KV window → O
projection → residual → RMSNorm → Swish-gated FFN → residual —
assembled from the rungs 1–4 primitives into ONE zeolite blob, driven
through the decode loop on /dev/accel/accel0, **every step every
output BIT-EXACT vs the CPU layer reference**. `src/workload_layer.rs`
+ the `zeolite layer --steps N` host loop.

## 1. The shape

The real model (DeepSeek-R1-Distill-Qwen-1.5B, config.json in
~/.cache/zeolite/deepseek-r1-1.5b): hidden 1536, 12 Q / 2 KV heads
(GQA ratio 6), head_dim 128, intermediate 8960, 28 layers. The gate
runs the SAME TOPOLOGY at the CMX budget's honest scale — the
full-width FFN needs 27.5 MB/GEMM of weights, 20x the 1.37 MiB
workspace; rung-1b weight streaming is the recorded follow-up:

| | real | gate | note |
|---|---|---|---|
| hidden | 1536 | 256 | = q_heads × head_dim (the real relationship) |
| Q heads | 12 | 4 | |
| KV heads | 2 | 2 | **GQA ratio 2** — the grouping mechanism is real |
| head_dim | 128 | 64 | 128 needs hidden 512 → 2.6 MB of projection weights |
| intermediate | 8960 | 448 | the rung-2 max-FFN class |
| window | 1024+128 | 8 | the rung-3/4 window |

## 2. The layer as emitted

- **17 DPU work items**: Q proj [256×256], K proj [256×128], V proj
  [256×128], 4× QK^T (live-weight KG over the K window, n=8→16 with
  the zero-region tail), the mask eltwise add (z=64), 4× PV
  (live-weight KG over the V^T window), O proj [256×256 — the K
  dimension carries the 4-head concat], the residual-1 eltwise add,
  up proj [256×448], down proj [448×256], the residual-2 eltwise add.
- **ONE SHV work item, a 9-invocation linked list** (the rung-2/4
  mechanism): rms_norm, rope_ilv(q), rope_ilv(k, in-place),
  softmax_inner_mask_aware ×4, rms_norm, activation_swish — **all four
  prebuilt kernels in one blob** (4-KiB text windows: swish@0,
  rms@4096, rope@8192, softmax@16384).
- **29 managed barriers** (tick → b1[28 producers: 5 inputs + 12
  weight + 8 live-tab + 3 gamma/zero DMAs] → the branch/join chain →
  b_final[6 output-DMAs]).
- **6 link-chained output DMAs**: new_kv, layer_out, attn_out, res1,
  dbg_scores_masked, dbg_probs. **5 JIT inputs**: token, kv_history,
  cos, sin, mask.
- **CMX budget**: cursor ends at 0xF35C0 of the 0x168000 limit —
  996,608 B used (67.6%): the six projection GEMMs' weights+KG tables
  are 875,520 B (89% of the used space), activations ~14.8 KB,
  live-weight QK/PV tabs 5 KB, SHAVE task structures 1.3 KB. The
  remaining 478 KB is the headroom a rung-1b streaming pass would
  start from.

## 3. The numerics contract (bit-exact by construction)

Every act kernel sits in its hardware-pinned domain; every GEMM in an
exact, order-independent f32 class. The load-bearing trick: **±16-dense
RMS rows**. Both norms' row-sums are then EXACTLY 65536 = 4⁸
(order-free f32; the real eps 1e-6 is f32-invisible at 2^16), so
`ir = f16(1/sqrt(65536)) = 1/256` is an exact dyadic — gamma1 = 256
returns xn1 = x, gamma2 ∈ {16,32} makes xn2 = ±{1,2} INTEGER (the
swish input band).

- **Wq/Wk are signed permutations** (per GQA group): q_h = k_g as
  vectors, and every {0,±1}² cos/sin pair map is a signed-scaled
  orthogonal transform — so the QK^T diagonal q_rot_t·k_rot_t = q·k
  (~2¹⁴) dominates the off-diagonals (~±500): the softmax is EXACTLY
  ONE-HOT at slot t (exp args ≤ −12 → f16-subnormal → FTZ 0; the
  rung-4 pin). The gate asserts the ≥12 gap and the host regenerates
  the token on a miss (rare; the diagonal dominates by construction).
- **The rank-128 GQA residual contract**: at ratio 2 the V path
  carries 128 of the 256 residual channels; the gate's Wo returns the
  attention output as −2·x on channels [0,128) and 0 above — res1 =
  [−x₀ | x₁], still ±16-dense (the second perfect-square row). This
  is the honest algebra of GQA at ratio 2, stated in the weights
  rather than hidden.
- **Wup rows carry ≤8 nonzeros in {−1,0,1}**: |up_out| ≤ 16 — inside
  the swish kernel's probed integer band [−32,31]. **Wdown is the
  rung-2 one-hot dyadic class** (single exact product per row on the
  fractional swish output).
- QK scale 1.0 at the gate (ZEOLITE_LAYER_REAL_SCALE=1 restores
  1/sqrt(hd); the reference models any scale — the choice only moves
  the data inside the pinned expf domain).

Documented divergences (checked, not trusted): the current-step K/V
rows are host-precomputed and pre-appended into the window (rung 4);
the two Q heads of a GQA group coincide (the dominance contract) —
the per-head task structure is fully exercised.

## 4. The gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| (a) t=0 single forward (empty window) | **PASS** — step 0 of the loop: all 6 outputs bit-exact, 11.9 ms (first-run overhead) |
| (b) THE RUNG GATE `zeolite layer --steps 8` | **PASS** — 8/8 steps, EVERY step ALL 6 outputs (new_kv, layer_out, attn_out, res1, scores_masked, probs) BIT-EXACT; run twice, identical |
| no-regression | exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm / exec-shave / exec-shave-act / exec-rope / exec-softmax / exec-attn / decode / copy / copy2 / copy3 PASS; all 13 compile fixtures + mnist_full (--exec, --npu-head, --image 0-7) PASS; `zeolite blob` sha256 unchanged (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96); 355 tests green; fmt clean |

**Per-step timing** (debug build): the NPU job (submit → completion)
runs **~0.70–0.85 ms/step** steady-state; the 66 ms/step loop average
is the debug-build CPU reference (4 GEMVs of 10⁵–10⁶ mults + the
retry loop) — release-build host code would collapse that. For scale:
the rung-4 attention block alone was ~0.6 ms/step; the layer adds the
FFN (2 GEMMs, 448-wide) and both norms for ~+0.2 ms.

## 5. What the full-width layer needs

1. **Rung 1b — weight streaming — LANDED (2026-11-28)**: the FFN at
   REAL width (up 1536->8960 -> Swish -> down 8960->1536) is bit-exact
   in one ~11.7-ms NPU job (docs/dpu-field-derivation.md "The streamed
   z MatMul (rung 1b)"): double-buffered KG slots, te-pane output
   slicing, the 96-id barrier budget + next_same_id reuse. What
   remains for the full layer: grafting the streaming machinery into
   THIS builder (the projections: Wq/Wo at chunk ~160, Wk/Wv resident)
   and a third reuse round (~160 virtual barriers).
2. **The expf disassemblies** (MoviTools): softmax's 10976-B and
   swish's 2032-B texts, to close the fractional-argument 1-ulp
   classes and drop the integer-score/one-hot data contracts.
3. **The rms sum-order pin** on fractional rows (the tiling order) —
   same class.
4. Then: the in-blob KV append (scatter SHAVE kernel or per-slot
   DMAs), M>1 chunk prefill, the remaining 27 layers + lm_head, and
   int4-on-the-wire (§3.4 of the gap doc).

## 6. THE STATEMENT

After tonight, "a transformer layer on zeolite" means: **one full
decoder layer — both RMSNorms, the GQA attention (RoPE, live-weight
QK^T/PV over a growing KV window, masked softmax), the O projection,
both residuals, and the Swish-gated FFN — compiles to a single
zeolite blob (17 DPU + 1 SHV work item, 29 barriers) and executes
autoregressive decode on the NPU, bit-exact against the CPU reference
at every step, at ~0.8 ms/step.** The assembly is proven; the scale
is the CMX budget's honest fraction (1/6 linear, 1/36 areal). What
stands between this and the real 1.5B layer is engineering (weight
streaming, the expf pins), not mechanism — every mechanism the real
layer needs is now hardware-proven in this repo's own emitters.

## 7. The follow-up stage: the in-blob KV append + M>1 chunk prefill

**LANDED (2026-11-28, night).** The two recorded mechanical follow-ups
from §5 item 4 — the host-side KV append and the M=1-only attention
window — are gone. `src/workload_layer.rs` (the same module, the layer
now parameterized by chunk width) + the `zeolite layer-prefill`
harness.

### 7.1 The in-blob KV append

The blob now maintains the KV window itself: CMX→DDR append DMA
descriptors write each chunk's roped-K/V rows DIRECTLY into the
`kv_history` input buffer at slots [t0..t0+m). The destination is a
JIT-relocated PER-STEP pointer — two extra graph inputs
(`kv_slot_k`/`kv_slot_v`) whose host pointers advance to the chunk's
window slots each step; the relocations re-apply on every
execute-command allocation (elf_parser.cpp:1052-1104 →
applyInputOutputs → vpux_hpi.cpp:486-493 — the exact mechanism the JIT
tensor addresses already use). A post-append full-window refresh
(b_app → b_win) re-copies the updated window into CMX before QK^T/PV.
The host NEVER writes kv_history between steps (only the initial
history seeding); the gate reads the device window after the loop and
compares bit-exact.

**What moved in-blob vs what stayed host (vs the real system's
split):** the real system's write-in-place design (docs/llm-npu-gap.md
§2.1) has the HOST write the new K/V into the KV buffer slot between
steps ("host writes new K/V into the KV buffer slot, graph only
reads" — the OV GenAI pipeline's copy-back); our blob absorbs that
write (K: a 1-D/2-D-gather copy per KV group; V: a 2-B-lane 2-D
scatter per (group, slot) into the transposed V^T section — the
column write the PV live-weight KG layout forces). What stays host:
the per-step SLOT POINTER (two words), the token/cos/sin/mask inputs,
and the submission itself — strictly less than the real system's host
loop. ZEOLITE_INBLOB_KV=0 bisects back to the rung-4/5 host-append
flow.

Three hardware findings en route:
1. **The DMA lists execute IN ORDER** — the refresh descriptor must
   trail the weight/tab DMAs in list 0.0; a b_app-waiting descriptor
   ahead of the bootstrap weight traffic deadlocks the job into a
   firmware ABORT (status 256).
2. **2-B-lane 2-D scatters work** (the ACT_SWIZZLE class at
   width_dst=2) — the V^T column appends.
3. The eltwise PPE's `ppe_scale_lclamp` does NOT apply on this path
   (probed with lclamp = the softmax threshold; masked lanes still
   read −inf) — recorded as a negative result.

### 7.2 The M>1 chunk (prefill) — the causal rules

`build_layer_blob(spec, m)` emits the SAME layer at chunk width m
(m=1 is decode): M-GEMM projections/QK^T/PV/O (M rides the conv
framing's Y axis), m invocations per row kernel (rms, rope, softmax,
swish — the ropes per head/group slice so the roped q blocks land
packed per head), and the per-row causal mask block
[q_heads][m][2·max_seq].

- **The growing-prefix semantics**: row c attends to slots [0..t0+c]
  — each row's mask row carries 0 for j ≤ t0+c else the sentinel, and
  each row's softmax (one invocation per (head, row)) normalizes over
  its own live prefix. The one-hot dominance contract holds per row
  (the gate regenerates the chunk until every row is gap-ok).
- **The sentinel is f16 −inf, not −65504.** The rung-4 threshold
  mask's dead band is only ±512 wide (threshold −64992); the chunk's
  FUTURE slots hold real K rows (masked sums reach −67552), so any
  finite sentinel lets `score + sentinel` escape the dead band and
  the softmax counts future lanes as live. −inf pins every masked
  lane dead unconditionally; the kernel excludes −inf lanes exactly
  like the rung-4 sentinels (probs bit-exact on hardware).
- **Sub-z-line K: the M-position stride is align16(k)·2, not k·2.**
  PV's k = s = 8 is half a z-line; each M-position occupies one full
  32-B z-line (the IDU's addressing atom) — the softmax's own
  [m][2s] row block IS the PV M-GEMM activation. A packed [m][8]
  activation misreads positions (hardware-found at m=4).
- The PV head outputs [head][m][hd] scatter into the [m][hidden] O
  activation concat (2-D scatter per head, the golden d3 class; m=1
  skips it — the single row is the concat).

### 7.3 The gates (all on /dev/accel/accel0, all run TWICE identical)

| gate | result |
|---|---|
| (a) `zeolite layer --steps 8` (the no-host-append decode) | **PASS** — 8/8 steps all 6 outputs BIT-EXACT; `kv_history: 2048/2048 BIT-EXACT (the blob maintains the window — NO host append)`; ~0.8-0.9 ms/step steady-state |
| (b) `zeolite layer-prefill --prompt 4 --hist 2` (the M=4 prefill against a 2-token history) | **PASS** — the growing-prefix semantics (token 0 sees 3 slots, …, token 3 sees 6) verified in the reference and bit-exact on hardware; the in-blob append writes 4 slots in one submit |
| (c) THE COMPOSITION `zeolite layer-prefill --prompt 4 --steps 4` | **PASS** — 4 prompt tokens prefilled in ONE M=4 chunk, then 4 M=1 decode steps continuing from the prefilled KV, all bit-exact, the window maintained by the blob across BOTH graphs (the m=4 and m=1 blobs share the window BO) — the full autoregressive lifecycle |
| no-regression | exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm (incl. the m=8 M-GEMM) / exec-shave / exec-shave-act / exec-rope / exec-softmax / exec-attn / decode / copy / copy2 / copy3 PASS; all 17 compile fixtures + mnist_full (--exec, --npu-head, --image 0-7) PASS; `zeolite blob` sha256 unchanged (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96); 357 tests green; fmt clean |

The prefill chunk runs at ~9.5-11 ms per submit (first-run
overhead) — the debug-build host reference dominates the loop as on
rung 5. ZEOLITE_INBLOB_KV accepts `k`/`v` (one append kind in-blob,
the host covers the other) for future bisection.

### 7.4 What the full lifecycle looks like now

`zeolite layer-prefill --prompt 4 --steps 4` compiles TWO static-shape
blobs from ONE emitter (the m=4 chunk blob and the m=1 decode blob),
initializes two Graphs over the SAME window buffer, prefills the
prompt in one M=4 submit (17 DPU + 1 SHV work items, 35 managed
barriers, 20 CMX-list descriptors — the appends, the head-concat
scatter and the six outputs), then decodes token by token through the
m=1 blob — and at no point between submits does the host touch the KV
window: every K/V row in it was placed there by an in-graph DMA. The
remaining gap to a real prefill loop is the same as rung 5's: scale
(weight streaming, full widths) and the expf pins — not mechanism.
