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

## 8. The full-width layer — stage 15 (the real 1.5B attention dimensions)

**LANDED (2026-11-29).** `zeolite layer-full --steps 8` runs the layer
at the REAL DeepSeek-R1-Distill-Qwen-1.5B **attention dimensions** —
hidden 1536 = 12 Q heads × 128 head_dim, 2 KV heads (GQA ratio 6),
window 8 — with **every projection weight-streamed** through the
rung-1b machinery, the in-blob KV append, and random fractional f16
tokens (the expf-pin gates): **8/8 steps, ALL 6 outputs + kv_history
BIT-EXACT vs the CPU reference, run twice identical, ~4 ms/step NPU
job time.**

### 8.1 The CMX plan at full width

| region | bytes |
|---|---|
| profiling floor (0x18000 + 32 B × 147 workloads) | 104,576 |
| activations (token/xn1/kv/cos/sin/mask/q_odu/kvout/q_rot/scores×3/pv_head/pv_cat/o_odu/res1/xn2/up 3,520/swish 3,520/down/out_p/res2/gammas) | ~150,000 |
| KG data slot pair (shared, max chunk = Wup 176×1536×2) | 1,081,344 |
| KG table slot pair | 4,096 |
| qk/pv live-weight tabs (12×256 + 12×2048) | 27,648 |
| SHV task structures (29 invocations) | 4,000 |
| invariant list (143 × 352) + variant list | ~84,000 |
| **total** | **~1.456 MB of the 1.475-MiB workspace (98.7%)** |

Stream chunks: Wq/Wo @128 (12 chunks each), Wk/Wv @128 (2 each), Wup
@176 (40), Wdown @32 (48) — 148 descriptors of weight traffic per
step, ~66 MB of weights streamed through two 540-KB KG slots. Barrier
count 171 on the 96-id pool (75 round-2 reuses, `real(v) = 4 + ((v−96)
mod 92)`, firing-order ids).

### 8.2 The streaming graft

The layer builder's own weight path: each streamed projection is ONE
DPU work item — an invariant+variant per chunk chained via
next_sram_job (the oracle's 14-variant chain), the ODU output by te
slice (Wup's 2 panes), the K-split eltwise for Wdown — with the fills
in list 0.0 **split around the window refresh** (the two-sided
deadlock below). The barrier graph: ids in firing order, b_final(2)/
b_eout(3) dedicated early ids, producer/consumer counts tallied from
the emitted masks (correct by construction).

### 8.3 Six hardware findings (all deterministic, all bisected)

1. **THE TASK ORDER IS LOAD-BEARING**: emitting the O/up/down
   projections before the QK^T/PV tasks aborts the job (status 256)
   even with exact managed counts — the rung-5 order (Q,K,V | QK,mask,
   PV | O,res1 | up,down | res2) is required.
2. **THE TWO-SIDED FILL/REFRESH DEADLOCK**: the streamed re-fill
   descriptors must be SPLIT around the window refresh — the QKV
   fills (chains rooted at b_rms1) BEFORE it, the Wo/Wup/Wdown fills
   (chains rooted at b_pv/b_rms2/b_sw ← b_win) AFTER it. The refresh
   itself waits b_app ← the appends ← b_rk/b_v ← the K/V chains ←
   their fills; either side alone deadlocks the other.
3. **THE OUTPUT-DMA REUSE HAZARD**: the link-chained CMX list executes
   in order; with e_layer (waiting b_eout, the last barrier) first,
   the other output DMAs' waits stay pending until job end — leaving
   b_o/b_res1/b_sm/b_p configs live for round-2 reuse posts to
   corrupt. e_layer goes LAST.
4. **THE b_in PRODUCERS MUST PRECEDE THE FILLS**: a barrier-waiting
   fill ahead of the tab/gamma DMAs deadlocks the whole list.
5. **THE DEAD-BARRIER RULE**: a managed config with prod=0/cons=0
   (an over-allocated b_c) must not be emitted.
6. **THE 88-CHUNK BOUNDARY (the FFN limit)**: the layer graph
   supports at most 88 Wup+Wdown streamed chunks — at 89 the Wo chain
   deterministically computes its chunks 2+ on unfilled KG slots
   (watchdog abort ~60 s; partial-output forensics: ds/probs/res1
   complete, attn_out only 256/1536 valid, layer_out zero). The
   boundary is insensitive to barrier counts (pad probes to 177
   pass), descriptor counts (271-desc configs pass and fail), and id
   alignments (head/mid shifts change nothing); the STANDALONE FFN
   blob runs 120 chunks (re-verified on this hardware), so it is the
   interaction with the layer's late-rooted FFN chains (their fills
   bunch up pending behind b_rms2/b_o while the attention runs).
   **STAGE 18 (2026-11-29) — the boundary RE-DERIVED as a BARRIER-SPAN
   law, not a chunk law** (full bisect table below): the FFN region's
   barrier span — the virtual barriers from Wup's w to down, = FFN
   chunks + 3, equivalently everything firing after b_rms2 — must be
   ≤ 91. Correctly-wired pad barriers INSIDE the FFN region (posted by
   Wup's last chunk, consumed by the swish invocation) fail the
   PASSING 88-chunk config at span 92 with the identical signature;
   pads BEFORE the region (span unchanged) pass at up to 183 total
   barriers. A dozen mechanism hypotheses were eliminated by dedicated
   probes (see §8.3.1). The law is contextual, not absolute: the
   standalone FFN blob passes at span ~107 (round-1-heavy region) and
   the REAL COMPILER's own 404-barrier blob (zbarr200.blob) RUNS on
   this hardware (44.7-ms job, stage-18 run) with a different reuse
   geometry: 64 reals, 64-stride chains up to 7 configs deep, a
   64-entry bootstrap and WI enqueues distributed across barriers —
   so the boundary is our 96-real/92-stride/2-deep/tick-enqueue
   geometry interacting with the firmware's managed-schedule player,
   and the real scheduler's own logic (the npu_compiler translation)
   is the recorded path to the crack.

### 8.3.1 The stage-18 boundary bisection (the span law + the eliminated hypotheses)

All on /dev/accel/accel0, `layer-full --steps 1` (the failure is
per-job, step 0), deterministic across runs. "FFN span" = the count of
virtual barriers from Wup's `w` to `down` (the last bid) = Wup+Wdown
chunks + 3 = everything firing after b_rms2.

**The failure signature, decomposed** (ZEOLITE_LAYER_INTER=8960 and
every failing config below): job status 256 after the ~60-s watchdog;
`attn` output has EXACTLY chunks 0/1 valid (256/1536 nonzero, chunks
2+ bit-zero — Wo computed on stale/zero KG tables); `res1` IS complete
(e_res1 ran ⇒ b_res1 ⇒ b_o fired ⇒ **the Wo chain COMPLETED** — it is
corrupted, not hung); `layer_out` zero ⇒ b_eout never fired ⇒ the FFN
hung. The EWAIT probe (redirecting e_layer's wait to b_up/b_sw/b_down)
returns status 14 with layer_out still zero at ALL THREE — **b_up
never fires: the WUP chain is the one that hangs** (or never starts).

**The pass/fail boundary table** (chunk sizes via ZEOLITE_LAYER_STREAM
= c0..c5; pads via the ZEOLITE_LAYER_PAD hooks, correctly wired — see
below):

| config | FFN chunks | FFN span | n_barriers | dma00 | result |
|---|---|---|---|---|---|
| inter 7040 stock (Wup@176×40 + Wdown@32×48) | 88 | 91 | 171 | 271 | **PASS** |
| Wo@96 (16 Wo chunks) | 88 | 91 | 175 | 277 | **PASS** |
| Wq@64 + Wo@64 (24/24 chunks) | 88 | 91 | 179 | 283 | **PASS** |
| inter 6400 Wup@160×40 (same slot geometry as the fails) | 88 | 91 | 171 | 269 | **PASS** |
| stock + PAD=4 / 12 (pads BEFORE the FFN region) | 88 | 91 | 175/183 | 275/283 | **PASS** |
| inter 6560 Wup@160×41 | 89 | 92 | 172 | 273 | FAIL |
| inter 6720 / 6880 (Wup 42/43) | 90/91 | 93/94 | 173/174 | 274/275 | FAIL |
| inter 7040 Wup@160×44 | 92 | 95 | 175 | 277 | FAIL |
| inter 7040 Wup@128×55 | 103 | 106 | — | — | FAIL |
| inter 7040 Wdown@16 (96 chunks) | 136 | 139 | 223 | 375 | FAIL |
| inter 4096 Wup@128×32 + Wdown@16×96 | 128 | 131 | 211 | 349 | FAIL |
| inter 8960 stock (Wup@160×56 + Wdown@48×64) | 120 | 123 | 204 | 333 | FAIL |
| stock 88 + PAD2=1 (ONE correctly-wired pad INSIDE the FFN region) | **88** | **92** | 172 | 271 | **FAIL** |
| stock 88 + PAD2=2 / 4 | 88 | 93/95 | 173/175 | 271 | FAIL |

The PAD2 rows are the discriminator: FFN chunks, fills, variants and
descriptors all IDENTICAL to the passing stock config; ONE extra
correctly-wired mid-FFN barrier (posted by Wup's last chunk, consumed
by the swish invocation — a tick-posted pad inside the region is an
INVALID probe: its post lands on whatever config holds its real at
job start, the round-1 barrier, and corrupts it) flips it to the
identical failure. The boundary is the SPAN, not the chunks.

**Eliminated hypotheses** (each with its dedicated probe):

1. **Fill/descriptor/chunk counts**: Wo@96 and Wq@64+Wo@64 add chunks
   and fills — pass; PAD2 adds zero fills — fails.
2. **Total barrier/descriptor counts**: 183-barrier / 283-descriptor
   configs pass; 172/273 fails; Wo@96 (175/277) passes where Wup@160
   (175/277 — IDENTICAL counts) fails.
3. **Virtual-id assignment/alignment**: PAD shifts (1..12) on failing
   configs change nothing; the passing Wo@96 vs failing Wup@160 pair
   shares the same id layout for the whole FFN region.
4. **Real-id coverage of the FFN region** ("leave one pool real
   free"): ZEOLITE_LAYER_POOLSKIP=79 remaps the round-2 pool onto 91
   reals (footprint ≤ 91, real 79 never reprogrammed) — still fails.
5. **Root-real reprogramming** (a next_same successor on b_rms2's or
   b_w(Wup)'s real — the exact discriminator in the stock map):
   ZEOLITE_LAYER_NOROOT=1 excludes the reals of rms2/all six w
   barriers/sw from the pool and forces next_same_id=MAX on the late
   roots — verified in the emission — still fails.
6. **Just-in-time arming** (late barriers arming from in-FFN
   namesakes): ZEOLITE_LAYER_STRIDE=48/60/64 (reuse stride shrink onto
   the top-S reals) — still fails.
7. **Early chunk-0/1 table-fill slot corruption**: ZEOLITE_LAYER_T01=1
   gates chunks 0/1's table fills on the slot-serialization barrier —
   still fails.
8. **Bootstrap pre-programming**: ZEOLITE_LAYER_BOOTSTRAP=all (every
   virtual id in initial_barriers) — instant status-12 failure (the
   runtime will not pre-program round-2 configs).
9. **The window refresh / in-blob appends**: ZEOLITE_INBLOB_KV=0
   (host-append, no refresh, no append descriptors) fails EARLIER
   (all outputs zero — even the attention never drained).
10. **Fill-list order** (the recorded stage-15 crack hypothesis):
    ZEOLITE_LAYER_FILLORDER=wdo/wod (FFN fills before Wo's, after the
    refresh) — the PASSING 88-chunk config deadlocks with nothing
    past the K/V projections: **the DMA list executes in order with
    head-of-line blocking — the engine cannot skip past the FFN's
    late-rooted blocked fills to reach the refresh**. The two-sided
    fill/refresh split (finding 2) is load-bearing and the recorded
    "let the FFN fills drain during the attention" is INFEASIBLE as
    stated: the fills are inherently paced by the double-buffered
    slots (fill f+2 is gated on variant f's b_c) — no fill can run
    more than ~2 chunks ahead of compute at ANY slot count of 2, and
    CMX cannot hold more slots at full width.
11. **CMX layout / slot sizes / fill byte counts**: inter 6400
    Wup@160 passes with the same 0x78000 slot pair and the same fill
    data sizes as failing configs; FFN fill BYTES are chunking-
    invariant (2·inter·hidden·2) and inter 6560 fails with FEWER
    bytes than the passing inter 7040.

**What survives — the span law, and its context**: the FFN-region
barrier span ≤ 91 in the in-layer context (a ~76-80-barrier pre-FFN
region, 16 round-1 FFN barriers, the rest round-2). The law is NOT a
hardware count limit: the standalone rung-1b FFN blob passes at span
~107 (its region is round-1-heavy — 92 of ~110 barriers are
bootstrap-installed), and the REAL COMPILER's own 404-virtual-barrier
blob (zbarr200.blob, the zgroup-stage compiler-as-oracle artifact)
**was executed on this hardware this stage** (`zeolite exec`, 44.7-ms
job, clean completion — its copy-check mismatch is the expected
conv-vs-copy artifact): 404 barriers on **64 reals** (a permutation,
not identity), **next_same stride 64** (one 52-stride segment), chains
up to **7 configs per real**, a **64-entry bootstrap**, and **WI
enqueues distributed across barrier configs** (work_item_idx/enqueue_
count on many entries) rather than our single tick-time enqueue of all
work items. The boundary is therefore a property of OUR reuse geometry
(96 reals / 92-stride / ≤2 configs per real / one tick enqueue)
interacting with the firmware's managed-schedule player. The best
remaining hypothesis: the player's config-programming walk (the
next_same_id traversal that installs round-2+ configs) has a bounded
reach (~91-92 entries past its current position, or an aggregate
armed-config budget the deep-chain/distributed-enqueue geometry stays
under); the compiler's own scheduler avoids it by construction. The
1:1 npu_compiler translation (the successor initiative) recovers that
logic from source — its barrier-reuse/bootstrap/enqueue emission
(add_bootstrap_barriers.cpp and the barrier-map scheduling files) is
where the real crack lives.

**Forensic tooling added** (all env-gated, emission-neutral by
default; the stock emission and the `zeolite blob` sha256 baseline are
unchanged): ZEOLITE_LAYER_SCHED_DEBUG (the full barrier table
v/name/real/prod/cons/next_same + the fill schedule in list order +
per-variant wait/post masks, and the attn-tail zero forensics on
failure), ZEOLITE_LAYER_PAD/PAD2 (correctly-wired span probes),
ZEOLITE_LAYER_T01, ZEOLITE_LAYER_FILLORDER, ZEOLITE_LAYER_STRIDE,
ZEOLITE_LAYER_POOLSKIP, ZEOLITE_LAYER_NOROOT, ZEOLITE_LAYER_BOOTSTRAP,
ZEOLITE_LAYER_EWAIT (FFN hang localization), and the 32-entry DPU
profiling-buffer dump on failure.

### 8.4 The FFN boundary — CRACKED (stage 21; the historical constraint below)

**The boundary is broken (2026-11-29, §8.4.2): the ring-discipline pool
assignment runs the REAL 8960 FFN in-layer bit-exact — `layer-full`
defaults to the full width, and layer-real/model-real/token-real/
prompt-real run the untruncated FFN.** The historical record:

The real 8960 intermediate needs ≥ 104 chunks at every CMX-legal slot
size (Wup@160 = 56 + Wdown@48/64 = 48/64; bigger chunks overflow the
slot pair past the workspace). **The maximum legal in-layer FFN WAS
intermediate 7040** — Wup@176×40 + Wdown@32×48 = exactly 88 chunks,
78.6% of the real width — and it was what `layer-full` ran by default
(ZEOLITE_LAYER_INTER=7040 restores the historical truncation). The
attention block — the hard part to scale — is at 100% real dims.
Stage 18 re-derived the boundary as the FFN barrier-span law (§8.3.1)
— it was a property of the old reuse geometry, not a hardware limit
(the compiler's own 404-barrier geometry runs), and the crack was the
scheduling-geometry change (§8.4.2) predicted by the npu_compiler
translation's mechanism statement (§8.4.1).

### 8.4.1 THE MECHANISM STATEMENT — what the real scheduler does differently (stage 20, wave 4)

**Derived by RUNNING the translated npu_compiler machinery on our FFN
region's dependency structure** (`tests/vpux_wave4_ffn_gate.rs`: 88
Wup+Wdown chunks, 4 ops each, double-buffered slot deps — the §8.3.1
region; the list scheduler, barrier_info's optimization passes, and the
BarrierSimulator ring walk from barrier_simulator.cpp:421-560 +
linkNextIds :1007-1020, on 64 hardware reals). The measured geometry:

| metric | real compiler (zbarr200.blob) | our hand-rolled | the translated algorithms on our FFN graph |
|---|---|---|---|
| virtual barriers | 404 | 171-223 | 351 (one per dep edge) |
| transitive reduction / merge | — | — | merges NOTHING (0 removed): a chain graph has no redundant edges |
| hw reals | 64 | 96 | 64 |
| reuse stride (next_same distance) | 64 | 92 | **63-67** |
| configs per real (chain depth) | up to 7 | ≤2 | **5-6** |
| bootstrap (pre-programmed reals) | 64 | ~96 (all) | **64** |
| enqueue distribution | across barrier configs | single tick | **89 distinct DMA issue cycles** |

**The mechanism, concretely:**

1. **The real compiler does NOT compress the barrier graph.** Its VPURT
   lowering creates one virtual barrier per dependency edge, and
   barrier_info's optimization (the full transitive reduction +
   same-producer merge, translated and run here) removes NOTHING on a
   streaming chain — every edge is load-bearing. 351 barriers for our
   88-chunk region is the same class as the real blob's 404. Our
   hand-rolled emitters instead try to fit the region into a small pool
   with aggressive reuse (96 reals, 2 rounds) — the geometry the
   firmware chokes on.

2. **The reuse geometry is a RING, and its stride is the hardware
   barrier count.** BarrierSimulator assigns reals from a ring: VIDs are
   armed eagerly in order until all 64 reals are live (the 64-entry
   bootstrap), and a real returns to the ring only after its barrier's
   LAST consumer runs. On our region this yields stride 63-67 and chain
   depth 5-6 — statistically the zbarr200 geometry, NOT our 92-stride /
   2-deep one. **The firmware's config-programming walk (the §8.3.1
   "bounded reach ~91-92" hypothesis) is satisfied BY CONSTRUCTION: the
   next_same successor of any armed config is ~numBarriers (64) VIDs
   ahead — comfortably inside the reach — whereas our 92-stride pool
   places every round-2 config exactly PAST it.** That is why span 91
   passes and 92 fails in our geometry while the compiler's 404-barrier
   blob runs clean.

3. **Enqueues are paced, not ticked.** The list scheduler issues each
   fill DMA at its own cycle (89 distinct DMA issue cycles for 89 DMAs,
   paced by the double-buffer slot gates), and the WLM page split
   (barrier_pages_split.cpp) attaches per-page enqueue DMAs to per-page
   barriers — the distributed work_item_idx/enqueue_count of the real
   blob. Our emitters post every work item at one tick, which front-
   loads the config walk.

**The crack, for the hand-rolled emitters:** switch the barrier pool to
the ring discipline — reuse stride ≈ 64 (the hardware barrier count),
chains as deep as the region needs, bootstrap = the full real
population, and paced enqueues. This is a bounded, local change to the
emitter's pool assignment (the dependency structure, fills and computes
stay as they are); the firmware interaction it fixes is characterized
above. (Longer term the wave-5/6 scheduler + assign_physical_barriers
translation replaces the hand-rolled geometry wholesale — byte-equal to
the real compiler by construction.)

Honest scope: the cycle costs in the experiment are structural
stand-ins (the VPUNN boundary, recorded), and the fill/compute overlap
requires the prefetch pass (prefetch_data_ops.cpp — the recorded next
scheduler increment; without it the translated core schedules data ops
just-in-time). Neither affects the barrier-geometry conclusions, which
depend only on the dependency structure and the ring discipline.

### 8.4.2 THE CRACK (stage 21, 2026-11-29) — the 88-chunk boundary is broken, the real 8960 FFN runs

**LANDED.** The emitters' barrier pool assignment now carries the ring
discipline — and the full-width FFN (intermediate 8960, 120 streamed
chunks, barrier span 123 > the old law's 91) executes in-layer
BIT-EXACT. `layer-full` defaults to 8960 (the real Qwen3-1.5B width;
`ZEOLITE_LAYER_INTER=7040` restores the historical truncation), and
layer-real / model-real --layers 28 / token-real / prompt-real all run
the untruncated FFN.

**The geometry that cracked it — the HYBRID ring** (workload_layer.rs
+ workload_shave_act.rs):

| metric | old map (stage 18) | the hybrid ring (stage 21) |
|---|---|---|
| round-1 (bootstrap) | identity, first 96 VIDs | identity, first 96 VIDs (UNCHANGED) |
| round-2+ reals | 4..95 (92 reals) | **4..67 (the 64-real ring)** |
| reuse stride | 92 | **64 past the first wrap** |
| chain depth at 204 VIDs | 2 | **3** |
| enqueue pacing | single tick | **the FFN trio (Wup/Wdown/res2 work items) enqueues at the last PV head's barrier** — causally strictly before every barrier they wait; the SHV work item stays at the tick (its rms1 invocation waits b_in) |

The first wrap keeps stride 92 (round-2 starts at VID 96 = bootstrap
size + 4); every successor past that is 64 VIDs ahead — inside the
firmware's ~91-entry config-programming reach (§8.3.1), where the old
map placed round-2 configs exactly past it. ZEOLITE_LAYER_RING=0
bisects back to the old map (its stage-18 probes intact);
ZEOLITE_LAYER_PACE=0 bisects the enqueue pacing; ZEOLITE_LAYER_
RING=pure reproduces the FAILED pure ring (below).

**Why the pure ring fails — the early-release hazard (hardware-found,
the one new mechanism this stage):** the faithful BarrierSimulator
geometry (bootstrap 68, stride 64 from VID 4) deterministically
corrupts the Wo chunks 2+ at EVERY width — including the previously
passing 7040. A parked DMA fill waiting real r is released by the
FIRING of whatever config is installed on r at poll time: the pure
ring puts Wo's chunk barriers (VIDs 68+) onto reals 4.. whose round-1
configs (b_rms1, the Wq chain) are still armed when the engine polls
Wo's early fills — the fill releases at b_rms1's firing and clobbers
the KG slots. The old map never hit this because its round-1 identity
bootstrap makes every early-polled fill wait its OWN config, and its
recycled reals are only waited by deep-FFN fills polled long after the
round-1 configs fired. The hybrid keeps exactly that property and
changes only the reuse stride — the compiler's own answer to the same
hazard is pacing the fills out of the engine's early window (the WLM
page split's per-page enqueue DMAs, barrier_pages_split.cpp — the
compiler's `barrier_computation.cpp` simulation enforces the same
invariant, `to_virtual[real] == vid` at consumption time, and its
`start_after`/`clean_after` fields are documented as MEANINGLESS under
WLM — the pacing there is the enqueue distribution, which our
distributed WI enqueues mirror at work-item granularity).

**The new boundary, characterized honestly:** the ring LIFTED the FFN
span law from 91 to ~131-150, it did not remove it. Bisected with
ZEOLITE_LAYER_INTER (Wup@160/Wdown chunking as the emitter picks):
inter 8960 (span 123) / 10240 / 11264 (span 131) PASS; inter 10752
(span 151) / 11776 (span 191) / 12288+ FAIL — the signature unchanged
(attn chunks 2+ corrupt). The real model needs only span 123, so the
8960 gate is solid; the residue is recorded for the wave-5/6 scheduler
translation (the full barrier_simulator/barrier_computation port with
paced fills — the recorded path to a boundary-free geometry).

**The standalone streamed-GEMV generalization (the lm_head stretch):**
the same hybrid ring in workload_shave_act lifts the standalone
streamed MatMul from its 128-virtual cap (~120 chunks) to **384
chunks in one job, bit-exact** — proven on the exact token-path head
shape [1,1536]x[1536,N]@160 with pseudorandom weights: N=61440 (40.4%
of the 151936 vocab) PASS, N=69120 fails on the CMX task-list assert.
The full-vocab NPU lm_head is therefore NO LONGER barrier-blocked: the
new blocker is the CMX task-list x slot-size product (~576 B of
descriptor list per 160-wide chunk against the 480-KB double-buffered
slot pair — the full 950-chunk head's lists alone overflow the
1.44-MiB workspace). The full head is a PANE-STREAMING result: 3 jobs
of <= 384 chunks cover the vocab, each well inside the proven
geometry. Recorded follow-up: wire the real lm_head weights + the pane
loop into the token path — **DONE as stage 22 (§8.7)**: the 3-pane
head runs the real weights at 19 ms/step (the host head it replaces
cost 2212 ms/step release) and is token-real's default head.


### 8.5 Gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| (a) t=0 single forward | **PASS** — step 0 of the loop, all 6 outputs bit-exact, 11.5 ms first-run |
| (b) THE GATE `layer-full --steps 8` at the REAL 8960 (stage 21) | **PASS** — 8/8 steps ALL 6 outputs + kv_history BIT-EXACT, ~4.5 ms/step (PACE on and off) |
| (b-pre) `layer-full --steps 8` at the historical 7040 | **PASS** — unchanged (the ring is a no-regression there) |
| real-model chain at 8960 | layer-real --steps 8 PASS (in-envelope); model-real --layers 28 PASS (4.52 ms/layer-submit); token-real --layers 28 PASS; prompt-real PASS |
| the standalone head shape | 1536x61440@160 (384 chunks, 40.4% of the vocab, one job) BIT-EXACT — the lm_head stretch (§8.4.2) |
| scaled no-regression | layer --steps 8 (plain + --random, both widths), layer-prefill --prompt 4 --hist 2, --prompt 4 --steps 4 PASS; all exec*, decode, copy* PASS; 15 compile fixtures + mnist_full (--exec/--npu-head/--image 0-7) PASS; `zeolite blob` sha256 unchanged; 627 tests green; fmt clean |

### 8.6 THE STATEMENT (stage 21)

**The REAL full-width Qwen layer runs on zeolite**: the real 1.5B
geometry — hidden 1536, 12 Q / 2 KV heads at head_dim 128, GQA ratio
6, RoPE, masked softmax, both residuals, AND the full 8960-wide FFN —
every projection weight-streamed through 540-KB double-buffered KG
slots, the barrier graph on the 96-id pool with the 64-real
ring-discipline reuse (stride 64, §8.4.2), executing autoregressive
decode on the NPU bit-exactly against the CPU reference at ~4.5
ms/step. The 88-chunk boundary that capped the FFN at 78.6% width is
CRACKED; the honest residue: the new span law (~131-150, §8.4.2) and
the lm_head, whose full-vocab NPU form is a 3-pane streaming job
(blocked by CMX task-list space, not barriers — DONE as stage 22,
§8.7: the 3-pane head is the token-real DEFAULT, 19 ms/step). What
remains to the real 1.5B model: int4-on-the-wire, and a release
build of the host loop.

### 8.7 THE NPU 3-PANE LM_HEAD (stage 22, 2026-11-29)

**LANDED.** The full-vocab `[1,1536]x[1536,151936]` head GEMV — the
biggest per-step cost left in the real-model decode path (the host
head: **2212 ms/step** release, same-session measured) — runs on the
NPU as **THREE standalone streamed-GEMM blobs** at **19 ms/step**
(116x), real weights, `token-real`'s DEFAULT head since this stage
(`--host-head` restores the CPU head; the reference chain always keeps
the exact host head — the gate is unchanged). New subcommand
`zeolite head-real` (the standalone gate); the real-weights injection
is `FfnConfig::real_mm_weights` (the dequanted f16 matrix, used
IDENTICALLY by the blob builder and `ffn_reference`).

**The pane math** (from the §8.4.2 characterized boundary — 384 chunks
PASS, 432 FAIL on the CMX task-list assert):

- the vocab 151936 at the proven 160-wide stream chunk needs
  ceil(151936/160) = **950 chunks** — 2.5x the 384-chunk boundary, so
  the minimum pane count is ceil(950/384) = **3**;
- each pane is ONE standalone streamed-GEMM blob (the §8.4.2 emitter
  with the hybrid ring), partial logits in its own DDR output buffer,
  the panes submitted sequentially (the blobs share the CMX workspace
  address map — the device must serialize them, and the queue does;
  overlap is NOT assumed);

| pane | outputs (padded) | chunks | te panes (<=8192, 160-divisible) |
|------|------------------|--------|----------------------------------|
| 0    | 61440            | 384    | 8 x 7680                         |
| 1    | 61440            | 384    | 8 x 7680                         |
| 2    | 29440            | 184    | 4 x 7360                         |

Pane 2 covers the vocab remainder 29056 **plus 384 zero pad rows**
(152320 padded rows total): the vocab is not a multiple of 160, and the
te-pane width must be both <=8192 and a multiple of the stream chunk —
29120 = 4x7280 FAILS the emitter's assert (7280 not 160-divisible);
29440 = 4x7360 is the smallest 160-aligned cover. Pad rows are
all-zero f16 weights (logit exactly 0.0); the concatenated argmax
scans only [0,151936). ~576 B of invariant+variant descriptor list per
chunk: pane 0/1 carry 384x576 = 221 KB of lists against the 1.44-MiB
workspace alongside the 480-KB double-buffered slot pair — at the
measured boundary; the full 950-chunk head's 547 KB of lists is what
overflows it.

**The decode step with the NPU head** (`run_real_token_gate`): real
embedding → 28 NPU layers → HOST final RMSNorm (1536 elements, the
pinned f16 model with the real gamma — trivially cheap, kept host) →
the 3 pane blobs (one shared input BO, sequential submits) → host
argmax over the concatenated f16 logits (134k lanes, a trivial scan).
The argmax itself stays host by design (not a gate to move).

**The gates** (hardware, /dev/accel/accel0, release, run twice —
deterministic):

| gate | result |
|---|---|
| (a) staged, per pane shape, integer contract | `exec-shave-act` `ZEOLITE_FFN_SPEC=1536x61440@160` and `1536x29440@160` **BIT-EXACT** (61440 re-confirms §8.4.2; 29440 first run) |
| (b) `head-real` (real weights, real final-norm'd embedding-row inputs) | **PASS** — every pane ENVELOPE WITHIN BOUNDS vs the dataflow reference (k-ascending f32 + one PPE f16 round) at within-16-ulp **1.000, MAX 1 ULP**, zero sign flips; concatenated argmax == the exact host head's argmax 4/4 inputs, top-10 overlap 10/10, top-logit deltas <= 0.0009 |
| (c) THE GATE `token-real --layers 28 --steps 4 --npu-head` | **PASS** — 4/4 steps argmax MATCH vs the CPU reference chain, top-10 9-10/10, top-logit deltas <= 0.0004; the per-layer envelope drift at depth is the KNOWN stage-18 L=28 phenomenon (printed, never absorbed); L=1 also PASS (4/4, 10/10) |
| no-regression | the full battery — layer-full (8960), layer-real, model-real L=28, token-real host-head, prompt-real, all exec*, decode, copy*, the compile fixtures + mnist_full (--exec/--npu-head/--image 0-7), `zeolite blob` sha256 unchanged, 639 tests, fmt — **ALL PASS** (the commit log has every line) |

**The timing** (same session, release, L=28, 4 steps):

| head | ms/step | note |
|---|---|---|
| host (the before) | **2212** | 2 x 233 MB u8-pc GEMV, single-threaded |
| NPU 3-pane (the after) | **19** | 31-33 ms first-run (cold), 18.8-19.2 warm; 116x |

End-to-end NPU compute per decode step: 28 x 4.9 ms/layer-submit
(~137 ms) + 19 ms head = **~156 ms/step** — the wall (~6 s/step) is
now the CPU reference chain (3.5 s/step) + the reference-side host
head, i.e. VERIFICATION overhead, not the pipeline. Setup once per
process: layer dequant 5.7 s + 28 graphs 2.5 s + head panes 3.9 s
(dequant 2.3 + 3 blobs/graphs ~1.6); peak RSS 4.72 GB at L=28.

The honest residue: the pane count is a TASK-LIST boundary workaround,
not a scheduler feature — the wave-5/6 barrier_computation port with
paced fills is the recorded path to a boundary-free geometry (and with
it, possibly fewer/wider panes); the f16 logit rounding is inherent to
the ODU output class (the envelope shows it is 1-ulp clean, and the
argmax gate holds); pane-internal fill/compute overlap was NOT
pursued (the panes serialize on the shared CMX map by construction).

## 8.8 The qkv biases — stage22-qkv (the KG word-3 PPE path)

The real model's trained q/k/v biases ride the projections' KG table
word 3 (f32 bits; q/k rope-permuted within head blocks exactly like
their weight rows so entry e carries the bias of the physical row at
e); the CPU reference adds the same f32 bias to the accumulator
before the single f16 round. Full record:
docs/real-weights.md §10 + docs/dpu-field-derivation.md "The KG word-3
bias (stage22-qkv)".

- **The DPU order, hardware-pinned**: the PPE FP pipeline applies the
  bias BEFORE the scale — `out = (acc + word3)·word2` (the
  exec-dpu-mm discriminator: M1 64/64 bit-exact, M2 0/64 at
  b·(1−s) = 2.25), exactly what getBiasFunc's pre-division of the
  bias by the weight scale implies (nce_sparsity.cpp:92-99). On this
  f16 path word 2 = 1.0 → `f16(acc + bias)`, the stage-11 conv-bias
  model.
- **The envelope recharacterization** (layer-real's probs sub-bar):
  the trained biases PEAK the attention — scores reach ±61 where the
  bias-free class sat near 0 — so the softmax amplifies the
  irreducible 1-ulp GEMV-order score noise (scores_masked is max 1
  ulp, CLEANER than bias-free's 375) by e^δ−1 ≈ 3% per lane ≈ 30-55
  ulp at f16 normal probs. The bar is now score-relative,
  `2 + 1024·(e^(Σ|δ|)−1)` over the step's differing score lanes: it
  degenerates to the original max-2-ulp bar in the small-score regime
  (the bias-free A/B ZEOLITE_REAL_NO_BIAS=1 still passes the ORIGINAL
  bar) and bounds the amplification in the peaked regime. The
  within-16-ulp ≥ 0.90 and non-finite-hard bars are UNCHANGED.
- **Gates**: layer-real (envelope PASS, run twice), model-real
  --layers 28 (224/224 within bounds), token-real --layers 28 (argmax
  MATCH), prompt-real (8/8 argmax MATCH — the bias CHANGES the
  predictions vs the bias-free chain, as expected for a formerly
  documented modification); the full battery + blob sha256 unchanged.
  Timing impact: none (word 3 rides bytes that already stream).

## 9. The multi-layer model — stage 16 (from "a layer" to "a model")

**LANDED (2026-11-29).** `zeolite model --layers L --steps N` chains L
full-width Qwen layers: layer i's output IS layer i+1's input, each
layer with its OWN weights and its OWN KV window, every layer-step
verified bit-exactly against the chained CPU reference. **L=2 and L=4
gate PASS** (all 6 outputs per layer per step + every layer's
kv_history bit-exact, random fractional f16 tokens, run twice
identical), at **~4.6–4.8 ms/layer-submit NPU** — linear in L
(~18.6 ms/step at L=4).

### 9.1 The composition design — SEQUENTIAL BLOBS

The full-width layer uses 98.7% of the CMX workspace (cursor
0x1536C0 of the 0x168000 limit = 1,388,224 of 1,474,560 B; headroom
86,336 B) and 204 virtual barriers on the 96-id pool. Multi-layer
composition was evaluated both ways:

- **(a) SEQUENTIAL BLOBS (the design, green)**: L graphs, one per
  layer, L execute calls per step — the host feeds layer i's
  `layer_out` as layer i+1's `token` input between submits (a 3-KB
  device→host→device copy; the reference chain consumes the same
  device-computed values, so every per-layer gate is exact regardless
  of the chain). This is how the real system handles
  NPU-memory-constrained models — one layer's working set resident at
  a time, the weights re-streamed per layer per step (~66 MB/layer/
  step through the shared-in-design 540-KB slot pair). Host state per
  layer: one KV window BO (8 KB here); the cos/sin/mask schedules are
  shared (position-dependent only).
- **(b) ONE BLOB with L layers: INFEASIBLE at full width, on two
  independent measured constraints.** (1) **CMX**: a second in-blob
  layer adds ~180 KB — its activation set (~100 KB: q_rot, the three
  score blocks, probs, pv, res1, xn2, the 2×7040 up/swish pair, down,
  out) + its invariant/variant lists (176 × 576 B ≈ 82 KB, measured
  0xC4A0 + 0x7D20) + SHV task structures (~4 KB) — against the
  86,336-B headroom; the KG slot pair is shared (weights stream
  sequentially) so slots do NOT multiply, but the overage is ~2×.
  Reclaiming it means shrinking the slot pair below ~490 KB, which
  drops the max Wup chunk 176→160 and pushes the FFN to 92 chunks —
  past the **88-chunk in-layer streaming boundary** (§8.3 item 6), the
  second, independent blocker (already AT 88 at the maximum legal
  intermediate 7040). The barrier count is NOT the binding constraint:
  204×L virtual ids on the 96-id pool need ⌈(204L−96)/92⌉ reuse
  rounds, which the firing-order `next_same_id` mechanism supports in
  principle. Sequential blobs is the honest fallback — and the real
  system's own shape.

### 9.2 The per-layer weights — the salt

`QwenLayerSpec::salt` (the layer index) mixes a per-layer key
(`lkey(salt) = salt·0x9E3779B9`, XOR-identity at 0) into every
deterministic weight generator: the Wq/Wk shared signed permutation
(shifted by `salt·104729 mod hd` — still bijective; the head-block ==
group-block equality that carries the dominance contract reads the
SAME function on both sides), the Wv/Wo signs, and the Wup/Wdown hash
mixers. Every algebraic contract is salt-invariant (pinned by tests);
salt 0 is bit-identical to the single-layer emitters, so all prior
blobs and gates are unchanged.

### 9.3 The numerics of the chain (why random f16 composes)

The RMSNorm at every layer boundary is self-balancing: whatever
magnitude layer i's residual stream carries (measured: res2 lands in
±[1, 30] from the ±[0.25, 2] token class), `xn1 = x·ir·256` with
`ir = f16(1/√Σx²)` returns the normed row to the same ±[1.6, 13] band
(the layer-full --random class), so every layer's scores, swish args
and FFN products stay inside the pinned kernel domains — no integer
data contract is needed at any depth. The softmax is genuinely
fractional (not one-hot) on this data; the pinned expf models carry it
bit-exactly.

### 9.4 The gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| (a) `model --layers 2 --steps 8` | **PASS** — 16/16 layer-steps ALL 6 outputs BIT-EXACT, both layers' kv_history 4096/4096 BIT-EXACT, run twice identical, ~4.8 ms/layer-submit NPU |
| (b) `model --layers 4 --steps 8` | **PASS** — 32/32 layer-steps + 4×kv_history BIT-EXACT, ~4.6 ms/layer-submit (~18.6 ms/step), linear in L |
| no-regression | layer-full --steps 8, layer --steps 8 (plain + --random), layer-prefill (--prompt 4 --hist 2, --prompt 4 --steps 4), exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm / exec-shave / exec-shave-act / exec-softmax / exec-attn / exec-rope / decode / copy / copy2 / copy3 PASS; all compile fixtures + mnist_full (--exec / --npu-head / --image 0-7) PASS; `zeolite blob` sha256 unchanged (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96); 370 tests green; fmt clean |

### 9.5 What the MODEL needs beyond this

1. **The embedding + lm_head**: a token-embedding lookup (a DMA/gather
   from a DDR table — no compute) and the final
   hidden→vocab projection (a streamed GEMV exactly like Wq, N=vocab
   ≈ 151k → ~1182 chunks... needs the chunk-boundary crack or a
   K-split pane strategy; the mechanics are all proven).
2. **The 88-chunk boundary crack** (§8.3 item 6): a fill-scheduling
   change that lets the FFN chains' weight fills drain during the
   attention — the gate to the real 8960 intermediate AND to fewer,
   larger chunks at lm_head width.
3. **int4-on-the-wire** (the gap doc §3.4): the weight-stream traffic
   is the per-step cost driver (~66 MB/layer/step); int4 weights halve
   it. The KG table's sparse-map word already carries the sparsity
   machinery the NCE supports.
4. **L=28** (the real model): purely mechanical from here — 28 graphs,
   ~530 MB of blob constants, ~4.7 ms × 28 ≈ 130 ms/step projected at
   the measured per-layer rate (the debug-build host reference, not
   the NPU, is the current wall).
5. **Prefill at depth**: `layer-prefill`'s M>1 chunk machinery is
   M=1-only under streaming (the oracle schedule constraint); a
   multi-layer prefill needs either the M>1 streamed form or L×M=1
   submits per prompt token.

## 10. The model bookends — stage 16 (`zeolite token`)

The layer's input and output paths completed (src/bookend.rs): the
DECODE STEP of the model — token id → embedding row → the full-width
layer on the NPU → lm_head → argmax → the predicted token, one command.

**The embedding is a pointer, not a task.** The [vocab, hidden] f16
matrix lives in one NPU-visible BO; per step the layer blob's `token`
input argument is bound directly at `embed + id*hidden*2`, and the
blob's existing input DMA streams exactly that row. Zero per-step
copies, zero extra tasks/barriers — the lookup the OV IR expresses as a
2.3-million-way `Gather` is a 3-KB row select, and the host (or the
pointer binding itself) is the right tool. The NPU-side 1-hot GEMV
formulation is recorded and rejected: it would stream the entire
embedding matrix per step to multiply it by a basis vector.

**The lm_head stays host** (the stage11-head sanctioned CPU-head
hybrid): `layer_out` returns from the NPU as it already does; the host
applies the [hidden, vocab] f32-accumulate GEMV and argmaxes. The
NPU-side streamed form is blocked by chunk arithmetic, not by will:
vocab 151936 needs ≤192-output chunks (two double-buffered KG slots in
the 1.36-MiB workspace) = 792+ chunks, against the 120-chunk standalone
(rung 1b) and 88-chunk in-layer (§8.3) proven boundaries — an
order-of-magnitude gap that only a multi-JOB streaming design (re-submit
per chunk group, partial logits accumulated in DDR) could close.
Recorded as the follow-up; the host path is what a real system does for
a head this shape anyway.

**Gates** (debug AND release, identical predictions): 8 steps, random
token ids, embedding rows in the expf-pin band — every step all 6 layer
outputs bit-exact, logits 1000/1000 bit-exact vs the reference path
(same host GEMV on bit-exact inputs — the GEMV itself is pinned by the
order-independence test under the dyadic integer contract), the
cross-order check (k-ascending vs pairwise tree) 0-25 final-ulp diffs
per step with the prediction stable, kv_history bit-exact with no host
append. Scale test at the real vocab 151936: 33 ms/step multithreaded
against a stored 466-MB f16 matrix = 14.1 GB/s of weight streaming
(scalar single-thread: 162 ms / 2.9 GB/s — the LUT conversion path
matters). The full decode step: **npu ~4-5 ms + host lm_head 2 ms
(gate vocab) ≈ 7 ms/token** — the model skeleton's per-layer cost.

**The skeleton**: embedding (host) → full-width layer (NPU) → lm_head
(host) → argmax. Multi-layer composition is the remaining structural
gap: N layers need either N blob submissions sharing the KV window BOs
(hidden state through DDR, the host loop — the OV plugin's own design,
§2.1 of the gap doc) or CMX-resident chaining within one blob (the
multi-conv chain machinery, at a CMX budget that forces weight
streaming per layer anyway). With 28 layers at the measured 4 ms/step
the NPU floor is ~115 ms/token before the FFN boundary crack and int4
weights — consistent with the gap doc's §3.5 honest projection.
