# Real trained weights through the zeolite stack — stage 17

**LANDED (2026-11-29).** The mission: run DeepSeek-R1-Distill-Qwen-1.5B's
REAL TRAINED WEIGHTS end-to-end through the translated stack — extraction
from the OpenVINO IR, dequant, the full-width NPU layer, the decode step
(embedding → NPU layer → full-vocab lm_head → argmax), and multi-layer
scaling. New subcommands: `zeolite layer-real`, `zeolite token-real`,
`zeolite model-real`; new module `src/ov_model.rs`.

The model lives at `~/.cache/zeolite/deepseek-r1-1.5b/`
(`openvino_model.xml` 2.4 MB + `openvino_model.bin` 1,143,694,157 B —
downloaded this session; the earlier census runs had only the .xml).
`ZEOLITE_OV_DIR` overrides. The .bin is read POSITIONALLY (`read_at`) —
never copied, never staged in `/tmp`.

## 1. The extraction and dequant design

Per the census (docs/llm-npu-gap.md §1.2), confirmed by parse:

- **Linear weights** (`q/k/v/o_proj`, `gate/up/down_proj`): int4-gq —
  Const i4 `[N, G, 128]` (group size 128) dequantized in-graph as
  `Convert f16 → Multiply` by an f16 `[N, G, 1]` per-group scale. NO
  zero-point. Host dequant at load: `w = f16(nibble × scale)`, one f16
  round per element (the f32 product of two f16 values is exact, so one
  RNE round IS the correctly-rounded f16 multiply — the IR's own chain).
- **Bookends** (`embed_tokens`, `lm_head`): u8 per-channel asymmetric —
  `w = f16((u8 − zp) × scale)` with u8 zp `[V,1]` and f16 scale `[V,1]`.
- **Norm gammas**: anonymous f32 Consts `[1,1,1536]` feeding each
  `.../aten::mul/Multiply_1` — found by EDGE WALK (the IR's `<edge>`
  list), not by name (they have none). `model.norm.weight` the same way.
- **qkv biases**: bf16 Consts, 28 × {1536, 256, 256} — extracted
  (widened exactly to f32), APPLIED since stage22-qkv (§10).
- **RoPE**: the IR's own inv_freq Const `[1,64,1]` (read, not
  recomputed; verified == `10000^(−i/64)` element-wise).

### The nibble convention — cross-validated against the original checkpoint

OV's sub-byte packing is LSB-first (`ov-src
src/core/dev_api/openvino/core/type/element_iterator.hpp:67-69`,
`is_lsb_packed` true for every type but u1; the BitProxy's shift starts
at 0), signed two's-complement nibble. **Validated decisively** against
`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` `model.safetensors` (HTTP
Range reads of layer-0 `q_proj.weight`, a few MB):

- `round(orig / scale) == nibble` on **128/128** elements of group 0;
- the group scale equals `max|orig| / 8`;
- dequant-vs-original correlation **0.9928** over 60 random groups (the
  residual is the encoder's own int4 noise: max |err| 0.0371 ≈ 3.5
  quanta — not a decode bug).

## 2. Honest model deviations (applied IDENTICALLY to blob and reference)

1. **FFN width 7040 of the real 8960** — the in-layer 88-chunk streaming
   boundary (docs/layer.md §8.3). gate/up truncated to their first 7040
   rows, down to its first 7040 columns: 78.6% of the FFN channels
   survive. THE MODEL IS MODIFIED — recorded, not hidden. The full-width
   8960 FFN is hardware-proven standalone (rung 1b).
2. **The RoPE channel permutation** — the blob's `rope_ilv` kernel is
   INTERLEAVED (pair (2i, 2i+1)) while the real model uses NeoX
   rotate-half (pair (d, d+hd/2); the IR's Slice/Concat rotate-half).
   Folded into the WEIGHTS: Wq/Wk rows permuted within each head block
   (physical 2i := logical i, 2i+1 := logical i+hd/2), cos/sin rows
   pair-duplicated. An ALGEBRAIC IDENTITY: Q and K are permuted
   identically so every QK^T dot is unchanged; V and Wo stay natural
   (RoPE does not touch V). Pinned by test against the raw dequant.
3. **The f16 execution class** — the blob pipeline is f16 end-to-end
   (the pinned act-kernel models); the real IR runs the residual stream
   in f32. Gammas round f32→f16 once; cos/sin f64→f16 once. Same on both
   sides. (The real layer-0 gamma carries 12 NEGATIVE values, min
   −0.115 — R1-distill's own trained weights.)
4. **qkv biases** — APPLIED (stage22-qkv, §10): the KG word-3 path,
   hardware-proven, both sides identical. RETIRED as a deviation.

## 3. Gate outputs — the honest numerics characterization

### `layer-real` (gate 2): layer 0, 8 steps, real embedding-row inputs
### (BOS 151643 then deterministic ids), real RoPE tables, 1/sqrt(128) QK scale

Hardware (/dev/accel/accel0), debug AND release, **run twice — outputs
IDENTICAL (deterministic)**, ~5.2 ms/step NPU job:

- every step: job status 0, all 6 outputs + kv_history returned;
- **NOT bit-exact** — the honest standard was attempted and
  characterized: the DPU GEMV summation order is not the reference's
  sequential-f32 order (the stage-14 recorded class — "no simple
  candidate order fits"), so real-fractional 1536-term rows land at
  last-ulp distance. Measured per output (8 steps):
  - `probs` (softmax): 91–100% exact, **max 1 ulp** — the pinned
    softmax/expf models HOLD on real activations;
  - `scores_masked`: 62–98% exact, max ~375 ulp (near-cancelling lanes);
  - `new_kv`/`layer_out`/`attn_out`/`res1` (the GEMV outputs): 26–95%
    exact, dominated by 1–2 ulp, long tail to ~1000 ulp on subnormal
    near-cancelling sums, sign flips ≤ 2/1536;
  - `kv_history`: follows `new_kv` (the window holds the differing K/V
    rows — same root cause).
- **THE GATE** (never claimed as bit-exactness; the mnist-real-image
  precedent): the real-weight noise ENVELOPE — no non-finite hw values,
  ≥ 90% of every output's elements within 16 f16 ulp, probs max 2 ulp.
  **PASS WITHIN BOUNDS** at 0.94–1.00 within-16-ulp fractions.

### `token-real` (gate 3): the REAL DECODE STEP

token id → real embedding row (zero-copy row binding) → full-width NPU
layer 0 (real weights) → HOST HEAD (final RMSNorm with the real
`model.norm` gamma + the **full-vocab 151936 lm_head GEMV** over the
real u8-pc weights, f16-dequant → f32 k-ascending MAC — the IR's own
chain, the sanctioned CPU head) → argmax → the predicted token feeds
the next step (the true decode loop, BOS-seeded).

Hardware, debug AND release with IDENTICAL predictions:

- **every step's prediction MATCHES the CPU reference's argmax** —
  PASS;
- top-10 logits overlap **10/10** per step; top-logit deltas ≤ 1e-4;
- the predicted token is BOS (a 1-layer prefix of a 28-layer model with
  the truncated FFN — semantically expected; the gate is reference
  agreement, which is what holds).

### `model-real` (gate 4): multi-layer scaling

L chained sequential blobs, EACH with its real weights (layer l's
device layer_out feeds layer l+1's token):

- **L=2 × 8 steps** and **L=4 × 4 steps**: every layer-step job status
  0, envelope WITHIN BOUNDS on all 6 outputs of every layer, **PASS**;
- ~**4.6 ms/layer-submit NPU** (linear in L — the pseudorandom model
  gate's own 4.6–4.8 ms; the real weights cost nothing extra: the same
  bytes stream through the same KG slots).

## 4. Timing summary

| gate | NPU | host | notes |
|---|---|---|---|
| layer-real (8 steps) | 5.2 ms/step | — | debug ≈ release |
| token-real (4 steps) | 6.2 ms/step | head 2.7–5.1 s/step release (8–12 s debug) | the head is TWO full-vocab GEMVs (hw + ref), single-threaded, per-element software f16 dequant — the bookend's 33 ms/step stored-matrix multithreaded number shows the optimization headroom. SUPERSEDED (stage 22, §8): the NPU 3-pane head is the default, 19 ms/step |
| model-real L=2/L=4 | 4.6 ms/layer-submit | reference ≈ 1.9–3.6 s/step debug | L=4: dequant+build 10.4 s once |

## 5. What remains to a full real-model decode

1. **The FFN width** — the 88-chunk in-layer streaming boundary (the
   real 8960 needs ≥ 104 chunks). The standalone rung-1b FFN blob runs
   120 chunks; cracking the boundary (or a multi-job layer split)
   restores 100% of the model.
2. **The qkv biases** — **DONE (stage22-qkv, §10)**: the KG weight-table
   word-3 bias path, hardware-proven on the GEMV class (the order probe:
   the DPU applies the bias BEFORE the scale), applied identically to
   blob and reference.
3. **int4-on-the-wire** — the dequant happens on the host at load
   (the sanctioned first step, gap doc §3.4 option 1); the NCE's
   compressed-weight modes for native int4 KG tables are the separate
   offline mission.
4. **The lm_head on the NPU** — **DONE (stage 22, §8 below)**: the
   3-pane streamed-GEMM head runs the real weights (envelope max 1 ulp,
   argmax MATCH on every gated step) at 19 ms/step vs the host head's
   2212 — and is `token-real`'s DEFAULT (`--host-head` restores).
5. **Prefill at depth** (§9.5 of layer.md) — unchanged from the
   pseudorandom model's open list.

## 6. STAGE 18 — the L=28 full skeleton: the memory architecture

**LANDED (2026-11-29).** `model-real --layers 28`, `token-real --layers
28`, `prompt-real`: all 28 layers of DeepSeek-R1-Distill-Qwen-1.5B with
their real trained weights, chained on the NPU.

### 6.1 The decision data (examples/l28_measure.rs, release, laptop)

| quantity | per layer | x 28 |
|---|---|---|
| dequant (`layer_weights`) | 259 ms | 7.3 s (once) |
| blob build (`build_layer_blob_w`) | 77 ms | 2.2 s (once) |
| dequanted f16 weights | 54.3 MB | 1.52 GB |
| blob bytes (riding in the Graphs) | 54.7 MB | 1.53 GB |
| CPU reference (`layer_reference_chunk_w`) | 118 ms/layer-step | 3.3 s/step |

### 6.2 The options, measured

- **(a) disk LRU of dequanted layers under ~/.cache/zeolite/** — the
  full set is only 1.52 GB (NOT the feared 2.1 GB: the FFN truncation
  to 7040 and the f16-not-f32 storage both shrink it); with 23 GB
  available a disk cache is pure complexity — REJECTED.
- **(b) re-dequant per submit** — 259 ms x 28 = 7.3 s ADDED to every
  step (the L=4 gate's own 10.4 s build cost was the warning);
  REJECTED.
- **(c) per-layer on-demand dequant at blob-build time, the dequanted
  layers resident in the weights cache** — CHOSEN. Each layer's
  `RealLayerWeights` is built once (7.3 s total), used for BOTH the
  blob and every reference step, and stays in RAM; the blob bytes ride
  inside the initialized `Graph`s (the ElfParser's device BOs hold the
  weights the NPU streams). MEASURED PEAK RSS at L=28: **3.29 GB**
  (weights 1.52 + blobs ~1.53 + working set), on 30 GB RAM — fits with
  7x margin. Nothing is staged under /tmp (the .bin is read
  positionally, `read_at`, as since stage 17).

### 6.3 The gates at L=28 (release, /dev/accel/accel0)

- **model-real --layers 28 --steps 8**: 224 layer submits, job status 0
  on all, the REAL-WEIGHTS ENVELOPE **WITHIN BOUNDS on every one of the
  224 layer-steps** (no non-finite, ≥ 90% within 16 ulp, probs max 2
  ulp) — the stage-17 gate UNCHANGED and holding at 28x depth on the
  LCG-token dataset. PASS. ~3.8-4.6 ms/layer-submit NPU (linear in L;
  the wall is the reference, 3.3 s/step, and the once-off 9.5 s
  dequant+build).
- **token-real --layers 28 --steps 4**: the FULL-MODEL decode step —
  real embedding → 28 NPU layers → real final-norm + FULL-VOCAB
  151936 lm_head → argmax. **Every step's prediction MATCHES the CPU
  reference chain's argmax** (the chain feeds hw outputs forward on the
  hw side and reference outputs on the reference side — each side
  self-consistent, the divergence growing by construction). Top-10
  overlap 10/10, top-logit deltas ≤ 6e-4. PASS.
  - THE HONEST DEPTH CHARACTERIZATION: on this BOS-input class, 134 of
    the 672 field comparisons drift below the L=1-calibrated
    within-16-ulp-0.90 bar (measured minimum ~0.865, max ulp ~2000 on
    near-cancelling subnormal sums, ZERO non-finite) — the 1-2-ulp GEMV
    diffs of every layer COMPOUND through the residual stream, exactly
    the anticipated depth phenomenon. The token-real gate (since stage
    17) is the ARGMAX MATCH; the drift is printed per field, never
    absorbed. model-real's LCG dataset stays within the bar at the same
    depth — the envelope is input-class-dependent at L=28, which is
    itself a recorded finding.
- **prompt-real** (the real prompt): BOS 151646 + "Once upon a time" =
  [12522, 5193, 264, 882] (encoded by the model's own tokenizer.json;
  `scripts/encode-prompt.py` is the derivation record — byte-level BPE,
  the GPT-4 pre-tokenizer restricted to ASCII), teacher-forced through
  the 28-layer chain, then the true decode loop. Predicted chain vs the
  CPU reference: **8/8 MATCH** — ` Once → upon → a → time` then
  ` reaching` (which repeats: greedy decode of a truncated-FFN,
  bias-free-QKV 28-layer prefix — semantically degenerate as expected
  and honestly recorded; REFERENCE AGREEMENT is the gate, and it
  holds). Token strings printed live from the tokenizer vocab.

### 6.4 The full-decode timing breakdown (L=28, release)

| component | time | note |
|---|---|---|
| dequant (28 layers) | 6-7 s once | 54.3 MB/layer |
| blob build + Graph init | 2.5-3.3 s once | 28 blobs |
| NPU chain | 3.8 ms/layer-submit = 107 ms/step | 28 submits/step; the cleanest measured window (token-real L=28) |
| CPU reference chain | 118 ms/layer-step isolated = 3.3 s/step | the wall-clock dominator |
| host head (full vocab, both sides) | 2.7 s/step | 2 x 233 MB u8-pc GEMV |
| peak RSS | 3.29 GB | |

The NPU compute is 107 ms/step of a ~6 s wall — the gate's own
reference and head dominate. (The bookend's stored-matrix multithreaded
head measured 33 ms/step — the optimization headroom, unchanged.)
TIMING CAVEAT (honest attribution): this session ran concurrently with
two other agents on the same host (the FFN-boundary crack's device
probes + a Kani verification batch, load average up to 7); under that
load the same gates measure up to 25-45 ms/layer-submit and 233
ms/layer-step reference. Every hardware gate above was run only after
the documented pgrep device-free check; the numbers in the table are
from the quietest windows, and the PASS results are load-independent
(deterministic).

## 7. What "the real 1.5B on zeolite" means today (the honest statement)

REAL: the actual DeepSeek-R1-Distill-Qwen-1.5B OV-IR weights — all 28
layers, the real embedding, the real final norm, the real full-vocab
151936 lm_head, the real RoPE tables — decoded autoregressively
(embedding row → 28 chained NPU layer blobs → host head → argmax →
feedback) with the prediction chain matching the same-weights CPU
reference at every step, on real tokenizer-encoded prompts.

MODIFIED/PENDING (each applied IDENTICALLY to blob and reference):
1. ~~**FFN width 7040 of 8960** (78.6%)~~ — **RETIRED (stage 21, the
   ring crack)**: every gate runs the full 8960 FFN
   (`layer-real`/`model-real` print FFN 8960/8960; the truncation code
   is identity at 8960 and only activates under the
   ZEOLITE_LAYER_INTER=7040 historical bisect).
2. ~~**qkv biases not applied** (§5.2)~~ — **RETIRED (stage22-qkv,
   §10)**: the real biases ride the KG word 3 on the NPU and the f32
   accumulator add in the reference, both sides identical,
   hardware-gated.
3. **The f16 execution class** + the RoPE weight permutation (§2) —
   algebraic identities, not approximations.
4. **The window is 8 positions** (the static-shape contract) — prompt +
   decode must fit 8 tokens; prefill-at-depth is the recorded follow-up.
5. **int4 dequants on the host** at load (§5.3); the NPU sees f16.
6. ~~**The lm_head and final norm run on the host**~~ — **RETIRED
   (stage 22, §8)**: the lm_head runs on the NPU as 3 streamed-GEMM
   panes (token-real's DEFAULT); only the final RMSNorm (1536
   elements) and the argmax stay host.

## 8. STAGE 22 — the NPU 3-pane lm_head

**LANDED (2026-11-29).** The full-vocab head GEMV on the NPU — see
docs/layer.md §8.7 for the pane math (950 chunks at the proven
160-wide stream chunk vs the 384-chunk task-list boundary → 3 panes
61440+61440+29440, the last padded with 384 zero rows for the
160-divisible te-pane width), the gates, and the design record.

- `zeolite head-real`: the standalone gate — real weights, real
  final-norm'd embedding-row inputs, per-pane envelope vs the
  dataflow reference (within-16-ulp 1.000, **max 1 ulp**, zero sign
  flips) + concatenated argmax == the exact host head (4/4 MATCH,
  top-10 10/10). PASS, run twice identical.
- `token-real --npu-head` (now the DEFAULT, `--host-head` restores):
  the full decode step with ZERO host GEMV — embedding → 28 NPU
  layers → NPU 3-pane head → host argmax. L=1 and L=28 PASS: every
  step's argmax MATCH vs the CPU reference chain; the L=28 per-layer
  envelope drift is the known stage-18 depth phenomenon, unchanged.
- **Timing** (same session, release, L=28): host head 2212 ms/step →
  NPU 3-pane **19 ms/step (116x)**; end-to-end NPU compute ~156
  ms/step (28 x 4.9 ms layers + head) of a ~6 s wall now dominated by
  the CPU reference chain (3.5 s/step). Setup once: head dequant
  2.3 s + 3 blob builds ~1.6 s; peak RSS 4.72 GB at L=28.
- The modification list above loses its item 6; what remains to "the
  real 1.5B decodes on zeolite, unmodified geometry, NPU
  head-to-head": the qkv biases (§5.2), int4-on-the-wire (§5.3), the
  8-position window / prefill-at-depth, and the reference-chain wall
  (verification overhead, not pipeline).

## 10. STAGE 22-QKV — the qkv biases through the KG word-3 PPE path

**LANDED (2026-11-29).** The last *correctness* modification on the
real-model list: DeepSeek-R1-Distill-Qwen-1.5B's trained q/k/v biases
(bf16, 28 × {1536, 256, 256}) applied on BOTH sides — the NPU layer
blob's Wq/Wk/Wv KG tables carry them in descriptor word 3, the CPU
reference adds the same f32 value to the f32 accumulator before the
single f16 round. The model is geometrically complete on the QKV path.

### 10.1 The bias-order derivation (citations + the hardware probe)

- **Compiler side** (`npu_compiler`
  `src/vpux_compiler/src/dialect/VPU/utils/nce_sparsity.cpp`):
  `getBiasFunc` (:34-105) — for the isFloat path (f16 in/out) with
  NON-quantized weights the stored word 3 is the bias VERBATIM
  (filterQuantScales = {1.0}); the pre-division `biasVal /=
  filterQuantScales[oc]` (:92-99) fires only for quantized weights.
  `getWeightsTable` (:204-260) writes word 3 = `getBiasFP(oc)`.
- **DPU side — the order, PINNED ON HARDWARE** (the stage17-int4
  derived-only follow-up, now gated): with word 2 = s and word 3 = b
  the PPE FP pipeline computes `out = (acc + b) * s` — the bias is
  added BEFORE the scale. Evidence: the exec-dpu-mm discriminator
  (`ZEOLITE_MM_BIAS=3 ZEOLITE_MM_SCALE=0.25 ZEOLITE_MM_SPEC=256x64`,
  f16 weights, deterministic-integer inputs so both candidates are
  exactly representable): **M1 `(acc+bias)*scale` matches 64/64
  BIT-EXACT; M2 `acc*scale+bias` matches 0/64** (they differ by
  b*(1-s) = 2.25 — far above 1 f16 ulp). This is exactly what the
  compiler's pre-division implies (storing b/s only makes the
  effective bias correct under M1), and it retroactively confirms the
  stage17-int4 derived model `out = (acc + bias/s)*s`.
- **The staged plumbing gate** (bias path isolated, both orders
  coincide at s = 1): `ZEOLITE_MM_BIAS=5 ZEOLITE_MM_SPEC=256x64` —
  64/64 BIT-EXACT NPU vs CPU.
- On the layer's f16 path the scale word is 1.0, so the DPU computes
  `f16(acc + bias)` — the same model as the stage-11 chained conv bias
  (hardware-proven bit-exact there, and the same PPE FP pipeline the
  layer blob's projections run).

### 10.2 The wiring

- `ov_model::layer_weights`: the q/k bias vectors are PERMUTED within
  head blocks exactly like their weight rows (physical 2i := logical
  i, 2i+1 := logical i+hd/2 — the RoPE permutation's bias twin), so
  `biases[g][n]` is the bias of the row at physical output channel n;
  v stays natural. Pinned by test against the raw bf16 reads.
  `ZEOLITE_REAL_NO_BIAS=1` zeroes both sides — the A/B bisect switch.
- `build_layer_blob_w`: word 3 of every Wq/Wk/Wv KG entry = the f32
  bits of that entry's physical row's bias (streamed chunks carry the
  global row's bias; tail entries past `rows` stay 0). The
  pseudorandom path (rw = None) keeps word 3 = 0 — `zeolite blob`'s
  sha256 baseline is UNCHANGED
  (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96).
- `layer_reference_chunk_w`: the q/k/v GEMVs add `bias_at(g, n)` to
  the f32 accumulator before the f16 round — the PPE order.

### 10.3 The gates (all /dev/accel/accel0, release, run after the
### device-free check)

- `layer-real` (8 steps, real inputs): envelope WITHIN BOUNDS, PASS,
  run twice identical. THE HONEST ENVELOPE RECHARACTERIZATION: the
  trained biases PEAK the attention (scores reach ±61 where the
  bias-free class sat near 0 — the bias-free A/B
  ZEOLITE_REAL_NO_BIAS=1 still passes the ORIGINAL bar, proving the
  emitter path is not regressed). The softmax amplifies the
  irreducible 1-ulp score noise (scores_masked max 1 ulp, CLEANER
  than bias-free's 375) by e^δ−1 ≈ 3% per lane — at f16 normal probs
  (p/ulp(p) ∈ [512,1024)) that is 30-55 ulp BY CONSTRUCTION. The
  probs sub-bar is now SCORE-RELATIVE: `2 + 1024·(e^(Σ|δ|)−1)` over
  the step's differing score lanes — it degenerates to the original
  max-2-ulp bar in the small-score regime and bounds the amplification
  in the peaked regime (observed max 55 vs bar ~100).
- `token-real --layers 28 --steps 4` (NPU 3-pane head): every step's
  argmax MATCHES the biased CPU reference chain; PASS.
- `model-real --layers 28 --steps 8`: envelope WITHIN BOUNDS on all
  224 layer-steps; PASS (4.75-4.82 ms/layer-submit, unchanged).
- `prompt-real` (BOS + "Once upon a time", 8 positions): **8/8 argmax
  MATCH** vs the biased reference, top-10 overlap 10/10, top-logit
  deltas ≤ 1e-4. THE BIAS CHANGES PREDICTIONS, as expected for a
  formerly-documented modification: the bias-free chain predicted
  ` Once → upon → a → time → reaching` (§6.3); the biased chain
  predicts `,` (token 11) at every step — greedy-decode degeneracy of
  the 8-position-window prefix, honestly recorded; the gate is
  agreement with the biased reference, which holds.
- No-regression battery: layer, layer-full, layer-prefill, model,
  token, decode, copy/copy2/copy3, exec, exec-dpu, exec-dpu-gen,
  exec-dpu-zgroup, exec-dpu-mm, exec-shave, exec-shave-act, exec-rope,
  exec-softmax, exec-attn, head-real — ALL PASS; all compile fixtures
  PASS (+ mnist_full_28x28 --npu-head --image 0-31, 32/32);
  `zeolite blob` sha256 UNCHANGED; 654 tests green; fmt clean.

### 10.4 Timing impact

NONE measurable: 5.8 ms/step layer-real (bias-free 5.85), 4.6-4.9
ms/layer-submit at L=28, NPU head 19 ms/step — the bias rides the KG
table bytes that already stream (16 B/entry, word 3 was already
transferred as zero).

### 10.5 What remains on the real-model list

int4-on-the-wire (§5.3 — the host dequant at load), the 8-position
window / prefill-at-depth, and the reference-chain wall (verification
overhead, not pipeline). The FFN width and qkv-bias items are both
RETIRED — the geometry is complete.

