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
  (widened exactly to f32), NOT yet applied (see §5).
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
4. **qkv biases not applied** — see §5.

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
| token-real (4 steps) | 6.2 ms/step | head 2.7–5.1 s/step release (8–12 s debug) | the head is TWO full-vocab GEMVs (hw + ref), single-threaded, per-element software f16 dequant — the bookend's 33 ms/step stored-matrix multithreaded number shows the optimization headroom |
| model-real L=2/L=4 | 4.6 ms/layer-submit | reference ≈ 1.9–3.6 s/step debug | L=4: dequant+build 10.4 s once |

## 5. What remains to a full real-model decode

1. **The FFN width** — the 88-chunk in-layer streaming boundary (the
   real 8960 needs ≥ 104 chunks). The standalone rung-1b FFN blob runs
   120 chunks; cracking the boundary (or a multi-job layer split)
   restores 100% of the model.
2. **The remaining layers** — mechanical (L=28 needs ~2.1 GB of
   dequanted weights in RAM at the current shape, or per-layer
   on-demand dequant; the composition itself is proven at L=4).
3. **The qkv biases** — extracted (bf16 → f32); applying them needs the
   KG weight-table word-3 bias path (the stage-11 conv-bias mechanism)
   proven on the GEMV class, plus a PPE-order probe. Recorded
   follow-up; until then the gates run the model with biases removed
   (identically on both sides).
4. **int4-on-the-wire** — the dequant happens on the host at load
   (the sanctioned first step, gap doc §3.4 option 1); the NCE's
   compressed-weight modes for native int4 KG tables are the separate
   offline mission.
5. **The lm_head on the NPU** — the bookend chunk math stands (792+
   chunks vs the 120/88 proven boundaries); the host head is the
   sanctioned shape.
6. **Prefill at depth** (§9.5 of layer.md) — unchanged from the
   pseudorandom model's open list.
