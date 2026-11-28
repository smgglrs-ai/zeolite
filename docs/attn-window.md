# The attention block — rung 4

**LANDED (2026-11-28).** The rung-4 increment of the LLM ladder
(docs/llm-npu-gap.md §3.2/§4): the attention chain — RoPE, masked
softmax, the M-GEMM, and the full attention step over the rung-3 KV
window — on the NPU, hardware-verified bit-exactly. `src/workload_attn.rs`
+ `workload_rope.rs` + `workload_softmax.rs` + the M-GEMM extension of
`workload_dpu_mm.rs`; the `zeolite exec-rope` / `exec-softmax` /
`exec-attn` harnesses.

## 1. The three kernels and their ABIs

All three derived by the compiler-as-oracle method (the predecessor's
vcl harness, moved to `~/.cache/zeolite/oracle/`; the vcl compiler
loader .so at `~/.cache/zeolite/ov-libs/`).

### RoPE — `rope_ilv` (the oracle blob `zattn_rope.blob`)

The oracle: an IE::RoPEOp, INTERLEAVED, one 256-row with a cos/sin
pair. The params ABI (reproduced byte-exactly, the
`rope_oracle_params.bin` fixture): `[input, cos, sin, output memrefs]
[ONE i64 attr = IE::RoPEMode INTERLEAVED = 1] [per-memref dims/strides
arrays]`. Two hardware findings:

1. **cos/sin are consumed PER OUTPUT ELEMENT**: `out[j]` uses
   `(cos[j], sin[j])` — pair i's two outputs read indices 2i/2i+1. The
   OV frontend pre-interleaves the caches (each pair's value
   duplicated); our blobs store n-wide rows and the host builds them
   pre-interleaved. (The oracle blob itself declares [128]-wide cos
   memrefs for a 256 row — never run by the compiler with compact
   rows; our emitter uses the probed n-wide contract.)
2. **The f16 rounding model is TRUE f16 ARITHMETIC**:
   `out = f16(f16(a*cos) - f16(b*sin))` — each product rounded to f16,
   then the IEEE f16 add/sub. Probed 256/256 bit-exact on finite
   random f16 (the f32-products-single-round model coincides on
   integer/dyadic data and diverges on 83/256 of arbitrary rows).
   Non-finite inputs saturate (outside the pinned domain).

### Masked softmax — `softmax_inner_mask_aware` (the GQA oracle blob)

**The mask mechanism (the mission's question — live-prefix length or a
mask tensor?): a THRESHOLD on input values.** Lanes ≤ the threshold are
excluded from the max/sum normalization (and read as zero). The
threshold rides the SoftMaxOp's `padSize` IntegerAttr, packed
`(f16bits & 0xFFFF) | (pad & 0xFF) << 16 | (1 << 24)`
(sw_kernel.cpp:1355-1364); the compiler default is −64992.0 (f16
0xfbef) → packed 0x0100fbef — the exact word the GQA oracle's softmax
chunks carry. The mask is DATA-dependent: the producer writes
below-threshold sentinels into the dead lanes; no mask tensor input,
no live-length input.

ABI findings (hardware-probed):
- The two IntegerAttrs serialize as an i64 pair per the compiler
  serializer, but **the KERNEL READS THEM AS U32s** — the i64 form
  degenerates (uniform 0.5 outputs, the threshold never armed); the
  working form is `[u32 axis][u32 packed]` + 48-B zero pad.
- **The numerics pin** (fitted on three captured rows): the argument
  `(x − max)` rounds to f16; each exp rounds to f16 WITH FTZ
  (subnormal exps read 0); the sum accumulates the f16 exps in f32
  (exact for f16 addends — order-independent); the quotient is one f16
  round with FTZ on subnormal outputs.
- **RESIDUAL CLASS (recorded)**: on FRACTIONAL arguments the kernel's
  own expf carries a ~2e-4 relative bias that flips the f16 rounding
  of the exp on ~10-30% of lanes (boundary-adjacent values). On
  INTEGER arguments the kernel expf is exact (probed −1..−20). The
  exact expf needs a MoviTools disassembly of the 10976-B text — the
  same recorded follow-up as the swish expf. The attention gate keeps
  every exp argument an integer (below).

### The M-GEMM (the oracle blob `zattn_m4.blob`, [4,128]x[128,8])

The M>1 GEMM is the z=K matmul with **M riding the conv framing's Y
axis**: `tensor_size0 = 1 | M<<14`, ONE 1xM workload, `te_dim` y = M−1;
the packed [M,K] f16 input IS the multi-line-z activation (ONE plain
1-D input DMA); the output is the M-row 2-D gather (N·2-B payload rows
at the align16(N)·2 z-line stride, `d1_size_src = M−1`, dst
contiguous). No new register classes. `DpuMatMulSpec` gained `m`;
gates: [4,128]x[128,8], [8,128], [4,256]x[256,64], [3,64]x[64,20],
[8,1536]x[1536,208], and chained M>1 pairs — all bit-exact first run.

## 2. The attention block (the rung gate)

The census shape: 2 KV heads × 128 head_dim (hidden 256), window 8,
one query token per step. Per step:

```
x [1,256] --Wq--> q --rope--> q_rot   \
        --Wk--> k --rope--> k_rot      | new_kv (output)
        --Wv--> v                     /
per head: scores = (q_rot_h . K_window_h^T) * scale     [live weights]
mask:    scores += mask_t            [eltwise add, JIT input 0/-65504]
probs =  softmax_inner_mask_aware(scores_h padded to 16)
attn_h = probs_h . V_window_h        [z=K matmul, k=8, live weights]
attn [2,128] --Wo--> out [1,256]
```

**THE LIVE-WEIGHT TRICK (the rung's structural finding):** the QK^T
and PV matmuls read the KV WINDOW as their KG weight data — the KG
table descriptors (constant section) carry data_offsets relative to a
wt_offset that points INTO the kv_history CMX region. The KG data
layout contracts: K `[head][seq][head_dim]` (QK^T's per-output weights
= the K rows) and V **TRANSPOSED** `[head][head_dim][seq]` (PV needs
V^T contiguous per output dim). The c_out=8 QK^T's tail KG entries
(weight_num 16) point at a dedicated zero region — with the
ABSOLUTE-pointer form `data_off = zero_region − wt_base` (no +0x240;
the +0x240 form reads past the region and poisons the pad lanes —
hardware-found).

**The scale** rides the QK^T KG table's scale word (word 2): the PPE
FP pipeline applies it at runtime (`scores = f16(f32(acc) · scale)`).

**The mask** is a per-step JIT input row `[2 heads][16]`:
`[m_t(0..8) | −65504 × 8]` where `m_t(j) = 0` for j ≤ t — ONE eltwise
add folds the causal + window + z-pad masking; the softmax threshold
does the rest.

**The current-step K/V rows** (documented divergence): QK^T must see
slot t but the rung-3 append is host-side (post-step), so the HOST
pre-computes the current K row (projection + rope — exactly what its
reference computes) and feeds the window with slots [0..=t]; the
blob's own k_rot/new_kv outputs are verified bit-exact against it
every step. The in-blob alternative (a scatter SHAVE kernel or
per-slot DMAs) is the recorded follow-up.

**The data contract (the bit-exactness domain):** integer tokens
{−1,0,1} × integer weights {−1,0,1} × cos/sin in {0,±1} — every
projection, RoPE output, and QK^T score is an INTEGER, so every
softmax exp argument is an integer (the kernel expf's exact band; the
fractional mid-arg band carries its recorded bias). The gate uses QK
scale 1.0 (`ZEOLITE_ATTN_REAL_SCALE=1` restores 1/sqrt(hd) — the
reference models any scale; only the data's position inside the
pinned expf domain changes).

## 3. The gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| (a) RoPE standalone (`exec-rope`) | **PASS** — n=256 and n=128, gate dataset (integer x, dyadic pre-interleaved cos/sin) AND finite-random probe, all BIT-EXACT |
| (b) Masked softmax (`exec-softmax`) | **PASS** — n=8 (the window), both datasets BIT-EXACT; wider rows carry the recorded expf residual |
| (c) M-GEMM (`exec-dpu-mm ZEOLITE_MM_SPEC=MxKxN`) | **PASS** — [4,128]x[128,8] + the shape sweep + chained M>1 pairs, BIT-EXACT |
| (d) THE RUNG GATE (`exec-attn`) | **PASS** — the 8-step decode loop, EVERY step ALL 6 outputs (new_kv, attn_out, q_rot, k_rot, scores_masked, probs) BIT-EXACT vs the CPU reference; the t=3 full-intermediate dump; ~0.6 ms/step steady-state (debug build) |
| no-regression | exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm / exec-shave / exec-shave-act / decode PASS; `zeolite blob` sha256 unchanged (795525b2…); 351 tests green; fmt clean |

## 4. What rung 5 needs

- **The attention blob's structures are the layer vocabulary**: the
  live-weight KG trick (data-dependent weights through static
  descriptors), the per-step JIT mask/cos/sin inputs, the multi-output
  link-chained DMA list (6 descriptors), the mixed DPU+SHV graph (9
  DPU work items + 1 SHV work item with a 4-invocation linked list).
  The residual+FFN tail (rung 5) composes onto this directly.
- **The softmax expf disassembly** (MoviTools, the 10976-B text) would
  close the fractional-arg residual and free the integer-score data
  contract; same for the swish expf (2032 B). UPDATE 2026-11-28: the
  swish expf is CLOSED (exhaustive table) and the softmax expf is
  characterized to a bounded residual with the best-measured model
  wired — see docs/expf-pins.md §3; the layer now passes on RANDOM
  fractional tokens (`zeolite layer --steps 8 --random`).
- **The M>1 attention step** (chunk prefill): the M-GEMM is gated;
  the attention blob at M>1 needs the per-row rope/softmax invocations
  (M rope invocations per tensor, M softmax rows) and the M-row QK^T
  activation staging — mechanical extensions of this rung's
  structures.
- **The in-blob KV append** (scatter_update SHAVE kernel or per-slot
  DMAs) would remove the host-precompute divergence.
- **Weight streaming** (rung 1b) remains the blocker for real hidden
  widths: this rung's 4×256×256 GEMMs fit CMX; a real layer's
  2560×2560 does not.
