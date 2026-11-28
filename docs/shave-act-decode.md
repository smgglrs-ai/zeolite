# The SHAVE act-kernel params ABI — rung 2 decode (Swish, RMSNorm)

**LANDED (2026-11-28).** The rung-2 increment of the LLM ladder
(docs/llm-npu-gap.md §3.2/§4): parameterized invocation of the PREBUILT
act kernels (`activation_swish`, `rms_norm` from
`sw_runtime_kernels/kernels/prebuild/act_shave_bin/`) inside zeolite's
blobs, composed between the rung-1 z=K MatMul layers — the elementwise
layer of a transformer, hardware-verified bit-exactly.

The method follows the stage-12/13 oracle pattern: the real v1.39.1
driver compiler driven through the vcl C ABI as an oracle
(`/tmp/opencode/zoracle_shv`, single cluster; blobs `zshv_sc_swish.blob`,
`zshv_sc_rms.blob`, `zshv_sc_multi.blob`; the decoded params sections
committed as `src/shave_{swish,rms}_oracle_params.bin`), decoded
field-by-field against the MemRefData layout below, then reproduced
BYTE-EXACTLY by our own builder (`workload_shave_act::build_act_params`
— the `swish_params_match_oracle` / `rms_params_match_oracle` pins).

## 1. The kernel argument blob (`shave.params`)

The CURRENT `sw_params::MemRefData` format (common_types.h, `#pragma
pack(1)`, 40 B packed):

| offset | field | oracle value |
|---|---|---|
| 0x00 | dataAddr u64 | raw CMX address (NO reloc — the compiler emits none for CMX buffers) |
| 0x08 | isStatic u32 | 1 |
| 0x0c | numDims u32 | 4 |
| 0x10 | dimsAddr u32 | patched by an R_VPU_32 self-relative reloc |
| 0x14 | stridesAddr u32 | patched by an R_VPU_32 self-relative reloc |
| 0x18 | dataType u32 | 2 (NN_FP16) |
| 0x1c | dimsOrder u64 | PER-KERNEL: swish 0x2431, rms_norm 0x4321 |
| 0x24 | location u32 | 2 (NN_CMX) |

(The golden convert blob's build PREDATES this layout — its reloc
offsets pin the delta; see docs/shave-golden-decode.md.)

Per invocation, laid out by `sw_kernel_rewriter.cpp createKernelParams`
+ `kernel_params.cpp serializeCached`:

```text
[ MemRefData x n_inputs ][ MemRefData x n_outputs ][ scalar attrs ]
[ input dims i32[4] x n_in ][ input strides u64[4]-in-bits x n_in ]
[ output dims i32[4] x n_out ][ output strides u64[4]-in-bits x n_out ]
```

— i.e. ALL INPUTS' dims arrays, then ALL INPUTS' strides arrays, then
the OUTPUT dims/strides (pinned by both oracle blobs; the rms gamma is
an INPUT — its arrays land in the input group). dims = [Z,1,1,1] (the
flat element count innermost — exactly the rung-1 [1,1,Z] z-line row);
strides IN BITS = [16, Z*16, Z*16, Z*16]. Each invocation's chunk is
64-B aligned inside the merged section; the section ends with a 128-B
zero tail (the release-descriptor area).

Per-kernel scalar attrs (the compiler side: VPUIP/IR/ops/sw_kernel.cpp
getKernelInfo — FloatAttr serializes as 4-B f32, IntegerAttr as 8-B
i64 SExtValue):

| kernel | memrefs (in order) | scalar attrs |
|---|---|---|
| activation_swish | input, output | f32 beta (sw_kernel.cpp:2319-2321) |
| rms_norm | input, gamma, output | f32 eps, i64 epsMode=ADD_SUM(3) (sw_kernel.cpp:3196-3207) |

## 2. The multi-kernel blob layout (zshv_sc_multi)

ONE `shave.text` section; each DISTINCT kernel at a 4-KiB boundary
(rms @+0, swish @4096, zero pad between, +128-B tail). The
per-invocation `task.shave.range.i` VpuActKernelRanges (40 B each, one
per invocation, contiguous) carry text_window_base relocations with the
WINDOW-OFFSET ADDEND into the same section; kernel_entry stays
0x1d000000 (window-relative 0). The oracle's swish .text is
byte-identical to the checked-out `activation_swish.4000xx.elf` .text
(2032 B), rms to `rms_norm.4000xx.elf` .text (3712 B) — the prebuilds
match the current compiler bit-for-bit (unlike the golden convert).
The `shave.runtime` stays the golden blob's nnActEntry build
(runtime_version 0x00010009, same as the current prebuild).

**The invocation list is a LINKED LIST** (the decisive multi-invocation
find): `invo[i].next_aki_wl_addr` = the successor's RAW CMX address
(32-bit), 0 terminates. The oracle's multi blob chains invo[0] →
invo[2] on one SHV work item and starts invo[1] on a second.
`kernel_invo_count` on the range stays 0 — a 37XX field the 40XX
firmware ignores. Without the chain, a 2-invocation blob DEADLOCKS on
hardware (status 256; the unchained invocation never posts its barrier).

## 3. The kernel models (hardware-pinned, 2026-11-28)

The prebuilt kernel SOURCES are not public (sw_runtime_kernels ships
prebuilds only), so the numerics were pinned by DIRECT PROBES: a
leading `swish@N`/`rms@N` chain feeds EXACT f16 inputs
(ZEOLITE_FFN_INPUT=file:) straight into the kernel and reads the raw
outputs.

**Swish** (`workload_shave_act::swish_reference`):

```text
swish(x) = f16( x * FTZ_f16( sigmoid_f32(x) ) )
```

— the sigmoid is computed in f32, then ROUNDED TO F16 WITH FLUSH-TO-
ZERO (an f16-subnormal sigmoid flushes to signed zero: hw gives -0.0 at
x ≤ -10 where the true swish is ~-4.5e-4), then the product in f32 with
one RNE round to f16. Probed BIT-EXACT on integers [-32,31] (64/64) and
[-4,4) (1536/1536). On NON-INTEGER inputs the kernel's expf differs
from the host expf in a 1-ulp class (187/208 on a dyadic row) — the
exact expf needs a MoviTools disassembly of the 2032-B .text (recorded
follow-up).

**RMSNorm** (`workload_shave_act::rms_reference`, epsMode ADD_SUM):

```text
acc = row f32 sum of squares + eps   (exact for integer rows)
ir  = f16( 1/sqrt(acc) )
out = f16( f16( x * ir ) * gamma )
```

— the RECIPROCAL is rounded to f16 before the product, and (the ORDER
pin, added by the rung-3 rms@256 probe 2026-11-28, docs/decode-window.md
§2) the x·ir product is rounded to f16 BEFORE the gamma multiply — a
plain `f16(x*gamma*ir)` coincides with this on the 1536-wide gate's
dataset but diverges on ~12% of a 256-wide row (32/256). Probed
BIT-EXACT on an integer row at [1,1536] (1536/1536) and [1,256]
(256/256).

**The integer-row contract (RETIRED 2026-11-28 for the token input —
docs/expf-pins.md: the swish expf is CLOSED by the exhaustive 65536-
entry table and the rms residual was fast_rqt, now pinned; the rms sum
ORDER is provably unobservable). The weight classes below remain as
algebraic exactness, not numerics pins.** The FFN chain feeds act
kernels INTEGER rows: a MatMul whose output feeds an act
layer uses the dense {-1,0,1} weight class (integer chain inputs →
exact integer rows, |row| ≤ 2048 + integrality asserted in the
reference). Post-act GEMMs use the one-hot dyadic class (single exact
f32 product per row — order-independent).

## 4. The exec harness

`zeolite exec-shave-act` — `ZEOLITE_FFN_SPEC` is a comma-separated
chain ("KxN" MatMuls, "swish", "rms"; "@N" gives a leading act's
width), `ZEOLITE_FFN_RANDOM=1` the full-random diagnostic,
`ZEOLITE_FFN_INPUT=file:<f16>` the probe mode, `ZEOLITE_FFN_DUMP` the
dump. Two hard requirements found on hardware:

- the act-shave path REQUIRES the profiling BO (a GraphProfilingQuery
  over an untracked CACHED_DMA buffer — the exec-shave pattern);
  without it the `.rlt.mappedInference.profiling` JIT reloc fails
  "Invalid symbol index for ioBuffers" against the empty profiling
  buffer list.
- the tick DMA's scratch word pair lives at constant-section end-64 —
  a pure-act chain has an empty constant section and must reserve it.

## 5. The gates (all on /dev/accel/accel0)

| gate | chain | result |
|---|---|---|
| (a) | MatMul(1536→208) → Swish → MatMul(208→64) | 64/64 BIT-EXACT, 9.6 ms |
| (b) | RMSNorm @ [1,1,1536], per-channel gamma + eps | 1536/1536 BIT-EXACT |
| (c) RUNG | MatMul(1536→416) → Swish → MatMul(416→64) — the LARGEST CMX-resident N | 64/64 BIT-EXACT, 9.5 ms |
| multi-invocation | MatMul → Swish → Swish → MatMul | 64/64 BIT-EXACT |
| multi-kernel | MatMul → Swish → RMSNorm → MatMul (both kernels, 4-KiB windows) | executes, both kernels chained; 1-ulp on the unpinned non-integer domains |

N=416 is the max CMX-resident FFN intermediate (the 1440-KiB workspace:
N=416 fits, N=432 rejects with the CMX-budget assert — the weights,
N*K*2 resident bytes per GEMM, are the limiter; larger N needs rung-1b
weight streaming).

## 6. What rung 3 needs

- **RoPE and Softmax** — the same method (vcl oracle blobs for
  `roi_rotate`/single-shave softmax or the grouped kernels, params ABI
  decode, direct probes to pin the models). Softmax is the first
  REDUCTION kernel — expect a sum-order pin like rms's.
- **The swish expf + rms sum-order ulp classes** — a MoviTools
  disassembly of `activation_swish.4000xx.elf` (2032 B) and the rms
  tiling order would close the last 1-ulp gaps on non-integer domains
  and let the integer-row contract be dropped.
- **Rung 1b weight streaming** (per-chunk KG streaming + barrier reuse
  via next_same_id, spec'd by zmm_k1536_n8960.blob's 17-barrier
  schedule) — required for real FFN widths (8960).
- **The multi-act-kernel numerics**: composing two act kernels feeds
  each an unpinned domain (swish output → rms input and vice versa);
  with the expf/sum-order pins above, the multi-kernel composite
  becomes bit-exact by construction.
