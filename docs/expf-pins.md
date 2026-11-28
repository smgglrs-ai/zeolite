# The expf pins — closing the 1-ulp numerics classes

**LANDED (2026-11-28).** The two recorded 1-ulp classes that forced the
integer-data contracts on every layer gate (docs/shave-act-decode.md §3,
docs/attn-window.md §1) are closed — by exhaustive characterization, not
by the recorded blocker (a MoviTools disassembly):

- **Swish expf: CLOSED, exhaustively.** The kernel is a pure per-element
  map, so the 65536-entry input→output table IS the specification —
  bit-exact on ALL f16 inputs by construction.
- **rms reciprocal: CLOSED, identified.** The kernel's `fast_rqt` is the
  classic bit-hack rsqrt + 2 Newton steps — reproduced exactly in the
  reference. (The feared "rms sum-order" residual does not exist: the
  sum order is provably unobservable through the f16 `ir`.)
- **softmax expf: PARTIALLY closed (the honest residual).** The
  reference models the activation_exp table — the best measured exp —
  and the residual is bounded and recorded below. The `--random` LAYER
  GATE PASSES on top of it.

**THE GATE: `zeolite layer --steps 8 --random` PASSES** — the full
rung-5 transformer layer, every step's all 6 outputs bit-exact, on
random fractional f16 tokens (full mantissas, exponents [-2,2)), on the
default seed and 5 more seeds. The integer token contract is dropped.
The structured WEIGHT classes stay (they are algebra, not numerics:
signed permutations and one-hot dyadics make the projection GEMVs exact
independent of the DPU's summation order — see §5).

## 1. Swish — the exhaustive table (CLOSED)

All 65536 f16 bit patterns through one `swish@65536` probe blob (one
DMA, 8.7 ms): `src/swish_f16_table.bin` (128 KiB). Deterministic across
repeat runs and POSITION-INDEPENDENT (a shuffled re-probe reproduces
every entry). Findings vs the formula model
(`f16(x·FTZ_f16(sigmoid_f32(x)))`):

| class | count | note |
|---|---|---|
| integer inputs | 0 disagreements | the rung-2 pinned band, 65536/65536 |
| expf 1-ulp class | 4293 | 3729 one-ulp, 553 two-ulp (fractional inputs) |
| output FTZ | 4090 | true swish is f16-subnormal → signed zero (NEW: the formula missed it) |
| NaN/±Inf | — | NaN→NaN (0x7e00), +inf→+inf, -inf→NaN |

`swish_reference` consults the table at beta = 1.0 (every blob this
tree emits); the formula stays the beta ≠ 1 fallback. Gates: the full
65536 round-trip BIT-EXACT, `swish@512` on random finite f16 BIT-EXACT
(was 65/512 mismatched), rung-2 gates unchanged.

## 2. activation_exp — the expf probe kernel

`activation_exp.4000xx` wired as an FFN chain layer (`exp@N`); captured
exhaustively as `src/exp_f16_table.bin` (128 KiB). The kernel's expf is
**exact on integer args** (0/65536 disagreements) and rounds 1 ulp off
host f16(exp) on **4416 fractional args** (3392 one-ulp + 1023 at the
mantissa-1023 rounding boundary) — the recorded ~2e-4 relative bias
class. Subnormal exps flush to zero; exp(0) = 1.0 exactly. The
kernel's symtab names its implementation: `vexpf_v16f32` (599 B, the
vectorized f32 expf) + the scalar `expf` (335 B) from mlibm.

## 3. softmax — the honest residual (PARTIALLY closed)

`softmax_inner_mask_aware`'s symtab shows NO exp symbol — the exp is
INLINED ASM (`softmaxInnerMaskAwareVecBatch8` / `Batch8` / `1Line`),
a different implementation from activation_exp's.

**Characterization infrastructure** (all committed): the row-batched
softmax invocation form ([n,rows,1,1] — each row normalized
independently, hardware-verified) turned characterization into batch
sweeps; four full sweeps over all 65536 args (rows [0, δ] at
multiplicities k = 1, 3, 7, 15 — 1.09M output lanes) are the corpus.

**What the sweeps established:**
- the sum is EXACT f32 of the lane exps (not f16 accumulation, not
  approximate reciprocals — each candidate model was measured and
  rejected: f16-sequential sums 52-62%, f32 with f16-rounded
  reciprocal 78.5%);
- the lane exp `t` is an f32 value that is NEITHER exactly exp(x) NOR
  exactly activation_exp's f16 value: no single f16 `t` satisfies all
  four sweeps for ~40% of args, and no simple sum model explains the
  rest. The best fitting structure found: `out = f16(t/S)` with
  `S = 1 + f16(k·t)` for repeated-lane rows (the "...Multiply" in the
  sibling kernel's asm name) — feasible for 29218/50070 args;
- the reference's exp = the activation_exp table, the best measured
  model: **96.1%** of the 1.09M-lane corpus (vs 93.4% for the exact
  f64 exp), **100% on 200 random 16-lane rows (3200 lanes)** — the
  layer's actual workload shape, **100% on integer args** (the
  pre-existing pinned envelope).

**The residual**: on boundary-adjacent fractional args
(~6/64 lanes on the deliberately adversarial flip-set dataset,
1/64 on the fixed random probe row), softmax's asm expf rounds its f32
value differently from BOTH activation_exp's expf and the host exp.
`exec-softmax` datasets 1-2 report this count (dataset 0 — the
integer gate — stays strict).

**The recorded follow-up** (the original blocker, now with a concrete
path): a MoviTools disassembly of `softmaxInnerMaskAware1Line` (1526 B
at .text+0xa10). MoviTools is obtainable from Lenovo's NPU driver
package `r2gvp04w_v2.exe` (see the npunlock project's GET_MOVITOOLS
guide: `moviAsm64.dll`/`moviCompile64.dll`/`mlibm.a`/`mlibVecUtils.a`);
the DLLs are Windows (wine needed). The probe kernels for reading the
softmax family's f32 exp at full precision are already wired:
`softmax_convert_fp32` (f16-in/f32-OUT; runs on NPU4000 with the i64
attrs form — the gqa 64-B attr block also runs it) and `softmaxFp32`
(f32-in/f32-OUT; runs, but the params need shape plumbing — currently
uniform-zero outputs). Both are `ZEOLITE_SM_CFP32=1` / `ZEOLITE_SM_FP32=1`
on `exec-softmax`.

## 4. rms — fast_rqt identified (CLOSED), sum-order PROVED moot

The rms kernel's symtab: `asm_sum_of_squares` (393 B) +
`fast_rqt_impl<If,i,2>` / `<i,4>`. Probes ([1, a, b, 0...] rows,
gamma0 = 1 so out[0] = ir) over 108 (acc, ir) hardware samples:

**fast_rqt(acc) = the bit-hack rsqrt + TWO Newton steps in f32:**

```text
y  = from_bits(0x5f3759df - (bits(acc) >> 1))
y  = y * (1.5 - 0.5*acc*y*y)      # f32, twice
ir = f16(y)
```

108/108 fit (the magic's low bits are immaterial at f16 precision; the
4-iteration variant fits only 106/108 — the 256-wide rows use the
2-iteration form). fast_rqt rounds one f16 ulp BELOW f16(1/sqrt(acc))
on ~2% of accs — e.g. acc = 736.4177 (the layer step-3 token row),
which made the first `--random` run fail at every rms output. Pinned
pairs are unit-tested (`fast_rqt_hw_pins`).

**The sum-order question is closed ANALYTICALLY** (no probe needed):
for any f16 row of n ≤ 2048 elements, the f32 sums of the (exact, f16
squared) terms differ between orders by at most ~n·2⁻²⁴ ≈ 2⁻¹³
relative — a factor of ~32 BELOW the f16 rounding bucket of ir
(2⁻¹¹ relative). The rms output cannot observe the summation order;
the sequential reference is exact for ALL rows by proof.

Negative result, recorded: the rms kernel does NOT row-batch
([n,rows,1,1] processes only row 0 — unlike softmax; ZEOLITE_FFN_RMS_ROWS
keeps the probe hook).

## 5. The DPU GEMV summation order (measured, not pinned)

With fractional data the DPU's f32 accumulation is NOT exactly the
sequential-k reference: on random fractional activations, ~0.1% of
outputs land 1 ulp off (2 elements in 30 seeds × 64 outputs at
[1,256,64]; [1,64,8] and [1,128,32] clean). Constraint analysis on
40 offline-found discriminating inputs: no simple candidate order
matches (sequential 11/20, pairwise 9/20, reversed 9/20, block-8..64
7-11/20, exact-widened-sum 11/20) — the NCE's internal order is its
own fixed pattern. The layer's WEIGHT classes make this moot for the
gate (each projection row has exactly one nonzero ±1 or one-hot dyadic:
the accumulation is a single exact product); QK^T/PV/up rows over
fractional activations carry the ~0.1%/element class. The
`ZEOLITE_MM_INPUT`/`ZEOLITE_MM_RANDOM`/`ZEOLITE_MM_SEED` probe hooks on
`exec-dpu-mm` are the follow-up entry point.

## 6. What this frees — the honest boundary

Bit-exactness now holds, against the real prebuilt kernels, on:

- **swish on ALL 65536 f16 inputs** (by table construction);
- **rms on ALL f16 rows** (fast_rqt pinned; sum order proved
  unobservable; the reciprocal/multiply-order pins from the rung-2/3
  gates unchanged);
- **the full transformer layer on RANDOM FRACTIONAL f16 tokens**
  (6 seeds × 8 steps × 6 outputs) — the integer token contract is
  dropped;
- softmax on integer args (the pinned envelope) and on random
  16-lane rows in the measured model (3200/3200) — with a RECORDED
  residual on adversarially boundary-adjacent fractional args where
  the asm expf's f32 value rounds differently than both candidate
  models;
- DPU GEMVs whose rows are exact-product classes (permutation/one-hot
  weights) on arbitrary activations; fractional multi-term rows carry
  a ~0.1%/element 1-ulp class vs the sequential reference.

The remaining follow-ups, in leverage order: (1) the MoviTools
disassembly (Lenovo package + wine) of `softmaxInnerMaskAware1Line`
and the NCE order — closes §3/§5 exactly; (2) the
softmax_convert_fp32/softmaxFp32 params plumbing for a direct f32-expf
readout; (3) rms row-batching (or another batched acc probe) for a
denser fast_rqt confirmation sweep.

## 7. The gates (all on /dev/accel/accel0)

| gate | result |
|---|---|
| swish 65536-element round-trip | **PASS** — 65536/65536 BIT-EXACT |
| swish@512 random finite f16 | **PASS** — 512/512 (was 65/512 mismatches) |
| swish@65536 shuffled position-independence | PASS — every entry reproduced |
| exp@65536 round-trip vs the table | PASS (the table is the capture) |
| rms fast_rqt pins (unit) | PASS — 5/5 pinned (acc, ir) pairs |
| **THE RUNG-5 RANDOM GATE** `layer --steps 8 --random` | **PASS** — 8 steps × 6 outputs, seeds: default + 5 |
| layer (integer contract, unchanged) | PASS |
| exec / exec-dpu / exec-dpu-gen / exec-dpu-zgroup / exec-dpu-mm / exec-shave / exec-shave-act / exec-softmax / exec-attn / exec-rope / decode | PASS |
| `zeolite blob` sha256 | 795525b2… unchanged |
| cargo test | 357 green; fmt clean |
