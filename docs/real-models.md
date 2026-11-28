# Real ONNX models — scouting report for the model compiler

Stage 11-models (2026-11-27, night). Mission: download real models, run
them through our own inspection tooling, find what compiles TODAY, what
the night's parallel work unlocks, and put real trained weights (not
pseudorandom) through `zeolite compile --exec` on hardware.

**Headline: PASS.** The MNIST-12 conv1, extracted with its real trained
weights (Add-bias folded, C_in zero-padded 1→4, input cropped to the
16x16 tile limit), compiles and executes bit-exactly on
/dev/accel/accel0: 2048/2048 outputs match the CPU reference — the first
real-model-derived weights through the full ONNX→NPU pipeline.

## 1. What was downloaded

`scripts/download-models.sh` (committed) fetches into
`~/.cache/zeolite/models/` (NOT committed):

| model | bytes | sha256 (prefix) | source |
|---|---|---|---|
| mnist-12.onnx | 26,143 | 5c688690… | onnx/models `validated/vision/classification/mnist/model/` |
| mnist-8.onnx | 26,454 | 2f06e72d… | same dir, opset-8 variant |
| mnist-12-int8.onnx | 10,969 | 5eac0752… | same dir, QOperator variant |
| squeezenet1.1-7.onnx | 4,956,208 | 1eeff551… | `…/squeezenet/model/` |

URL findings (documented so nobody re-pays this): the onnx/models GitHub
repo stores binaries in **Git LFS** — `raw.githubusercontent.com/onnx/models/main/...`
returns a 130-byte LFS pointer, not the model. The working form is the
media redirect
`https://media.githubusercontent.com/media/onnx/models/main/<path>`.
The layout was confirmed via the GitHub contents API
(`validated/<domain>/<task>/<family>/model/<file>`). No audio/embedding
conv model was found in the zoo small enough to bother with; MNIST +
SqueezeNet cover the conv-frontend space (grayscale 1-ch, RGB 3-ch,
1x1/3x3/5x5 kernels, fire-module 1x1 mixes).

## 2. Per-model analysis

Produced by the new `zeolite inspect-model <file>` (`src/onnx/inspect.rs`)
— a LENIENT protobuf walk, separate from the compiler's strict front-end:
real models carry producer metadata, doc strings, external-data
annotations and unknown ops that the strict parser rightly refuses, but
inspection must be able to look at them to report what blocks
compilation. The inspect path never lowers; the compile path's rejection
discipline is untouched (`matmul.onnx` still inspects, still refuses to
compile). For each Conv it prints every failed envelope constraint
(compile::lower stops at the first; an inspector lists all).

### mnist-12.onnx (CNTK, ir_version 7, opset 12) — the primary target

```
Input3 [1,1,28,28] f32
  0 Conv    Convolution28   k5x5 s1 SAME_UPPER   1→8ch   (weights Parameter5 [8,1,5,5])
  1 Add     Plus30          bias Parameter6 [8,1,1]
  2 Relu    ReLU32
  3 MaxPool Pooling66       2x2 s2                    → [1,8,14,14]
  4 Conv    Convolution110  k5x5 s1 SAME_UPPER   8→16ch  (Parameter87 [16,8,5,5])
  5 Add     Plus112         bias Parameter88 [16,1,1]
  6 Relu    ReLU114
  7 MaxPool Pooling160      3x3 s3                    → [1,16,4,4]
  8 Reshape / 10 MatMul / 11 Add      (256→10 classifier head)
```

Envelope verdicts (inspect-model):

- **conv1** (Convolution28): fails only (a) input is f32 (re-export as
  f16 — the extraction does this). Kernel 5 ≤ 15 ✓, SAME_UPPER pads
  [2,2,2,2] ≤ 7 ✓, stride 1 ✓, C_in=1 — see the C_in discovery below.
  (The old "output tile 28x28 > 16x16" rejection is GONE — stage11-tiling
  dissolved the cap; the full 28x28 input compiles and runs bit-exact.)
- **conv2** (Convolution110): f32, **C_in=8** (the 5..15 z-group open
  item — or zero-pad to 16, see §5), output tile 14x14 ✓ (fits!), kernel
  5x5 pads 2 ✓.

### mnist-12-int8.onnx

QOperator graph: QuantizeLinear → QLinearConv ×2, QLinearAdd,
QLinearMatMul, MaxPool ×2, DequantizeLinear. Entirely outside the f16
envelope (quantized dtypes, scale/zero-point tensors). Recorded as the
reference for what a quantized front-end would face; not a target.

### squeezenet1.1-7.onnx (opset 7, no value_info)

66 nodes: **26 Conv + 26 Relu + 8 Concat + 3 MaxPool + 1 AveragePool +
Reshape + Dropout**. conv0: 3→64ch 3x3 s2 on 224x224 (f32, C_in=3,
111x111 tile — three envelope failures). The fire modules are 1x1 convs
(concat inputs of 64–576 channels, all ≥16 multiples — the dense z-line
path) — a good second target once multi-conv + relu land, but 224x224
inputs need output tiling first; a cropped-input extraction works today
for any single conv (C_in 3 → pad to 4).

## 3. NEW HARDWARE DISCOVERY: C_in 1..3 mismatches

The documented envelope said "C_in ≤ 4 (cm-compressed packed
activations)". **That was only ever proven at C_in=4** (the golden) and
C_in=16 (dense). Probing with pseudorandom fixtures that vary ONE
dimension at a time (C_in ∈ {1,2,3,4} × the MNIST shape, k5x5, 16x16
tile — all probes in /tmp, reproducible from
`scripts/extract-conv.py` + the generator helpers):

| probe | C_in | result |
|---|---|---|
| cin1/cin2/cin3 (k2x2, 8x8) | 1, 2, 3 | **MISMATCH** (all outputs) |
| cin4 (k2x2, 8x8) | 4 | PASS |
| k5 (C_in=4, k5x5 p2, 16x16 out) | 4 | PASS |
| tile16 (C_in=4, 15x15 out) | 4 | PASS |
| mnistshape (C_in=1, k5x5 p2, 16x16 out) | 1 | **MISMATCH** |

So: kernel 5x5, pad 2, and the full 16x16 tile are all proven fine; the
cm-compressed packed-activation path is broken for C_in < 4 (the
`cm_sp_pattern = (1<<C_in)-1` + packed-NHWC declaration presumably needs
the same z-group interleave the 4<C_in<16 open item describes — the
partial-nibble-group case). The envelope claim narrows to **C_in == 4 or
a multiple of 16**; `inspect-model` now reports C_in 1..3 as a named gap
with the workaround. The proper fix (deriving the partial-group
interleave from `bufferize_vpu_nce_ops_interface.cpp` /
`dpu_tiler.cpp`) is codegen-agent territory.

**Workaround used for the real-weights gate (numerically exact):**
zero-pad C_in to 4 — declare the input [1,4,H,W] with channels 1..3 all
zero and pad the OIYX weight tensor's in_c dimension with zeros. Zero
channels contribute nothing to any output. `extract-conv.py
--pad-channels 4` does this; the fixture test pins that the real channel
is nonzero and the padded ones are exactly zero.

## 4. The real-weights hardware gate

```
$ python3 scripts/extract-conv.py ~/.cache/zeolite/models/mnist-12.onnx \
      src/onnx/testdata/mnist_conv1_16x16.onnx --crop 16 16 --pad-channels 4
  Conv 4->8ch k5x5 s1 SAME_UPPER, input [1,4,16,16] -> output [1,8,16,16] f16,
  bias: Add 'Plus30' folded; weights byte-exact from 'Parameter5' (3200 B f32,
  C_in zero-padded 1->4)

$ zeolite compile src/onnx/testdata/mnist_conv1_16x16.onnx -o m.blob --exec
  compile --exec: job done (status 0), 10.2 ms end-to-end
  NPU compute VERIFIED: 2048 outputs match the CPU reference conv (bias included)
```

Transformations applied, each legal and documented in the script:
1. **Add→bias folding** — the zoo's MNIST carries the conv bias as a
   separate Add; folded into the Conv's B input (the same fusion the
   npu_compiler performs: IE.ConvolutionOp bias → KG weight-table word 3,
   nce_sparsity.cpp getWeightsTable — already our Stage 10-integrate
   path).
2. **f16 declaration** — weights stay f32, byte-exact; the compiler's
   single RNE f16 conversion at table build is the only rounding (the
   same contract as every hardware-proven fixture).
3. **Crop 28→16** — the no-tiling envelope limit; a 16x16 input window
   through the real 5x5 kernel.
4. **C_in pad 1→4** — §3.

The fixture (3.5 KB) is committed as a test
(`src/onnx/testdata/mnist_conv1_16x16.onnx`) with tests pinning the
inspect verdict, the compile acceptance, and the weight-padding shape.

## 5. Relu and MaxPool — how the real compiler handles them (NPU40XX)

### Relu: a PPE post-op, fused into the conv's task — no extra DPU work

The npu_compiler never emits a standalone Relu after an NCE conv. The
chain is:

1. `IE::attributizePostOp` maps `IE::ReLUOp` → `IE::ReluAttr`
   (`src/dialect/IE/IR/ops_interfaces.cpp:186-194`) — ReLU, LeakyRelu,
   PRelu, Clamp, Eltwise-wise Add/Mul all become **post-op attributes**
   on the layer (`LayerWithPostOpInterface::isSupportedPostOp`,
   `include/vpux/compiler/dialect/VPU/utils/layer_post_ops_utils.hpp`).
2. The arch PPE factory turns `IE::ReluAttr` into `PPEMode::LRELU`
   (`src/NPU37XX/dialect/VPU/impl/ppe_factory.cpp:199-215`,
   `callback<IE::ReluAttr>`; the PPEMode enum is
   `tblgen/vpux/compiler/dialect/VPU/attributes.td:248-293` — LRELU=13,
   with MAXIMUM=8, LPRELU=15, GELU=31 … as siblings).
3. The NPU40XX PPE config lowering recognizes LRELU as plain relu and
   **zeroes the negative slope**: "relu or relux — zero negative slope →
   preluMultStatic = 0, preluShiftStatic = 0"
   (`src/NPU40XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/
   expand_dpu_config_invariant_ppe.cpp:188-193`).

In OUR translated registers this is a tiny delta: `VpuDPUVariant`
already carries the PPE block — `ppe_prelu` (offset 156,
prelu_mult:11/prelu_shift:5) and `ppe_misc` (offset 168, ppe_mode) —
documented in `docs/dpu-field-derivation.md` (golden = NOOP:
ppe_prelu mult=1, `configureIntPPE:194`). Fused Relu = ppe_mode set to
the LRELU encoding + prelu_mult 0 (and the FP path
`configureFpPPE:84-110` leaves bias/scale untouched for CONV tasks).
**The reference model changes too**: `conv_reference` applies
`max(0, x)` after the bias, before the f16 convert — the PPE FP
pipeline order (bias in f32 → activation → f16 convert).

This is the recommended FIRST increment of the morning: real conv1 +
fused Relu through the PPE, gated bit-exact against the extended
reference on the committed MNIST fixture.

### MaxPool: a native NCE task type — NOT a strided conv

ONNX MaxPool is `max` over the window (with FLOOR rounding) — max is
not expressible as a convolution (sum), so the "strided conv trick"
does not exist for it. (AveragePool would be a conv with constant
1/N weights; MNIST uses MaxPool.) The real compiler's answer is a
dedicated DPU task type:

- `VPUIP::NCETaskType` enum (`tblgen/vpux/compiler/dialect/VPUIP/
  attributes.td:62-77`): CONV=0, **DWCONV=1, MAXPOOL=2, AVEPOOL=3**,
  ELTWISE=4, IDENTITY=5, REDUCE*=6..8 — the NCE engines natively run
  pooling as a task class.
- `VPU::NCEMaxPoolOp::isSupported`
  (`src/dialect/VPU/IR/ops/nce_max_pool.cpp:82-142`): 4D tensors, FLOOR
  rounding, `NCEInvariant::isAttrsSupported` (the same KY/KX/SY/SX/pads
  register-field limits as conv — our 4-bit kernel / 3-bit pad/stride
  envelope carries over), channel alignment, layouts.
- The NPU40XX lowering marks the IDU workload type
  (`expand_dpu_config_invariant_idu.cpp:211-215`,
  `workloadType = IDUWorkloadType::MAXPOOL`) and force-disables the
  depthwise 3x3-s1 optimization ("Must be set = 1 (true) for MAXPOOL
  ops", `configureDepthWiseCfg`, same file :236-240).
- Register layer: the weights-table offset reloc is still emitted for
  MAXPOOL even with no weights operand ("wt_offset needs to be set even
  if there is no weights operand in MAXPOOL",
  `src/NPU40XX/dialect/NPUReg40XX/ops/dpu.cpp:112-115`).

So the MaxPool increment = derive the MAXPOOL-mode DPU invariant/
variant from `expand_dpu_config_invariant_{idu,mpe,odu}.cpp` the same
way Stage 10 derived CONV (the MPE reduction is max instead of
accumulate — see `dpu_tiler.cpp` / the MPE mode policy in our
derivation doc). Larger than the Relu delta, but no new machinery
class.

### For MNIST's conv2 specifically

C_in=8 hits the 5..15 z-group open item — but the SAME zero-pad trick
applies: pad the pool output to 16 channels (conv2 input declared
[1,16,14,14], channels 8..15 zero, conv2 weights padded 8→16 in_c).
conv2's output tile is 14x14 — already inside the envelope. So the
conv1→relu→pool→conv2→relu chain needs exactly: multi-conv chaining
(tonight's parallel worktree) + PPE Relu + MAXPOOL task + this padding;
no tiling, no new C_in rule.

## 6. Recommended morning target

**Primary: MNIST conv1 + fused Relu** — the smallest real-model prefix
reachable with (envelope + one small increment):

- extraction: `scripts/extract-conv.py` chained twice (conv1, then
  conv1→relu as one fused node once the compiler takes a `Relu` op and
  folds it — front-end: accept `Conv → Relu` two-node graphs, lower to
  the same single DpuConvSpec + a `post_op: relu` flag);
- codegen: the PPE register delta of §5 (ppe_mode + prelu_mult=0);
- gate: `compile mnist_conv1_relu.onnx --exec` bit-exact vs the
  extended CPU reference, on the committed real-weights fixture;
- then stack the parallel agent's multi-conv chaining for
  conv1→relu→maxpool→conv2 (needs the MAXPOOL task type + the conv2
  8→16 channel pad), which is the full MNIST conv trunk.

**Op gap list, in dependency order** (from the inspect reports):

| op | count (MNIST/SqueezeNet) | unblocks | mechanism |
|---|---|---|---|
| Relu | 2 / 26 | every conv layer | PPE post-op fusion (§5) — smallest |
| multi-conv | 2 / 26 chained | conv trunk | parallel worktree (CMX-chained DPU tasks) |
| MaxPool | 2 / 3 | MNIST conv2, SqueezeNet stems | NCETaskType::MAXPOOL DPU task (§5) |
| C_in 1..3 & 5..15 | — | unpadded real models | cm z-group derivation (§3; codegen agent) |
| output tiling | — | 28x28/full-size inputs | DONE (stage11-tiling) — the 16x16 cap was phantom; single workloads to 512/dim, H-slabs beyond |
| Reshape | 2 / 1 | classifier heads | LANDED for the head (host-side, stage11-head) — metadata-only elsewhere once MatMul exists |
| MatMul (+Add) | 1 / 0 | MNIST head | LANDED both ways: the host head (stage11-head, default) AND the NPU head (stage12-matmul, `--npu-head` — the oracle shows the real compiler lowers it to a 1x1-conv-class DPU task, no SHAVE) |
| Concat/AveragePool/Dropout | 0 / 9 | SqueezeNet | after the above |

**Fallback if the Relu-PPE delta slips**: the committed
`mnist_conv1_16x16.onnx` already passes today (§4) — the morning demo
exists regardless.

## 7. Reproducing

```sh
scripts/download-models.sh                       # -> ~/.cache/zeolite/models/
cargo run -q -- inspect-model ~/.cache/zeolite/models/mnist-12.onnx
python3 scripts/extract-conv.py ~/.cache/zeolite/models/mnist-12.onnx \
    /tmp/mnist_conv1.onnx --crop 16 16 --pad-channels 4
cargo run -q -- compile /tmp/mnist_conv1.onnx -o /tmp/mnist_conv1.blob --exec
```

Gates run this session: `cargo build` clean; `cargo test` 245 green
(240 + 5 new: inspect on fixtures/matmul/lenient-skip, the MNIST fixture
inspect+compile pair, the C_in 1..3 gap report); `zeolite blob` sha256
unchanged
(795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96);
exec / exec-dpu / exec-dpu-gen / exec-shave PASS on hardware;
`compile mnist_conv1_16x16.onnx --exec` PASS (2048/2048 bit-exact);
`cargo fmt --check` clean.

## 8. MaxPool status (stage11-maxpool + stage11-poolconv, 2026-11-28)

§5's finding is LANDED: MaxPool compiles as a native
NCETaskType::MAXPOOL DPU task, every register field derived and
oracle-cross-checked (docs/dpu-field-derivation.md "The MAXPOOL task").
Hardware-proven compositions: Conv→Relu→MaxPool (bit-exact, incl. THE
MILESTONE — mnist_conv1_relu_pool_16x16.onnx, real weights, 1024/1024),
pool→pool (probed via the emitter), and — stage11-poolconv — Conv AFTER
MaxPool: the recorded "stale bytes at the pool's completion barrier"
was an emit_blob placement-zip bug (the consuming conv's weight table
was copied to constant offset 0), NOT an engine visibility issue. See
the derivation doc's "The MAXPOOL -> CONV boundary (RESOLVED)" for the
root cause, the compiler-as-oracle differential that ruled out the
engine, and the two latent f16 subnormal converter bugs the real-model
gate exposed.

**FULL-SIZE INPUTS** (stage11-tiling): the 16x16 output-tile cap was a
misreading of CUBOID_16x16 (the MPE's internal granularity, not a
workload extent bound — the real compiler emits a single 28x28 workload
for a 28x28 conv, and hardware probes are bit-exact at 28x28/128x128/
512-per-dim). `compile mnist_conv1_relu_28x28.onnx --exec` — 6272/6272
bit-exact at the model's FULL input; `compile
mnist_conv_trunk_full_28x28.onnx --exec` — 256/256 bit-exact, the
complete trunk at native geometry. Outputs beyond 512 rows slab over H
(one invariant+variant per slab, buffer-offset placement, chained) —
hardware-proven at 2-3 slabs.

**THE FULL MNIST CONV TRUNK** (stage11-poolconv):
mnist_conv_trunk_16x16.onnx — conv1→relu→pool1→conv2→relu with REAL
trained weights (Parameter5/6/87/88, cropped 16x16, channels zero-padded
to the z-line contract) — `compile --exec` 1024/1024 bit-exact, the
deepest real-model prefix yet (four ops). The stretch landed the same
night: mnist_conv_trunk_full_16x16.onnx adds pool2 (3x3 s3, Pooling160)
— the COMPLETE conv trunk, five ops, 64/64 bit-exact. Remaining for the
full MNIST classifier: Reshape + MatMul + Add (the head), a separate
milestone.

The 3x3 pool question is resolved: any unpadded window 1x1..=15x15
with strides 1..=8 is register-supported (MNIST's pool2 3x3-s3
included) — the dw3x3s1OptDisable bit disables a CONV fast path, not
pool geometries. Padded pools are rejected (the IDU zero-pad wins the
max — the npu_compiler's own workaround is a slice+concat,
handle_large_kernels.cpp:578-611).

## 9. The classifier head — the COMPLETE model (stage11-head, 2026-11-28)

The head analysis (the tiling report's section (d)):
`Reshape([1,16,4,4] -> [1,256]) -> MatMul(256x10) -> Add` is a single
~5-KMAC GEMV — trivially fast on the host. NCE-MatMul is a different
MPE mode class, deliberately deferred; the CPU-head hybrid is the
sanctioned design, and it is LANDED: the front-end lowers the tail
sequence into a host-side `CompiledHead` (f16 weights, single RNE at
lowering — the conv-table contract; f32 bias), the blob is unchanged
trunk work (DPU sections byte-identical to the trunk-only fixture),
and `compile --exec` applies the head to the NPU's DDR trunk output
(NHWC->NCHW-flat reorder + f32-accumulate GEMV + argmax), checking the
prediction against the full CPU reference.

The fixture is the ENTIRE mnist-12 graph —
`src/onnx/testdata/mnist_full_28x28.onnx`
(scripts/extract-mnist-full.py; the head's weight-Reshape is folded
into the [256,10] initializer declaration, a metadata op on a
constant). The real-image gate: `compile --exec --image <n>` feeds MNIST
test images (scripts/download-mnist.sh; the CNTK model takes RAW 0-255
pixels) through the whole path.

Numbers (on /dev/accel/accel0): pseudorandom input — trunk 256/256
bit-exact, head prediction MATCHES the reference. 32 real images —
32/32 prediction agreement, 32/32 correct (100%). 200 images —
200/200 agreement, 199/200 = 99.5% (the published test accuracy is
~99%; f16 rounding costs nothing measurable). Timing ~1.0-1.8
ms/image end-to-end in the DEBUG build (NPU trunk 0.96-1.7 ms + host
head 0.07-0.10 ms) — the head is ~5% of the pipeline.

The honest bit-exactness boundary (new finding): real pixel
magnitudes break trunk bit-exactness at a 1-ulp f16 rate (3/32 images,
one element each) — every prior fixture was bit-exact only because its
small-integer inputs made the f32 accumulation exact under ANY
summation order; 0-255 pixels produce 19-bit products whose 100-term
sums exceed f32 exactness, so the NPU's summation order and the
reference's differ at rounding boundaries. Predictions unaffected; the
image gate is prediction agreement with the ulp count reported. See
TRANSLATION_PLAN.md stage11-head for the full record.

## 10. The head on the NPU (stage12-matmul, 2026-11-28)

§9's deferred question — what the real compiler does with the head
MatMul — is answered and implemented. **The oracle** (the vcl
compiler-as-oracle harness, `/tmp/opencode/zoracle_mm`): a
[1,256]x[256,10]+Add head lowers to an ALL-DPU blob, NO SHAVE sections
(the prebuilt matmul.4000xx.elf act kernel is not used) — the head
task is a 1x1-CONV-class DPU task (tensor 1x1 x Z=256, weight_size=K,
weight_num=align16(N), CUBOID_16x16 MPE mode, the Add in the KG bias
word), unrolled over 4 clusters with identical descriptors. Full
decode in docs/dpu-field-derivation.md "The NCE MatMul".

**`--npu-head`** opts the head onto the NPU as one more DPU layer (a
KY=H x KX=W kernel conv over the trunk tail's z-lines — the same GEMV
through the proven conv mechanics; the host head stays the default).
`compile mnist_full_28x28.onnx --exec --npu-head`: 10/10 logits
bit-exact vs the head-conv reference (pseudorandom), prediction MATCH;
`--image 0-31`: 32/32 agreement, 100% vs labels, 1 ulp over 320
logits; `--image 0-199`: 200/200, 99.5%. Timing: NPU trunk+head 0.904
vs trunk+host-head 0.987 ms/image — the on-device head is free and the
whole classifier is ONE NPU job (only the 20-B logits return to DDR).
