# vpux stage28-zdec2 — the ZDEC2 CLOSING session (2026-11-30/12-01, branch stage28-zdec2): DetectInPlaceEltwise + the tiling family + the Concat unlock + four bufferize owners — the DefaultHW pipeline reaches ZERO loud gaps, m4 crosses the whole 80-member chain, gqa-rot crosses OneShotBufferize, and zdec2's oracle route reaches VPU.Concat at the reference's exact exit composition

The mission: drive zdec2 (the biggest corpus entry) toward
byte-identity. The session landed **eight members** across the
DefaultHW tail and the bufferization, plus one substrate bug fix,
with dump evidence at every position. THE zdec2 full-blob gate was
NOT reached — the honest remainder table is section (d).

## (a) The per-member closure walk

### 1. VPU.DetectInPlaceEltwise — TRANSLATED (commit 1)

The recorded stop. **The evidence first**: `scripts/vpux-refdump.sh
zdec2 DetectInPlaceEltwise` BEFORE vs AFTER — **byte-identical except
the header**: the reference NO-OP on zdec2 (all 4 `VPU.NCE.Eltwise`
ops decline via the #65421 fitIntoCMX arm — 3×2048 B activations
against the 1.5 MiB CMX).

The 1:1 translation (`detect_in_place_eltwise.rs`):
- the pattern's four gates (:43-102): the is_inplace skip, the
  fitIntoCMX decline, the sprLUT/PPEFp arm (PPEInt-only substrate —
  the cited dead arm), the single-use + non-block-arg +
  isCompatibleForInplaceOp walk setting `is_inplace`;
- `NCEEltwiseOp::fitIntoCMX` (nce_eltwise.cpp:33-104) complete: the
  same-operand buffer set, the optional weight-table operand slots at
  OC·4 (nce_invariant.cpp:231-257 over dpu.td:837-842), the
  single-result getReduceOutputBuffers early return (the multi-result
  arm LOUD), getTotalCMXSize, and
  `calculateAlignedBuffersMemoryRequirement` (const_utils.cpp:475-483
  + utils/swizzling_utils.cpp:47-100 — the NPU40XX arm
  offsetAlignment 32768 / sizeAlignment 1024, the delta-sort + offset
  simulation, now the shared helper);
- `isCompatibleForInplaceOp` (utils/types.cpp:423-449).
- 5 lib tests: the swizzle algorithm pins (incl. the offset-round
  trace 33792), the compat gates, both pattern arms, the multi-use and
  block-arg declines.

### 2. VPU.TilingStrategyAssignment — TRANSLATED as the decision skeleton (commit 2)

The "not provable without the cost model" note was WRONG in an
interesting way: **every attr-setting path is gated BELOW the cost
model** (the finding):
1. the builtin precomputed strategy table is 40XX-EMPTY
   (`setBuiltinTable` only in the NPU50XX/60XX singleton inits);
2. `enableTilingFullSearchSpace` = false (option default) — the
   TemporalTilingDriver path dead;
3. `getTilingMode` selects ISOLATED only when the op does NOT fit
   CMX (minNumTiles all 1 at 1 tile — the pinned MultiCluster
   no-op);
4. the prefetch arm dies at `prefetchTilingConditionSatisfied`
   :371-380 — the neutral tile supported in PREFETCHING mode (the
   op + parent pair fits).

**Dump-proven no-op on zdec2** (BEFORE/AFTER byte-identical).
`tiling_strategy_assignment.rs` implements the skeleton with the
superset CMX-fit predicate (all operands+results per op — a superset
of every per-op fitIntoCMX list) and the prefetch pair bound; an op
that does not fit errors LOUDLY (the VPUNN search boundary — the
honest gap).

### 3. The tilingStrategy-attr-absence no-ops (commit 2)

- **VPU.OutputPipelineTiling** + **VPU.ApplyTiling**: both act only
  on ops carrying a `tilingStrategy` attr — none exist while TSA is
  the derived no-op (the runtime predicate).
- **VPU.ConvolutionSplitOverInputChannel**: the pattern roots at
  NCE.Convolution AND skips attr-less ops (:195).
- **VPU.MoveTensorOpsToCMX**: both walks root at mlir tensor-dialect
  ops (tensor::PadOp :53-56 / tensor::InsertSliceOp :66) — the
  tensor-dialect-absence predicate (the substrate never produces
  them; AdjustMemorySpace's CMX copies always have layer-op
  producers).
- **THE PIPELINE NOW HAS ZERO LOUD GAPS** (80 members; the count test
  re-pinned 3 → 0).

### 4. THE ZDEC2 CONCAT UNLOCK (commit 2)

The mission's named known item — "the stage-25 IE.Concat rename
(check whether it's still needed post-round-7)": **still needed**
(the reference exit carries VPU.Concat; round-7's PC 37 needs it).
The DRR rename (`convert_layers_to_VPU.td:124-137`, the plain
`drr_rename!`) lands and **zdec2's stage-2a chain completes
ConvertLayers2VPU** for the first time.

**THE ORACLE RESULT** (tests/data/vpux-wave6-oracle.txt, re-pinned):
zdec2's DefaultHW entry now carries the REFERENCE'S EXACT EXIT
COMPOSITION — `NCEConvolution=17 + NCEEltwise=4 + MaxPool=2 +
PermuteCast=37 + Concat=2 + RoPE=4` — the round-7 recorded target.
The oracle route then advances through the DefaultHW prefix
(VPU.Copy=80 from AdjustMemorySpace, the GatherDMA/Convert DMA
conversions) to OneShotBufferize.

### 5. AdjustForOptimizedLayers — the predicate refined (commit 2)

The old name-presence predicate was too weak for the SoftMax/
Multiply/Swish roots. Refined with the real decline derivations
(adjustForAxisZeroOpt + the softmax/multiply/unary multi-shave arms
over NUM_ACT_SHAVES=2, the pinned per-tile SHAVE_ACT count —
resources.cpp:186-196): **dump-proven reference no-op** (BEFORE/AFTER
byte-identical on zdec2). On the wave-7 hand-built chain our zdec2
stops there FIRED by the `[8,256,1,1]` N=8 Swish forms — the
recorded IE-tail residual owning the divergence (pinned by the new
`zdec2_crosses_convert_layers_2_vpu` test).

### 6-8. The bufferize owners (commits 3-4)

- **ConvertOpBufferizeModel** (bufferize_sw_ops_interface.cpp:317-333
  + sw_kernel.cpp:1928-1932): the DMA arm (F32→BF16/F16 only,
  NPU40XX/utils.hpp:18-33) LOUD (no corpus member); the SW arm with
  getKernelImpl's 40XX dispatch (f16→f32 convert_p00 / ≤1-byte→f16
  convert_p01 / fp64 pairs convert_p02 / else "convert") and
  isConfigSupported's supportedModes table transcribed.
- **VPU.GatherDMAOp** (bufferize_vpu_ops_interface.cpp:631-672): the
  addressing-mode resolution, the CMX indices copy (the hardware
  limitation), the output CMX alloc, VPUIP.GatherDMA
  (elementSize/padding/port = 0 + the addressing attr), the DDR
  result buffer + the createCopyResult copy-back.
- **VPU.MaxPoolOp** (sw_kernel.cpp:2979-3000): the front-identity
  padded kernel/strides/pads arrays, entry "max_pool".
- **THE MEM_PERM SPELLING FIX** (a substrate bug the work exposed):
  `parse_mem_perm` now accepts the canonical-name spelling too
  (order_attr_str's other arm — e.g. "CN" on zdec2's rank-2
  MemPermutes) through the name→DimsOrder table → to_permutation.

**gqa-rot now CROSSES OneShotBufferize entirely** (the parallel
session's entry — the oracle-pinned composition: VPUIP.GatherDMA=2 +
SW.Kernel=6 + Copy=7 + GenericReshape=9 + memref.alloc=17; the
wave-8/9 pins re-pinned to the completed form).

## (b) THE zdec2 vpux-diff — NOT REACHED; the byte-granular remainder

The zdec2 blob emission is not reachable this session. The honest
chain state (two routes):

| route | state | the binding owner |
|---|---|---|
| the oracle route (the reference-trace member list — the exact composition) | DefaultHW prefix crossed, OneShotBufferize advanced through Convert → GatherDMA → MaxPool → MemPermute | **VPU.Concat bufferization** ('.as_fc.as_convolution' — ConcatOpBufferizeModel, bufferize_sw_ops_interface.cpp:343) |
| the wave-7 hand-built stage list | ConvertLayers2VPU completes, DefaultHW stops at member 6 | **VPU.AdjustForOptimizedLayers fired by the [8,256,1,1] N=8 Swish** — the IE-tail residual (the hand list is missing the members that reshape the FFN activations; the oracle route has them) |

The remaining zdec2 owners (ordered by the oracle route):
1. **VPU.Concat bufferize** — the current stop.
2. Whatever OneShotBufferize hits next (the SW-layer corpus set is
   mostly translated; the NCE-task creation for zdec2's 17 convs is
   the m4-machinery reuse).
3. **VPU.SplitNCEOpsOntoWorkloads** + ComputeNCEInputWorkloads —
   the genuinely-firing workloads split (dump: 142 + 96 diff lines;
   the VPU.DPU.Workload regions + minimumHardwareExecutionCost attrs
   — every value pinned in the zdec2 dump).
4. **VPU.WrapVerticalFusionRegion + the VF family** — fires on
   RoPE-carrying entries (dump: 232 diff lines — nearly every layer
   op wrapped in VPU.VerticalFusion with tilingStrategy [1,…] and
   VPU.Yield; rope/gqa-rot's DefaultHW stop).
5. **VPU.EfficientIROrder** — fires on zdec2 (dump: 42 diff lines —
   the QK conv reordered past the independent pv chain; mnist/zdec2's
   DefaultHW stop on the hand route).
6. The blob emission for zdec2's 23 DPU tasks + the SW zoo (the m4
   machinery exists).

**Dump-proven reference NO-OPS on zdec2** (BEFORE/AFTER
byte-identical — all preserved as
`~/.cache/zeolite/refdump/zdec2-<Pass>-{BEFORE,AFTER}.ir`):
TilingStrategyAssignment, OutputPipelineTiling, ApplyTiling (+
ApplyTilingMVN1Sum), OptimizeSharedInputCopyForConcat, CMXConcat,
MoveReflectPadToCMX, MoveTensorOpsToCMX, CorrectNCEWorkloads,
ShiftOutputWorkloadsForHalo, OutlineEntireMainContent,
AdjustForOptimizedLayers, DetectInPlaceEltwise.

## (c) Compile perf — not reached (no zdec2 blob). The rope/m4 perf
gates stay green (unchanged code paths).

## (d) The honest state

- **rope**: blob IDENTICAL (66224 B) — unchanged, gate green.
- **m4**: blob IDENTICAL (32528 B) — unchanged, gate green; the
  DefaultHW chain now CROSSES ALL 80 MEMBERS (the first full-chain
  completion; the AdjustMemorySpaceForSHV copies the only firing
  delta).
- **gqa-rot**: DefaultHW stops at WrapVerticalFusionRegion (the VF
  family, dump-proven firing on RoPE carriers);
  OneShotBufferize CROSSED (this session).
- **mnist-12 / zdec2**: DefaultHW stops at EfficientIROrder on the
  hand route (dump-proven firing).
- **zdec2**: the recorded blocker DetectInPlaceEltwise CLOSED
  (dump-proven no-op); ConvertLayers2VPU COMPLETES (the Concat
  unlock); the oracle route reaches the bufferization with the
  reference's exact exit composition.

No regression at every commit: all suites green (853 lib lines),
fmt clean, `zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
unchanged, rope + m4 byte gates green, goldens untouched.
