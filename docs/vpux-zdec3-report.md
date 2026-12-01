# vpux stage28-zdec3 — the ZDEC2 CONTINUATION (2026-12-01, branch stage28-zdec3): the Concat bufferize + the per-axes canonicalizer — zdec2 CROSSES OneShotBufferize and enters the VPURT.Task graph; the workloads split verified net-equivalent on zdec2's own dumps; the remainder re-quantified at the byte level

The mission: from the merged master state (the 80-member zero-loud-gap
DefaultHW pipeline, ConvertOpBufferizeModel + GatherDMA/MaxPool
bufferize landed) to zdec2's byte-identical blob gate (852248 B). The
session landed **the Concat unlock (three members)** and **the
verification of the workloads-split / VF-family firing forms**, and —
the honest headline — **re-derived the true remainder**: crossing the
bufferization exposed that zdec2's DefaultHW exit still diverges from
the reference at the SHAPE level (the pv MemPermute chain), which the
per-class inventory pins had papered over. THE blob gate was NOT
reached; the byte-granular remainder is section (d).

## (a) The closure walk

### 1. VPU.Concat bufferization — TRANSLATED (commit 1)

The recorded stop ('.as_fc.as_convolution'). The pattern
(`bufferize_sw_ops_interface.cpp:271-285` ConcatOpBufferizeModel →
`canBeBufferizedToCopies` → `bufferize_vpu_ops_interface.cpp:393-409`):
ONE output buffer (`allocateBuffers individualBuffers=false`), per
input a SubView at the static_offsets row + a Copy
(`rewriteWithOffsets` :352-389 — the firing arm), then
`VPUIP.ConcatView` over the copy results + the buffer. The SubView
keeps the BASE's compact logical strides — dump-pinned
(`zdec2.AFTER.ir:258`: `strides = [16, 1, 16, 16]` elements on the
64x16x1x1 NHWC base — logical dims N,C,H,W; on this substrate's
bit-majority getStrides that is [256, 16, 256, 256]). The per_axis
(rewriteWithAxis :298-350) and strided arms are LOUD — no substrate
producer, no stand-in.

### 2. VPU.ShapeCast — TRANSLATED (commit 1)

`bufferize_vpu_ops_interface.cpp:592-604`: `VPUIP.ShapeCast` carrying
the shape attr — the DEDICATED overload the
VpuGenericOneShotBufferizeModel at :926 dispatches to (NOT the
GenericReshape template; zdec2 carries 13 of them in the reference's
post-bufferize dump).

### 3. THE SUBSTRATE GAP THE UNLOCK EXPOSED — ConvertPerAxisToOffsets (commit 1)

Our zdec2 Concat carried `per_axis` (our EAC/batch-op creators use the
axis builder) where the reference's bufferize-entry Concats carry
`static_offsets`. The flip happens in the **IE.ConcatOp canonicalizer**
— `ConvertPerAxisToOffsets` (`concat.cpp:319-354` +
`concat_utils.cpp:132-150`), registered FIRST in the Concat group
(:641-646). Dump-pinned: per_axis after ExpandActivationChannels,
static_offsets from the next canon slot on. Landed in canonicalizer.rs
(the registration order preserved; the stale "no Concat on the corpus"
scope note updated with a GQA/MNIST RECONCILE marker — the note
pre-dated the zdec2 EAC unlock). The Fuse* Concat arms remain scoped
gaps.

**THE ORACLE RESULT**: zdec2's 27-line FLIPS from BLOCKED-on-VPU.Concat
to the completed composition — `ConcatView=2 + Copy=90 + DPUTask=21 +
NCEClusterTask=21 + SW.Kernel=15 + ShapeCast=11 + SubView=8 +
GatherDMA=1 + memref.alloc=127` — and stages 28-31 now run:
**zdec2's first entry into the VPURT.Task graph** (Task=128).

### 4. THE GOLDEN-vs-DEVELOPER-BUILD FINDING (recorded, load-bearing for the gate)

The zdec2 golden (852248 B, sha c205f108…) is reproducible ONLY by the
DEB-shipped compiler build (verified byte-identical twice this
session). The developer build of npu_compiler 0ce4ad625 — the build
every refdump IR dump comes from — emits **852184 B** for the same
input (64 bytes fewer, first divergence at byte 1633, in the task-list
content). All IR dumps used as pinned evidence are therefore from a
build whose BLOB differs from the golden by 64 bytes. The gate target
stays the golden (852248); the day the emission closes, the last-mile
diff must be attributed build-vs-logic with this on record.

### 5. The workloads split — VERIFIED NET-EQUIVALENT on zdec2 (commit 2)

Mission item 2. The reference's SplitNCEOpsOntoWorkloads +
ComputeNCEInputWorkloads FIRE on zdec2 (23 VPU.DPU.Workload regions at
the OneShotBufferize entry — the newly-pinned
`zdec2-OneShotBufferize-BEFORE.ir`), but with numDPU=1 +
numClusters=1 (the golden NPU4000 config) every region is the 1-way
FULL-EXTENT tile — the same derivation the stage28-mnist module made,
now dump-proven on zdec2. **Our substrate's attr form carries exactly
those extents**: the q/kv convs' [1,128,4,2] output → (W,H,C)
end-inclusive [1,3,127] — the dump's inSizes/outSizes in the DPUTask
coordinate space. Pinned by
`zdec2_nce_workloads_match_the_reference_dump_extents` (all 21 NCE
ops full-extent, 1-way start [0,0,0]). `minimumHardwareExecutionCost`
(848 convs / 203 maxpool in the dump) is VPUNN-scheduling-only —
NOT ELF-serialized on either side (verified against the reference ELF
backend and our nce_cluster_task) — recorded, no translation owed for
the blob gate.

### 6. The VF family + EfficientIROrder — the firing forms pinned (commit 2)

- **WrapVerticalFusionRegion** fires on zdec2 (the 232-diff-line pair:
  nearly every op wrapped in VPU.VerticalFusion with tilingStrategy
  [1,…] + VPU.Yield) then **NETS TO IDENTITY at the bufferize
  boundary** — 0 VerticalFusion regions in the OneShot entry dump. The
  stage28-mnist "family nets to identity on the corpus" derivation
  HOLDS on zdec2, now against zdec2's own dumps. Pinned by
  `zdec2_boundary_state_has_no_vertical_fusion` (the flip becomes
  visible the day the firing form is translated).
- **EfficientIROrder** fires on zdec2 (the 42-diff-line pair): the qk
  conv moves AFTER the independent pv chain in program order — a pure
  reorder, no op changes. Not yet translated on the substrate (our
  DefaultHW member is the recorded no-op; the reorder is
  blob-load-bearing only through task ORDER in the final emission —
  named in the remainder).

## (b) THE zdec2 vpux-diff — NOT REACHED; the byte-granular remainder

The zdec2 blob emission is not reachable this session. The honest
chain state after this session (the oracle route, all stages run):

| position | ours | reference (dump) | the binding owner |
|---|---|---|---|
| DefaultHW exit (26) | NCE ops 21 (17 conv + 4 eltwise), MaxPool 2 as VPU.MaxPool | 23 NCE ops (17+4+2 NCE.MaxPool) | **the IE-tail pv MemPermute chain**: our pool is [1,64,8,2] NWHC where the reference's is [1,64,8,1] NCWH — ours is rank-2 [8,64]→[64,8] at the 23q entry where the reference is rank-4 post-AffineReshape (the MemPermute-positioning family); MaxPoolToNCE then faithfully declines our divergent form (the reference's addTargets gate `NCEMaxPoolOp::isSupported` with checkLayout would decline NCWH too — the reference's pool is NHWC-input at stage 24) |
| DefaultHW exit (26) | Copy=80 | Copy=117 | the reference's per-NCE-op CMX operand/output copies (`VPU.Copy {out_mem_space = CMX}` around every NCE op — AdjustMemorySpaceForSHVOps' NCE handling) |
| DefaultHW exit (26) | ShapeCast 11 / AffineReshape 47 | 13 / 44 | the same pv chain |
| OneShotBufferize exit (27) | crossed, composition recorded | crossed | — (the deltas above propagate) |
| ConvertAsyncOpsToTasks (31) | Task=128, barriers 130 | **Task=76, barriers 254** | the reference's VPUIP copy-fusion tail (Copy 127 → 39 NNDMA: FuseLastCopy / OptimizeConcatViewCopies / MovePureViewOpBeforeCopy — some translated, not firing on our composition) + the 2 missing NCE maxpools |
| blob | not emitted | 852248 B (deb build) | the 23-task emission through the m4/rope serializer machinery + the above |

The reference's task-level exit inventory (the emission target,
`zdec2-ConvertAsyncOpsToTasks-AFTER.ir`, newly pinned): Task=76,
Barrier=254, DeclareBuffer=71, NNDMA=39, NCEClusterTask=23,
SW.Kernel.run=21, SubView=98, GenericReshape=52, PermuteCast=44,
ViewOp=26.

## (c) Compile perf — not reached (no zdec2 blob). The rope/m4 perf
gates stay green (unchanged code paths; `cargo test --test
vpux_gate_check` 5/5).

## (d) The honest state

- **rope**: blob IDENTICAL (66224 B) — gate green, unchanged.
- **m4**: blob IDENTICAL (32528 B) — gate green, unchanged.
- **gqa-rot**: unchanged this session (OneShotBufferize crossed by the
  zdec2 session; DefaultHW stops at WrapVerticalFusionRegion).
- **zdec2**: **OneShotBufferize CROSSED** (this session — the Concat
  bufferize + ShapeCast + ConvertPerAxisToOffsets); the VPURT.Task
  graph reached (Task=128); the workloads split verified
  net-equivalent; the VF family verified net-identity; the remainder
  re-quantified: (1) the IE-tail pv MemPermute chain (the ROOT owner —
  it blocks the MaxPool→NCE conversion and the AR/ShapeCast deltas),
  (2) the NCE CMX-copy family (37 copies), (3) EfficientIROrder's
  reorder + the copy-fusion tail (Task 128→76), (4) the 23-task
  emission, (5) the golden-vs-developer-build 64-byte attribution.
- The goldens are READ-ONLY and untouched; every refdump this session
  wrote only under ~/.cache/zeolite/refdump/.

## (e) ADDENDUM (commit 4) — the NCEEltwise kernel-geometry fix

A failing-member sweep of the full oracle route surfaced a real
substrate bug the per-class inventories had papered over:
**SplitNCEOpsOntoWorkloads errored on zdec2's 4 NCEEltwise ops**
("has no kernel_size"). The reference NEVER reads a kernel attr for
eltwise — `NCEEltwiseOpModel`
(include/.../interfaces/nce_op_interfaces.hpp:71-88) returns the
interface CONSTANTS {1,1}/{1,1}/zero-pads (same for NCEReduce; only
the pool model reads the attr; the conv-like model reads the raw
filter shape). Fixed in `kernel_geometry` (with a GQA/MNIST RECONCILE
note — the shared file's mnist-era form demanded the attr).

**THE FLIP**: zdec2's `run_to_nce` state (the wave-7 gate's entry —
ConvertLayers2VPU blocked, no VPU.Concat) now crosses ALL 80 DefaultHW
members with NO loud stop (the wave-7 pin re-derived). On the FULL
oracle route (with the Concat unlock) the remaining loud members —
the 26-line swallow convention, the recorded refinement surface — are:

| members | the owner |
|---|---|
| 2/15/36/63/64/66/68/76 (ConcatRepeatingBlocksOutlining, OptimizeConcat#1/2/3, OptimizeSharedInputCopyForConcat, CMXConcat, MoveReflectPadToCMX, LegalizeDynamicShapeConcatForSWLayers) | the "no VPU.Concat in the corpus" no-op predicates pre-date the zdec2 EAC unlock — the reference's REAL decline conditions (the dump pairs prove the no-ops on zdec2's 2 static_offsets Concats) are the named refinement |
| 40 WrapVerticalFusionRegion | the net-identity family (verified this session — the wrap fires, nets to identity; the no-op-proof mechanism cannot express fires-then-identity) |
| 78 AdjustMemorySpaceForSHVOps | the embedding si32→i64 Convert's DMA arm (adjust_memory_space_for_shv_ops.cpp:98-100) — the same owner as the 37-copy CMX family |

No regression at every commit: all suites green (20 test binaries),
fmt clean, `zeolite blob` sha256 795525b2…c96 unchanged, rope + m4
byte gates green, goldens untouched.

