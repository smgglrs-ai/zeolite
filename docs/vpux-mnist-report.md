# vpux stage28-mnist — the MNIST-12 closing session: the tiling family + EfficientIROrder + the workloads family land as dump-derived translations; mnist-12 crosses its recorded blocker and the whole VPU DefaultHW stage; the task graph reaches the 5-NCEClusterTask/3-fused-constant form; the byte gate's remaining owners named from the decoded golden task graph (2026-11-30/12-01, branch stage28-mnist)

The mission: drive mnist-12 from its recorded stop at
VPU.TilingStrategyAssignment to the byte-identical blob. Three
increments landed (each committed green); the chain now crosses the
entire VPU DefaultHW stage and the bufferization into the golden's
own task counts, and the remaining byte-gate owners are named from
the reference's own task-graph dump (the ground truth, archived at
`docs/data/mnist-12-convert-async-ops-to-tasks-before.ir`).

## (a) The per-member closure walk

### VPU.TilingStrategyAssignment — CROSSED (dump-proven no-op + the derivational decline)

THE EVIDENCE (scripts/vpux-refdump.sh <entry> tiling BEFORE|AFTER, all
five corpus entries): the IR is byte-identical entering and leaving
TilingStrategyAssignment, VfTiling, OutputPipelineTiling, ApplyTiling,
CopyOpTiling and NNDMATiling on mnist-12 / zattn-m4 / zattn-rope /
zattn-gqa-rot / zdec2. The only mutating member the filter matches is
SetupTilingConstraint — the init-compiler config-option pass that runs
BEFORE the stage-2a start (its FragmentationAvoidRatioPipeliningLarge
Weights product is the SparsifyWeights session's derived-dead option).

THE DERIVATION (why the cost model is NOT needed): the pass's only IR
mutations are tilingStrategy attr assignments, and every path to them
declines under the golden config:
1. the builtin strategy table is EMPTY on NPU40XX (singleton_initial
   izer registers it on NPU50XX/NPU60XX only);
2. enableTilingFullSearchSpace / enableDynamicDimAlignment are
   cl::init(false);
3. minNumTiles is all-1s (static shapes, dims <= 8192);
4. getTilingMode returns ISOLATED/PIPELINING only for an op that does
   NOT fit CMX untiled — the translated fitIntoCMX accounting
   (operands + results + the 16-B/OC weight-table reservation vs the
   1571840-B total CMX); an over-budget op errors LOUDLY (the VPUNN
   strategy-search residual, generate_tiling.cpp:157-170);
5. every NCE prefetch / SW pipelining candidate declines at
   isPrefetchingTilingSupported / isPipeliningTilingSupported —
   interface methods that DEFAULT TO FALSE (ops_interfaces.td:715-736)
   with ZERO VPU-dialect overrides — so the VPUNN query is
   UNREACHABLE at this stage.

OutputPipelineTiling acts only on NCE ops already carrying a
tilingStrategy attr (none exist); ApplyTiling applies the same absent
attrs. Both walk-checked loudly.

### VPU.ConvolutionSplitOverInputChannel — the no-op condition CORRECTED (a finding)

The old AbsentOp("VPU.Convolution") was name-wrong: the pattern roots
on VPU.NCE.Convolution (OpRewritePattern<NCEConvolutionOp>, :47) and
skips every op without a tilingStrategy attr (:163-170) or with
sparsified I/O (:157-162). The new predicate is the
tilingStrategy-absence (the TSA decline) — dump-proven on zattn-m4
whose conv IS the sparsified NCE form.

### VPU.EfficientIROrder — TRANSLATED (the positional-effect check)

mnist's five NCE compute ops trip the old no-op-or-gap form. The pass
is translated as the positional check over every arm:
- the VF-block arm is dead in the substrate (the wrap+merge+unroll
  family NETS to identity when no VFPatternMatcher root exists —
  Dequantize/SoftMax/SDPA chains, vf_pattern_matcher.cpp:31-34;
  WrapVerticalFusionRegion's predicate refined to that derivation);
- reorderConcatBranches is cl::init(false);
- reorderOperations' per-op moves are CHECKED: an eltwise must
  already sit after its last parent, every other NCE op immediately
  before its first user; a would-move op errors loudly (the emission
  order IS the blob's task order);
- the Dequant-weights pull and the weightTableScale arm decline on
  the corpus's 3-operand NCE form.

### VPU.SplitNCEOpsOntoWorkloads + VPU.ComputeNCEInputWorkloads — TRANSLATED

THE CORPUS DERIVATION: numDPU = 1 (the config dump's own
`ExecutorResource 1 of @DPU`) + numClusters = 1 make every DpuTiler
split-pool candidate the 1-way split — ONE workload covering the whole
output; the VPUNN cost choice is inconsequential;
enableVPUNNPreSplit = false. The input windows are
backInferWorkload's receptive fields (inputForOutputDim 1:1) + the
per-op channel rules. THE PINNED GOLDEN VALUES (lib tests): conv1
inEnd [27,27,15] outEnd [27,27,15]; pool1 inEnd [27,27,15] outEnd
[13,13,15]; pool2 inEnd [11,11,15] outEnd [3,3,15]; the FC conv
inEnd [0,0,255] outEnd [0,0,15] — all mpe CUBOID_16x16.

CorrectNCEWorkloads + ShiftOutputWorkloadsForHalo: the honest no-op
derivations (no sparse activations / depthwise / permute; the halo
walk requires distributed types — dead at 1 tile).

### The tail-prefix owners (two 1:1 fixes the walk forced)

- MoveViewOpToTheFrontOfCopy's GenericReshape stride update
  GENERALIZED to the 1:1 inferReshapeOutputStrides
  (reshape_utils.cpp:106-171): mnist's [1,16,4,4]->[1,256,1,1] merge
  now derives; m4's size-1-drop form is the subsumed compact arm (the
  m4 byte gate re-verified IDENTICAL).
- FuseConstants' no-weight-table arm CORRECTED (a finding): the
  reference DECLINES a task with no weight table (matchAndRewrite
  :215-217 — the MaxPool form); our loud error was wrong.

### The board after this session

| entry | before | after |
|---|---|---|
| mnist-12 | VPU.TilingStrategyAssignment | **the full VPU DefaultHW stage + the bufferization + the tail prefix — 5 NCEClusterTasks (3 CONV + 2 MAXPOOL = the golden's count), 3 fused weight constants; stops at VPUIP.StaticAllocationDDR (the input-chain divergence, below)** |
| zattn-m4 | VPU.TilingStrategyAssignment | **the VPU stage COMPLETES; the blob BYTE-IDENTICAL (unchanged gate)** |
| zattn-rope | VPU.TilingStrategyAssignment | **the VPU stage COMPLETES; the blob BYTE-IDENTICAL (unchanged gate)** |
| zattn-gqa-rot | VPU.TilingStrategyAssignment | VPU.AdjustMemorySpaceForSHVOps (the Convert-on-DMA arm — the stage27 report's own named owner) |
| zdec2 | VPU.DetectInPlaceEltwise | unchanged (the parallel agent's entry) |

## (b) THE mnist vpux-diff output — NOT EMITTABLE YET (the honest statement)

The chain stops at VPUIP.StaticAllocationDDR: our bufferize
materializes the EAC-expanded activation as a DDR memref.alloc (the
Expand outbuff — the linear-scan panic names it), while the reference
writes the f32->f16 ConvertDMA directly into a strided SubView of the
conv's CMX input buffer and fills the C-pad tail with a zero-const
NNDMA. NO DDR staging buffer exists in the reference form. The blob
diff lands when the chain completes the tail.

## (c) Compile perf

Not measurable this session (the emission is blocked at the same
boundary). The partial chain (import -> the full IE chain ->
DefaultHW -> bufferization -> the tail prefix) runs in ~10 ms; the
reference's own compile is 0.158-0.24 s (the refdump logs) — the
one-sided <= 1.2 gate is expected to pass by the rope/m4 precedent
(0.63 ms / 1.1 ms vs 49 ms / 65 ms).

## (d) The honest remainder (the named owners, from the decoded golden task graph)

The ground truth: `docs/data/mnist-12-convert-async-ops-to-tasks-
before.ir` (the refdump at ConvertAsyncOpsToTasks). The byte gate
needs, in dependency order:

1. **THE INPUT CHAIN** (the binding blocker): the ConvertDMA +
   zero-pad-const DMA pair writing into the conv's CMX input buffer
   via strided SubViews — the owner is ConvertOpBufferizeModel
   (bufferize_sw_ops_interface.cpp:317-333, "DMA for f32->f16/bf16,
   else SW layer") — THE SAME owner gqa-rot's bufferize blocks on
   (ZDEC2/GQA RECONCILE) — plus the EAC pad-const DMA (the reference's
   `dense<0>` [1,15,28,28] const copied into the buffer's C-tail
   SubView). Our current form stages the expanded activation in DDR
   and copies it DDR->CMX with an NNDMA.
2. **The output tail**: the f16->f32 sink Convert is a SHAVE
   builtin_Convert exec on tile 0 (executor @SHAVE_ACT), with the
   output views (SubView + PermuteCast + GenericReshape) INSIDE the
   DMA execs; ours emits the views + DMA in a different shape.
3. **parent_input/parent_output task operands** (the prefetch
   accounting on every NCEClusterTask — the reference's task frame
   carries them; the variant's prefetch fields consume them).
4. **The SwizzlingSchemeAttr (key 5, sizeAlignment 1024)** on the DPU
   output buffers — a config correction: some swizzling IS on in the
   golden compile (the wave-6 option resolution said off — the dump
   is the empirical proof it fires on the activation buffers).
5. **is_superdense** on the 3x3 MaxPool task (the NCESparsity
   superdense rule — the task creation's recorded predication gap).
6. The emitter's DPU-task derivation for the mnist geometry: the pads
   are currently hardcoded 0 (m4 had none) — read kernel_padding; the
   MAXPOOL task type (the golden's 2 pool tasks).

The m4 machinery that carries over unchanged: the FuseWeights const
form with RelocateWeightsTable CMX-relative pointers, the
FeasibleAllocation CMX layout, the barrier/task machinery, the
single-workload variant register model.

## Gates

- m4 + rope full-blob byte gates IDENTICAL (re-verified after every
  increment).
- The new mnist boundary gate (tests/vpux_gate_check.rs): the chain
  crosses DefaultHW + bufferization, 5 NCEClusterTasks + 3 fused
  constants, the tail stops at the named input-chain divergence.
- 4 new workloads lib tests (the golden's exact extents), 4 tiling
  lib tests, 2 EfficientIROrder lib tests.
- All 19 test suites green; fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens untouched.
