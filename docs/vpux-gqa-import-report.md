# vpux stage-28 — THE ROOT DIVERGENCE FOUND AND CROSSED: the reference DECOMPOSES gqa-rot's GQA in the OV frontend (the AttentionDMA path retracted); the decomposed graph lands + the walk to the SDPA chain (2026-12-01, branch stage28-gqa)

## (a) THE FINDING — the wave-4 pin was ours, not the reference's

The mission entered expecting the remaining gqa-rot owners to be the
bufferization members (ConvertOpBufferizeModel + GatherDMA/UnrollGatherDMA
— the stage27-vpup2 report's named gaps) and the rank-2-vs-4D gather
shape. The dump says otherwise, and the difference is at the very
root — the import:

- **The reference's OV frontend runs
  `ov::pass::GroupQueryAttentionDecomposition` BEFORE the IE import**
  (NGraphPasses::runNGraphPasses → addCommonOptimizationsPasses,
  IE.cpp:6148-6171), gated by `isGQAFlashEligible`
  (frontend/group_query_attention_utils.cpp:87-121):
  - NPU40XX requires **optimizationLevel == 3** for the flash kernel
    (`isPlatformCompatible` :32-42; the default ImportNetworkConfig
    level is 1, IE.hpp:65), AND
  - the flash kernel needs **totalSeqLen >= 512**
    (GQA_FLASH_KERNEL_MIN_SEQ_LEN, group_query_attention_utils.hpp:34).
  - zattn-gqa-rot's GQA (past_key [1,1,4,128] → cacheSeqLen 4) is NOT
    flash-eligible at ANY optimization level → **the reference
    DECOMPOSES it** into RoPE eltwise chains + ScatterUpdate KV-cache
    writes + the Greater/Select mask + a whole `IE.SDPA`, and
    `ConvertGQAToAttentionDMA` runs as a NO-OP (it only fires when the
    import kept the GQA — "parsed directly to AttentionDMA at import
    time when eligible", fuse_attention.cpp:1398-1401).
- **The wave-4 "convert-gqa-to-attention-dma fires on zattn-gqa-rot"
  pin is RETRACTED** — it pinned OUR chain's behavior on the
  un-decomposed import, not the reference's. Evidence:
  - `scripts/vpux-refdump.sh zattn-gqa-rot ConvertVariadicSplitToStridedSlice
    BEFORE` — the reference's raw-import IR (55 ops, NO
    GroupQueryAttention/AttentionDMA): the interleaved-RoPE
    deinterleave/reinterleave chains, the cos/sin Gathers, the
    ScatterUpdates, Greater/Select with the f16 -65504 min constant,
    the 4-input IE.SDPA.
  - `NPU_SERIALIZE_CANONICAL_MODEL=1` over the same entry — the
    post-nGraph-passes ov model (76 layers, all 22 constant values
    extracted; the canonical ground truth this session's translation
    is pinned against).
  - The golden blob's section set (`task.dpu.invariant/variant` +
    `shave.text` + 2 `task.dma` sections) and the reference compile's
    SHAVE-op list (`builtin_Convert, builtin_Convert.convert_p01,
    builtin_RoPE, builtin_Select` — NO attention/flash kernel) are the
    decomposed graph's product.
- **LOC NAMES (a recorded finding)**: the reference's decomposed nodes
  carry ov process-global instance-counter names
  (`ov::Node::m_next_instance_id`, node.cpp:57 — "Reshape_483",
  "Constant_2771"); the counter depends on every node construction
  inside libopenvino's pass machinery and is not 1:1-translatable.
  Loc names provably do not reach the blob (zattn-rope/zattn-m4 are
  byte-identical with our own loc chains); the pass uses appendLoc
  chains off the GQA's loc.

## (b) What landed

1. **`DecomposeGroupQueryAttentionPass`**
   (`src/vpux/passes/group_query_attention_decomposition.rs`) — the
   OV decomposition 1:1 (corpus-scoped to the firing config:
   do_rotary + interleaved, full-rotary, static full-length cache,
   causal, no window, no sink/bias, scale==0, no KV quantization,
   kv_num_heads_factor 1; the not-taken arms are loud), run at the
   head of the IE chain (positionally the OV pre-import pass — our
   substrate imports the XML directly). The OV
   ConstantFolding/CommonOptimizations normalizations the reference's
   frontend applies to the raw decomposition output are applied at
   creation, each cited: Range/ShapeOf/Concat-shape folds to Const,
   the Unsqueeze(cos/sin,[0,1]) → Reshape [1,1,S,half], the
   Subtract(Add(x,1),4) → Add(x,-3) chain, the per-call perm consts,
   the output Transpose+Reshape pair folded to the single Reshape.
   Output pinned against the raw-import dump (op sequence, types,
   attrs, constant values) via the wave-4 stage-delta pin + the
   wave-6 oracle characterization.
2. **`ConvertShapeTo4DPass` completed on the >4D arms**:
   - `TransposeConverter` (:2613-2656) + `getMergedPermutationAndShape`
     / `extendPermutationAndShape` / `normalizePermutation`
     (utils/permute_utils.cpp:167-289) — the RoPE 5D transposes
     ([1,1,4,64,2]→[1,1,4,2,64]) convert to the merged 4D form
     (Reshape [1,4,64,2] → Transpose [0,1,3,2] → Reshape — exactly
     the reference's member-132 dump form), and `isLegalTransposeOp`
     carries the real merged-shape legality.
   - `SelectConverter` (:3311-3427) — the mask Select's three inputs
     4D-ified (leading 1s / the 5D leading-dim merge), the NUMPY
     broadcast result, the output reshaped back.
3. **The batch-op-processing no-op proofs refined**: the old blunt
   "any IE.Concat" census is replaced by the translated match gates —
   `isBatchConcat` (:56-66) + the PropagateSoftmax (:97-118) and
   PropagateReshape (:235-266) match chains, run as post-pass
   tripwires (the RoPE last-axis Concats derive the reference's
   decline per op; the sliced 3D-matmul form is a genuine
   PropagateReshape match — pinned by a new unit test that asserts
   the loud gap).
4. **Two substrate bugs found by the walk, fixed**:
   - `f32_to_f16_bits(0.0)` panicked (shift overflow on the
     subnormal/zero path — the C++ `m >> shift` reads 0 there).
   - `ConvertVariadicSplitToStridedSlice`'s axis normalization was
     missing (the raw-import form carries axis=-1).

## (c) Where the chain stops now — the named remaining owners

UPDATE (commit 3, same session): **the members-48/62 owners landed** —
`DecomposeAttentionPass` (the corpus arm of decompose_attention.cpp:
replaceMaskFp16MinWithInf — the mask's f16 -65504 splat branch becomes
f16 -inf (0xFC00) — + the QK MatMul (transpose_b) / the OnResult scale
Multiply / the f16 mask Add / the maskAware SoftMax / the SV MatMul
(the WH-swap peel, transpose_b=false); Step 7's V-preprocessing move
is a proven no-op on the corpus — the peeled V's ScatterUpdate
producer is multi-use) and `FuseRoPEPass` (the pairwise Concat pattern
of fuse_rope.cpp:321-486 — BOTH RoPE eltwise chains re-fuse to
`IE.RoPE{PAIRWISE}`, the golden's builtin_RoPE task; the outer
deinterleave/reinterleave chains survive, exactly the reference's
member-132 dump form). A substrate fix rode along: the pure-float
isNCEEltwiseSupported arm now DECLINES on non-f16 non-quantized inputs
(the i64 seqlens Adds) instead of erroring — the reference's own
behavior (eltwise_utils.cpp:75-78).

**gqa-rot now crosses the ENTIRE translated IE subset** (the wave-4
stage deltas + the wave-6 oracle carry the full walk: the 3-convs +
2-RoPE + gathers + ScatterUpdates + Greater/Select mask + SoftMax +
MaxPools + MemPermutes composition at the 23r position — the
reference's pre-VPU shape) and stops at `ConvertIEToVPUNCE`:

UPDATE (commit 4): the [19,19] conv was a SUBSTRATE BUG, found and
fixed — `walk_and_apply_patterns` applied ROOTED patterns to every op
(mlir's OpRewritePattern<OpT> type-guarantees the root; our substrate's
equivalent is the name filter, which the walk skipped) —
MatMulToConvConverter converted the mask Add (its [1,1,4,4]x[4,4]
operands pass shouldConvertMatmul) into a conv the reference never
forms. With the root filter, gqa-rot forms EXACTLY the reference's two
convs and **crosses ConvertIEToVPUNCE + ConvertLayers2VPU's NCE arm:
VPU.NCEConvolution 2 + VPU.NCEEltwise 1 + VPU.Copy 11** — the
DPU-form compute the golden's task.dpu sections carry. The zdec2
t2pc pin rippled (+1 Transpose) — re-pinned.

**THE NEXT OWNER (named)**: `ConvertLayers2VPU` fails to legalize
**IE.Convert** — the decomposed graph's op set (Convert, Greater,
Select, ScatterUpdate, RoPE, SoftMax, MaxPool, Gather, MemPermute,
PermuteCast, ShapeCast, Expand, Slice, Concat) needs the conversion/
tree's renames (the parallel agents' area for zdec2/mnist — the same
patterns serve gqa-rot; the i64 seqlens Converts become si32 somewhere
before the boundary in the reference — the member-132 dump's
tensor<4xsi32> indices).

| # | member | owner | state |
|---|---|---|---|
| 1 | 43 `IE.fuse-attention` | `createAttentionFromSDPA` | **TRANSLATED (commit 2)** |
| 2 | 48 `IE.decompose-attention` | `decomposeAttention` | **TRANSLATED (commit 3)** |
| 3 | 62 `IE.fuse-rope` | the pairwise Concat pattern | **TRANSLATED (commit 3)** |
| 4 | 132 `IE.convert-subtract-to-add` | the RoPE Subtracts died with the re-fusion — the pass's corpus gate is now the i64 seqlens Adds' decline path (needs verification when the walk reaches it) | carried |
| 5 | 128 `ConvertShapeTo4D` | TransposeConverter + SelectConverter | **TRANSLATED (commit 1)** |
| 6 | `ConvertIEToVPUNCE` | the [19,19] middle-conv divergence (above) | **THE NEXT OWNER** |
| 7 | the DefaultHW workloads/tiling members (NCE DPU workloads for the 3 convs) | loud gaps today | walk pending |
| 8 | **the mission's bufferization members** (ConvertOpBufferizeModel, GatherDMA bufferize + UnrollGatherDMA, ScatterUpdate/Select/Greater/RoPE/SoftMax bufferize) | the stage27-vpup2 named gaps | unchanged owners |
| 3 | 62 `IE.fuse-rope` | fuse_rope.cpp (577 l) — the RoPE eltwise chains RE-FUSE into `IE.RoPE` (the member-132 dump's `IE.RoPE{PAIRWISE}` form — the golden's `builtin_RoPE` SHAVE task) | gap |
| 4 | 132 `IE.convert-subtract-to-add` | the res_0 Subtracts → Add(-x) | gap |

The mission's item 2 (the rank-2-vs-4D INDEXED-arm divergence) is
CLOSED BY THE ROOT FIX: the reference's gathers enter the chain from
the DECOMPOSED graph (the OV buildRotaryTable's 4D reshape), and the
GatherDMA INDEXED form the mission quoted is produced by the already-
translated ConvertOpToDMA on that graph — the divergence existed only
because our graph was the AttentionDMA-path product.

## (d) The honest state

- No new entry crosses the byte gate this session: gqa-rot's blob is
  NOT emittable end-to-end (the SDPA chain + the workloads members +
  the bufferize members are the remaining walk, each named above with
  its dump position). THE GATE stays as the mission defined it
  (`the_gqa_full_blob_diff` → IDENTICAL, 311384 B) — it cannot be
  honestly asserted yet.
- rope + m4 byte gates GREEN (unchanged), all 20 suites / 845 tests
  green, fmt clean, `zeolite blob` sha256
  795525b2…c96 unchanged, goldens untouched, the refdump
  infrastructure extended (the canonical-model serialization trick:
  `NPU_SERIALIZE_CANONICAL_MODEL=1` through the dev-build loader).
- The gqa-rot arms in waves 4/5/7/8/9 + the wave-6 oracle are
  RE-PINNED to the decomposed-graph expectations (the stage-delta
  derivation comments carry the dump evidence); the wave-8/9 gqa arms
  now assert the IE.Attention stop as the honest state.
- A form residual to carry into the next session: the reference's
  member-42 `ResolveStridedSlice` converts the RoPE half-splits'
  StridedSlices to plain `IE.Slice` (the member-48 dump's form) — our
  chain keeps StridedSlice until the ShapeTo4D stop; the conversion
  is a named small owner alongside DecomposeAttention.
