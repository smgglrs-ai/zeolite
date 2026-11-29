# vpux wave 7 stage 2a — the IE-tail residual (2026-11-29, branch stage24-ieres)

Divergence-ledger **stage 2a — the IE-tail residual**: **THE GATE
FIRES.** With the translated stage-2a members at their pinned
positions, **ConvertIEToVPUNCE stops being a corpus no-op**: mnist-12
carries **VPU.NCEConvolution ×2 + VPU.NCEEltwise ×1**, zdec2 carries
**VPU.NCEEltwise ×4** (its every Add) — the wave-7 no-op proofs flip,
which is the designed success signal. The KG weight tables the stage-2
builder generates are byte-checked against the golden form
({data_offset, 0xFFFFFF, 0x3F800000, 0}, per-OC stepping).

## (a) The reference-side dump — **RUN, THE EVIDENCE IS IN**

The recorded follow-up required a DEVELOPER build of the reference
compiler (the release wheel's .so compiles the printing env vars out,
`developer_config.cpp:37-50` — confirmed empirically). Built from the
pinned revisions (OV @ `88f8c6bf7c46` from openvino_config.json +
npu_compiler @ `0ce4ad625`, preset developer-build-release), with two
semantics-free build-config patches (a restricted-PATH reconfigure
dropping a stale `find_program(VALGRIND)` cache hit; GCC 16.2
`-Werror` false-positive suppressions) and one missing target built
afterwards (`openvino_ir_frontend` — the model reader needs the IR FE
plugin, which `ov_dev_targets` does not build).

**The dumps** (committed under docs/data/):
- `mnist-12-pre-ConvertIEToVPUNCE.ir` (26 lines) +
  `zdec2-pre-ConvertIEToVPUNCE.ir` (155 lines) — the ground-truth
  pre-conversion IR the reference actually had.
- `refpipeline-mnist.txt` — the FULL ordered 565-member pipeline
  trace (IE → VPU DefaultHW → VPUIP → ... → ELF), extracted from a
  `.*`-filter BEFORE_AFTER dump: the per-pass inventory deltas show
  exactly which member fires what.

**The dump's verdict on the stage-2a work list:**

1. **The pinned member order is VALIDATED**: the dump's members
   258-310 (ConvertToMemPermute → …the whole stage-2a region… →
   AdaptODUPermute) match the split member list in
   `build_ie_pipeline_40xx` line-for-line (softmax positioning :260,
   the expansion :274, OptimizeSliceExpand :276/:281, the 2nd PAR
   :285, MemPermuteProcessing :291-295, DimensionAlignment's 3rd PAR
   :307).
2. **The reference's ConvertIEToVPUNCE output on mnist = VPU.NCE ×5**
   ("Before ConvertLayers2VPU: VPU.NCE 5, MPEEngine37XX 5, PPEInt 5")
   — **the same 5-NCE-op count my stage-2a chain produces** (the
   composition differs: theirs 3 conv + 2 pool — the FC as a conv and
   the Adds as conv biases; mine 2 conv + 2 pool + 1 eltwise).
3. **The mnist Adds are folded BEFORE the conversion, not converted**:
   the trace shows `Canonicalizer` folds one Add (the zero-splat fold,
   add.cpp's `fold`), `ConvertToScaleShift` (:143 of the real order)
   converts the other two to ScaleShift, and a later Canonicalizer +
   `ConvertScaleShiftToDW`/AdjustScaleShift chain folds them INTO THE
   CONVS' BIAS OPERANDS (the dump's convs carry 3 operands + fused
   `post_op = #IE.Relu<>`). The mission's named "fuse-add-to-conv-bias"
   is REAL on 40XX but arrives via the ScaleShift route, not the
   NPU60XX pass.
4. **The MatMul → padded 1×1 Convolution** (`convert-matmul-to-conv` +
   the expansion's OC pad 10→16 + the final [1,10] slice) — our
   substrate keeps VPU.MatMul (SW).
5. **The MemPermute tail collapses everything**: the reference enters
   the region with MemPermute ×4 + Reorder ×13 pre-AdjustLayout (we:
   2 + 9), `PropagateMemPermuteThroughSoftMax` FIRES on mnist (PermuteCast
   ×3 + one MemPermute consumed — ours is a no-op on our different
   pre-state), and exits with ZERO MemPermute/LayoutCast (the
   positioning + OptimizeSliceExpand + MemPermuteProcessing collapse
   them all; we exit with MemPermute ×2 + LayoutCast ×3).
6. **The expansion fires with the same forms my translation builds**
   (input Expand [0,15,0,0], the filter's `PadWithZero<[8,15,0,0]>` =
   my OC+IC pads, the bias' [0,8,0,0]) — but the reference then
   COLLAPSES most Expand/Slice pairs via OptimizeSliceExpand (exit:
   1 Expand + 1 Slice on mnist; we carry 5 + 3).
7. **zdec2's pre-conversion IR**: IE.Convolution ×17 (every MatMul
   became a conv), Add ×4, MemPermute ×2, PermuteCast ×37, ShapeCast
   ×11 — a very different composition from our (MatMul 17, MemPermute
   19, AR 25); the full diff is the follow-up work list.

The remaining stage-2a translation work list, now dump-derived (in
pinned order): MovePermutePostEltwise (:262), PropagateMemPermuteBeforeOp
(:265), PropagateMemPermuteThroughEltwise (:267), AdjustMemPermuteAroundOp
(:270), AdjustConvolutionShape (:272), **OptimizeSliceExpand (:276/:281 —
collapses the Expand/Slice pairs)**, AdjustConvolutionWeights (:277),
AdjustConvolutionInputShape (:278), AdjustInputShape (:279),
MemPermuteProcessing (:291-295), and — for the mnist composition to
match the reference exactly — the ConvertToScaleShift route (:143 +
the ScaleShift→conv-bias folding) and convert-matmul-to-conv's FC
forms.

## (b) Per-pass translation status (pinned order, all cited)

| pass | citation | status |
|---|---|---|
| fold_const_declare reorder fix | reorder.cpp:60-64 | **FIXED** — `reorder_content_bytes` materializes the permuted content window (the recorded wave-7 caveat; load-bearing the day a conv fires — which is NOW); test `const_reorder_fold_permutes_content` ([2,3] NC→CN → [0,3,1,4,2,5]) |
| propagate-mem-permute-through-softmax | propagate_mem_permute_through_softmax.cpp (236 l) | **TRANSLATED** — SwapSoftmaxAndMemPermute (benefitHigh=3) + InsertMemPermuteBeforeAndAfterSoftmax (benefitLow=1), the full order algebra (applyPermutation, getPermutationFromOrders, inversePermutation, MemPermute type inference); 3 unit tests |
| expand-activation-channels | expand_activation_channels.cpp (845 l) | **TRANSLATED** (the corpus-relevant surface) — the arch37xx AlignedChannelsOpModel legality (canBeExecutedOnNCE = the basic NCEInvariant::isSupported, the alignment getters) + VPUIP::NCEInvariant::verifyChannels per-op overloads + generalRewrite + the Convolution/MaxPool8/Add/SoftMax/MatMul rewriters + the expand_utils const-fold machinery (byte-level padded content); 4 unit tests incl. byte-level filter-pad verification; GroupConv/AvgPool(≠corpus)/Interpolate/etc. fail LOUDLY (applyFullConversion semantics) |
| the 2nd propagate-affine-reshape | pipelines.cpp:115 | **WIRED** (the wave-6 PAR translation at its second pinned site; the 3rd site recorded in the DimensionAlignment gap :39) |
| IE.Expand/Slice → VPU renames | convert_layers_to_VPU.td:1510-1526/:1483-1494 | **TRANSLATED** (unreachable before — no Expand/Slice ever reached the conversion) |
| fuse-add-to-conv-bias | NPU60XX pipelines.cpp:31 | **EVIDENCE-CORRECTED: NPU60XX-ONLY** — it does NOT run on our NPU40XX target (grep: createFuseAddToConvBiasPass appears only in the NPU60XX IE pipeline). The mission's named item is a no-op by config on 0x643E. |
| optimize-reduce-ops-with-mem-permute | (242 l) | gap — a PROVABLE corpus no-op (zero Reduce ops on any corpus entry at this position) |
| legalize-nd-mem-permute | (256 l) | gap — provable no-op (the corpus MemPermutes are rank-4 = LEGAL_RANK) |
| move-permute-post-eltwise / propagate-mem-permute-before-op / through-eltwise / adjust-mem-permute-around-op / optimize-slice-expand / adjust-* / handle-eltwise-with-small-height / mem-permute-processing / final-transformation members | per-member citations in `build_ie_pipeline_40xx` | gaps — the wave-6 monolithic gap is now SPLIT into the per-member pinned list with exact pipelines.cpp line citations + option defaults (all TRUE) |

The pinned pipeline member list is corrected/completed against the
builder's exact lines (pipelines.cpp:94-122): the :104/:110/:122
canonicalizers, the :111 second optimize-slice-expand, the :112 CSE,
the :113 uniquify-similar-ops, :115 PAR-2, :116 uniquify-branches,
:118 propagate-expand, :119 fuse-permute-quantize-expand, :121
swap-operations — MemPermuteProcessing correctly AFTER the expansion.

## (c) The gates

- **THE FLIP** (`stage_2a_expansion_flips_the_nce_no_op`,
  tests/vpux_wave7_nce_check.rs): the full pinned chain (wave-5/6
  prefix + the stage-2a members + ConvertIEToVPUNCE +
  ConvertLayers2VPU) —
  - mnist-12: **NCEConvolution ×2 + NCEMaxPool ×2 + NCEEltwise ×1 =
    exactly 5 NCE ops, matching the golden blob's 5 DPU tasks**
    (task.dpu.invariant); zero unconverted VPU.Convolution; every
    NCEConvolution carries the KG weights table with the golden word
    form (sparsity 0x00FFFFFF, scale 0x3F800000, bias 0, per-OC
    data-offset stepping);
  - zdec2: `VPU.NCEEltwise=4` (every Add).
  The wave-7 `convert_ie_to_vpu_nce_is_a_corpus_no_op` gate re-derived:
  pre-stage-2a, mnist converts exactly its one already-aligned pool
  (see the name-bug correction below).
- **THREE more root causes found + fixed on the way** (the pool
  conversion):
  1. **a wave-7 latent name bug**: MaxPoolToNCE rooted at `IE.MaxPool`
     while the substrate's opset8 import is `IE.MaxPool8` — the pools
     could NEVER match by name; the wave-7 "corpus no-op" was
     over-determined;
  2. the pool rounding check read the Enum→Opaque print form via
     `as_str` (always None → "not supported" → the expansion never
     fired on pools);
  3. IE.MaxPool8's dead opset8 indices output (2 results vs the
     reference's 1) broke replaceOp — first-result replacement with
     the extras asserted unused.
- No-regression: 754 lib tests + all 13 test binaries green, fmt,
  `zeolite blob` sha256 795525b2…c96 unchanged, all five goldens
  verified against manifest.json (one golden, zattn-m4.xml, was
  accidentally clobbered by a mis-aimed `zeolite blob` invocation and
  RESTORED byte-exact from the `zoracle_attn 2` generator — sha
  38746a5d… re-verified; the generator is the recorded corpus source).
  The wave-6 oracle re-pinned with the derivation documented (mnist
  stage 24/25: MaxPool8 2→1 + NCEMaxPool 1).
- The wave-4 pinned-count gate re-derived three times (25→32→33→36)
  as the split exposed real pinned sites.

## (d) The updated divergence ledger

| # | stage | status |
|---|---|---|
| 1 | VPU DefaultHW pipeline | PINNED + PREFIX-PROVEN (wave 7) |
| 2 | ConvertIEToVPUNCE | TRANSLATED (wave 7) — **NO LONGER A CORPUS NO-OP (stage 2a): mnist NCEConvolution ×2, zdec2 NCEEltwise ×4** |
| 2a | the IE-tail residual | **PARTIALLY CLOSED (this session)**: softmax positioning + expand-activation-channels + the 2nd PAR + the Expand/Slice renames TRANSLATED, the pinned member list completed, THREE more wave-7 latent bugs fixed (the MaxPool name bug, the rounding attr form, the MaxPool8 2-result replaceOp); **mnist-12 = exactly 5 NCE ops (the golden's DPU task count), zdec2 = NCEEltwise ×4**; REMAINING: the MemPermute tail (move-permute-post-eltwise, before-op, through-eltwise, adjust-around-op, mem-permute-processing/convert-to-op) + optimize-slice-expand (collapses the surviving Expand/Slice pairs — 5 Expand + 3 Slice remain on mnist) + adjust-input-shape/conv-shape members + the ScaleShift processing for mnist's 2 const-bias Adds (broadcast-input-for-add correctly declines them; the reference routes Add(1xCx1x1 const) → ScaleShift → DW conv) + the reference dump run itself (the .so link finishes; scripts/vpux-refdump.sh) |
| 3 | OneShotBufferizeVPU2VPUIP + the bufferize pattern sets | GAP — the next binding stage for the blob bytes |
| 4 | async scheduling + ConvertAsyncOpsToTasks | TRANSLATED (wave 6) |
| 5 | the VPUIP DefaultHW tail | GAPS — order + options pinned |
| 6 | VPUIP→VPUMI40XX→VPUASM→NPUReg40XX→ELF | GAP — container proven |

## Honest residual (recorded, not hidden)

1. The dump IS in (§a) — the remaining work list is now
   dump-derived. The biggest deltas vs the reference's pre-conversion
   IR: the Adds-as-conv-biases route (ConvertToScaleShift + the
   ScaleShift folding), the MatMul→conv conversion for zdec2's 17
   matmuls, the MemPermute tail's full collapse, and
   OptimizeSliceExpand.
2. The surviving Expand/Slice pairs (mnist 5+3, zdec2 8+4) — the
   reference exits the region with 1+1 on mnist (OptimizeSliceExpand
   collapses the pairs).
3. The MemPermute tail is untranslated; zdec2's 19 MemPermutes flow to
   ConvertLayers2VPU as VPU.MemPermute (the reference exits with 2).
4. mnist's 2 remaining VPU.Add (the reference has none — they are conv
   biases).
5. The reference developer build produces a byte-DIFFERENT blob than
   the wheel (85936 vs 86000 B on mnist — the developer build carries
   extra dev sections); the golden-sha equivalence check must use the
   wheel .so (the vpux-golden.sh path), which is unchanged.
