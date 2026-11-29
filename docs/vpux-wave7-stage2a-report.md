# vpux wave 7 stage 2a — the IE-tail residual (2026-11-29, branch stage24-ieres)

Divergence-ledger **stage 2a — the IE-tail residual**: **THE GATE
FIRES.** With the translated stage-2a members at their pinned
positions, **ConvertIEToVPUNCE stops being a corpus no-op**: mnist-12
carries **VPU.NCEConvolution ×2 + VPU.NCEEltwise ×1**, zdec2 carries
**VPU.NCEEltwise ×4** (its every Add) — the wave-7 no-op proofs flip,
which is the designed success signal. The KG weight tables the stage-2
builder generates are byte-checked against the golden form
({data_offset, 0xFFFFFF, 0x3F800000, 0}, per-OC stepping).

## (a) The reference-side dump — the build (evidence infrastructure)

The recorded follow-up ("the reference-side IE_NPU_IR_PRINTING_FILTER
dump") required a DEVELOPER build of the reference compiler: the
release wheel's .so compiles the printing env vars out
(`developer_config.cpp:37-50` is `VPUX_DEVELOPER_BUILD || !NDEBUG`-
gated — confirmed empirically: no IR printed). Built, from the pinned
revisions:

- **OpenVINO** at `88f8c6bf7c46` (npu_compiler's openvino_config.json
  pin, = the wheel's compiler-ID commit): ov_dev_targets +
  openvino_intel_npu_plugin + compile_tool, Release —
  `~/.cache/zeolite/ov-src/build-x86_64/Release`.
- **npu_compiler** at `0ce4ad625` (the revision every citation in this
  repo names): preset `developer-build-release` (VPUX_DEVELOPER_BUILD),
  ENABLE_TESTS=OFF, thirdparty/llvm-project built from source.
  Artifacts land in the OV build's bin dir
  (`libopenvino_intel_npu_compiler.so` +
  `libopenvino_intel_npu_compiler_loader.so`); the loader dlopens the
  compiler .so from its own directory
  (vcl_compiler_loader.cpp:30-33).
- **Two local build-config patches** (recorded, semantics-free): a
  restricted-PATH reconfigure to drop a stale `find_program(VALGRIND)`
  cache hit without callgrind headers (valgrind-devel has since been
  installed), and `-Wno-error=maybe-uninitialized /
  -Wno-error=unused-but-set-variable` for GCC 16.2 false positives the
  repo's validated compilers (GCC 11.4+/Clang 17) do not emit.
- Harness: `scripts/vpux-refdump.sh` (stage the loader+compiler pair,
  drive `zeolite vpux-golden` with
  `IE_NPU_IR_PRINTING_FILTER=ConvertIEToVPUNCE
  IE_NPU_IR_PRINTING_ORDER=BEFORE`, memory protocol: one model,
  ulimit -v 6000000, timeout 300, dumps under
  `~/.cache/zeolite/refdump/`) + `scripts/vpux-refdump-diff.py` (parse
  the dump into the wave-6 oracle's per-op-class inventory format and
  diff against the substrate's stage-24 lines — the diff IS the work
  list).

**Status at session end: the compiler .so is in its final link** (the
~500-static-library link of the developer build). The dump run is the
first command of the follow-up session; the harness above is ready.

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

1. The reference dump has NOT yet been run (the developer-build .so is
   in its final link at session end) — the work list above is
   inference-from-source, as the wave-7 report's was; the dump diff
   (`scripts/vpux-refdump.sh` + `vpux-refdump-diff.py`) is the first
   follow-up and may REORDER the remaining priorities (e.g. show the
   reference's pre-conversion IR differs in ways the current
   translations don't yet model).
2. The surviving Expand/Slice pairs (mnist 4+2, zdec2 8+4) — the
   reference's optimize-slice-expand collapses Expand→op→Slice chains;
   untested whether the golden blobs' task mix matches with them
   present.
3. The MemPermute tail is untranslated; zdec2's 19 MemPermutes flow to
   ConvertLayers2VPU as VPU.MemPermute (the reference's positioning +
   processing would change that inventory).
4. mnist's 2 remaining VPU.Add (1 of 3 converted).
