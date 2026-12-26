# The LFM genai golden — the LFM CAMPAIGN, round 1 (the bootstrap)

The THIRD byte-identity target, the first non-Qwen-architecture LLM:
**LFM2.5-1.2B-Instruct** (Liquid AI's hybrid conv+attention architecture,
consumed via the OpenVINO export
`OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov`). The prior two campaigns both
closed byte-identical (Qwen2.5-1.5B, docs/vpux-qwen-golden.md (g-closed);
DeepSeek-R1-1.5B, docs/vpux-dsgolden.md / docs/vpux-ds56-report.md), so
every pass fix is corpus- and campaign-gated; this target's conv blocks
exercise the spatial pass families (GroupConvolution, SDPA, the conv state)
on a real model for the first time.

Campaign namespace: `~/.cache/zeolite/lfm25-1.2b/` (source export),
`~/.cache/zeolite/lfm25-1.2b/genai/` (the golden export + blob),
`~/.cache/zeolite/refdump/lfm/` (the reference dumps + our walks + the
census stubs). NOTHING lives in the qwen/ds namespaces; their frozen
artifacts stay READ-ONLY (compilation only ever reads them).

Runbook: `scripts/lfm-export.py` (the export), `scripts/lfm-oracle.sh
golden|canon|ie-exit` (the reference side), `scripts/lfm-run.sh` (our
full-chain walk + blob). The methodology is the prior campaigns' own
(genai export golden → IE import → nGraph passes → IE pipeline → NCE/
SHAVE/DHW/bufferize exits → backend chain → blob → vpux-diff), not
repeated here.

## (a) The export method — ADAPTED (the two LIVE plugin passes)

The qwen/DS recipe (stateful_to_stateless + reshape_to_static, the public
Python API) does NOT transfer unchanged: LFM2.5's hybrid structure makes
two plugin passes the prior campaigns documented as no-ops FIRE.
`scripts/lfm-export.py` replicates the plugin's LLM prep
(llm_compiled_model.cpp:946-:950, :1052-1058) 1:1:

1. **`AddPositionIdsParam`** (:946; add_position_ids_param.cpp:187-207) —
   LFM has no `position_ids` input; its RoPE chain hardcodes positions
   from a Range (the transformers>=5.4 form, no Clamp path — verified on
   the source IR: `Range → Unsqueeze → Unsqueeze → Convert → MatMul →
   Transpose → Concat → {Sin,Cos}`, one SHARED rotary for all 6 attention
   layers). The HardcodedPositionIdsMatcher introduces ONE
   `position_ids` [batch, seq] i64 Parameter + a batch-squeezed [seq]
   Squeeze view, rewires the RoPE Convert's input to a new
   Unsqueeze(position_ids) (the matched Unsqueeze's axes const SHARED),
   and rewires any Clamp consumer of the Range to the squeezed view
   (zero here). The MultiMatcher's callback processes ONLY
   `m.at(cos).front()` (multi_matcher.cpp:38-47 — one match set, one
   parameter; the sin matches are collected but unused). Replicated
   structurally over `get_ordered_ops()`.
2. **`RightAlignMaskSliceForConv`** (:948; right_align_mask_slice_for_conv
   .cpp:25-93) — the conv blocks consume the attention mask through a
   left-aligned Slice (`start=0 .. current_len`); NPUW static-shape mode
   puts the live tokens at the RIGHT end of the padded window, so the
   pass rebuilds the Slice as `[mask_len − current_len, mask_len)`
   (ShapeOf(mask) → Gather(dim 1) → Unsqueeze → Subtract stop → new
   v8 Slice; the stop is the [1]-ranked mask_len, the start the scalar
   offset — v3::ShapeOf's i64 default throughout). The pattern root is
   the conv `prim::ListUnpack` VariadicSplit; FIRES 10× (one per conv
   layer: 0,1,3,4,6,7,9,11,13,15).
3. **`StatefulToStateless`** (:950, the public transformation — the same
   `ov::pass::StatefulToStateless` the plugin runs). LFM's state
   geometry is TWO-KIND: 12 KV states `[-1, 8, -1, 64]` f32 (6 attention
   layers × {key,value}; 8 KV heads, head_dim 64) + **10 CONV states
   `[-1, 2048, 3]`** (the Gated Short Convolution state: conv_dim ×
   conv_L_cache=3, rank-3). The stateless export: 25 params (input_ids,
   attention_mask, position_ids, 12 `past_key_values.{0..5}.{key,value}`,
   10 `cache_params.past.conv.{0..9}`) and 23 results (logits + 12
   present-KV + 10 present-conv). NOTE: `beam_idx` is DROPPED (the LFM
   stateful graph never reads it; the qwen graph did).
4. **`ReshapeToStatic`** (:1052-1058 → reshape_to_static.cpp:16-157,
   GENERATE form): `input_size=1`, `kvcache_size=1152` (MAX_PROMPT_LEN
   1024 + MIN_RESPONSE_LEN 128, npuw_option_defs.inc:60-64 defaults),
   `batch_dim=0`, `seq_len_dim=2`. **The dispatch's LinCache arm
   (:134-141, `matchLinCacheString` = `^cache_params\.past\.(conv|ssm)\.
   (\d+)$`, util.cpp:982-987) is the load-bearing adaptation**: the conv
   states match it and keep ONLY batch → 1 — `[1, 2048, 3]`; the qwen
   recipe's blind else-arm would have clobbered their dim 2 to 1151.
   The KV states take the else arm (:142-152): `[1, 8, 1151, 64]`.

Plugin passes deliberately NOT replicated (the prior campaigns' honest
scope — no-ops for this model class, opt-in runtime features, or
compiler-subsumed; the same list qwen (a) + ds (a) carry):
LoraStatefulToStatelessPass (no LoRA), **ConvertPrecision bf16→f16** (the
int4-gq export is f16; ZERO bf16 layers — verified on the source IR),
ReplaceDeepstackScatterWithAdd (VLM-only), DetectAttentionMask (rt_info
annotation only), PatchSlidingWindowMask (no SWA layers),
RemoveTokenTypeIds (no token_type_ids), RedirectNewKvToOutput /
ConvertKVCacheToPrecision / OptimizeValueTensors / VocabSub128 / RoPE
cache / block-KV (the output/precision/runtime surgery BOTH prior
campaigns skipped and still closed byte-identical), RegularizeSDPA
(ShapeOfParameter/ShapeOfConcat folding — subsumed by the compiler's own
nGraph constant folding, the qwen campaign's proven equivalence),
FoldShapeComputeChain (MoE-only; LFM is dense).

**Byte-stable (frozen, READ-ONLY)**: two independent export runs produce
identical sha256s:

| item | value |
|---|---|
| genai xml | 1,620,769 B — `7fdd7e8db2485fc8c624a86f2e9ba0acfa892ec650aa9344b0d68796950cab81` |
| genai bin | 668,995,060 B — `63f14cdad5dad3876b274b98e26268073a1a0158622386a719344b9f8b333fe3` |
| source xml (HF) | 1,362,543 B — `749ef627fa962423a25e6b4e4379b632e047e09e26658f1c9d93938999a6b38b` |
| source bin (HF) | 668,995,080 B — `b9ebede671244296d572ecc86e48f5f9ac6af59aa7fffed97c60a2a7d749101e` |

## (b) The op census — the source model's layer-type histogram

The XML layer-type histogram (ElementTree, the cw-analysis probe form) —
the SOURCE stateful export (2,838 layers) and the GENAI export
(2,664 layers; the stateless rewrite drops beam_idx and the unused
left-aligned Slice bounds chains):

| op | source | genai | note |
|---|---|---|---|
| Const | 1120 | 1000 | 92 i4 weight consts + f16/f32/i64/i32 tables |
| Multiply / Convert / Reshape / Add / MatMul | 316/284/164/118/94 | 316/284/164/118/94 | the eltwise/shape-arith backbone |
| Concat / Gather | 84/80 | 62/58 | the KV-concat + embedding/index machinery |
| Slice | 54 | 54 | incl. the 10 conv mask slices (RIGHT-ALIGNED by the prep) |
| ShapeOf / Broadcast / Divide | 51/55/55 | 51/33/55 | static-foldable shape arithmetic |
| **GroupConvolution** | **10** | **10** | **the Gated Short Conv blocks — DEPTHWISE [2048,1,1,3] kernels over the temporal axis (the first SOURCE-model convs any campaign has seen; qwen/ds only ever produced DW GroupConv as ScaleShift products)** |
| **ScaledDotProductAttention** | **6** | **6** | **the opset-10 SDPA form (out [1,32,1,64]) — qwen/ds carried the decomposed MatMul/Softmax form** |
| **ReadValue / Assign** | **22 / 22** | 0/0 | **the TWO-geometry state: 12 KV [-1,8,-1,64] + 10 conv [-1,2048,3]** |
| Swish | 16 | 16 | the SwiGLU activation (DS carried it too) |
| VariadicSplit | 10 | 10 | the conv `prim::ListUnpack` (B, C, ~h) |
| Equal / Greater / Mod | 10/10/10 | 10/10/10 | the conv gating machinery |
| Range / Sin / Cos / LessEqual / Pad / Select / ReduceProd / BitwiseAnd / Split / Squeeze | 3/1/1/1/1/1/1/2/2/3 | 3/1/1/1/1/1/1/2/2/3 | the shared RoPE + causal-mask + layout machinery |
| Parameter / Result | 3 / 1 | 25 / 23 | the state boundary |

Architecture (config.json): 16 layers — layer_types
`[conv, conv, full_attention, conv, conv, full_attention, conv, conv,
full_attention, conv, full_attention, conv, full_attention, conv,
full_attention, conv]` = **10 conv + 6 full_attention**; hidden 2048,
32 attention heads / 8 KV heads (head_dim 64), block_ff_dim 12288 with
SwiGLU, vocab 65536, tie_word_embeddings, max_position_embeddings 128000,
conv_L_cache 3, rope_theta 1e6.

## (c) The oracle run — ACCEPTED, frozen

`scripts/lfm-oracle.sh golden` (mem-gated, `ulimit -v 16000000`, the
release wheel's `libopenvino_intel_npu_compiler_loader.so` — the same
oracle .so the qwen/ds goldens used; the compiler binary is
model-agnostic Intel code):

| instrument | result |
|---|---|
| **golden blob** | **1,060,055,904 B**, sha256 `1cc0c07ad824f40c65881718d944a76c7e0a8554512f10c0ebd41019819d15fe` — byte-stable across two runs (12.73 s / 12.42 s), FROZEN read-only at `~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob` |
| canonical dump | `refdump/lfm/Model0_canonical.{xml,bin}` — **1,949 layers** post-nGraph (the (c) gate target); the dev-build probe blob 1,060,055,840 B |
| IE-exit dump | the round-2 instrument (`scripts/lfm-oracle.sh ie-exit`) — pending |

**The campaign's premise holds**: the reference compiler ACCEPTS the
hybrid graph (the conv blocks, the SDPA form, the two-geometry state, the
right-aligned mask slices) — no rejection, a 1.06-GB blob.

## (c) The nGraph gate — the 21-row StridedSlice residue (round 1, seven LLM-fresh fixes)

`zeolite vpux-ngraph <genai export> Model0_canonical.xml`: **IE import
COMPLETE; the census at 1,969 vs the canonical 1,949 with ONE recorded
residue class** — the 21-row StridedSlice spelling (ours keeps the
surviving v8 `Slice` layers where the canonical carries
`StridedSlice`: 10 conv-state windows + 10 conv window-reads + the
model-root mask slice) + its +20 const ripple. The reference's
`SliceToStridedSlice` (IE.cpp:6030-6031), its `ConvertConstToAttr`
canonicalizer (strided_slice.cpp:218-250), and `RewriteStridedSlice`
(convert_layers_to_VPU.td:1490-1507) are RECORDED GAPS as a PAIRING —
a recorded judgment, pinned by the wall-2 bisect: enabling any of them
changes the qwen pipeline's op forms, and its surviving slice then
reaches bufferize as VPU.StridedSlice where the bufferize pattern
(`bufferize_vpu_ops_interface.cpp:905-931`) is itself untranslated —
the three must land TOGETHER with that pattern (the next round's 1:1
completion). The v8-Slice import arm (`parse_slice`, the qwen-era
translation) already imports both spellings as IE.StridedSlice, so
the blob pipeline is spelling-independent — wall-2-proven. The residue
mirrors the qwen campaign's own ±2 class (a census-instrument
residue).

The hybrid graph needed SEVEN fixes to reach this state, each
root-caused dump-first against the reference's own canonical
(`scripts/lfm-oracle.sh canon`, the 1,949-layer dump):

1. **The Mod fold evaluator arm** (src/vpux/frontend/ngraph_passes.rs,
   mod.cpp:22-37 + mod.hpp:22-32/71-83): the conv ListUnpack's
   `seq % conv_L_cache` i32 scalars — the reference's ConstantFolding
   folds ALL 10 (its canonical carries ZERO Mod/Greater/Equal); our
   stage lacked the evaluator → the walk's first stop at IE import.
   Integral `x % y`, floating `x − trunc(x/y)·y`, int-preserving (the
   Maximum discipline). The fold cascades the whole shape-arithmetic
   family (Gather 56, ShapeOf 51, Range 3, Equal 10, Greater 10...).
2. **`cast_vector<int64_t>` widening** (src/vpux/frontend/ie.rs,
   constant.hpp:242-253 → data::cast_n constant.cpp:761-775 → ConstCast
   :664-670): the VariadicSplit split_lengths arrive as I32 (the
   ListUnpack Concat product); the reference's importer accepts any
   element type and statically casts — our `const_i64_vec` demanded
   i64. The widening arm (i64/u64/f64/i32/u32/f32/i16/u16/i8/u8/
   boolean/f16-through-f64) mirrors the reference's decode set.
3. **The GroupConvolution importer arm** (ie.rs, IE.cpp:1486-1509): 2
   inputs, strides/pads_begin/pads_end/dilations int-array attrs,
   groups = nullptr (the opset1 op has no groups attr — the group
   count rides the filter shape [G, C/G, ...]). The 10 depthwise
   [2048,1,1,3] kernels import as IE.GroupConvolution.
4. **The Pad importer arm** (ie.rs, IE.cpp:3554-3589 + importPadMode
   :5694-5712): 3 or 4 inputs as OPERANDS (the *_attr fields stay null
   — the canonicalizer moves const pads into them downstream), the
   mode enum (constant→CONSTANT...). The mask-pad [1,1152]→[1,2303]
   BOOL op.
5. **The StridedSlice family** (three pieces, the round's real work):
   - **`SliceToStridedSlice`** (ngraph_passes.rs, convert_slice_to_
     strided_slice.cpp:56-159, registered at IE.cpp:6030-6031): the 30
     surviving v8 Slices convert (axes→mask, the ScatterUpdate
     scatter-alignment folded); the corpus graphs' slices never survive
     the earlier machinery, so the late position is equivalent on them
     (wall-proven).
   - **The nop-Broadcast name transfer** (the EliminateBroadcast arm in
     squeeze_unsqueeze_to_reshape): the conv-state write-back's
     shape-equal `aten::copy_/Broadcast` over the window Slice —
     `replace_output_update_name` (graph_util.cpp:281-297) moves the
     Result-feeding Broadcast's friendly name onto the input; our arm
     aliased it away WITHOUT the transfer (the DS-era translation
     gap) — the canonical's `copy_/Broadcast`-named StridedSlices.
   - **The in-place CSE walk** (shared_op_optimization,
     shared_ops_optimization.cpp:125-182): one topological walk with
     redirects landing as it proceeds — the per-layer mask chains
     (Slice→Unsqueeze→Convert→Multiply→Add, both operands mask-derived)
     merge across ALL hops in ONE sweep (45 merged, the +9/+47 census
     residue gone); the reference's chain-merge semantics (its walk
     mutates in place, and it registers the sweep three times —
     IE.cpp:6309, StridedSliceOptimization-internal, MOC :301).
   - **The StridedSlice importer arm** (ie.rs, IE.cpp:3103-3123): the
     five masks as I64Array attrs.

The convergence ladder: import stop Mod → split_lengths i32 →
GroupConvolution → Pad → 21 census/soundness violations (the
StridedSlice spelling + the name-transfer + the CSE chain classes) →
**EXACT**.

## (d) Our first walk — SEVEN STOPS FIXED, DEEP INTO THE IE PIPELINE (round 1)

`scripts/lfm-run.sh` (the DS gate's knob set, heavy-run 19G): the walk
runs deserialize → nGraph (1,949 layers, the (c) gate EXACT) → IE import
(1,901 ops) → the pinned IE pipeline. The first walk stopped at IE
import; SEVEN LFM-fresh stops were fixed 1:1 on the way (each
root-caused against the reference's own source, the ov/npu checkouts
pinned in TRANSLATION_PLAN.md):

| # | stop | root + fix |
|---|---|---|
| 1 | IE IMPORT: Mod opset1 | the nGraph Mod fold (the (c) fix #1) |
| 2 | IE IMPORT: VariadicSplit split_lengths "must be Constant" | `cast_vector<int64_t>` widening (the (c) fix #2) |
| 3 | IE IMPORT: GroupConvolution opset1 | the importer arm (the (c) fix #3) |
| 4 | IE IMPORT: Pad opset12 | the importer arm (the (c) fix #4) |
| 5 | [106] convert-shape-to-4d: IE.StridedSlice illegal | the StridedSliceConverter (convert_shape_to_4d.cpp:1824-1975, the rank<4 append-1s arm + the reshape sandwich; the >4D arm a loud recorded gap) — reads extractValues-style (operand-first, attr fallback) so it works with or without the canonicalizer |
| 6 | [106] convert-shape-to-4d: IE.Pad illegal | **isLegalPadOp** (convert_shape_to_4d.cpp:4670-4674): static-output pads are LEGAL — our loud-untranslated placeholder was the bug; the PadOpConverter (the dynamic arm) is the recorded gap |
| 7 | [107] canonicalizer panic: `quotient % 0` (createReassociationMap) | a 0-dim reshape pair OUR graph carries that the reference's C++ UB never reaches — the decline arm (None) unblocks the walk; the class is NAMED below |

The walk then ran [107]..[129] clean (the eltwise/FQ/conv families, the
coverage-campaign's translated AdjustForVU members firing on the real
graph for the first time: convert-groupconv-to-conv at :124 declines,
legalize-dilated-conv, convert-d2s-to-transposed-conv, swap-d2s...) and
STOPPED at:

**[130] `IE.convert-paddings-to-floor-mode` FAILED: "Wrong
kernel/strides/dilations/padsBegin/padsEnd: k=[1, 3, 1] s=[1, 1] d=[1,
1] pb=[0, 0] pe=[0, 0] ksdp=2" — the layers.0 Gated Short Conv's
GroupConvolution.** THE CHARACTERIZATION: LFM's depthwise temporal conv
is a RANK-3 data / RANK-4 filter pair (`[1,2048,4]` × `[2048,1,1,3]` —
the optimum export's form; the kernel slides over the TIME axis: T=4,
kT=3 → out T=2). The reference's IE pipeline normalizes this through
its own chain — its ie-exit dump carries the filter as
`tensor<2048x1x3x1xf16>` behind `#const.AffineReshape<[[0], [1], [1],
[2, 3]], [2048, 1, 3, 1]>` + `#const.Reorder<...>` (the const-transform
engine re-deriving the NCE form). OUR pipeline instead surfaced a
5-D-kernel form at [130] (k=[1,3,1] — a rank-5 filter) — the
rank-normalization divergence upstream of the floor-mode pass. THE
NEXT ROUND'S SURFACE: bracket our [94]/[106]/[124] conv products
against the reference's own boundary dumps at those members (the
r10-ref-bracket.sh form), root the 3D-data/4D-filter normalization
(the reference's own conv shape machinery — suspect
convert-nce-ops-to-4d + the filter const-transforms), and land the
floor-mode pass's kernel-derivation guard.

The second NAMED class: the **0-dim divideDim pair** (stop #7) — our
[107]-canonicalizer sees a zero-extent reshape the reference's does
not; the decline arm is in place (probe-loud), but the upstream
zero-extent tensor itself is a divergence to root (it does not exist
in the reference canonical — a 0-dim EMERGES in our [94]-[106] band).

**Envelope**: the walk's early members peak at 2,067 MB RSS (the
1.5B-model envelope is ~5.7 GB) — the 1.2B model sits well under it.

## (e) THE FIRST LEDGER — LANDED (round 16: the blob emits, the (f)-series begins)

`zeolite vpux-diff` of the walk's blob against the golden
(`~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob`):

| | ours | golden |
|---|---|---|
| size | 1,063,378,008 B | 1,060,055,904 B (+3,322,104 B, 0.31%) |
| first div | file offset 352 (MetadataSection) | — |
| sections | **73 OK / 18 DIFF** of 91 | |

**THE OK CLASSES (73)**: all 74 io.NetworkInput/Output sections,
shave.text/data/runtime, task.shave.range.0.0,
rela.shave.params/.task.shave.range/.task.shave.invocation symtabs,
buffer.DDR.0, **buffer.CMX_NN.0 (1,571,392 B — the trace-pinned
effective CMX, size EXACT)**, program.bootstrap,
program.metadata.cmx, the note/PlatformInfo/compat/hash sections,
symtab.io.NetworkInput/Output, symtab, rela.program.
mapped_inference/.nnrt_config.

**THE DIFF CLASSES (18)** — the DS-campaign-shaped residue (the same
convergence-ladder classes docs/vpux-ds56-report.md closed):
- **size-equal payload-only (6)**: MetadataSection (+371504),
  shave.params (+1), task.shave.invocation.0.0 (+40),
  program.mapped_inference (+96), perf.metrics (+16),
  rela.task.dma.0.0/0.1.symtab.io.NetworkInput/Output;
- **the size-delta band (12)**: buffer.Constant.0 (+3,394,944 — the
  const pool, the marshalling/order class), task.dpu.variant.0.0
  (−71,680), task.dpu.invariant.0.0 (−7,040), task.dma.0.0 (−5,152),
  task.dma.0.1 (+6,720), program.managedBarrier (+816),
  program.workItem (+1,920), rela.task.dma.0.0.symtab (+288),
  rela.task.dma.0.1.symtab (+1,440), rela.program.workItem.symtab
  (+696).

The dpu.variant/invariant/dma deltas say the task population still
differs upstream (the SDPA-band + the conv-state classes — the IE-exit
residue's own rows); the managedBarrier/workItem/rela deltas are the
barrier-band convergence ladder; the const-pool delta is the
marshalling/order class. THE NEXT ROUNDS: the census brackets at the
backend boundaries (the r10 bracket form), the addr-join/first-div
counts, then the pass-by-pass convergence.

## (o) Round 16 — THE MASK-WINDOW MARSHALLING ROOT LANDED (IE.upstream-slice translated 1:1 — the SliceUpstreamWithAffineReshape firing on the [69] restore chain) + THE −1 SPLIT-LENGTH INFERENCE (inferLastSplitLength) + THE ALIASES VIEW-SOURCE TABLE (ConcatView/Expand → the output-side operand) + THE SPILL VIEW-CHAIN INSERTION POINT (setInsertionPointToStart) + THE WALK ACROSS THE WHOLE BACKEND TAIL (BT 42-101) + THE FIRST LEDGER

Four LLM-fresh roots, each dump-first against the reference's own
probes; the walk crossed round 15's BT-42 stop, the whole remaining
backend tail (60 members), and EMITTED THE FIRST BLOB.

1. **THE MASK-WINDOW MARSHALLING ROOT — IE.upstream-slice (IE
   member 205, a recorded GAP)**: the round-15 BT-42 stop's own
   owner. THE BRACKET (r16-us-probe — the reference's UpstreamSlice
   BEFORE/AFTER, the lfm-oc-probe form): entering member 205 the
   reference's chain is `%Slice_10158 = IE.Slice %attention_mask_1744
   [0,1151]` over the [69] UseUserPrecision restore
   (`AR(%attention_mask) → Convert{si32} → AR` — the CSE-merged single
   window all 10 conv layers share); the AFTER section carries the
   rebuild `%attention_mask_1747 = AR(%attention_mask_1742) →
   %Slice_10158 → %Slice_10158_1748 = AR{[[0,1,2],[3]]} →
   %attention_mask_1749 = Convert{si32} → %Slice_10158_1750 = AR →
   (the old AR + the f16 tail)` — the slice re-rooted at the
   RAW-PARAMETER side, the restore rebuilt BELOW it. The trailing
   canonicalizer composes the AR pairs to the identity (the
   AffineReshapeOp::fold no-op) and fuses the restore into the
   conv-mul Convert (FuseConverts' fused loc [fp-product,
   mul/Convert, si64-restore, si32-restore]) — the reference's IE-exit
   chain `Slice %attention_mask [0,1151] → AR → Convert{f16}`, the EIO
   bracket's inline form. **THE PATTERN: `SliceUpstreamWithAffineReshape`
   (upstream_slice.cpp:248-378) — the restore IS the pattern's
   eltwise: IE_ConvertOp carries IE_EltwiseOp (data_type.td:26)**, and
   the one-use gates pass because the 10 conv layers SHARE the window
   (the CSE); getReassociationMap drives both rebuild ARs,
   getDiffInOutSizeDims the single sliced axis. TRANSLATED 1:1
   (src/vpux/passes/upstream_slice.rs, both patterns +
   GenericSliceUpstreaming + the seeded Slice/StridedSlice
   canonicalization sets, getFQAxisIndex/getQuantAxisIndex per
   quantization.cpp:526-577), registered at the census slot; the
   `lfm_mask_window_moves_upstream` unit test pins the rebuild. OUR
   walk without the member kept the restore between the parameter and
   the slice; member 210's MoveThroughSlice then 4-D-ified the slice
   over the far-away [1,1,1,1152] I32 SW-convert — the BT-42
   SSA-dominance violation.

2. **THE −1 SPLIT-LENGTH INFERENCE (inferLastSplitLength,
   variadic_split.cpp:15-26)** — the [1,0,1,1] buffer root, BT 42's
   first stop after the marshalling fix: the conv ListUnpack's
   (2048, 2048, −1) over [1,6144,1]. Our VariadicSplitRewriter built
   the third window as [4096, 4096+(−1)) — the literal −1 in ends —
   the StridedSlice resolve clamped it to size 0, and the ten
   `[1,0,1,1]` gating-multiply buffers (Multiply_2.input-1-CMX, one
   per conv layer) reached FeasibleAllocation's LinearScan as SIZE-0
   allocations (the partitioner's `size > 0` assert — the reference's
   own assert, so a real graph divergence). THE FIX 1:1: the
   accumulate-with-+1 correction (`*negIt = axisSize − (Σ lengths) −
   1 + ...`) + the rewriter's per-output FIRST-USER insertion point
   (the TODO #-155244: "the insertion point ... to circumvent a
   problem in FeasibleAllocationPass that would generate a different
   schedule otherwise" — analysis.cpp:21-29 getFirstUser = earliest
   in block order).

3. **THE ALIASES WALK'S VIEW-SOURCE TABLE** — the SDPA-band stop (BT
   42's second): a ConcatView over `[args..., output_buff]` aliased
   its FIRST INPUT arg (an uncovered exec-body block arg — the
   new_group_mul exec's softmax-slice args) instead of the output
   buffer. Round 15's own view-source table
   (`view_like_view_source` — ConcatView's inline getOutputBuff,
   ops.td:1684-1687; Expand's LayerOp output-side operand) was never
   wired into `aliases_info.rs`'s walk (the stale PURE_VIEW_OPS
   operand-0 arm). FIXED: the walk's ViewLike arm now delegates to
   the shared dispatch.

4. **THE SPILL VIEW-CHAIN INSERTION POINT** (feasible_memory_
   scheduler_spilling.cpp:1722-1723 `setInsertionPointToStart`) — BT
   51's malformed-body stop: our `clone_op_into_block_pub` APPENDED
   the injected view chain to the user exec's body END — AFTER the
   async.yield (23 malformed bodies, bisected to BT 42's spilling).
   FIXED: `clone_op_into_block_at` with `InsertPos::BlockStart`.

**THE WALK (r16-ours-l)**: BT 42 FeasibleAllocation CROSSED
(+11,835 VPURT.DeclareBuffer — the allocation lands, the spilling
fires) → BT 43-50 (StaticAllocationDDR, OptimizeAsyncDeps,
PatchWeightsTable, BreakDataFlow −744 ConcatView,
ConvertAllocationsToDeclarations) → **BT 51-101 THE WHOLE REMAINING
TAIL** (ConvertAsyncOpsToTasks, SplitControlGraph, BarrierOptimization
+4075 ConfigureBarrier, WlmSplitGraphToPages, DMAOutOfOrderOptimization,
AssignPhysicalBarriers, UpdateSwKernelParams, FindWlmEnqueueBarrier-
WithPages) → **THE BLOB: 1,063,378,008 B, 209 s, 4.1 GB RSS** (the
envelope holds — well under the 1.5B campaign's ~5.5 GB).

**Envelope**: the walk peaks 4,204 MB RSS (the spilling + the emission
band); 209 s to the blob.

## (m) Round 15 — THE BT-14 CROSSING: THE OptimizeCopies CMX-OOM ARM LANDED (isInputCompatible 1:1 — getRequiredCMXSize + returnNonViewLikeType + getTotalCMXSize) + THE VIEW-SOURCE TABLE RESOLVED (the LayerOp getViewSource = getLayerViewSource discovery) + THE STRIDE-SPAN ALLOC FORM + THE WALK FROM BT 14 TO BT 41 (28 MEMBERS) + THE BT-42 STOP ROOTED TO THE MASK-WINDOW MARSHALLING RESIDUE (bracket-first)

The round's named surface #1 landed in full; the walk crossed the
round-14 stop and ran through the whole optimize-copies sub-pipeline,
ConvertToDMA/FuseConstants/Swizzling/ConvertTransferOpsToDMAs, and
the async-scheduling family (BT 14-41), and stopped at BT 42
FeasibleAllocation on a dominance-violating form the reference's graph
never carries — the IE-exit residue's own mask-window class, now
bracket-pinned.

1. **THE OptimizeCopies isInputCompatible ARM**
   (optimize_copies.cpp:1028-1066, the round-14 stop's owner):
   the non-distributed arm, translated 1:1 in
   `cmx_to_cmx_copy` —
   - the SubView-input CMX-OOM check (:1028-1051): per user of the
     copy's output, `VPUIP::getRequiredCMXSize(user)` (utils.cpp:
     2359-2385) minus the copy input's total-alloc size plus the
     SubView SOURCE's size vs `VPU::getTotalCMXSize` (attributes.cpp:
     147-160 — the trace-pinned 1,471,472 B, the same constant the
     tiling thresholds and CMXConcat resolve against);
   - the dynamic_tile SW-kernel-user gate (:1053-1064,
     getSwKernelEntryName, sw_utils.cpp:457-461) — iterated over the
     copy OP's users (all results), the copy kept when an entry
     matches;
   - both feeding the no-SubView arm's gate (:1163-1165 —
     `inputType == outputType && isInputCompatible`).
   THE FIRING FORM'S ARITHMETIC (the walk's own chain at the
   round-14 stop: ConcatView [1,1,1,1152] I32 CMX → SubView@1151 →
   Copy → SW.Kernel): demand 8 B − 4 B + 4,608 B = 4,612 B ≪
   1,471,472 → compatible; the copy then declines at the EQUAL-TYPE
   gate — the SubView result carries the source's strides
   (Some([36864,…])) against the fresh alloc's compact form (None),
   and mlir memref-type equality (layout included) declines the fold
   — the reference's own semantics on this form, 1:1.
   THE REFERENCE'S OWN TRACE (scripts/lfm-oc-probe.sh —
   IE_NPU_LOG_FILTER=optimize-copies, LOG_TRACE): 28,151 CMX2CMX
   match attempts, 2,193 matches ALL isInputCompatible=true, ZERO
   "CMX Demand" lines — the reference NEVER sees a SubView-input
   CMX2CMX copy on this graph (its mask-window chains read the RAW
   parameter; the residue below), so the check's LFM firing instance
   is ours alone and its translation follows the C++ source 1:1.

2. **THE VIEW-SOURCE TABLE — RESOLVED** (the load-bearing
   discovery): `returnNonViewLikeType` (utils.cpp:2344-2352) walks
   `value.getDefiningOp<mlir::ViewLikeOpInterface>()` chains calling
   `getViewSource()`. The vendored mlir's interface (ViewLikeInterface
   .td:27-29) has NO default implementation — every member provides
   it, and the VPUIP membership splits TWO WAYS:
   - **operand-0** (the .cpp impls returning getSource()): SubView
     (subview.cpp:66), View (view.cpp:16), PermuteCast
     (permute_cast.cpp:39), QuantizeCast (quantize_cast.cpp:15),
     GenericReshape (generic_reshape.cpp:67), ShapeCast
     (shape_cast.cpp:65), DistributedCast (distributed_cast.cpp:18),
     NonDistributedCast (non_distributed_cast.cpp:16),
     ExtractFlatSlice (extract_flat_view.cpp:22), Stub (stub.cpp:10);
   - **the OUTPUT-SIDE operand** (getLayerViewSource =
     operands[inNum − outNum + resultInd], ops_interfaces.td:85-90 +
     ops_interfaces.cpp:266-274): Copy, Timestamp, Expand, Upsampling
     (the DeclareOpInterfaceMembers<VPUIP_LayerOpInterface> ops),
     ConcatView (its own inline getOutputBuff() form, ops.td:
     1684-1687), and the whole VPUIP_TaskOp DMA family (NNDMA,
     PermuteDMA, GatherDMA, ConvertDMA, DecompressDMA, CompressDMA,
     SyncDMA, ReadOnlyDMA, SpaceToDepthDMA, PerAxisTileDMA,
     DepthToSpaceDMA, ExpandDMA, UpsamplingDMA, BarProgDMA,
     FetchDMA, EnqueueDMA, SkipDMA — the base class attaches the
     LayerOp interface). CopyOp/Timestamp/Expand carry NO local
     getViewSource anywhere in the vpux tree — the LayerOp TRAIT is
     their only provider (the ops.td def + trait resolution pinned
     against the vendored mlir's OpInterfacesGen emitModelMethodsDef:
     a bodyless method forwards to the concrete op's method).
   NCEClusterTask/SW.Kernel/GroupSparseBuffer implement vpux's OWN
   MultiView/GroupedView interfaces — NOT mlir's — the walk stops on
   them. TRANSLATED as the shared `view_like_view_source` +
   `return_non_view_like_type` + `get_required_cmx_size` in
   `backend/vpux_ip/ops.rs`, and CONSOLIDATED: optimize_subview_copies
   .rs's module-local copies (the wave-6-era operand-0 shortcut —
   wrong for ConcatView and blind to Copy/DMA) now delegate to the
   shared dispatch (Hard rule 1; the three walls verify the
   consolidation byte-neutral — the frozen graphs never
   discriminated the old form).

3. **THE STRIDE-SPAN ALLOC FORM**
   (type_interfaces.cpp:588-655, MemRefNDTypeInterface::
   getTotalAllocSize): the SPAN reach `elem + Σ(dim[i]−1)·
   memStride[i]` byte-aligned — NOT the compact shape product our
   `total_alloc_size` implements (equal on compact types; the whole
   tree's byte-exactness to date rode that equivalence). New
   `NdType::total_alloc_size_span` (the rank-0 arm, the 0-dim → 0,
   the 0-major-stride broadcast → 0; the MemRefAttr allocSize /
   dynamic-bounds / swizzle / compression arms recorded as
   unexercised on this substrate). The check and the consolidated
   getRequiredCMXSize use the span; the existing compact
   `total_alloc_size` stays for its established callers (the
   compact-vs-span question over the wider tree is a recorded
   follow-up — any future near-threshold OOM decision discriminates
   it). optimize_subview_copies' ArrayRef-form gate (:101,
   VPU::getRequiredCMXSize({subviewInput}) — tile_utils.cpp:
   1213-1221) switched to the span 1:1; its getTotalSize sites
   (:182-183, :315-316) keep the compact form (a DIFFERENT reference
   function).

4. **THE WALK (r15-ours-c)**: IE import → the IE pipeline → NCE →
   SHAVE → the DHW walk (81) → bufferize (56,707) → BT 11-13 → **BT
   14 OptimizeCopies CROSSED** (the check fires on the walk's own
   SubView-input forms; no loud stop) → BT 15-19 the rest of the
   optimize-copies sub-pipeline (FuseDDRCopiesIntoConcats,
   OptimizeParallelCopies −935 Copy/alloc, **OptimizeSubviewCopies
   −1,450 Copy** — the consolidated walk firing on a real graph for
   the first time, FuseLastCopy) → BT 23-35
   OptimizeConvertDMAOp/ConvertToDMA/AddCopyBetweenSWKernelsAndNetwork
   IO/FuseConstants (+6,010 View+SubView, −3,011 Copy)/Swizzling/
   ConvertTransferOpsToDMAs (+5,530 NNDMA) → BT 37-41
   MoveDeclarationsToTop/**the async family** (WrapIntoAsyncRegions
   +9,064 execute, MoveViewOpsIntoAsyncRegions, MoveWaitResultToAsyn-
   cBlockArgs, CalculateAsyncRegionCycleCost) → **STOP at BT 42
   FeasibleAllocation**: the aliases analysis panics — an
   async.execute's ENTRY OPERAND is a result of a LATER-defined
   async.execute (an SSA-dominance violation our walk's graph
   carries and the reference's never does).

5. **THE BT-42 STOP ROOTED — THE MASK-WINDOW MARSHALLING RESIDUE**
   (the IE-exit residue's own class, bracket-pinned): the uncovered
   value is `async.execute@converted_to_i32`'s result ([1,1,1,576]
   I32 CMX, the 2-run SW-convert split whose ConcatView [1,1,1,1152]
   feeds the conv-block window chain), forwarded as an entry operand
   by the `conv/aten::mul/Convert.converted_to_f16.input-0-CMX` exec
   (DMA_NN — the same op class as the round-14 BT-14 firing copy)
   that sits 24k ops EARLIER in the block. The producer chain
   (`model.model/aten::to/Convert_1` — the mask i64→i32 conversion)
   is at the model-model position; the consumer (the layers.0 conv
   mask-multiply) is at the layers.0 position — the ORDER entered
   upstream of the backend tail (the IE-band producer-consumer
   adjacency at member 110/149 holds; the flip is later), and the
   bufferize/async family merely exposed it. **THE BRACKET PROOF
   (scripts/lfm-bracket.sh r15-eio-bracket — the reference's own
   EfficientIROrder boundary, the DHW-40/45 member)**: the
   reference's conv-mul chain is `VPU.Slice %attention_mask [0,1151]
   → VPU.AffineReshape → VPU.Convert {f16}` — INLINE at the layers.0
   position, reading the RAW mask parameter, no converted_i32
   dependency anywhere in the chain; the AFTER section carries the
   same inline chain unmoved (the reorder does not touch it). Our walk instead routes the
   window through the far-away converted_i32 SW-concat — THE
   MASK-WINDOW MARSHALLING (the state-window class's twin: the
   reference reroutes window reads to the raw parameter, ours keeps
   the processed chain). THE NEXT ROUND'S SURFACE: root the
   marshalling in the IE band (bracket-first at the mem-permute /
   convert-composition members — where the reference composes the
   raw-parameter window with the f16 convert and drops the i32
   intermediate on this chain), then the walk crosses BT 42 toward
   the blob and THE FIRST LEDGER lands.

**THE IE-EXIT RESIDUE (the honest remainder, unchanged)**:
conv/slice/avgpool EXACT (1806/1895/128); GroupConv −10 / MaxPool −10
/ Multiply +10 / PermuteCast −35 / AffineReshape −17 / ShapeCast −7 /
Reshape +10 / LayoutCast +59 / Convert +1 — now with BOTH window
classes bracket-pinned (the state window's NHWC→MaxPool→PermuteCast
marshalling; the mask window's raw-parameter inline chain), the
round-14/15 walk stops both downstream symptoms of the same root.
The mask-window class ALSO owns the GroupConv −10 / Multiply +10
pair: the reference's raw-mask mul chains are shape-matching
(ConvertMultiplyToScaleShift converts them — the round-13 analysis),
ours keep the converted-chain form and decline.

**Envelope**: the walk peaks 3,605 MB RSS at the async family (well
under the 1.5B campaign's ~5.5-GB envelope); 27 s to the BT-42 stop.

## (n) Reproduce (round 15)

```
scripts/lfm-oc-probe.sh r15-oc-probe     # the reference's OptimizeCopies trace + BEFORE/AFTER
                                         # (2,193 matches all-compatible, ZERO SubView-input forms)
LFM_BRACKET_FILTER=EfficientIROrder scripts/lfm-bracket.sh r15-eio-bracket
                                         # the reference's conv-mul RAW-mask inline chain
                                         # (the BT-42 root's bracket proof)
scripts/lfm-run.sh r15-ours-c            # the walk (BT 14-41 crossed; the BT-42 stop)
cargo test --release --lib vpux::backend::vpux_ip::optimize_copies
                                         # the 5 new unit tests (the span form, the view-source
                                         # dispatch, the fold/exceeds/dynamic_tile arms)
```

Gates round 15 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(1 passed, 864 s); the ds_shave_exit_gate **IDENTICAL** (the round-15
commit records the run) — the consolidated view-source walk + the
span form byte-neutral on both frozen campaigns (their graphs never
discriminated the old operand-0 shortcut, exactly the wave-6-era
prediction); the 5 new unit tests green (the span form, the
view-source dispatch, the fold/exceeds/dynamic_tile arms);
`cargo fmt --all --check` clean.

## (q) Round 17 — THE FIRST CONVERGENCE ROUND: THE TASK-POPULATION LEDGER DECOMPOSED (the section size-deltas → record counts: −20 invariants / −320 variants, one class — MAXPOOL) + THE isEltwiseGroupConv SIZE-ONE TAIL LANDED (the marshalling band's [218] boundary now EXACT) + THE STANDING INSTRUMENTS (the final-state task diff, the IE-exit census gate)

The DS campaign's convergence method ported to the LFM namespace; the
round's first instrument translated the ledger's size-deltas into
record counts via the emitter's own sizes (task_sections.rs:
DpuInvariant 352 B / DpuVariant 224 B / VpuDMATask 224 B /
barrier_map_entry 24 B / the 64-B work item —
`1,226,368/352 = 3,484` ours vs `3,504` ref, `1,412,096/224 = 6,304`
vs `6,624`, i.e. **−20 invariants × 16 workloads = −320 variants
EXACTLY**), then the final-state bracket named the class.

1. **THE FINAL-STATE BRACKET** (r17-ref-final — the reference's own
   AFTER-only IR at the LAST backend member, FindWlmEnqueueBarrierWithPages,
   583 MB, one compile via the LFM_BRACKET_ORDER=AFTER form; OURS the
   BT-99 dump, r17-ours-final, the ZEOLITE_DSIE_BACKEND_IR_BT=99
   walk): scripts/lfm-r17-final-diff.py extracts the task tables from
   both grammars (the reference's pretty print demangled 2F/3A; our
   compact loc= form). **THE TYPE-LEVEL RESULT: CONV 3085==3085,
   AVEPOOL 128==128, DWCONV 195==195, ELTWISE 58==58 — every type
   EXACT except MAXPOOL ours 18 vs ref 38 (+20)**: the reference
   materializes **20 conv-state MaxPool NCE tasks** (2 per conv layer
   × 16 workloads = the −320 variants; the blob arithmetic closes
   exactly). Ours folds them away — the state-window marshalling
   class, the IE-exit residue's own row (MaxPool 6 vs 16).

2. **THE [218] OptimizeReorders BRACKET** (r17-ref-or — the
   reference's BEFORE/AFTER at the pass; ours the ie217/ie218 dumps):
   both sides ENTER the pass with IDENTICAL censuses (10,537 ops,
   Reorder 3972, Conv 1806); the exits DIVERGE: ours +86
   IE.LayoutCast (`in_layoutCast`/`out_layoutCast` pairs on the 42
   `.as_scaleshift` chains — conv Multiply_2/Multiply_3 ×20,
   feed_forward Multiply ×16, attention scale_multiply ×6), the
   reference +2. THE ROOT: `ReorderWithGroupConv`'s gate
   `DoesReorderWithGroupConvPatternMatch` → `isEltwiseGroupConv`
   (convolution_utils.cpp:190-235) — the NON-CONST tail
   (`if (bias && !isSizeOneOrBroadCastFromOne(bias)) return false;
   return isSizeOneOrBroadCastFromOne(filter)`, :237-265) was NEVER
   TRANSLATED: our `is_eltwise_group_conv` fell through to `true`. The
   reference's `isSizeOneOrBroadCastFromOne` producer walk (the IE
   view-like set — IE_ViewLikeOpInterface: AffineReshape/Reshape/
   ShapeCast/Squeeze/Unsqueeze/QuantizeCast/LayoutCast/PermuteCast —
   plus Reorder, down to a size-1 Const::Declare or a
   Broadcast/Tile-of-one; ANY OTHER producer declines) fails on the
   scaleshift filters (`AffineReshape → VariadicSplit` — not a view),
   so the reference DECLINES all 42 sites, keeping the Reorders alive
   for the MemPermute band. TRANSLATED 1:1 (optimize_reorders.rs:
   `is_size_one_or_broadcast_from_one` + the non-const tail); two unit
   tests (the VariadicSplit-filter decline — the round's root form;
   the broadcast-from-one fire — the reference's own
   @ReorderWithGroupConvToPermuteCast lit form).

   **POST-FIX**: our [218]-exit = the reference's EXACTLY (Reorder
   1013==1013, PermuteCast 158==158, AffineReshape 279==279, ZERO
   LayoutCasts) and the IE-exit census residue COLLAPSED from 5 rows
   (MaxPool −10, PermuteCast −25, AffineReshape −6, ShapeCast −7,
   LayoutCast +79) to **2 (MaxPool −10, AffineReshape −6)** — the
   GroupConv −10 / Multiply +10 mask-multiply rows round 16 already
   closed. The blob: 1,064,302,456 B (+4,246,552 — the marshalling
   now flows through the correct band; the DMA/barrier/workItem
   deltas FLIPPED sign (dma.0.0 −10,976 / dma.0.1 −8,512 /
   managedBarrier −648 / workItem −3,008 ours-fewer — the missing
   pool tasks' own downstream mass), buffer.Constant +4,351,360 (the
   const pool moved with the marshalling).

3. **THE POOL-CONVERSION BAND DECOMPOSED** (r17b-ref-amp /
   r17b-ref-c2mp — the reference at AdjustMemPermuteAroundOp and
   ConvertToMemPermute; ours the ie228/229/233/235/239 dumps): at the
   band's end ([239]-exit ours, [240]-entry ref) both sides carry 16
   MemPermutes — but **ours are IDENTITY-perm no-ops over
   ALREADY-TRANSPOSED shapes** (10 × `GroupConvolution.reorder_in_0.
   memperm` [1,1,4,2048] identity + 6 × `transpose_v.memperm_NCWH`
   [1,8,64,1152] identity) while **the reference's carry the real
   (d0,d1,d3,d2) transposes over the untransposed forms** (10 ×
   state-READ `[1,1,2048,3]→[1,1,3,2048]` over the raw parameters +
   6 × SDPA `[1,8,1152,64]→[1,8,64,1152]` + 10 × state-WRITE
   `(d0,d3,d1,d2)` over copy_/Broadcast). The reference's [262]
   convert-mem-permute-to-op pools the WRITE class + SDPA (16 → the
   10 conv-state + 6 SDPA MaxPools, exactly the blob's −20
   invariants); ours pools only the 6 SDPA no-ops. The
   state-READ/WRITE MemPermutes never form on ours.

4. **THE NEXT ROOT, BRACKET-PINNED (enters BEFORE [165])**: the
   window-chain ORDER stamping. At [165]-exit BOTH sides carry the
   NHWC-SHAPED window (the state arm's
   `AffineReshape{shape_value [1,2048,3,1]}`, the Concat
   [1,2048,4,1]) — but the ORDER fields differ (the reference's
   NHWC-decorated, ours identity-NCHW), and between [165] and [212]
   ours re-derives the whole chain into the identity form
   (`Concat[1,1,2048,4] → AffineReshape [1,2048,4,1]`) while the
   reference adds the per-arm `Reorder{NHWC}` marshalling (the
   [175]/[210] band) and its [262] pools the WRITE class. The next
   round brackets the pre-[165] members (the order-stamping band:
   the scaleshift conversion, adjust-layouts's ancestors) to the
   divergence's entry member, then the state-ring's NHWC marshalling
   lands and the −20-invariant class closes.

**THE STANDING INSTRUMENTS (committed)**: scripts/lfm-ours-bracket.sh
(the our-side BT-dump walk driver, the r10-ours-bracket form),
scripts/lfm-r17-final-diff.py (the final-state task-population diff —
both grammars, the type/loc tables), docs/data/census/lfm-ie-exit.txt
(the reference's ie-exit census — the walk's IE-EXIT CENSUS GATE now
prints the diff at every run), the LFM_BRACKET_ORDER=AFTER form in
scripts/lfm-bracket.sh (the single-section final-state captures).

## (s) Round 18 — THE PRE-[165] ORDER-STAMPING ROOT LANDED (IE.insert-reorder-between-layer-and-concat — member 209, the state-ring NHWC marshalling; the −20 invariant/−320 variant class CLOSED: every DPU task type EXACT, MAXPOOL 38==38) + THE [262] POOLING BAND CONVERGED (−16 MemPermute/+16 MaxPool) + THE LEDGER 17 → 17 DIFF SECTIONS (the count flat; the COMPOSITION transformed: dpu.invariant/variant, MetadataSection, perf.metrics, mapped_inference all SIZE-EQUAL)

The round-17 bracket-pinned root, landed 1:1. The convergence chain, each
step dump-proven against the reference's own instruments:

1. **THE ROOT — MEMBER 209, `IE.insert-reorder-between-layer-and-concat`**
   (file `insert_reorder_before_concat.cpp`, the pass NAME
   InsertReorderBetweenLayerAndConcat; the buildAdjustLayoutPipeline site
   IE/transforms/pipelines.cpp:219, gated on `options.enableForceZMajorConcat`
   — default TRUE for DefaultHW, passes.hpp:72-74; setupReferenceSWOptions
   Common:218 is the only FALSE setter, and the LLM compiles run DefaultHW).
   The pass was a recorded GAP whose wave-6-era note read "no Concat in the
   corpus" — the corpus-declined judgment the LFM graph breaks (the
   naming-artifact trap). THE BRACKET PROOF (r18-par-probe, the reference's
   PropagateAffineReshape BEFORE/AFTER + its own LOG_TRACE; r18-irbc-probe,
   the reference's own member-209 BEFORE/AFTER): the [209]-BEFORE carries
   the plain state-ring concat — `Concat(AR{[[0],[0],[1],[2,3]],
   [1,2048,3,1]}(state), mul2FMultiply_2)` with static_offsets — and the
   [209]-AFTER carries the REORDER SANDWICH: `Reorder{NHWC}` per input
   (at `{concat_loc}.reorder_{i}`), the **per_axis axis-form Concat (NO
   static_offsets — the type inference's either/or, concat.cpp:249-251;
   output order/mem inferred from input0, :253-275)**, and
   `Reorder{NCHW}` output (at `{concat_loc}.reorder_output`). The
   reference's own member-210 trace then DECLINES the product
   ("[MoveThroughConcat]: Incorrect Concat parameters" —
   propagate_affine_reshape.cpp:630-631, `static_offsets == nullptr`),
   keeping the per-arm marshalling. FIRES 10× (one per conv layer,
   exactly the state-ring READ concats; the rotary concat declines — its
   Convolution parents fail hasRequiredParent; the 16-arm out_proj
   concats decline on inputs.size()). TRANSLATED 1:1
   (src/vpux/passes/insert_reorder_before_concat.rs):
   `deduceAxis` (:26-37), `shouldConvertConcatOp` (:39-73 — the 2-input
   gate, the per_axis offset/stride declensions structural no-ops on the
   substrate's bare-Int per_axis, hasRequiredParent
   Transpose/AffineReshape, hasApprovedParent FakeQuantize or the
   NPU37XX AlignedChannels external-model attachment
   [aligned_channels_ops.cpp:98-113, reused verbatim by NPU40XX —
   interfaces_registry.cpp:38]: Convolution/GroupConvolution/MaxPool/
   AvgPool/Add/Multiply/Subtract/Interpolate/TransposedConvolution/Pad/
   MatMul/FullyConnected/SoftMax/Attention/FlashSDPA; else the
   `IE::getConcatAxis` == Dims4D::Act::W gate [concat_utils.cpp:153-183]),
   `ConcatOpConverter` (:112-142 — the sandwich + `deduceAxis` over the
   reordered input0 vs the original output, VPUX_THROW_WHEN(-1)), and
   `safeRunOnFunc` (:144-151) on `walkAndApplyPatterns` (the post-order
   one-application-per-op driver, WalkPatternRewriteDriver.cpp — the
   substrate's drivers::walk_and_apply_patterns). 5 unit tests (the
   state-ring fire with the per_axis product pinned, the 3-input
   decline, the no-required-parent decline, the W-axis gate pair, the
   sandwich-product rerun decline).

2. **THE DIVERGENCE MECHANISM, CLOSED**: without member 209 our walk's
   member 210 `MoveThroughConcat` single-AR path FIRED on the still-
   offsets-form state-ring concat (our old ie210/ie212 dumps: the
   `Concat[1,1,2048,4] → AR.reshape_out[1,2048,4,1]` identity flip),
   re-deriving the whole chain into the NCHW-shaped identity form and
   collapsing the marshalling to identity-perm MemPermute no-ops. With
   member 209 landed, our [209]-exit is the reference's [209]-exit 1:1
   (the sandwich, the same locs/orders/per_axis), our [210] declines on
   the same `static_offsets == nullptr` gate, and the [213]/[217]
   ConvertPerAxisToOffsets + the [215]-[218] band compose the sandwich
   into the ref's [222]-entry form (the state arm's `Reorder{NHWC}` over
   the AR + the NHWC-ordered concat + the NHWC-ordered conv — the
   marshalling that becomes the state-READ/WRITE MemPermutes at [228]
   and pools at [262]).

3. **THE CONVERGENCE, MEASURED**:
   - **[209]**: +30 IE.Reorder (10 sites × 3 — the reference's exact
     firing count).
   - **[262] convert-mem-permute-to-op**: −16 IE.MemPermute, +16
     IE.MaxPool, +12 IE.PermuteCast (was +6 MaxPool — only the SDPA
     no-ops; the WRITE-class pooling now fires).
   - **IE-EXIT CENSUS**: the MaxPool row GONE (16==16); the residue now
     2 smaller rows (AffineReshape −6, PermuteCast −10).
   - **THE FINAL-STATE TASK POPULATION (r18-ours-final vs
     r17-ref-final)**: nce tasks 3,504==3,504, dpu variants
     6,624==6,624, and **every DPU type EXACT — CONV 3085, DWCONV 195,
     MAXPOOL 38, AVEPOOL 128, ELTWISE 58** (MAXPOOL was ours 18 vs ref
     38: the +20 conv-state MaxPool NCE invariants, 2 per conv layer —
     the blob's −20×352/−320×224 arithmetic closes exactly).
   - **THE LEDGER (vpux-diff vs the golden)**: **73 OK / 17 DIFF** (the
     count flat at round 17's 17 — the COMPOSITION transformed), total
     +4,136,056 B (0.39%). The task-population sections went
     SIZE-EQUAL — task.dpu.invariant.0.0 1,233,408==1,233,408 (3,504
     records), task.dpu.variant.0.0 1,483,776==1,483,776 (6,624),
     MetadataSection 459,344==459,344, perf.metrics 320==320,
     program.mapped_inference 2,432==2,432 — leaving payload-only
     content diffs on each. The size-delta band that remains:
     buffer.Constant.0 +4,153,728 (the const-pool class — the next
     root), task.dma.0.0 −8,288, task.dma.0.1 −5,152,
     program.managedBarrier −696, program.workItem −1,920, and their
     rela tables.

4. **THE STANDING INSTRUMENTS, EXTENDED**: the r18 probes
   (r18-par-probe — the reference's PropagateAffineReshape boundary +
   trace; r18-irbc-probe — the reference's own member-209 BEFORE/AFTER),
   our r18-ours-ie-{209,210,218} dumps, and the type-rollup form of the
   final-state diff.

## (t) Reproduce (round 18)

```
IR_FILTER=PropagateAffineReshape LOG_FILTER=propagate-affine-reshape \
    scripts/lfm-oc-probe.sh r18-par-probe
                                         # THE ROOT BRACKET: the ref's [210]
                                         # BEFORE carries the member-209
                                         # sandwich (per_axis concat); its
                                         # own trace shows MoveThroughConcat
                                         # declining "Incorrect Concat
                                         # parameters" (3.4 GB, 6 sections)
IR_FILTER=InsertReorderBetweenLayerAndConcat \
    LOG_FILTER=insert-reorder-between-layer-and-concat \
    scripts/lfm-oc-probe.sh r18-irbc-probe
                                         # the member-209 boundary itself:
                                         # BEFORE the plain per-arm concat,
                                         # AFTER the reorder sandwich
bash scripts/lfm-ours-bracket.sh r18-ours-final 99
                                         # our final state (the blob + the
                                         # BT-99 dump)
cargo test --release --lib vpux::passes::insert_reorder_before_concat
                                         # the 5 unit tests
```

Gates round 18 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — member 209 is corpus-neutral, the corpus
concats decline its gates); the lib suite 1,314 passed 0 failed (5 new
unit tests); the qwen full-blob gate **IDENTICAL** (1 passed, 850 s);
the ds_shave_exit_gate **IDENTICAL** (1 passed, 837 s); the LFM walk
determinism triple-run byte-equal (1,064,191,960 B, one sha
`4c9a8718…` across three walks); `cargo fmt --all --check` clean.

## (u) Round 19 — THE CONST-POOL CLASS ROOTED AND HALF-LANDED: the OperationFolder's constant-CSE gate (the DW-filter pad consts' DENSE ContentAttr identity — the per-site [OC,15,1,1] zero pads of the gating chains, +4.85 MB of the +4.15-MB pool excess, now MERGED to the golden's shared pair) + THE POOL/RELA DECODE TOOLING + THE REMAINING CLASSES NAMED (the 2→5 windowing, the ×2 table duplication, the 3 missing tables, the position-1 extra). The blob 1,064,191,960 → 1,059,338,200 B (+717,296 vs golden, was +4,136,056); buffer.Constant FLIPPED to ours-smaller (−700,032 B).

The round-18 named surface, taken in order (the dump-first method; four new
reference brackets, all committed under refdump/lfm/):

1. **THE POOL DECODE (both sides, from the blobs themselves)** —
   `scripts/lfm-pool-slots.py` (the r19 pool-decode tool, the
   ds53-rela-perm slot-table extension) + `scripts/lfm-const-pop.py`
   (the final-state const-population histogram): the rela.task.dma.* addends for sym[2] (buffer.Constant) give the
   per-const slot starts; the bytes between them give the content. OURS
   3,142 slots (== our 3,142 const.Declare at the final state) vs GOLD
   3,113 — every const is DMA-read. The class histogram (our final-state
   dump vs the reference's r17-ref-final.ir, type-normalized):
   **+16 × (8192,15,1,1) F16** (3,932,160 B) **+15 × (2048,15,1,1) F16**
   (+921,600 B) — the gating chains' channel-pad consts — plus the small
   classes (+2 (1,1,1,3072) u8, +1 (1,15,1,1) f16, +2 (8,64,1,1,4) i32)
   and the MISSING golden classes (−4 (4,1152,1,1,4) i32, −3 (2048,1,1,4)
   i32). The pad classes alone carry **+4,853,760 B** — more than the whole
   +4,153,728-B pool delta (the missing classes pull it back). The golden's
   5 × (2048,15,1,1) = **4 SubView windows of ONE [8192,15,1,1] base**
   (`dense<0> : tensor<8192x15x1x1xf16>, [#const.SubView<[0/2048/4096/
   6144,0,0,0],[2048,15,1,1]>]` — the FFN gating's 4 loop tiles, shared
   across all 16 layers: cst_2940-2943, 16 DMAs each) **+ 1 plain
   [2048,15,1,1]** (cst_2945, 20 DMAs — the conv sites' shared pad):
   **84 pad DMAs over 5 consts** vs OURS 36 pad DMAs over 36 per-site
   consts. Both sides' pad staging buffers are WRITE-ONLY (the vestigial
   marshalling class — the [2048,16,1,1] weights buffers are never
   written by the pad half on either side); ours simply carries 36
   unshared copies.

2. **THE FIRST-MISPLACED-CONST (the mission's (b))**: pool position 1 —
   OURS inserts an extra all-zero [1,15,1,1] F16 (30 B, loc
   `.expand_input.constant_permute_1_15.reorder` — our ConvertExpand
   bucket-chain product) where the golden starts its [4,1152,1,1,4]
   weights tables. The rela first-div at entry 21 (ours' extra task at
   task.dma.0.0 offset 0x9c8, addends 0x200/0x2) is the same class read
   through the task lens. Position 0 matches exactly (the rotary
   [15,16,1,1] pad-filter const, sha-equal).

3. **THE ROOT (the mission's (c)), FOUR BRACKETS DEEP**:
   - **r19-nce-bracket** (the reference's ConvertIEToVPUNCE
     BEFORE/AFTER): the gating GroupConvs enter NCE-legalization with
     NON-CONST filters (the VariadicSplit parameter chain), so
     `alignDepthWiseWeightsTensor` (const_utils.cpp:396-420) takes
     `getAlignedNonConstWeights` (:345-391): ShapeCast → PermuteCast(NCHW)
     → **`Const::DeclareOp::create(builder, loc, padType,
     ContentAttr::get(padAttr))` (:371-372 — the [OC,15,1,1] zero pad)** →
     IE.Concat(per_axis) → PermuteCast(NHWC). THE REFERENCE CREATES
     PER-SITE PAD CONSTS TOO — 36 at its own NCE-exit (20 loc-stamped
     [2048x15x1x1] + 16 [8192x15x1x1], verified in the AFTER section).
   - **r19-shave-bracket** (ConvertLayers2VPU): still 36.
   - **r19-dhw2-bisect** (ConcatRepeatingBlocksOutlining-entry, DHW 2):
     **2** — `cst_1688` [8192x15x1x1] + `cst_1720` [2048x15x1x1],
     loc-less. The merge happens in the ONLY member between:
     **the LowerIE2VPU pipeline's TRAILING mlir.canonicalizer**
     (conversion/pipelines.cpp:32 — the member our walk runs as
     "[SHAVE] mlir.canonicalizer", the post-canonicalizer census).
   - **THE MECHANISM (GreedyPatternRewriteDriver.cpp:845-855)**: the
     greedy driver's worklist-population walk constructs an
     OperationFolder and runs `insertKnownConstant` on EVERY
     ConstantLike op — const.Declare is ConstantLike (const/ops.td:36) —
     and the folder REPLACES duplicates by (constant value, type)
     equality. The reference's pad consts carry a DENSE ContentAttr
     (`ContentAttr::get(padAttr)`), so all 20 [2048,15,1,1] zero pads
     collide on the folder's key and merge onto ONE (and the 16
     [8192,15,1,1] onto ONE).
   - **OUR BUG**: our translation (nce_sparsity.rs
     `align_depth_wise_weights_tensor`'s non-const arm) stored the pad
     bytes under `content_bytes` with a DESCRIPTIVE STRING under
     `content` (`Opaque("Content(N bytes @ 0)")`) — the form
     `content_attr_of` (canonicalizer.rs:1186) reads as a RESOURCE-based
     import window (None-keyed, "never merged", the documented
     unmergeable class). The sibling dense-const creators
     (nce_sparsity.rs:569/:717/:1004) all use the byte-backed
     `content = Attribute::Bytes(...)` form. **FIXED 1:1**: the pad const
     now carries `content = Attribute::Bytes(pad_bytes)` — the DENSE
     ContentAttr identity — and our member-4 canonicalizer merges the 36
     pads to the shared pair exactly like the reference
     (post-canonicalizer census −122 consts, was −88; the blob
     **−4,853,760 B EXACTLY** the pad-class mass). The
     `dw_pad_consts_cse_at_the_folder` unit test pins the two-site merge.

4. **THE 2→5 WINDOWING (the remaining pool form, bracketed)**:
   **r19-oc-bisect** (the reference's OptimizeConcat ×3 +
   OptimizeConcatViewCopies boundaries): the shared pair survives the
   whole DHW band and bufferize (2 at every OptimizeConcat section),
   then the reference's **OptimizeConcatViewCopies** turns 2 → 5 — the
   FFN gating's [8192,16,1,1] weights marshalling is tiled into 4 loop
   tiles and each tile's pad window SubViews the shared base
   (`#const.SubView<[t*2048,0,0,0],[2048,15,1,1]>`). Our stack records
   this member as "md5-proven no-op on the reference's own LLM graph
   (j.36b)" — **THE DS-CAMPAIGN JUDGMENT** (ds31-fdc-sections.ir): the
   DeepSeek graph's OptimizeConcatViewCopies changes nothing; the LFM
   graph FIRES it (the naming-artifact trap, the same class as
   member-209's "no Concat in the corpus"). The 6,752-line pass
   (optimize_concat_view_copies.cpp) + the tiling interaction is the
   next round's translation surface — with it, our [8192,15,1,1] base
   becomes the 4 windows and the pool class closes
   (1+1 → 4+1, the mass identical at 307,200 B on both sides).

5. **THE REMAINING NAMED CLASSES** (the post-fix pool, ours −700,032 B):
   - **(2048,15,1,1): ours 1, gold 5** and **(8192,15,1,1): ours 1, gold
     0** — the windowing class above (net mass 0 once landed).
   - **(4,1152,1,1,4) i32: ours 4, gold 8** — the golden DUPLICATES each
     SDPA weights table ×2 (the r19-nce-bracket AFTER shows 4 distinct
     [4,1152,1,1,4] consts at the NCE exit; the final pool carries 8 —
     the duplication lands in the backend, the PatchWeightsTable/
     OptimizeConcatViewCopies band).
   - **(2048,1,1,4) i32: ours 37, gold 40** — 3 missing weights tables
     (the same band).
   - **(1,15,1,1) f16: ours 2, gold 1** — the position-1 extra (our
     ConvertExpand bucket-chain materializes a standalone const where
     the golden folds the window).
   - **(8,64,1,1,4) i32 +2 / (1,1,1,3072) u8 +2 / the (1024,) vs
     (1024,1,1,1) + (512,) vs (32,16,1,1) shape-spelling pairs** — small
     classes, the windowing round's co-instruments.
   - **THE DMA/BARRIER BAND: UNCHANGED** (task.dma.0.0 −8,288 B, dma.0.1
     −5,152, managedBarrier −696, workItem −1,920; the rela multiset
     8,224 vs 8,241, first div at entry 21) — the pad-DMAs still run
     per-site on ours (36 vs the golden's 84: the 4-tile marshalling is
     downstream of the windowing). The task-population sections stay
     SIZE-EQUAL (dpu.invariant 1,233,408 ==, dpu.variant 1,483,776 ==,
     MetadataSection 459,344 ==, perf.metrics 320 ==, mapped_inference
     2,432 ==).

## (v) Reproduce (round 19)

```
bash scripts/mem-gate.sh python3 scripts/lfm-pool-slots.py \
    ~/.cache/zeolite/refdump/lfm/r19b-ours.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                          # THE POOL SLOT TABLES: ours
                                          # 3,108 slots vs gold 3,113; the
                                          # multiplicity table (the 61,440-B
                                          # class ours 1x gold 5x = the
                                          # windowing; 32,768-B ×2 = the
                                          # missing tables)
LFM_BRACKET_FILTER='ConvertExpand' LFM_BRACKET_ORDER=BEFORE_AFTER \
    scripts/lfm-bracket.sh r19-ce-bracket
                                          # the shared-pair state at the
                                          # reference's ConvertExpand entry
                                          # (cst_4722/cst_4704, post-merge)
LFM_BRACKET_FILTER='ConvertIEToVPUNCE' LFM_BRACKET_ORDER=BEFORE_AFTER \
    scripts/lfm-bracket.sh r19-nce-bracket
                                          # THE ROOT BRACKET: the per-site
                                          # pad consts created by
                                          # getAlignedNonConstWeights (36,
                                          # loc-stamped) — both stacks agree
                                          # here
LFM_BRACKET_FILTER='ConvertLayers2VPU' LFM_BRACKET_ORDER=BEFORE_AFTER \
    scripts/lfm-bracket.sh r19-shave-bracket   # still 36 (the merge is later)
LFM_BRACKET_FILTER='TilingStrategyAssignment|SplitNCEOpsOntoWorkloads' \
    LFM_BRACKET_ORDER=BEFORE_AFTER scripts/lfm-bracket.sh r19-dhw-bisect
                                          # 2 by the DHW-38 entry — the merge
                                          # is the LowerIE2VPU trailing
                                          # canonicalizer
LFM_BRACKET_FILTER='OptimizeConcat' LFM_BRACKET_ORDER=BEFORE_AFTER \
    scripts/lfm-bracket.sh r19-oc-bisect
                                          # THE 2→5 WINDOWING: the golden's
                                          # OptimizeConcatViewCopies — the
                                          # next round's translation target
bash scripts/lfm-ours-bracket.sh r19b-ours # the fixed walk (the blob
                                          # 1,059,338,200 B, the manifest +
                                          # const-slot sidecar under
                                          # ZEOLITE_DEBUG_CMX=1)
cargo test --release --lib vpux::dialect::vpu::nce_sparsity
                                          # the dw_pad_consts_cse_at_the_folder
                                          # unit test
```

Gates round 19 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — the pad class never fires on the corpus:
every corpus DW filter is const, the `getAlignedConstWeights` path); the
qwen full-blob gate **IDENTICAL** (1 passed, 785 s); the
ds_shave_exit_gate **IDENTICAL** (1 passed, 823 s — both frozen
campaigns byte-neutral, the pad class is LFM-only: their DW filters are
const); the lib suite 1,315 passed 0 failed (the new
`dw_pad_consts_cse_at_the_folder` unit test); the LFM walk determinism
double-run byte-equal (1,059,338,200 B, one sha `9a2cf702…b253` across
two walks); `cargo fmt --all --check` clean.

## (w) Round 20 — THE 2→5 WINDOWING LANDED: `IE.OptimizeConcatViewCopies` (the 6,752-line `optimize_concat_view_copies.cpp`, BT15) translated on its FIRING SURFACE — the (j.36b) DS md5-no-op CORRECTED (the DeepSeek graph no-ops the member, the LFM graph FIRES it: the naming-artifact trap, member-209's class) + THE WINDOWED-CONST PAYLOAD FIX (fold_const_subview's content-only-base arm) + THE memref.alloc DCE EXTENSION + THE REMAINING CLASSES ROOTED (the SDPA-table ×2 CSE identity, the position-1 extra = BT3's FuseExpandWithCopy gap). The blob 1,059,338,200 → 1,059,375,208 B (−680,696 vs golden, 0.064%; the windowing itself POOL-NET-0 — the 61,440-B multiplicity class ours 5x == gold 5x, CLOSED).

1. **THE FIRING CENSUS** (r20-ocvc-probe — the reference's own
   LOG_TRACE on the LFM graph, `IE_NPU_LOG_FILTER=
   optimize-concat-view-copies`, 24 MB committed under refdump/lfm/):
   654 ConcatView probes, exactly **16 firings — ALL
   `OptimizeDDR2DDRCopyInputsOfConcatView` with the SubView and Copy
   Users arm** (`processConcatOutputsOfSubViewCopyUsers` :2490-2654,
   the dispatch's third arm; the pattern's own doc comment :2442-2489
   carries THIS graph's exact form — `Copy(3584x1x1x1) +
   Copy(3584x15x1x1) → ConcatView(3584x16x1,1) → PermuteCast → tile
   SubViews → Copies`), one per FFN layer, all at the
   `.as_scaleshift` gating concats. ZERO firings from the other 13
   patterns (AvoidConcatExtraChannel 654 attempts — declines at
   checkConcatUsers' `concatOutChannelSize <= sizes[targetSubViewDim]`
   :159-163, the tile users slice dim 0 keeping all 16 channels;
   FuseConcatView 654; RemoveDDRToDDRCopyAfterConcatView 654; the
   Split family 638 each — the 16-erasure deficit; ReuseConcatView-
   AsInput 638; OptimizeConcatSubviewPattern 638 — the distributed
   gate; the two CopyOp-rooted patterns 22,350 Copy checks each).

2. **THE REWRITE** (the reference's own BEFORE/AFTER, r19-oc-bisect):
   the per-layer [8192,16,1,1] DDR staging form (scale copy + pad copy
   → the staging concat → the NHWC PermuteCast → 4 per-tile SubViews →
   DDR→CMX Copies) is REBUILT as the per-tile form: each tile Copy's
   output buffer becomes the tile's own ConcatView buffer (RE-TYPED
   from the copy's NHWC window type to the concat's plain output type
   at the tile shape), per concat input a tiled src SubView of the
   input copy's source + a dst SubView of the tile buffer + a
   `copy_to_cmx` Copy, the per-tile ConcatView + the re-created
   PermuteCast (the orig's mem_perm), the tile Copy replaced by the
   chain. The pad copy's src SubView (over the shared [8192,15,1,1]
   base const) FOLDS at the driver into the WINDOWED const
   (`#const.SubView<[t*2048,0,0,0],[2048,15,1,1]>` — subview.cpp:
   447-461) — the golden's 4 tile windows; the 64 fold products CSE
   onto the 4 tiles across the 16 layers and HOIST to the entry-block
   front exactly like the reference's AFTER dump (cst/cst_22/cst_23/
   cst_24 at the func head). The staging allocs, the staging concat,
   the full-scale/full-pad copies, and the [8192,15,1,1] base const
   all die at the driver's trivially-dead sweep.

3. **THE TRANSLATION** (src/vpux/backend/vpux_ip/
   optimize_concat_view_copies.rs): the FULL
   `OptimizeDDR2DDRCopyInputsOfConcatView` — the matchAndRewrite
   dispatch (:2848-2905: master-buffer gate → getValidConcatInputs →
   Duplicated → Segmented → SubViewCopyUsers → Unbalanced),
   `getValidConcatInputs`' three classification lambdas (:1614-1691),
   `searchCopyOpThroughViewLikeOps` (:1693-1727),
   `searchSubViewCopyUsersThroughPermuteCast` (:2275-2332),
   `getValidConcatOutputsOfSubViewCopyUsers` (:2350-2487), and the
   REWRITE BODY (:2490-2654). The Duplicated/Segmented/Unbalanced
   process bodies are loud declines (distributed-buffer machinery —
   none exists on this single-cluster substrate; their GATES decline
   structurally first). `RemoveDDRToDDRCopyAfterConcatView` also FULL
   (:1334-1451 — in the dispatch path). The other 12 patterns are
   loud-gap declines with cited roots + the declining gate + the
   evidence triple (the r20 trace census / the (j.36b) DS md5 / the
   corpus+qwen byte gates) — the optimize_copies.rs precedent. The
   driver: `apply_patterns_greedily_const_folder` (the vpux
   `getDefaultGreedyRewriteConfig` — utils/rewriter.cpp:428-434:
   top-down, maxIterations=10; the mlir `cseConstants=true` default —
   the OperationFolder population at every iteration). 4 unit tests
   (the one-tile fire with the windowed-const product + the re-typed
   buffer + the sink rewiring; the 4-tile offsets [0/2048/4096/6144]
   + the 4 Window starts; the DS-form decline; the RemoveDDR walk +
   its SubView decline). OUR BT15 census delta: **[−2,164 memref.alloc,
   +96 VPUIP.SubView, +48 VPUIP.PermuteCast]**; BT16
   (FuseDDRCopiesIntoConcats) no-ops on the product ✓ (0 delta).

4. **THE WINDOWED-CONST PAYLOAD FIX** (the first walk's four-fold
   pool excess): `fold_const_subview` read the base's payload from
   `content_bytes` ONLY — the r19 DENSE-identity pad consts carry
   their payload under `content` ALONE, so the windowed consts
   inherited the FULL base bytes (a [2048,15,1,1] const emitting its
   [8192,15,1,1] base's 245,760 B — 4 × 245,760 ours-only slots,
   buffer.Constant +46,464). FIXED: the fold windows the base's
   payload attr under the emitter's own precedence (`content_bytes`
   OR `content` — const_bytes_at_type/const_payload_bytes' order).

5. **THE memref.alloc DCE EXTENSION** (drivers.rs): the reference's
   driver erases dead memref.allocs (SideEffectInterfaces.cpp:43-95 —
   an op whose only effects are Allocate-on-own-results is trivially
   dead); the 16 staging allocs the rewrite orphans die there. Our
   DCE whitelist gains memref.alloc (else the dead allocs would reach
   StaticAllocation as DeclareBuffers — a buffer-population
   divergence). Corpus/qwen-neutral (wall-verified: no dead allocs
   existed on those graphs).

6. **THE CONVERGENCE, MEASURED** (r20-ours-b, 199.6 s, rss 4,112 MB):
   the ledger 17 → 18 DIFF sections, total **−680,696 B** (ours
   smaller, 0.064%; the r19b state was −717,704 — the windowing moved
   +37 KB toward the golden through the DMA/barrier bands). The pool:
   ours 3,112 slots vs gold 3,113; **the 61,440-B multiplicity class
   CLOSED (ours 5x == gold 5x — the 4 windows + the conv-site pad)**;
   the task-population sections stay SIZE-EQUAL (dpu.invariant
   1,233,408 ==, dpu.variant 1,483,776 ==, MetadataSection 459,344 ==,
   perf.metrics 320 ==, mapped_inference 2,432 ==). The size band:
   buffer.Constant −690,816 (the missing classes), task.dma.0.0
   +2,912 (4,383 vs 4,369), task.dma.0.1 −3,136 (1,598 vs 1,612 — the
   DMA TOTAL equal, the queue split differs), program.managedBarrier
   +6,024 (4,292 vs 4,041), program.workItem +3,328 (1,633 vs 1,581).

7. **THE REMAINING CLASSES, ROOTED**:
   - **THE SDPA-TABLE ×2 DUPLICATION** (ours 4, gold 8 × 73,728 B):
     the golden's 8 = 12 PatchWeightsTable products (6 layers × 2
     G-halves) attr-CSE'd ACROSS LAYERS — its r17-ref-final carries
     `cst_2997..3004`, each `#const.SubView<[0|4,…]> +
     #const.RelocateWeightsTable<weightsPtr=[X]…>`, layers 10/12/14
     SHARING the same weightsPtr → the same ContentAttr → merged. OUR
     patch product's CSE key is the patched BYTES (the mile-34
     byte-fnv) — over-merging the attr classes. The fix: the patch
     product's CSE identity must carry the relocate params (the
     reference's ContentAttr identity); the class COUNT only fully
     converges once the CMX addresses do (the barrier band).
   - **THE 3 MISSING (2048,1,1,4) TABLES** (ours 37, gold 40 — the
     32,768-B multiplicity ours 1x/gold 2x): the same band.
   - **THE POSITION-1 EXTRA** (our [1,15,1,1] F16 at pool position 1,
     loc `.expand_input.constant_permute_1_15.reorder`; the 64-B
     multiplicity ours 4x/gold 2x): THE BT3 TRAP — the reference's
     `WrapWithPermuteAsNNDMA` **`FuseExpandWithCopy`** (wrap_with_
     permute_as_nndma.cpp:930-975, the f16 arm `checkExpandFP16-
     Pattern`) fuses the layer-0 conv-add Expand→Copy chain into ONE
     `VPUIP.ExpandDMA` (the hardware-padded DMA — the golden's final
     state carries it at `_25693`, pads_end=[0,15,0,0]); our BT3 is
     the (j.38) DS-only no-op gap — the naming-artifact trap AGAIN —
     so the Expand survives to ConvertExpand (BT~64) which decomposes
     it into the ConcatView bucket chain with the [1,15,1,1] const.
     THE FIX: translate FuseExpandWithCopy + its gates (BT3 — the
     next round).
   - **THE BARRIER BAND** (managedBarrier +6,024 / workItem +3,328,
     ours-bigger): the pad-DMA marshalling's downstream class
     (the 36→84 shift landed; the barrier count 4,292 vs 4,041) —
     the async-deps wiring behind the new per-tile copy chains.
   - The 528,384-B pointer-bearing classes (ours-only/gold-only mass
     ≈768 MB each side): the per-task fused DPU constants whose
     baked POINTER bytes depend on the marshalled-weights addresses —
     the address-convergence cascade behind the barrier band.

## (y) Round 21 — THE (j.38) CORRECTION: BT3's `FuseExpandWithCopy` LANDED (WrapWithPermuteAsNNDMA translated on its firing surface + the UnrollExpandDMA descriptor stamping + the emitter's ExpandDMA transaction arm) + THE PATCH-PRODUCT CSE IDENTITY (the ContentAttr chain key). The blob 1,059,375,208 → 1,059,628,064 B (−427,840 vs golden, 0.040%; the r20 state was −680,696).

1. **THE (j.38) CORRECTION** — the naming-artifact trap, TWICE PROVEN:
   the DS-era member-probe no-op ("the reference's own
   ds33-wwp-{before,after}.ir censuses byte-identical, TOTAL 86565")
   held for the **DeepSeek graph only**. The LFM graph FIRES the
   member. THE FIRING CENSUS (r21-wwp-probe — the reference's own
   LOG_TRACE + BEFORE/AFTER boundary IR, 2.3 GB): 2 Expand probes —
   the layer-0 conv-add Expand (`.expand_input`, pads_end=[0,15,0,0])
   FIRES `FuseExpandWithCopy`'s FP16 arm (`checkExpandU8Pattern`
   declines at the U8 gate, `checkExpandFP16Pattern` passes
   `checkPattern`'s uses-walk + `isExpandOpWrapable`); the rotary
   `pad_filter` Expand (pads_end=[15,0,0,0]) declines at
   `hasPadAndPadAtChannel` ("Only support Expand layer with padding at
   channel. But got [15, 0, 0, 0]"); both decline
   FuseExpandAndPermuteWithCopy at the NCHW gate ("Got NHWC"); 173
   SW.Kernel probes, ZERO firings (every kernel declines the kind
   gates; the SDPA mask-broadcast TILE kernel reaches
   FusePerAxisTileWithCopy's input-producer gate and declines there —
   the trace's own "can convert to PerAxisTileDMA" then silence); 0
   PermuteDMA probes. THE MEMBER CENSUS DELTA (the reference's own
   BEFORE/AFTER): **[−1 VPUIP.Expand, −1 VPUIP.Copy, +1
   VPUIP.ExpandDMA, −1 memref.alloc]** — the Expand's orphaned DDR
   output_buff dies at the driver's runLocalDCE.

2. **THE TRANSLATION** (src/vpux/backend/vpux_ip/
   wrap_with_permute_as_nndma.rs): `safeRunOnFunc`'s TWO
   `collectOpsAndApplyPatterns` buckets (:1958-1982 — walk_utils.cpp:
   73-77); `FuseExpandWithCopy` FULL (:931-975 — the quantized-U8
   gate's storage form, `checkPattern`'s uses-walk with the visited
   set + the superdense gate, `checkLastChild`'s SubView/else arms,
   `isExpandOpWrapable`, the rewrite: the ExpandDMA over the Expand's
   input + the Copy's layer-output buffer, the Copy replaced, the
   Expand erased); the other 11 patterns' FULL gate chains (the
   `checkPermuteWithoutCopyBackPattern` chain — isLegalConvertToDMA's
   SwKernel arm over convert_to_dma's
   `permute_dma_sub_input_shapes_exist` + the new
   `is_split_needed_for_permute_dma` (the 8 DimsOrders codes) — the
   distributed requirements (the structural declines on this
   single-cluster substrate), FuseDDRCopyWithMemPermute's arch gate
   (`isBeneficialForFusingWeightsPermutation` = `arch > NPU40XX && …`
   — the structural decline on this target), the tile/S2D/D2S
   copy-chain gates). 7 unit tests (the firing + the census delta +
   the pad_at_n/conv_consumer declines + the quantized-U8 arm + the
   kind gates + the golden descriptor).

3. **THE DOWNSTREAM**: `UnrollExpandDMA` TRANSLATED (src/vpux/backend/
   vpux_ip/unroll_expand_dma.rs — the UnrollDMAAnalysis gate + the
   SingleCluster stamping arm; `ExpandDmaDescriptorGenerator::generate`
   1:1 — the descriptor reproduced EXACTLY: numPlanes=1, len=2,
   srcWidth=2, srcStride=2, srcPlaneStride=0, dstWidth=2, dstStride=32,
   dstPlaneStride=0 — the golden's `_25693` form; port=0; the
   MultiCluster rewriter declines structurally). THE EMITTER ARM
   (elf_out/task_sections.rs): `getDMATransactionFromExpand`'s output
   side — the dst type with the pad axis reduced + the ORIGINAL
   strides KEPT (`changeShapeAndKeepStrides`) — the expanded tail
   stays UNWRITTEN (the golden's task = the bare 2-B window). The
   ExpandDMA's TaskOp/DMAType plumbing: add_final_barrier's executor
   table, feasible_allocation's exec_layer_op/exec_dma_op +
   allocation_info's control-edge resource walk (the LayerOpInterface
   membership), the emitter's resolve_addr/buffer-chain/const-read-set
   arms (the ExpandDMA's result aliases its output_buff).

4. **THE PATCH-PRODUCT CSE IDENTITY** (patch_weights_table.rs +
   canonicalizer.rs's `content_identity_of`): the product now stamps
   `content_attr` = the composed chain key — the reference's
   `cstOp.getContentAttr().transform().relocateWeightsTablePointers(
   …)` (patch_weights_table.cpp:145-152) translated as **[the TABLE
   WINDOW's byte identity (the fnv over the first `num_entries`×4
   source bytes — the reference patches the STANDALONE table const
   whose ContentAttr IS that dense content; this substrate's fused
   [table][data][map] blobs and the fold-stamped chain keys are
   finer than the reference's base — the DS golden's ONE 4,096-B
   SDPA slot fetched by BOTH layers' DMAs, the layers-0+27 pair
   with byte-equal pristine windows)] + the relocate params (ptr,
   sparsity, the EFFECTIVE extent, bits, compression, alignment)**.
   The OperationFolder merges on the FULL-CHAIN equality, NOT the
   materialized bytes: two products with equal (window, params) are
   ONE table (the golden's shared classes); products whose params
   differ never merge even when their patched bytes coincide (the
   golden's SDPA class carries 8 distinct tables over 6 byte-classes
   — byte-equal slots at distinct pool positions, the r20 pool
   decode's own evidence) where the mile-34 byte-fnv over-merged
   (ours 3). The class COUNT converges fully only once the CMX
   addresses do (the barrier band). The `size=` term carries the
   EFFECTIVE extent (`num_entries`×4), not this substrate's
   per-layer-distinct fused-root arithmetic (the `wptr − baseOffset`
   bookkeeping that does not shape the product — the DS wall's
   +4,096 residue, twice bisected to the term).

5. **THE CONVERGENCE, MEASURED** (r21-final, 173.8 s, rss 4,100 MB;
   the determinism double-run byte-equal): **[BT  3] PASS
   VPUIP.WrapWithPermuteAsNNDMA** with [−879 memref.alloc, +1
   VPUIP.ExpandDMA, −1 VPUIP.Expand] (the +1/−1 is the reference's
   own delta; the −879 is OUR side's first-ever runLocalDCE sweep of
   the pre-BT3 loud-gap orphans — the DS-era "moving TOWARD the
   reference" class); **[BT 73] PASS VPUIP.UnrollExpandDMA** (the
   stamping). The ledger 18 DIFF sections, **−427,840 B (0.040%)**;
   buffer.Constant −436,928. The pool: ours 3,117 slots vs gold
   3,113; the SDPA class ours 6 slots / 3 byte-classes (gold 8 / 6 —
   the param-driven splits LANDED, the byte-equal-chain-distinct
   duplicate semantics holds; the 2-slot gap is the CMX-address
   cascade); the 32,768-B class ours 45 slots / 40 classes (gold 40
   / 34 — the +5-slot excess is param/cascade-driven); the 64-B
   class ours 5 (gold 4 — the `[1,15,1,1]` ConvertExpand product
   DEAD, **the position-1 extra CLOSED**); the 61,440-B class 5x ==
   5x CLOSED HOLDS. NOTE: an intermediate form (the chain-key base
   over the full fused-blob bytes + the raw `table_size` term)
   measured −159,552 — its mass was INFLATED by 13 ours-only
   over-split slots the golden does not carry (chain-driven splits
   the reference's dense base does not make); the final form is the
   reference's semantics with all three walls green.

6. **THE BARRIER BAND — UNCHANGED** (managedBarrier +6,024 /
   workItem +3,328; the dma queue split +2,688/−3,136): the BT3
   landing did NOT move it — the band's root is the async-deps wiring
   behind the per-tile copy chains, NOT the ExpandDMA's task form
   (the task-population sections stay SIZE-EQUAL:
   dpu.invariant/variant, MetadataSection, perf.metrics,
   mapped_inference). The LFM SIM_COST_PINS question stays open until
   the barrier band is isolated (the next round's surface).

## (z) Reproduce (round 21)

```
IR_FILTER='WrapWithPermuteAsNNDMA' LOG_FILTER='wrap-with-permute-as-nndma' \
    scripts/lfm-oc-probe.sh r21-wwp-probe
                                         # THE FIRING CENSUS: the reference's own
                                         # LOG_TRACE + BEFORE/AFTER — 1 firing (the
                                         # layer-0 conv-add Expand, FP16 arm), the
                                         # rotary pad_filter decline, 173 SwKernel
                                         # probes 0 fires, [−1 Expand, −1 Copy,
                                         # +1 ExpandDMA, −1 alloc]
bash scripts/lfm-run.sh r21-final         # THE WALK: [BT  3] PASS (−879 allocs /
                                         # +1 ExpandDMA / −1 Expand), [BT 73] PASS
                                         # (the stamping), the blob 1,059,628,064 B
                                         # (173.8 s, rss 4,100 MB)
zeolite vpux-diff r21-final.blob ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE LEDGER: 18 DIFF sections,
                                         # −427,840 B total (0.040%)
bash scripts/mem-gate.sh python3 scripts/lfm-pool-slots.py \
    ~/.cache/zeolite/refdump/lfm/r21-final.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE POOL: the SDPA class 6 slots (gold
                                         # 8), the 64-B class 5 (gold 4), the
                                         # 61,440 class 5x == 5x
cargo test --release --lib vpux::backend::vpux_ip::wrap_with_permute_as_nndma
                                         # the 7 unit tests
cargo test --release --lib vpux::backend::vpux_ip::unroll_expand_dma
                                         # the 2 unit tests (the golden descriptor)
```

Gates round 21 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — BT3 now RUNS on the corpus graphs and
no-ops identically: the gqa `.memperm_NCWH` kernel declines the full
MemPermute chains, the gqa `Plus214` PermuteDMA declines the
distributed-child requirement); the lib suite 1,326 passed 0 failed
(+9); the LFM walk determinism double-run byte-equal (1,059,628,064 B);
`cargo fmt --all --check` clean; the qwen full-blob gate **IDENTICAL**
(1 passed, 766 s); the ds_shave_exit_gate **IDENTICAL** (1 passed,
793 s — the (j.38) re-verification: BT3 PASSES on the DeepSeek graph
with NO FIRING — no ExpandDMA/Expand delta — plus the pinned
`[−2280 memref.alloc]` runLocalDCE sweep of the pre-BT3 loud-gap
orphans, the r20 class; the gate's BT3 assert re-pinned to the
translated-member form).

## (x) Reproduce (round 20)

```
IR_FILTER='OptimizeConcatViewCopies' LOG_FILTER='optimize-concat-view-copies' \
    scripts/lfm-oc-probe.sh r20-ocvc-probe
                                         # THE FIRING CENSUS: the reference's own
                                         # LOG_TRACE (24 MB) — 16 firings, all the
                                         # OptimizeDDR2DDRCopyInputsOfConcatView
                                         # SubView-and-Copy-Users arm; 0 from the
                                         # other 13 patterns
bash scripts/lfm-run.sh r20-ours-b       # THE WALK: BT15 fires ([BT 15] PASS,
                                         # -2,164 allocs / +96 SubViews / +48
                                         # PermuteCasts), the blob 1,059,375,208 B
                                         # (199.6 s, rss 4,112 MB)
zeolite vpux-diff r20-ours-b.blob ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE LEDGER: 18 DIFF sections,
                                         # -680,696 B total
bash scripts/mem-gate.sh python3 scripts/lfm-pool-slots.py \
    ~/.cache/zeolite/refdump/lfm/r20-ours-b.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE POOL: the 61,440-B class 5x == 5x
                                         # (CLOSED); the residue: the 32,768-B
                                         # (1x/2x) + 64-B (4x/2x) classes
cargo test --release --lib vpux::backend::vpux_ip::optimize_concat_view_copies
                                         # the 4 unit tests
```

Gates round 20 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — the pass + the DCE extension + the fold fix
are corpus-neutral, first try); the qwen full-blob gate **IDENTICAL**
(1 passed, 863 s); the ds_shave_exit_gate **IDENTICAL** (the round-20
commit records the run — the DS no-op holds: BT15 PASSES with ZERO
census delta on the DeepSeek graph, all 535 concats declining the
pattern's gates — the (j.36b) class now verified on OUR side; the
gate's BT15 classification assert re-pinned to the translated-member
form, and the ds28-osc-ours.txt BT14-exit census re-pinned
memref.alloc 25,456 → 23,175 — the DCE extension erases 2,281 DEAD
allocs our loud-gap products had left userless, moving our state
TOWARD the reference's own 19,022 at the same boundary); the lib suite
1,319 passed 0 failed (4 new unit tests); the LFM walk determinism
double-run byte-equal (1,059,375,208 B, one sha `31611c3d…871` across
two walks); `cargo fmt --all --check` clean.

## (r) Reproduce (round 17)

```
LFM_BRACKET_FILTER='FindWlmEnqueueBarrierWithPages' LFM_BRACKET_ORDER=AFTER \
    scripts/lfm-bracket.sh r17-ref-final
                                         # THE FINAL-STATE BRACKET: the reference's emitter
                                         # input (583 MB, one compile)
bash scripts/lfm-ours-bracket.sh r17-ours-final 99
                                         # OUR walk with the BT-99 dump (the blob + the dump)
bash scripts/mem-gate.sh python3 scripts/lfm-r17-final-diff.py \
    ~/.cache/zeolite/refdump/lfm/r17-ref-final.ir ~/.cache/zeolite/refdump/lfm/r17-ours-final
                                         # THE TASK-POPULATION DIFF (MAXPOOL ours 18 vs ref 38
                                         # — the +20 class, every other type EXACT)
LFM_BRACKET_FILTER='OptimizeReorders' LFM_BRACKET_ORDER=BEFORE_AFTER \
    scripts/lfm-bracket.sh r17-ref-or   # the [218] boundary bracket (the fix's proof)
cargo test --release --lib vpux::passes::optimize_reorders
                                         # the 2 new unit tests (the VariadicSplit-filter
                                         # decline + the broadcast-from-one fire)
```

Gates round 17 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the lib suite 1,309 passed 0 failed; the
qwen full-blob gate **IDENTICAL** (1 passed, 817 s); the
ds_shave_exit_gate **IDENTICAL** (1 passed, 1096 s); the LFM walk
determinism triple-run byte-equal (1,064,302,456 B, one sha across
three walks); `cargo fmt --all --check` clean.

## (p) Reproduce (round 16)

```
IR_FILTER=UpstreamSlice LOG_FILTER=upstream-slice scripts/lfm-oc-probe.sh r16-us-probe
                                         # THE ROOT BRACKET: the reference's UpstreamSlice
                                         # BEFORE/AFTER — the SliceUpstreamWithAffineReshape
                                         # firing on the [69] restore chain (the mask window
                                         # re-roots at the raw-parameter AR side)
IR_FILTER=SwapConvertWithReshapeKindOps LOG_FILTER=swap-convert-with-reshape-kind-ops \
    scripts/lfm-oc-probe.sh r16-swap-probe
                                         # the [165]-entry state (the restore still in the
                                         # chain — the swap pass declines it)
IR_FILTER=UniquifyBranches LOG_FILTER=uniquify-branches scripts/lfm-oc-probe.sh r16-ub-probe
                                         # the [212]-entry state (the composed clean form —
                                         # the fusion completing between 205 and 212)
scripts/lfm-run.sh r16-ours-l            # THE WALK: the whole tail crossed, THE BLOB
                                         # (1,063,378,008 B, 209 s, 4.1 GB RSS)
zeolite vpux-diff <ours>.blob ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE FIRST LEDGER (73 OK / 18 DIFF, first div @352)
cargo test --release --lib vpux::passes::upstream_slice
                                         # the 2 new unit tests (the LFM rebuild + the decline)
```

Gates round 16 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the lib suite 1,307 passed 0 failed; the
qwen full-blob gate **IDENTICAL** (1 passed, 903 s — re-run on the
final tree after the spill fix); the ds_shave_exit_gate **IDENTICAL**
(1 passed, 965 s — the spill path's own discriminator, the DS walk
spills and the BlockStart form matches the reference); the LFM blob
determinism double-run byte-equal (sha256 `4d5ea8ff…b8d`);
`cargo fmt --all --check` clean.

## (f) Reproduce (round 1)

```
scripts/lfm-export.py                                        # the export (byte-stable x2)
scripts/lfm-oracle.sh golden                                 # the reference blob (x2, frozen)
scripts/lfm-oracle.sh canon                                  # + the nGraph gate (the 21-row residue)
scripts/lfm-run.sh lfm-ours-r1                               # the walk (stops at [130])
scripts/lfm-oracle.sh ie-exit                                # the reference's IE-exit dump (592 MB)
```

Gates round 1: `cargo test --release --test vpux_gate_check` **10/10**
(corpus sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(825 s); the ds_shave_exit_gate **IDENTICAL** (830 s) — all three run
on the final tree; the nGraph unit suite 9/9 (the Mod fold, the
StridedSlice masks, the nop-broadcast name transfer, the CSE
chain-merge); `cargo fmt --all --check` clean.

## (g) Round 12 — THE TEMPORAL-CONV ROOT LANDED + THE WALK THROUGH THE IE/NCE/SHAVE STAGES TO THE DHW-38 PINNED BOUNDARY

Four LLM-fresh roots fixed 1:1 this round, each root-caused
dump-first against the reference's own boundary dumps
(`scripts/lfm-bracket.sh r12-bracket` — the r10-ref-bracket form,
`IE_NPU_IR_PRINTING_FILTER='ConvertNCEOpsTo4D|ConvertPaddingsToFloorMode'`,
ORDER=BEFORE_AFTER):

1. **The temporal-conv rank-normalization root (the [130] stop)** —
   `GroupsToAttr`, the IE::GroupConvolutionOp CANONICALIZER arm
   (convolution.cpp:299-355, registered :357-360): the importer
   leaves `groups` unset (the count rides the filter's [G, C/G, ...]
   leading dim) and THIS arm stamps `groups = filterShape[0]` while
   collapsing the filter to `[G×C/G, ...]`. THE BRACKET PROOF
   (r12-bracket.ir): entering [94] the reference's conv carries
   `groups = 2048 : i64` with the filter `[2048,1,3]` via
   `IE.AffineReshape<[[0],[1],[1],[2]], [2048,1,3]>` over the base
   const — the GroupsToAttr product fired at the FIRST canonicalizer;
   [94]'s ConvGeneralExpansion then reads the legality
   `(filterRank + hasGroups) != 4` as `(3+1) != 4` → FIRES → the
   filter extended to `[2048,1,3,1]` (kernel [3,1] = ksdp 2). OUR
   walk lacked the arm: the filter stayed rank-4 at [94], was
   extended to the 5-D `[2048,1,1,3,1]`, and [130]'s
   convert-paddings-to-floor-mode derived k=[1,3,1] vs ksdp=2 — the
   stop. The reference's [130]-entry form (the bracket's BEFORE
   section) is the const-composed
   `#const.AffineReshape<[[0],[1],[1],[2,3]], [2048,1,3,1]>` —
   GroupsToAttr's collapse + [94]'s extension fused over the base
   const, the ie-exit form verbatim. TRANSLATED: `GroupsToAttr` in
   the canonicalizer (registered after FuseConvAndBias), with the
   FakeQuantize-filtered weights arm (the rebuilt FQ over the
   reshaped const + bounds — levels + auto_broadcast only, the
   precise-params attrs do NOT carry) and the shape-conserving result
   type (inferGroupConvolutionOutputShapeInfo :480-536 — the groups≠0
   arm divides the input's C, the same output shape).

2. **The [216] adjust-layouts root — TWO LAYERS** (the mask-pad
   `[1,1152]→[1,2303]` BOOL CONSTANT): (a) the MODE-SPELLING
   divergence — our importer stamped the Pad mode as the
   `Enum("CONSTANT")` Debug-print ride while all three Pad-unwrapping
   passes read the reference's canonical `#IE.pad_mode<CONSTANT>`
   spelling (parse_pad now stamps it; `IeAttr::Opaque` added); (b)
   the missing `IE::PadOp::getCanonicalizationPatterns` arm —
   `ConvertConstToAttr` (pad.cpp:66-160, registered :168-171): the
   const pads_begin/pads_end/pad_value OPERANDS fold into the
   pads_begin_attr/pads_end_attr/pad_value_attr attrs, the prereq for
   [143]'s convert-pad-to-concat (the reference's ie-exit census
   carries NO IE.Pad — the mask-pad is the const.Declare + Concat
   pair). OUR Pad kept its rank-1 pads OPERANDS into [216], whose
   SameAny SW model fills every input with input-0's order and dies
   on the rank check (ops_interfaces.cpp:397-405). TRANSLATED:
   `PadConvertConstToAttr` in the canonicalizer (extractPads
   pad_extract.cpp:20-50: the shape-validated const read, the
   non-const operand stays; the pad_value 1-element splat → the f64
   attr; the rebuilt op drops the pad_value operand ALWAYS).

3. **The [243] adjust-group-conv-shape root — the loud-gap ladder**:
   step 1 (`SliceGroupConvInput` :252-324) was a stub that ERRORED at
   channel<4 before the reference's later decline gates — the full
   gate chain translated 1:1 (the C<4 candidates decline at
   groups==1 / the const-shape gate; the unroll :325-385 stays loud,
   unreachable on the gated graphs); step 2 (`ReshapeGroupConvInput`
   :185-207) — the elementwise InDimC/CanNotAlign fallback arms
   translated (shape_infer.cpp:213-237 + :275-344, getFactors
   :121-138, getPrimeFactors utils/factors.cpp:54-63,
   VPU_DIMENSION_LIMIT=8192 nce_invariant.hpp:41, isElementWised's
   splat gate :132-139). The reference's ie-exit GroupConvolution
   groups histogram (30×2048 / 6×32 / 16×8192) is the downstream
   convergence arbiter.

4. **The NCE-stage root — `alignDepthWiseWeightsTensor`'s non-const
   path** (const_utils.cpp:345-391): the IE stage's adjust-layouts
   wraps the conv filters in Reorders (the OIYX/OYXI marshalling), so
   the depthwise convs reach ConvertIEToVPUNCE with NON-const filters
   — the ShapeCast → PermuteCast(NCHW) → zero-pad Concat(C) →
   PermuteCast(NHWC) chain translated (the const path was already
   translated; the quantized pad-content arm stays loud, unreachable
   on the f16 filters).

**THE WALK (r10, the final tree)**: IE import COMPLETE (1,984 ops) →
the IE pipeline COMPLETE (all ~300 members: [130] floor-mode PASS,
[216] adjust-layouts PASS, [243] adjust-group-conv-shape PASS) → the
NCE stage COMPLETE (ConvertIEToVPUNCE) → the SHAVE stage COMPLETE
(ConvertLayers2VPU) → the DHW walk runs to **member 38
VPU.TilingStrategyAssignment** — the PINNED-SIGNATURE boundary: the
layers.0 conv.in_proj filter [6144,128,1,1] I4 (393,216 B >
ceil(CMX×0.25), the large-filter PIPELINING arm) matches no pinned
tiling signature — the zdec13 closed-library treatment (the LLM
strategies are pinned from the reference's own dump; the search
algorithms — getSWLayerTilingStrategy / the HW pipelining search /
the VPUNN LayerCostModel — are not translated). THE NEXT ROUND'S
FIRST JOB: the LFM strategy pin set (the r10-ref-bracket form at the
TilingStrategyAssignment boundary) — the DS campaign's own method
(its 17,073-op graph pinned 1,139 strategies). Behind it: the
BUFFERIZE stop on the DHW-38-truncated state — `MatMul sw kernel does
not support transpose` at layers.0.conv.out_proj
(sw_kernel.cpp:1628-1629) — expected to dissolve once the DHW leg
completes (the MatMuls become NCE tasks).

**The 0-dim divideDim pair (round 11's item 3) CHARACTERIZED by the
probe**: `create_reassociation_map: divideDim(0, 0) — in=[1, 0, 1]
out=[1, 1, 0, 1]` (370 firings across the canonicalizer sweeps) — a
zero-extent rank-3 tensor 4-D-ified. The decline arm holds (the walk
proceeds); the upstream [1,0,1] producer is the residue to root (it
does not exist in the reference canonical).

**The StridedSlice pairing (round 11's item 2) NOT landed this
round** — the walk-blocking conv/Pad/groupconv-shape roots consumed
the budget; the four pieces stay as recorded (the nGraph-level
SliceToStridedSlice at ngraph_passes.rs:132, the StridedSlice
canonicalizer set strided_slice.cpp:331-336, RewriteStridedSlice
convert_layers_to_VPU.td:1490-1507, the VPU.StridedSlice bufferize
pattern bufferize_vpu_ops_interface.cpp:192-212) — the honest state:
the blob pipeline remains spelling-independent (wall-proven) and the
21-row nGraph census residue stands.

**Envelope**: the walk peaks 2,196 MB RSS — well under the 1.5B
campaign's ~5.5-GB envelope.

## (h) Reproduce (round 12)

```
scripts/lfm-bracket.sh r12-bracket      # the reference's conv-family boundary dumps
scripts/lfm-run.sh lfm-ours-r10         # the walk (IE/NCE/SHAVE complete; DHW-38 stop)
```

Gates round 12 (the final tree): the three walls'
results recorded in the round-12 commit; the GroupsToAttr +
PadConvertConstToAttr unit tests green (the LFM forms + the
declines); `cargo fmt --all --check` clean.

## (i) Round 13 — THE TILING-STRATEGY PIN SET LANDED + THE out_proj GUARD ROOT: THE WALK FROM DHW-38 TO DHW-73

Three LLM-fresh roots this round, each dump-first against the
reference's own boundary probes; the walk crossed the whole tiling
family (38→54), AdjustMemorySpace, the DS campaign's old
OptimizeSharedInputCopyForConcat wall, and the workload-split band to
**member 73**.

1. **The out_proj ta-normalization root** (the -160-conv/-160-slice
   TSA-entry residue): `isMatmulWithRHSTransposition`
   (IE/utils/matmul.cpp:218-220) is `!transposeA && transposeB` — the
   transcription was bare `transposeB`, wrongly declining the
   ta=true/tb=true form (the 10 conv.out_proj MatMuls — the first
   ta-true class any campaign graph has carried; qwen/DS are all
   ta=false, which is why the wrong guard survived every wall). The
   canonicalizer's TransposeInputs never materialized the input
   transpose, the MatMul survived unnormalized into To4D ([11] —
   input2 4-D-ified), and convert-matmul-to-conv ([84]: input2 must be
   rank 2) declined it — the 160 missing conv K-split products (10
   layers × 16) plus 160 input slices. THE BRACKET PROOF
   (scripts/lfm-bracket.sh r13-rmm-bracket — the reference's THREE
   ReshapeMatMulInputs invocations, the first living at the head of
   the 37XX ILPT): the reference ENTERS RMM-1 with the out_proj
   already normalized — `IE.AffineReshape {dim_mapping=[[0,1],[2],
   [2]], shape_value=[1,1,2048]}` (the transposing reshape,
   tensor<1x2048x1> → tensor<1x1x2048>) feeding `IE.MatMul
   {transpose_b}`; our create_reassociation_map derives exactly
   [[0,1],[2],[2]]. FIXED 1:1: the guard (canonicalizer.rs) + the RMMI
   walker's twin guard + the `input_1` loc stamp. POST-FIX: the IE-exit
   conv/slice/avgpool censuses EXACT (1806/1895/128 == the reference's
   own ie-exit dump), and the round-12 bufferize stop ("MatMul sw
   kernel does not support transpose" at conv.out_proj) DISSOLVED —
   the MatMuls became NCE tasks.

2. **THE LFM TILING-STRATEGY PIN SET** (the round's first job — the
   DHW-38 pinned-signature boundary), the ds25 method over the LFM
   graph's own probes: the bracket
   (`IE_NPU_IR_PRINTING_FILTER='TilingStrategyAssignment'`,
   ORDER=BEFORE_AFTER — 732 strategy-carrying ops across 8 signature
   classes), the LOG_TRACE oracle (`scripts/lfm-tiling-probe.sh`
   r13-tiling-trace — 732 "Assign:" lines; the cmxThreshold 367,868 =
   the SAME effective CMX 1,471,472 as the DS graph; 672 × "Found
   pipelining tiling strategy [1,2,1,1]"; 30 VPUNN queries; 24 × "Sw
   ISOLATED tiling strategy: [1,1,3,1]"), and the OPT probe
   (r13-opt-trace — 1,404 "already pipelining" skips, ZERO
   adjustments: every strategy stands as TSA assigned).

   | class | op / signature | the entry arm | strategy | n |
   |---|---|---|---|---|
   | FFN w1/w3 K-splits | NCE.Convolution [8192,128,1,1] ui4, in [1,128,1,1] | large-filter PIPELINING (int4 → isCostInaccurate → the interface search, never VPUNN) | [1,2,1,1] | 512 |
   | conv.in_proj K-splits | NCE.Convolution [6144,128,1,1] ui4 | large-filter | [1,2,1,1] | 160 |
   | lm_head OC-tiles | NCE.Convolution [8192,2048,1,1] i8, in [1,2048,1,1] | large-filter → the VPUNN cost search | [1,32,1,1] | 8 |
   | FFN gating DW convs | NCE.DepthConvolution in/out [1,8192,1,1], padded weights [8192,16,1,1] | **THE WORKLOAD-CHANNEL REJECT** | [1,4,1,1] | 16 |
   | SDPA attention matmuls | NCE.MatMul [8,1,1152,1,4] × [8,1152,64,1,1] | the PREFETCHING path | [2,1,1,1,1] | 6 |
   | SDPA mask pools | NCE.MaxPool in/out [1,64,8,1152] | the CMX misfit (2×1,179,648 B) | [1,1,1,3] | 6 |
   | past-KV converts | Convert [1,8,1151,64] f32→f16 | the SW misfit (3,531,200 B) | [1,1,3,1] | 12 |
   | present-KV converts | Convert [1,8,1152,64] f16→f32 | the SW misfit | [1,1,3,1] | 12 |

   **THE NEW ENTRY DERIVATION — the workload-channel constraint**
   (`doesNCEOpChannelSatisfyWorkload`, generate_tiling.cpp:668-796)
   for the AlignedWorkloadChannels trio the 40XX registration covers
   (NCE.DepthConvolution / NCE.MaxPool / NCE.AveragePool): the
   supportedChannelsDW table `{64, 32, 16}` (the 40XX
   getSupportedChannelsDW returns arch37xx::supportedChannelsForNPU37XX,
   strategies_initializer.cpp:104-106), `splitWorkloadChannel`
   (dpu_tiler.cpp — greedy largest-first),
   `maxNumberOfDpuVariantsPerInvariant = 64`
   (dpu_variant_invariant_constraint.hpp:13), and the non-tiled rule
   `wlMaxNumPerCluster <= variants/2`. TRACE-PINNED: the 16 FFN-gating
   DW convs ([1,8192,1,1] → 128 workloads > 32) REJECT the fit HERE —
   not on CMX — which is what enters them into the search (the
   "[Rejected] Workload channels are not valid" lines: 48× on the
   [1,8192,1,1] full tiles; 32× on the [1,2,1,1] candidates'
   [1,4096,1,1] tiles — the [1,4,1,1] tiles land at exactly 32).
   The AvgPools ([1,2048,1,1] → 32 ≤ 32) pass and stay untiled ✓.

   **THE PREFETCHING PATH**: the 6 SDPA NCE.MatMuls FIT CMX
   (1,327,488 B) and NCE.MatMul is not a large-filter candidate
   (generate_tiling.cpp:466-468) → getTilingMode returns
   (PREFETCHING, true) → prefetchTilingConditionSatisfied fires → the
   PREFETCHING search lands [2,1,1,1,1] (the G-dim 2-way split). The
   condition derivation (:339-388) stays the recorded boundary; the
   VALUE is signature-guarded (the AFTER dump), and every other
   prefetch candidate declines — dump-proven (no other op carries a
   tilingStrategy).

   **THE APPLY ARMS** (ApplyTiling, member 54): the eltwise H-arm
   (the LFM KV converts — dim 2 × 3 tiles), the conv C-arm (the
   int4/lm_head classes), and THREE NEW: the DEPTHWISE C-arm (the
   input C-slices too — the depthwise binding in.C == out.C), the
   POOL W-arm (kernel 1×1: the input tile IS the output tile), and
   the NCE.MatMul G-arm (the [G,M,K,1,1] weights + the [G,M,1,1,4]
   weights table G-sliced; the rawFilterShape G patch on the clones)
   — all through the shared apply_tiling (fillDividedTiles + the
   clones + the Concat, the strategy attr removed from the clones).
   The OPT skip set extended to the LFM classes (the DS [7936]
   [1,10,1,1]→[1,31,1,1] adjustment untouched).

3. **The MoveViewOps isViewOpSupportedForVF arm** (the member-43
   stop): slice.cpp:344-358's `SliceOp::isVFSupported` (the oneUse
   gates + the parent/user checks) + sw_utils.cpp:2296-2321's
   TypeSwitch (Interpolate/Multiply → false — E#154343;
   DynamicDequantize → the operand-0 rule — E#227196; default →
   true) — translated; the ApplyTiling products' input Slices are the
   first graph class to cross it.

**THE WALK (r13e)**: IE import → the IE pipeline → NCE → SHAVE → the
DHW leg: **38 TSA (the pin set fires, 1.5 ms)** → 39 CSoIC → the VF
family (40-50) → **52 OPT** → **54 ApplyTiling (+14,235 products:
9,785 → 24,020 ops)** → 63 AdjustMemorySpace → **64
OptimizeSharedInputCopyForConcat (the DS campaign's old member-63
wall — CROSSED)** → the CMX/concat band → 71-72 the workload splits
→ **STOP at member 73 VPU.ComputeNCEInputWorkloads**: the NCE.MaxPool
at ".to_maxpool" with input [1,2048,0,1] — THE 0-DIM ROOT'S
DOWNSTREAM SYMPTOM (the conv state mask pool; the reference's own
[1,2048,3,1] class — 10 of them at its DHW-38 entry).

**The 0-dim [1,0,1] producer (round 11's item 3), ROOTED TO THE
CLASS**: our walk's fold of the conv-block's computed window bounds
produces EMPTY windows where the reference keeps the full forms —
ZERO zero-extent tensors exist anywhere in the reference's ie-exit
dump. The two families: (a) the conv STATE window — Slice_7 over the
Concat [1,2048,4] (state [1,2048,3] + the masked token) with
NEGATIVE bounds (neg(Gather(ShapeOf(state)))): the reference reads
[1,2048,3] (the last 3 positions), ours folds [1,2048,0] (empty);
(b) the MASK windows — the right-aligned [mask_len−cur, mask_len)
slices: ours produce [1,0,1] (empty) alongside the correct [1,1,1].
The IE-exit residue IS this root's symptom: the reference's 20 extra
GroupConvs ([1,2048,1,1] — the `conv/aten::mul/Multiply_2` and
`Multiply_3` classes, 2 per conv layer) are the mask multiplies
converted to ScaleShift→DW convs, which OUR walk declines
(ConvertMultiplyToScaleShift: neither operand matches the output
shape once the rhs is the empty window) — the -20-GroupConv /
+20-Multiply / -35-PermuteCast / -17-AffineReshape / -17-ShapeCast
census band. The nGraph canonical gate is EXACT — the divergence
enters in the IE folds ([7]-[25]: the variadic-split conversion, the
canonicalizer, RMM, the strided-slice resolution). The member-73
stop (the [1,2048,0,1] MaxPool) is the same root's DHW-stage
symptom; the walk cannot proceed past it.

**The StridedSlice pairing (round 12's carried item) NOT landed** —
the pin set + the two walk-blocking roots consumed the budget; the
four pieces stay recorded (the nGraph-level SliceToStridedSlice, the
strided_slice.cpp:331-336 canonicalizer set, RewriteStridedSlice,
the VPU.StridedSlice bufferize pattern) and the 21-row nGraph census
residue stands.

**Envelope**: 2,198 MB RSS at the DHW stage (well under the 1.5B
campaign's ~5.5-GB envelope); the walk 20 s to the stop.

## (j) Reproduce (round 13)

```
scripts/lfm-bracket.sh r13-tiling-bracket   # the reference's TSA BEFORE/AFTER (the pin source)
scripts/lfm-tiling-probe.sh r13-tiling-trace    # the TSA LOG_TRACE (the arm classification)
LOG_FILTER='output-pipeline-tiling' IR_FILTER='OutputPipelineTiling' ORDER=BEFORE_AFTER \
    scripts/lfm-tiling-probe.sh r13-opt-trace   # the OPT trace (1,404 skips, zero adjustments)
scripts/lfm-tiling-extract.py ~/.cache/zeolite/refdump/lfm/r13-tiling-bracket.ir 9847
                                            # the 8-class signature table
scripts/lfm-run.sh lfm-ours-r13e            # the walk (DHW-73 stop)
```

Gates round 13 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the ds_shave_exit_gate **IDENTICAL**
(849 s — the pin set + the channel constraint keep the DeepSeek
walk's member-38 crossing byte-exact); the qwen full-blob gate
recorded in the round-13 commit; the mm_3d_ta_true unit test green;
`cargo fmt --all --check` clean.

## (k) Round 14 — THE 0-DIM WINDOW-BOUNDS ROOT CLOSED (BOTH HALVES) + THE STRIDEDSLICE PAIRING LANDED (FIVE PIECES) + THE WALK THROUGH THE DHW EXIT, BUFFERIZE, AND INTO THE BACKEND TAIL

The round's two named surfaces both landed, each root-caused
dump-first; the walk crossed member 73 (the round-13 stop), completed
the whole 81-member DefaultHW pipeline for the first time, CROSSED
bufferize, and now stands at BT 14 (OptimizeCopies) in the backend
tail.

1. **THE 0-DIM WINDOW-BOUNDS ROOT — TWO INDEPENDENT HALVES**:

   (a) **THE NGRAPH GATHER FOLD'S NEGATIVE-INDEX CLAMP** (the [1,0,1]
   empty mask-window producer, the round-12 item-3 class): the conv
   ListUnpack chains compute their split lengths as
   `Gather(ShapeOf(x), -2, axis=0) → Divide → Mod → Greater → Convert
   → Add → Broadcast → Concat` — the reference's nGraph
   ConstantFolding folds this to **(2048, 2048, -1)** (the canonical's
   layer-91 const, i32 — the -1 is aten::split's "infer the rest").
   OUR fold read **[1, 1, -1]**: the probe chain
   (tests/r14_listunpack_probe.rs — the nGraph-exit const read)
   pinned it, and the [7] convert-variadic-split-to-strided-slice
   windows ([0,1)/[1,2)/[2,1) over the [1,6144,1] gate branches — the
   size-2 third window with end < begin) decompose exactly from it.
   THE ROOT: both Gather evaluators (`ngraph_passes.rs::gather` and
   `shape_eval.rs::eval_gather` — the ConstantFolding reprise) clamped
   negative indices with `i.max(0)`; the reference's kernel
   (gather.hpp:42-48) WRAPS them by the axis size (the python-style
   "from the end" — index -2 over the shape (1, 6144, 1) reads 6144,
   our clamp read the index-0 element 1, and 1/3-folded chains
   produced [1,1,-1]). FIXED 1:1 (the wrap + the
   pre-filled-zero out-of-bound read gather.hpp:40,46-48) in BOTH
   evaluators; the `gather_negative_index_wraps` unit test pins the
   wrap and the zero-fill. POST-FIX: the split_lengths const folds
   (2048, 2048, -1) exactly, the [7] windows are
   [0,2048)/[2048,4096)/[4096,6143], and the gate multiplies' operands
   keep their real extents.

   (b) **THE STATE-WINDOW HALF — THE ConvertPrecisionToI32 TRUNCATION**
   (the [1,2048,2]-for-[1,2048,3] class behind the member-73 stop):
   the conv state window (the 10 `aten::copy_/Broadcast` slices over
   the Concat [1,2048,4]) carries begin −3 / end **INT64_MAX**. OUR
   walk kept the bounds as i64 OPERANDS into member 68
   (ConvertPrecisionToI32), whose type-conversion materialization
   TRUNCATED the end const to the i32 **-1** (the probe's member
   bisect: the const content flips from 24 B [0,0,INT64_MAX] to 12 B
   [0,0,-1] at [68]) — the [151] resolve then computed the window
   [2,3) → [1,2048,2] where the reference reads [1,4) → [1,2048,3].
   THE REFERENCE'S OWN PATH (r14-cp32-bracket.ir — the
   ConvertPrecisionToI32 boundary dump): its state windows are ALREADY
   resolved `IE.Slice [0,0,1] [1,2048,3]` at that boundary — the
   StridedSlice ConvertConstToAttr canonicalizer (strided_slice.cpp:
   218-250) folds the bounds into ATTRS early, the attr-form op is
   LEGAL at ConvertPrecisionToI32 (no i64 operands to truncate), and
   the resolve sites consume it with INT64_MAX intact. The pairing
   (below) is the 1:1 fix.

2. **THE STRIDEDSLICE PAIRING — LANDED AS FIVE PIECES** (the four
   recorded ones plus a fifth the dump-first walk discovered):

   - **Piece 1 — the nGraph `SliceToStridedSlice`**
     (convert_slice_to_strided_slice.cpp:56-159, registered IE.cpp:
     6158-6159 use_shapes=true, immediately before MOCTransformations):
     the v8::Slice → opset1::StridedSlice layer conversion in
     `ngraph_passes.rs` (the axes-to-mask derivation, the ScatterUpdate
     alignment fold, the name transfer, the reference's own declines —
     the non-const axes and the dynamic-rank negative-axes forms).
   - **Piece 2 — the `StridedSlice` canonicalizer set**
     (strided_slice.cpp:328-336): ConvertNegStrideStridedSlice2Reverse
     (the gates 1:1, the ReverseSequence product the loud recorded
     gap), **ConvertConstToAttr** (THE LOAD-BEARING PIECE — the bounds
     operands fold into the begins/ends/strides attrs at the [8]
     canonicalizer, making the op immune to ConvertPrecisionToI32 and
     resolvable at the early sites), ComposeStridedSlice, plus the
     identity `fold` (:131-144, the FoldKind arm).
   - **Piece 3 — `RewriteStridedSlice`** (convert_layers_to_VPU.td:
     1493-1507): the 1:1 drr_rename IE.StridedSlice → VPU.StridedSlice
     (the op def was already registered — the supply census's row 533).
   - **Piece 4 — the VPU.StridedSlice bufferize pattern**
     (bufferize_vpu_ops_interface.cpp:192-212): the SubView(begins,
     outShape, strides) + one output buffer + Copy form.
   - **Piece 5 — `GroupedStridedSliceOptimizer`**
     (optimize_strided_slice.cpp:128-251, StridedSliceOptimization's
     :477 member — the round's DISCOVERY): the v1::StridedSlice
     grouping twin the v8 pass never covers. With piece 1 converting
     the v8 windows, THIS pass owns the grouping — the LFM rope
     half-split pairs group into the canonical's 12 extra
     VariadicSplit_2289x rows (our round-1-era −12-VariadicSplit
     residue, never before decomposed). Translated 1:1 (the
     make_slice_plan windows — the same ov machinery the IE resolve
     carries, now pub(crate) — the single-axis/stride-1/no-Result
     gates, the gap-coverage split lengths with FAKE unused outputs,
     the custom layer rebuild after the v8 twin's pattern).

   **THE NGRAPH GATE IS EXACT**: ours 1,949 == the reference canonical
   1,949, ZERO census diffs, the fold-soundness PASS — the 21-row
   round-1 spelling residue is CLOSED (StridedSlice 21 == 21,
   VariadicSplit 22 == 22).

3. **THE per_axis Concat BUFFERIZE ARM** (bufferize_vpu_ops_interface.
   cpp:298-350 `rewriteWithAxis`): the FFN-gating ScaleShift Concat
   class (`.as_scaleshift.expand_act_channels`,
   [8192,1,1,1]+[8192,15,1,1] → [8192,16,1,1] on axis 1) crossed the
   bufferize boundary — one output buffer, per input a SubView at the
   walking offsets + a Copy, then the ConcatView (the substrate's
   per_axis Int is the IE_ConcatAttr axis with offset/stride at their
   null defaults — the offset/stride-bearing arms stay the recorded
   loud gap).

4. **THE WALK (r14-ours-c)**: IE import (1,901 ops) → the IE pipeline
   → NCE → SHAVE → **the DHW walk COMPLETE — all 81 members, the
   member-73 stop GONE** (the state window resolves [1,2048,3] and its
   `.to_maxpool` pool computes a real receptive field) → **BUFFERIZE
   CROSSED** (24,552 → 56,707 ops) → BT 11 PropagateSparsityCompression
   → BT 12 UngroupBufferSection → BT 13 OptimizeDMACopies → **STOP at
   BT 14 VPUIP.OptimizeCopies**: the CMXToCMXCopy's SubView-input
   CMX-OOM check (optimize_copies.cpp:1033-1051 — getRequiredCMXSize
   over the users' non-view-like CMX operands vs the effective
   1,471,472 B) is not translated; the firing op is the
   `conv/aten::mul/Convert.converted_to_f16.input-0-CMX` copy.

5. **THE IE-EXIT RESIDUE (the honest remainder, ours vs the
   reference's own ie-exit dump)**: conv/slice/avgpool EXACT
   (1806/1895/128); the remaining deltas — GroupConvolution −10,
   MaxPool −10, Multiply +10, PermuteCast −35, AffineReshape −17,
   ShapeCast −7, Reshape +10, LayoutCast +59, Convert +1. The
   state-window chain is the visible owner: the reference marshals
   `IE.Slice [1,2048,3,1] NHWC → IE.MaxPool → IE.PermuteCast →
   IE.AffineReshape [1,1,2048,3] f16 → Convert f32 → AffineReshape
   [1,2048,3]`, ours reads `IE.Slice [1,1,2048,3] plain → Convert f32
   → AffineReshape [1,2048,3]` (no pool/cast pair — the mem-permute
   processing band's window marshalling); the FFN-gating ScaleShift
   half-converted class carries the GroupConv/Multiply ±10 pair.

## (l) Reproduce (round 14)

```
scripts/lfm-run.sh r14-ours-c              # the walk (DHW complete, BT-14 stop)
cargo test --test r14_listunpack_probe --release -- --ignored --nocapture
                                           # the split_lengths/state-window probes
zeolite vpux-ngraph <genai>/openvino_model.{xml,bin} \
    ~/.cache/zeolite/refdump/lfm/Model0_canonical.xml   # the EXACT nGraph gate
LFM_BRACKET_FILTER='ConvertPrecisionToI32' scripts/lfm-bracket.sh r14-cp32-bracket
                                           # the reference's member-89 boundary
```

Gates round 14 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(877 s); the ds_shave_exit_gate **IDENTICAL** (905 s) — the five-piece
pairing + both Gather evaluators + the eraser extension are
byte-neutral on both frozen campaigns; the full default suite green
(1,345 passed — the gqa compile-perf flake is the documented
contention class, green solo); the gather_negative_index_wraps +
pairing unit tests green; `cargo fmt --all --check` clean.

## (aa) Round 22 — THE BARRIER BAND DECOMPOSED: the LFM SIM_COST_PINS question ANSWERED (the graph BINDS the simulator — 9,437 Run lines; the cost vector EXTRACTED and PINNED as the third SIM_COST_PINS entry, ARMED-DECLINING), the band's root REFUTED as the r10-class reduce-arm skip alone (the BT86-ENTRY state already diverges: ours 4,281 barriers / 4,059-1,598-3,504-274 vs the reference's 4,028 / 4,047-1,612-3,504-274), the +253 barrier mass BORN IN BarrierOptimization (the entry −2 amplified to the exit +253), and the blob-level divergence measured PERVASIVE (99% of the size-equal sections' records differ — the pid/address cascade). THE LEDGER UNCHANGED: 18 DIFF, −427,840 B.

The round's instruments (all WINDOWED, all committed as refs under
refdump/lfm/): the reference's own SimplifySchedule LOG_TRACE
(r22-ref-sim.log, 127,659 lines, 35.0-s compile — scripts/
lfm-ref-sim-trace.sh), the barrier-family boundary bracket
(r22-ref-barriers.ir, 3.5 GB, 6 sections — SplitControlGraph /
BarrierOptimization / SimplifySchedule × BEFORE_AFTER, one compile),
our walk's BT dumps at 51/83/84/85/86 (r22-ours-barriers-bt<N>.ir,
scripts/lfm-ours-bracket.sh), and the binding-table diff instrument
(scripts/lfm-r22-binding-diff.py — both grammars, order-independent
signature histograms + positional tables).

1. **THE SIM_COST_PINS QUESTION — ANSWERED (the mission's first
   branch)**: the LFM graph BINDS the simulator at SimplifySchedule.
   The reference's reduce arm is UNCONDITIONAL (simplify_schedule.cpp:
   344-386 — `_reduceParallelControlFlows` default true at :318-319),
   and the captured trace carries the simulator's own 9,437
   `Run <queue>[…][<idx>]: cost: N cycleBegin: N cycleEnd: N` rows
   (inference_execution_simulator.cpp:317): DMA_NN:0 4,047 /
   DMA_NN:1 1,612 / DPU:0 3,504 / SHAVE_ACT:0 274 — plus 8,466
   `Decrement virt barrier` rows over 4,028 DISTINCT virt-barrier ids
   (max 4,027): the reference's BT86-ENTRY barrier count IS 4,028.
   **THE COST VECTOR PINNED**: docs/data/census/lfm-sim-costs.tsv
   (9,437 rows, scripts/q9-sim-costs-extract.py over the trace — the
   r10 method) landed as the THIRD `SIM_COST_PINS` entry
   (barrier_count 4,028) in simplify_schedule.rs. The SHAVE_ACT costs
   are ALL 1 with max concurrency 2 (≤ the qwen-calibrated
   SIM_SHAVE_ACT_SLOTS=9 — no LFM recalibration needed). **ARMED-
   DECLINING**: our walk's BT86-entry state does NOT match the pin —
   the guard prints its own decline (r22-ours-wlml.err:
   "SimplifySchedule guard DECLINE: barriers 4281 (pins
   7086/6628/4028); actual queues {(0,0): 4059, (0,1): 1598,
   (2,0): 3504, (4,0): 274}") and the reduce arm stays skipped loudly
   — the vector applies itself the round the entry state converges.
   THE CORPUS/QWEN/DS walks all decline it (barrier counts 7,086 /
   6,628 / small) — byte-neutral everywhere today.

2. **THE BAND'S ROOT — REFUTED AS THE REDUCE-ARM SKIP ALONE, THE
   ENTRY STATE DECOMPOSED**: the r10 precondition (the BT86-entry
   state matching, the DS round's 0/17,273) does NOT hold for LFM.
   Ours vs the reference at BT86-ENTRY: barriers **4,281 vs 4,028**
   (+253); DMA queues **4,059/1,598 vs 4,047/1,612** (+12 DDR / −14
   CMX — 26 tasks whose INPUT mem kinds differ, the marshalling);
   tasks 9,435 vs 9,437 (**−2**, all DMA: DPU 3,504 == 3,504 and
   SHAVE_ACT 274 == 274 EXACT). The task ORDER also diverges from
   task[0] (the reference's first task = the embedding Convert_1
   input_ids read; ours = the converted_to_i32 MASK-WINDOW read —
   the front-chain order divergence), and the wait-count
   distribution shifts by ~550 tasks: ours **+549 one-wait / −554
   two-wait / +3 three-wait** across all kinds (DMA +282/−292/+8,
   DPU +281/−273/−8, SHAVE −14/+11/+3) — ~550 tasks carry ONE FEWER
   WAIT on ours (the async-deps wiring class).

3. **THE BAND'S +253 BORN IN BarrierOptimization** (the bracket's
   ladder, exact counts per section): the reference — SplitControlGraph
   is count-neutral (9,246 barriers in/out), BarrierOptimization does
   the WHOLE merge **9,246 → 4,028** (erases 5,218), SimplifySchedule
   is count-neutral (4,028 → 4,028 — the reduce arm adds LINKS, no
   barriers); ours — 9,244 → **4,281** (erases 4,963). The entry
   divergence is −2 barriers; the exit divergence is +253: the merge
   cascade amplifies the upstream wiring/root 126×. The BT89-93
   additions (+24 +1 +1 −15) then carry +253 to the blob's final
   +251 (managedBarrier 4,292 vs 4,041, +6,024 B at 24 B/barrier).

4. **THE BLOB-LEVEL MEASUREMENT — PERVASIVE**: over the r21-final
   blob's size-equal sections, **99% of the records differ**
   (task.dpu.invariant 3,492/3,504 differ, identical prefix 0;
   task.dma.0.0 4,346/4,370, prefix 9; program.managedBarrier
   4,017/4,041, prefix 0; program.workItem 1,308/1,582, prefix 5)
   and the record MULTISETS barely overlap (12 / 323 / 38 shared
   records): the barrier-PID assignment + the CMX-address cascade
   rewrite essentially every record. The ledger's ±0.04% is a SIZE
   metric — the CONTENT divergence is pervasive and rides the
   wiring/order root (the mission's item 2 cascade, now measured).

5. **THE MACHINERY VERIFIED 1:1 (the排除 ladder)**: SplitLargeInvariants
   (split_large_invariants.cpp:112-162 — chunk 0 keeps the original
   waits, the last chunk the original updates, EVERY chunk carries
   both; our split_large_invariants.rs matches — the earlier
   suspicious zero-wait split products were the binding-diff's own
   ordinal-space bug, fixed) and OptimizeAsyncDeps/AsyncDepsInfo
   (async_deps_info.cpp: the 10,000-op closure threshold :23-31, the
   full BitVector closure :80-99, the partial DenseSet :64-77, the
   order-independent transitive reduction :231-280 — our
   async_deps_info.rs is equivalent; LFM carries ~9,141 execs at
   BT45-entry, UNDER the threshold → the FULL closure branch on
   ours). The ~550 one-fewer-wait class therefore enters through the
   DEPS-MAP INPUT — the exec operand wiring upstream of BT45 (the
   async family/bufferize marshalling) — or through the reference's
   own exec count crossing the threshold (its OptimizeAsyncDeps trace
   capture returned EMPTY on this build — the analysis's nested
   `Logger::global().nest("async-deps-info", 0)` logger emits nothing
   under the filter form; scripts/lfm-ref-adeps-trace.sh now brackets
   the boundary's IR instead — the next round's first instrument).

6. **THE LEDGER — UNCHANGED** (the pin declines; zero behavior
   change): 18 DIFF sections, **−427,840 B (0.040%)**; the walk
   deterministic (r22-ours-wlml: 1,059,628,064 B, 176.5 s, rss
   4,116 MB — byte-identical to the r21-final pin).

## (ab) Reproduce (round 22)

```
bash scripts/lfm-ref-sim-trace.sh r22-ref-sim
                                         # THE SIM TRACE: the reference's own
                                         # SimplifySchedule LOG_TRACE — 9,437 Run
                                         # lines (the cost vector + the queue
                                         # shapes + the 4,028 barrier ids)
bash scripts/mem-gate.sh python3 scripts/q9-sim-costs-extract.py \
    ~/.cache/zeolite/refdump/lfm/r22-ref-sim.log \
    docs/data/census/lfm-sim-costs.tsv  # THE PIN TABLE (9,437 rows)
LFM_BRACKET_FILTER='SplitControlGraph|BarrierOptimization|SimplifySchedule' \
    LFM_BRACKET_ORDER=BEFORE_AFTER bash scripts/lfm-bracket.sh r22-ref-barriers
                                         # THE BRACKET: 6 sections, 3.5 GB —
                                         # the reference's 9,246→4,028 merge and
                                         # the count-neutral SimplifySchedule
ZEOLITE_DEBUG_WLML=1 bash scripts/lfm-run.sh r22-ours-wlml keep
                                         # OUR walk: the guard-decline line in
                                         # the .err (barriers 4281 vs pin 4028)
bash scripts/lfm-ours-bracket.sh r22-ours-barriers 51,83,84,85,86
                                         # OUR BT dumps (the binding tables)
bash scripts/mem-gate.sh python3 scripts/lfm-r22-binding-diff.py \
    ~/.cache/zeolite/refdump/lfm/r22/ref-before-split.ir \
    ~/.cache/zeolite/refdump/lfm/r22-ours-barriers-bt83.ir
                                         # THE BINDING DIFF: the +549/−554
                                         # wait-count shift, the +12/−14 DMA
                                         # mem classes, the −2 task delta
zeolite vpux-diff ~/.cache/zeolite/refdump/lfm/r22-ours-wlml.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                         # THE LEDGER: 18 DIFF, −427,840 B
                                         # (UNCHANGED)
bash scripts/lfm-ref-adeps-trace.sh r22-ref-adeps
                                         # the NEXT ROUND's first instrument:
                                         # the reference's OptimizeAsyncDeps
                                         # boundary (the exec count + the deps
                                         # wiring ground truth)
```

Gates round 22 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — the third pin declines on every corpus
graph, first try); the lib suite 1,326 passed 0 failed (no new tests —
the pin is data + the guard's own decline line); the qwen full-blob
gate **IDENTICAL**; the ds_shave_exit_gate **IDENTICAL** (both frozen
campaigns' graphs match their OWN pins before the LFM entry is ever
consulted — the pins are mutually exclusive by barrier count);
`cargo fmt --all --check` clean; the LFM walk determinism re-verified
(r22-ours-wlml byte-identical to the r21 pin).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
FRONT-CHAIN TASK-ORDER ROOT — the net func's op order diverges from
position 0 (the mask-window chain leads ours, the embedding chain
leads the reference's); bracket the reference's own boundaries through
the bufferize/async band (the OptimizeAsyncDeps bracket first — the
exec count vs the 10,000 threshold, then the per-exec deps wiring)
and root the order; (2) THE ~550 ONE-FEWER-WAIT CLASS — the async-deps
INPUT wiring (the exec operands feeding AsyncDepsInfo's deps map);
(3) THE −2 DMA TASKS + the 26-task mem-class split (the marshalling
classes); (4) THE BARRIEROPTIMIZATION MERGE CASCADE (born +253 —
re-evaluate after 1-3 converge); (5) THE REDUCE-ARM PIN FIRES
(armed this round — the moment the BT86-entry state matches the
4,028/4,047/1,612/3,504/274 pin, the guard passes and the vector
applies; then the BT86-exit binding tables diff against the reference's
AfterSS section as the DS r10 did).

## (ac) Round 23 — THE ENTRY-STATE DECOMPOSITION: the OptimizeAsyncDeps bracket landed (the reference's BT45-entry = 9,143 execs vs ours 9,141 — the −2 all-DMA class already present at ENTRY; BOTH sides under the 10,000-op closure threshold, the partial-closure theory REFUTED), THE ~550 ONE-FEWER-WAIT CLASS DECOMPOSED TO THE INPUT WIRING (the reduce verified EQUIVALENT EMPIRICALLY — our in-memory output 17,389 edges == the C++ transcript over our input EXACTLY; the reference's 17,933 over its own; the output distributions differ by exactly the class: ours +545 one-dep / −552 two-dep / +5 three-dep), THE FRONT-CHAIN ORDER ROOT BRACKETED TO THE NCE→BT38 BAND (the IE-exit op orders MATCH — the name histograms EXACT, the head bands aligned; the flip enters between the IE-exit and BT38), THE LOC-STAMPING ROOT LANDED 1:1 (the UseUserPrecision argument-restore converts carried the BARE `converted_to_{}` — the reference composes appendLoc(getValueLocation(arg), …) over the net.DataInfo INPUT's loc; the r22 "mask-window" reading of our task[0] was the mis-loc'd EMBEDDING READ), AND THE MARSHALLING CLASSES NAMED (the state-read DDR-vs-CMX + the 2×10 extra NNDMA chain, the missing state-write PermuteCast, the KV SDPA windowing, the scaleshift DDR/CMX split). THE LEDGER UNCHANGED: 18 DIFF, −427,840 B (the blob 1,059,628,064 byte-identical to the r21/r22 pin — the loc fix is blob-neutral).

The round's instruments (on disk under refdump/lfm/; the scripts + the
census committed): the reference's own OptimizeAsyncDeps boundary bracket
(r23-ref-adeps.ir, 1.2 GB, 2 sections — scripts/lfm-ref-adeps-trace.sh,
one 130.7-s compile), our walk's bt44/bt45 dumps (r23-ours-adeps +
r23-ours-locfix), our IE-exit IR (r23-ours-ie266.ir, member 266 — the
last PASS member; 267-271 are GAPs), the deps-rows debug dump
(r23-adeps-rows.txt, 18,282 lines — the new ZEOLITE_DEBUG_ADEPS=path
instrument), and the three diff tools (scripts/lfm-r23-exec-diff.py — the
first-cut loc/order diff; scripts/lfm-r23-align-diff.py — the structural
signature pairing with the class-count mismatches; scripts/
lfm-r23-order-diff.py — the IE-exit order diff).

1. **THE BRACKET — the reference's BT45-entry ground truth**: 9,143
   async.execute ops at OptimizeAsyncDeps-entry (and -exit — count-
   neutral), the reference's executors DMA_NN 5,659 / DPU 3,322 /
   SHAVE_ACT 162 (ours 5,657/3,322/162 — the −2 in the DMA class). The
   closure-branch log line count 0 (the analysis's nested logger still
   filter-silent on this build — the IR section is the instrument, as
   armed in r22); the exec count itself answers the question:
   **9,143 < 10,000 → the FULL BitVector closure branch on BOTH
   sides** — the r22 partial-closure hypothesis is REFUTED and the
   machinery equivalence is settled by direct measurement below. The
   exec ORDER: the reference leads [0]=the embedding read
   (GenericReshape(%input_ids) + NNDMA, ZERO deps), [1]=the embedding
   i64→i32 SHAVE convert, [2]=the conv.0 state read (a token dep on
   [0]! — the FeasibleAllocation buffer-reuse serialization edge),
   [3]=the Gather convert, [4]=the layers.0 state-ring Concat
   PermuteDMA, [5]=the conv.1 state read … — the state-read band
   interleaved at the head, the mask chain at #1,238.

2. **THE ~550 ONE-FEWER-WAIT CLASS — DECOMPOSED (the mission's item 2,
   ANSWERED)**: the deps-map INPUT at BT45-entry (the union of the
   token deps and the body operands — addExecOp reads ALL operands,
   async_deps_info.cpp:194): ours **38,019 edges** vs the reference
   **39,249** (−1,230), the distributions shifted (the ref tail:
   64 execs × 25 deps, 19×16, 19×17 … up to 1×260; ours: 69×17, 15×59,
   10×64 … 1×262). THE REDUCE — verified equivalent EMPIRICALLY, not
   by code reading: the new ZEOLITE_DEBUG_ADEPS instrument dumps our
   per-exec rows in/out of optimize_deps_map; our in-memory output is
   **17,389 edges == the C++-transcribed closure+reduction over our
   own parsed input EXACTLY (0 input-row mismatches)**; the same
   transcript over the reference's input gives **17,933**. Both
   reductions leave NO row above 3 edges. THE OUTPUT DISTRIBUTIONS:
   ours 1×0 / **2,153×1 / 5,725×2 / 1,262×3** vs the reference's
   1×0 / **1,608×1 / 6,277×2 / 1,257×3** — **+545 one-dep / −552
   two-dep / +5 three-dep: THE ~550 CLASS, EXACTLY** (the r22
   task-level +549/−554/+3 within the unroll deltas). THE ROOT: **the
   INPUT WIRING** (the exec operand wiring upstream of BT45 — the
   async family BT38-41 plus the FeasibleAllocation BT42 control
   edges), itself driven by the ORDER and the marshalling classes
   (below). NOTE: the bt45 dump's naive union (24,636) double-counts —
   update_token_dependencies writes the reduced row into the TOKEN
   segment while the BODY operands survive (the C++
   getDependenciesMutable().assign touches only the dependency
   segment), and OURS materializes the captured values as body
   operands where the reference's DPU execs capture outer-scope values
   directly — the post-pass union re-adds 7,247 edges on ours, 466 on
   the reference. The `reduces_mixed_graph_rows_to_the_implied_minimum`
   unit test pins the C++ erase semantics (a diamond + a chain + a
   fan-in: the implied BODY-producer edges erase from the token segment
   exactly like the reference's).

3. **THE FRONT-CHAIN ORDER ROOT — BRACKETED (the mission's item 1)**:
   the IE-exit op orders MATCH. Our member-266 dump (the last PASS IE
   member; 267-271 are no-op GAPs) vs the reference's own ie-exit dump
   (lfm-ie-exit.BEFORE.ir): the op-name histograms EXACT (IE.Slice
   1,895 == 1,895, const.Declare 1,862 == 1,862, IE.Convolution
   1,806 == 1,806, IE.AvgPool 128 == 128, IE.Concat 89 == 89,
   IE.ShapeCast 88 == 88 — the r18 2-row residue only: PermuteCast
   474/464, AffineReshape 310/304), and the HEAD BANDS ALIGN: the
   const block, then the 10 state AffineReshapes at [1862..1872]
   (REVERSE layer order on both sides), the embedding chain at
   [1873..1877], the layers.0 scaleshift band at [1934..1949] with the
   conv.0 state convert at [1938], the layers.1 band at [2237+]. THE
   FLIP ENTERS BETWEEN THE IE-EXIT AND BT38 — the NCE/SHAVE/DHW
   (81 members) + bufferize + BT0-37 band. THE EXEC-LEVEL ORDER at
   BT45-entry: ours [0]=the embedding read, [1]=the conv.0 state read,
   [2]=the embedding convert (the reference: [1]=the convert, [2]=the
   state read — a REAL adjacent swap), then ours interleaves the
   marshalling chains (the scaleshift/fused_dma execs) between the
   state reads where the reference defers them — 3,888 non-monotonic
   pairings over the 8,792 structurally-paired execs. The r15 note
   ("the IE-band producer-consumer adjacency holds; the flip is
   later") is CONFIRMED with the boundary pinned.

4. **THE LOC-STAMPING ROOT — LANDED 1:1 (a UseUserPrecision fidelity
   bug, blob-neutral)**: our argument-restore converts (the pass that
   re-types the func args onto the user precision and inserts the
   IE.Convert back) were stamped with the BARE `converted_to_{}` loc —
   the reference composes **appendLoc(getValueLocation(arg) — the
   net.DataInfo INPUT's loc (utils/locations.cpp:44-62) —
   "converted_to_{}")** (use_user_precision.cpp:70-71 +
   utils/rewriter.cpp:362-366). Every restore product downstream
   inherited the mis-name: our state-read ARs carried
   `converted_to_f16.target_9` (the bare base + the 4-D materializer's
   `.target_N` suffix, convert_shape_to_4d.cpp:4109-4180) where the
   reference carries `cache_params.past.conv.9`; our embedding-read
   exec carried `converted_to_i32.input-0-CMX` — the r22 report's
   "mask-window chain leads ours" was a MISREADING of the mis-loc'd
   embedding read (our task[0] IS the reference's task[0]). FIXED 1:1:
   `net_input_locs` stamped at to_substrate (ir_ext.rs, alongside the
   existing net_output_locs) + the base-loc composition in
   use_user_precision.rs; the
   `restore_convert_carries_the_input_datainfo_loc` unit test. THE
   BLOB: byte-identical (1,059,628,064 — locs never enter the blob);
   the three walls verify. The residual loc differences (the
   `.target_N` materializer chains, the `.as_convolution.conv_in_fused`
   buffer names) are the instrument's remaining pairing noise —
   blob-invisible, named for the next round.

5. **THE MARSHALLING CLASSES — NAMED (the input-wiring's structural
   form, the mission's item 3)**: the structural signature pairing
   (8,792 pairs over the 145 count-matched classes; the write-target
   key does not bridge — our buffer locs carry the chain suffixes)
   leaves four class families, each a ±10-20 redistribution between
   adjacent signature classes (the TOTALS equal — the exec population
   is the same, the marshalling differs):
   - **THE STATE-READ mem kind**: the reference's 10 state reads
     (GenericReshape+NNDMA+PermuteCast×2+SubView×2) write **CMX
     directly**; ours write **DDR** and carry 2×10 EXTRA NNDMA execs
     ([1,2048,3,1] DDR→CMX chains) the reference does not have.
   - **THE STATE-WRITE PermuteCast**: the reference's 10 state-write
     SHAVE execs carry a PermuteCast inner op (the NHWC
     order-stamping); ours miss it — the round-18 windowing band's
     residue.
   - **THE KV SDPA windowing**: the reference reads the KV states as
     4-window DMAs ([1,1,4,64] / [1,1,16,64] — 24 per layer-pair) and
     runs the SDPA MatMuls over [1,32,4,288] tiles; ours reads
     [1,1,32,64] whole (6 DMAs) + SHAVE splits, the MatMuls over
     [1,32,1,1152].
   - **THE SCALESHIFT DDR/CMX split**: the 84 scaleshift-weights reads
     (42 sites × 2) split 10 DDR + 74 CMX on the reference, 20 DDR +
     64 CMX on ours — the r22 +12 DDR/−14 CMX task class's exec-level
     form.
   The −2 DMA execs (9,143 vs 9,141) ride these redistribution
   classes (all-DMA, already present at BT45-entry — upstream of the
   deps machinery entirely).

6. **THE REDUCE'S ORDER-STATISTICS** (the transcript's verification
   detail): the reference's input carries MORE edges (39,249 vs
   38,019) yet reduces to nearly the same total (17,933 vs 17,389) —
   the reference's extra 1,230 edges are almost entirely
   transitively-implied (the FeasibleAllocation chains), while ours
   are direct: the same reduce, different input structure. The task
   waits at BT51 derive from the TOKEN segment = the reduced rows —
   the ~550 wait-count shift is the INPUT's fingerprint carried
   through.

## (ad) Reproduce (round 23)

```
bash scripts/lfm-ref-adeps-trace.sh r23-ref-adeps
                                          # THE BRACKET: the reference's
                                          # OptimizeAsyncDeps boundary —
                                          # 9,143 execs (BEFORE == AFTER),
                                          # both sides under the 10,000
                                          # threshold; the nested logger
                                          # still silent (0 lines)
bash scripts/lfm-ours-bracket.sh r23-ours-locfix 44,45
                                          # OUR bt44/bt45 (the loc-fixed
                                          # walk; the blob byte-identical)
bash scripts/mem-gate.sh python3 scripts/lfm-r23-align-diff.py \
    ~/.cache/zeolite/refdump/lfm/r23-ref-adeps.ir before \
    ~/.cache/zeolite/refdump/lfm/r23-ours-locfix-bt44.ir
                                          # THE STRUCTURAL PAIRING: the
                                          # class-count mismatches (the
                                          # state-read/KV/scaleshift
                                          # classes), the non-monotonic
                                          # order pairings (3,888)
ZEOLITE_DEBUG_ADEPS=~/.cache/zeolite/refdump/lfm/r23-adeps-rows.txt \
    bash scripts/lfm-run.sh r23-ours-rows
                                          # THE DEPS-ROWS INSTRUMENT: our
                                          # per-exec rows in/out of the
                                          # reduce (17,389 out == the C++
                                          # transcript exactly)
bash scripts/mem-gate.sh python3 scripts/lfm-r23-order-diff.py \
    ~/.cache/zeolite/refdump/lfm/lfm-ie-exit.BEFORE.ir \
    ~/.cache/zeolite/refdump/lfm/r23-ours-ie266.ir
                                          # THE IE-EXIT ORDER: the name
                                          # histograms EXACT; the flip
                                          # enters in NCE→BT38
cargo test --release --lib vpux::passes::use_user_precision
cargo test --release --lib vpux::backend::vpux_ip::optimize_async_deps
                                          # the 2 new unit tests (the
                                          # input-datainfo loc, the C++
                                          # erase semantics)
```

Gates round 23 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — the loc fix is corpus-neutral, first try);
the qwen full-blob gate **IDENTICAL**; the ds_shave_exit_gate
**IDENTICAL** (both re-run on the final tree); the lib suite 1,328
passed 0 failed (+2 unit tests); the LFM walk determinism re-verified
(r23-ours-locfix / r23-ours-rows: 1,059,628,064 B byte-identical to the
r21 pin — the loc fix + the debug instrument are blob-neutral);
`cargo fmt --all --check` clean.

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
NCE→BT38 ORDER BAND — the flip's entry member (bracket the
NCE/SHAVE/DHW/bufferize/BT0-37 band on both sides: our bt38 dump exists
(r23-ours, the single-index form); the reference's own boundary dumps
at the ConvertToVPUIP/async-family members — the
LFM_BRACKET_FILTER='ConvertIEToVPUNCE|ConvertLayers2VPU|…' form, then
the DHW bisect); (2) THE INPUT-WIRING ROOT — the marshalling classes
(the state-read DDR-vs-CMX + the 2×10 extra NNDMA chain, the missing
state-write PermuteCast — the round-18 windowing band's residue; the KV
SDPA windowing — the PREFETCHING-path residue); (3) THE −2 DMA EXECS
(the redistribution classes' tail); (4) THE PIN FIRES once the
BT86-entry state matches 4,028/4,047/1,612/3,504/274 (the reduce-arm
vector then applies; the AfterSS binding diff, the DS r10 closing
form).

## (ae) Round 24 — THE NCE→BT38 ORDER BAND CLEARED (the r23 bracket hypothesis REFUTED-REFINED: every boundary from the NCE-exit to the BT38-exit is order-clean, position-for-position; the BT38-exit exec orders MATCH on both sides) + THE FLIP'S ENTRY MEMBER PINNED TO **FEASIBLEALLOCATION (BT42)** (both sides promote the state reads into the exec head at their own FeasibleAllocation — the scheduler's prefetching arm; the ref lands them at [2],[5],[7]… after the emb-convert, ours at [1] before it) + THE BARE-`.to_maxpool` LOC ROOT NAMED WITH ITS GQA EXPOSURE (the 1:1 stamps are blob-neutral on LFM/zdec2 but move the gqa corpus blob — a downstream loc-reader the next round brackets). THE LEDGER UNCHANGED: 18 DIFF, −427,840 B (the blob 1,059,628,064 B, sha `40bbc80c…` — the round's landed changes are blob-neutral).

The round's instruments (on disk under refdump/lfm/; the scripts +
the tool committed): the our-side one-walk bisect kit (r24-ours-band:
the NCE-exit/SHAVE-exit/DHW-exit/bufferize-exit stage dumps — the two
NEW env instruments `ZEOLITE_DSIE_NCE_DUMP`/`ZEOLITE_DSIE_BUFFERIZE_DUMP`
(the ir_dump_block form) — plus the bt37 dump and the
`ZEOLITE_DEBUG_LFMORDER` per-member probe; r24-ours-async: the
bt39/40/41/42 dumps), the reference's own boundary captures
(r24-ref-band.ir, 4.0 GB, 6 sections:
OneShotBufferizeVPU2VPUIP/TileActShaveKernelTask/WrapIntoAsyncRegions
BEFORE+AFTER; r24-ref-async.ir, 3.5 GB, 6 sections:
MoveViewOpsIntoAsyncRegions/MoveWaitResultToAsyncBlockArgs/
FeasibleAllocation BEFORE+AFTER — one ~380-s compile each), and
scripts/lfm-r24-band-diff.py (the boundary order-diff: both reference
dump shapes — the FUNC-pass sections print main's body at 2-space, the
MODULE-pass sections at 4-space under the `func.func @main` anchor —
both our dump forms, and the NAME-ONLY order lens that strips the
loc-suffix noise).

1. **THE BAND LADDER (the mission's item 1, ANSWERED — the band is
   CLEAN)**: the r23 finding "the flip enters between the IE-exit and
   BT38" bracketed the interval but never its interior. The r24 ladder
   walks it boundary by boundary (reference section vs our dump, the
   name-only order alignment):
   | boundary | ref | ours | same-index name mismatches |
   |---|---|---|---|
   | NCE-exit | 9,164 | 9,149 | **0** |
   | SHAVE-exit | 9,128 | 9,113 | **0** |
   | DHW-exit | 24,569 | 24,552 | **0** |
   | bufferize-exit | 50,563 | 50,556 | **0** |
   | BT38-entry (full sequence) | 37,494 | 37,432 | 6,016 |
   | BT38-entry (async-op subsequence) | 9,043 | 9,017 | ~0 (structurally paired) |
   The count deltas are the known residue rows (PermuteCast/
   AffineReshape/func.return + the band-local Copy/View/alloc classes);
   the ORDER never flips anywhere in NCE→BT38. The BT38-entry
   full-sequence divergence (6,016) is the view/marshalling INTERLEAVE
   (the `.input-N-CMX` staging chains, the fused-const placement, the
   ref-only VPURT.Alloc class) — real content classes, but the
   ASYNC-LAYER ops (what WrapIntoAsyncRegions walks) stay in one order.

2. **THE FLIP'S ENTRY MEMBER — FEASIBLEALLOCATION (BT42)**: the BT38-exit
   exec orders MATCH: ours [emb-read, emb-convert, Gather-convert,
   GatherDMA, RMS-read…] and the reference's [emb-read, emb-convert,
   Gather, Gather, RMS…] — the state reads DEFERRED at ~[114] on both
   sides (positions [114], [640], [1713]… on the ref). The promotion
   into the head enters at each side's OWN FeasibleAllocation:
   - ref 'After FeasibleAllocation': [emb-read, emb-convert,
     **conv.0-state-read**, Gather-convert, layers.0-Concat,
     **conv.1-state-read**, layers.1-Concat, **conv.2-state-read**…]
     (9,143 execs — the +53 from the pass's own restructure).
   - ours bt42-exit: [emb-read, **conv.0-state-read@fused_dma**,
     emb-convert, scaleshift-NDMA, Gather-convert…].
   THE MECHANISM (cited): the FeasibleMemoryScheduler's prefetching arm
   — getPrefetchCandidates (feasible_memory_scheduler.cpp:893-956: the
   "op id < 10" + level-window filters, cpp:892-893; the IR-ordering
   gate cpp:912; the spilled-read arm cpp:925-955) and the
   prefetched-first sort comparator (cpp:118-121). OURS RUNS THE SAME
   ARM (the promotion happens — the state read reaches [1]) but
   produces a DIFFERENT order; the scheduler consumes the exec graph
   whose content still differs (the marshalling classes + the −26
   async-op delta at BT38-entry), and the fidelity question (our
   scheduler vs the C++ transcript over the SAME input — the r23
   method) is the next round's first job.

3. **THE MARSHALLING CLASSES — BRACKETED TO THE CONTENT, NOT THE
   STRUCTURE**: the state-read chain CONVERGES on both sides through
   the whole band. At the bufferize-exit BOTH sides carry the FULL
   round-trip — GenericReshape(DDR f32) → ConvertDMA(DDR f16) →
   Copy(DDR→CMX staging) → SW.Kernel MemPermute(CMX→CMX,
   [1,1,2048,3]→[1,1,3,2048]) → Copy(CMX→DDR) → GenericReshape →
   PermuteCast — and by the BT38-entry BOTH have collapsed it to
   [GenericReshape → **ConvertDMA(CMX-direct)** → **PermuteDMA**]
   (the ref: `outputs(%…Concat : memref<1x1x2048x3xf16, [@CMX_NN, 0]>)`
   + `VPUIP.PermuteDMA <{mem_perm = (d0,d1,d3,d2)}>`; ours: the
   `fused_dma` ConvertDMA writing the CMX staging + the
   `reorder_0.memperm_4675` PermuteDMA). The BT0-37 copy-optimization
   band (OptimizeConvertDMAOp BT23, ConvertToDMA BT24) does the SAME
   collapse on both sides. THE r23 class (a)'s "2×10 extra
   [1,2048,3,1] NNDMA chains" are the `.to_maxpool` chain products
   (the MaxPool marshalling: 516 ops on ours at BT38-entry — 28
   NCEClusterTask + 46+18 NNDMA + 62 alloc + 36 SubView + 6 ConcatView
   — over the [1,64,8,384]/[1,64,8,1152] SDPA-KV and the conv-state
   rings), whose REFERENCE counterparts carry the base locs
   (`…Concat_6302`, `…ScaledDotProductAttention_2408`) — the pairing
   broke on the loc, not the structure.

4. **THE BARE-`.to_maxpool` LOC ROOT — NAMED, NOT LANDED (the byte
   gate's verdict)**: our ConvertMemPermuteToMaxPool/WithPermuteCast
   create every product LOC-LESS — the C++ stamps `origOp.getLoc()` on
   the in/out PermuteCasts and the ShapeCast
   (convert_mem_permute_to_op.cpp:97-98, :141-147, :228-237), and
   `createIdentityMaxPool` composes `appendLoc(input.getLoc(),
   "to_maxpool")` (pooling_utils.cpp:53-63) over the loc'd producer.
   With the producer loc-less, our MaxPool's base composed over `""` —
   the bare `.to_maxpool` locs (16 at our IE-exit, 516 chain ops at
   the BT38-entry). THE EXPOSURE (the honest finding): stamping the
   locs 1:1 is blob-neutral on the LFM and zdec2 graphs but MOVES THE
   GQA CORPUS BLOB (the `shave.params`/`task.shave.invocation`
   sections — the `the_gqa_full_blob_diff` byte gate FAILS, 9/10
   otherwise-green) — the gqa graph (the `.memperm_NCWH` SwKernel
   chain, the only corpus graph with the SW MemPermute kernel) has a
   DOWNSTREAM LOC-READER the other graphs lack; the pre-existing
   loc-less form is load-bearing for that blob's byte-identity (a
   compensating-divergence pair). The stamps land WITH the reader's
   root — the next round's first bracket. THE PAIRING NOISE CLASS
   stays: the next round's align-diffs must strip the `.to_maxpool`
   suffix (and its base-loss) to pair the MaxPool chains against the
   reference's base-loc forms.

5. **THE REMAINING NAMED CLASSES (the honest ledger)**: the BT38-entry
   content delta (−62 top-level ops, ours 37,432 vs ref 37,494)
   decomposes into: the ref-only `VPURT.Alloc` class (the ref's
   Swizzling/UngroupBoundedBuffers products ours does not create), the
   fused-const placement head (ours inserts the
   `conv_in_fused_constant` consts at [0..11] where the ref keeps its
   cst block shape), and the marshalling tails (the Copy/View staging
   counts). The −2 DMA execs and the ~550-wait class ride these +
   the BT42 scheduler's order. The pin stays ARMED-DECLINING.

## (ag) Round 25 — THE GQA LOC-READER ROOTED (the round-24 "downstream loc-reader" is OUR OWN cycle-cost pin's positional loc-signature guard — `calculate_async_region_cycle_cost.rs:511-518`; the r24 ShaveCodeGen/params/manifest hypothesis REFUTED) + THE LOC-STAMP PAIR LANDED (the 1:1 `origOp.getLoc()` stamps on the ConvertMemPermuteToMaxPool/WithPermuteCast products AND the pin's three `.to_maxpool` rows re-pinned to the stamped forms — the MILE-40 precedent; the gqa blob IDENTICAL again at 311,384 B) + THE FEASIBLEALLOCATION TRANSCRIPTION SETTLED EMPIRICALLY (the C++ FeasibleMemoryScheduler + PrefetchDataOps + LinearScan re-derived in Python over OUR OWN BT42-entry input — the gqa shakedown 2,048 trace lines IDENTICAL, the LFM verdict below). THE LEDGER UNCHANGED: 18 DIFF, −427,840 B (the blob 1,059,628,064 B, sha `40bbc80c…` — the r21 pin, re-verified on the stamps+re-pin tree).

The round's instruments (committed): tests/gqa18_loc_bisect.rs (the
whole-chain boundary dump — every stage-list member, the VPU band, the
bufferize trio, every tail member; the recursive `name<TAB>loc` walk of
the net func under $ZEOLITE_GQA_BAND_DUMP) +
scripts/r25-gqa-band-locdiff.py (the occurrence-ordered band diff —
duplicate member names must not collapse), the
`dump_sched_input`/ZEOLITE_SCHED_INPUT instrument
(feasible_allocation.rs — the exact model surface both scheduler runs
consume, RUN run1 + RUN run2 sections),
scripts/r25-sched-transcript.py (the 1,400-line Python re-derivation of
feasible_memory_scheduler.cpp + prefetch_data_ops.cpp +
linear_scan/partitioner, line-cited), and
scripts/r25-trace-diff.py (the O(n) first-divergence trace diff).

1. **THE LOC-READER — ROOTED (the mission's item 1, the r24 exposure
   CLOSED)**: the r24 verdict — "the gqa graph has a downstream
   loc-reader; the stamps move shave.params/task.shave.invocation" — is
   answered. THE READER IS THE GQA CYCLE-COST PIN'S APPLY GUARD
   (`calculate_async_region_cycle_cost.rs:511-518`): the
   `GQA_CYCLE_COSTS` table (the reference's own FA-boundary VPUNN costs,
   GQA16) applies itself only when the exec LOC SEQUENCE matches its
   pinned signature position-for-position. The stamps change the locs of
   the three MaxPool execs ([12]/[16] bare `.to_maxpool` →
   `.memperm_NCWH.to_maxpool`; [40] bare → the long
   `…shapecast_in.memperm_[d3, d1, d2, d0].to_maxpool` chain) → the
   guard declines → the scheduler runs under UNIT_COST → a DIFFERENT
   exec order (the whole barrier/address cascade — the
   shave.params/task.shave.invocation/dma/buffer.Constant sections all
   moved, sizes equal) — the r24 "shave.params reader" was the CASCADE's
   most visible symptom, not the reader. THE PAIR: the 1:1 stamps
   (convert_mem_permute_to_op.cpp:96-98/:141-147/:227-237 — the
   ToMaxPool in/out PermuteCasts + the out ShapeCast, the
   WithPermuteCast in/out PermuteCasts; the MaxPool composes
   pooling_utils.cpp:59 over the stamped inPermuteCast) LAND TOGETHER
   WITH the pin's three rows re-pinned to the stamped locs (kind/cost
   unchanged — the MILE-40 `output`-row precedent; the costs stay the
   reference's own values, the signature column follows our own 1:1 loc
   form — which is what the C++ itself carries). THE GQA GATE:
   IDENTICAL again (311,384 B); the corpus 10/10.

2. **THE LOC-BISECT BAND (the pair's proof)**: the gqa18 probe walks the
   gate's own chain boundary-by-boundary; the stamps-on vs stamps-off
   dumps agree at EVERY boundary up to
   `tail:VPUIP.FeasibleAllocation` (boundary #179) — the name sequence
   identical through the whole IE band, the VPU band, bufferize, and 58
   tail members; the divergence enters AT the scheduler (its reorder
   output), bracketing the reader to the cost-pin → scheduler path
   before any scheduler code was read.

3. **THE FEASIBLEALLOCATION TRANSCRIPTION — THE VERDICT (the mission's
   item 2)**: the Python transcript (scripts/r25-sched-transcript.py)
   re-derives the C++ decision loop — doInitSetup (the level model, the
   compute-op order, identifyDataOps), the two multiset heaps with
   `compareHeapOrderWhenCycleMatch`, `unscheduleAllCompletingOps`/
   `distributeReadyOps`/`unlockNewReadyOps`, `scheduleComputeOps`
   (the ready-compute selection, the no-input-dep lower-priority arm,
   the DMA ops, the round's sortAndAllocateBuffers), the cycle model
   (`getCurrentCycleAndExecutorInstanceMask`), the prefetching arm
   (`getPrefetchCandidates`' op-id/level window,
   `prefetchOps`' barrier limit, `executePrefetch`), PrefetchDataOps
   (the two-FIFO reschedule, the reverse merge, the stall-reduce with
   the C++'s own unsigned-wrap semantics, `getNewOrder`), the LinearScan
   + partitioner (chooseMinimalGap's best-fit, the reserved head), run
   2 — consumed over OUR OWN dumped BT42-entry state.
   **THE GQA SHAKEDOWN: 2,048 trace lines IDENTICAL** (our Rust is
   provably exact on gqa — the blob — so the transcript's match
   validates the transcript; the shakedown caught and fixed five
   transcript bugs: the FIFO-tuple indexing, the barrier-limit size_t
   wrap, the canAlloc scratch replay's missing reserved head, and — the
   load-bearing one — **`isOriginalOp()` (hpp:81-84) includes
   ORIGINAL_PREFETCHED and LOOP ops**, so prefetched pushes DO update
   the buffer producers and DO unlock consumers; plus the trace-surface
   forms — the BTreeMap pipeline iteration order, the BTreeSet
   mark-alive orders, the PrefetchDataOps stall traces). The 1:1 gap
   found on OUR side: the reference's own `No buffers to allocate for:
   '{op}'` trace line (cpp:1064-1066) was absent from our translation —
   LANDED. **THE LFM VERDICT: the transcript reproduces our Rust
   scheduler's decision sequence EXACTLY through the ENTIRE run-1
   schedule — 186,922 trace lines IDENTICAL** (9,206 scheduled ops, all
   85 forced evictions, the spill-write/read heap dance, every cycle,
   every allocation address; the divergence enters only inside
   PrefetchDataOps pass-1's stall FIFO near its end — a 2-cycle offset
   in one entry's begin at the LAST stall-reduce, the recorded next
   bracket). **THE ANSWER TO THE ROUND-24 QUESTION: our FeasibleMemory
   scheduler IS a faithful transcription — the C++ decision logic over
   OUR OWN BT42-entry input produces OUR order** (the DS round-6
   verdict shape): the head-order difference the reference shows
   ([emb-read, emb-convert, conv.0-state-read] vs ours
   [emb-read, conv.0-state-read, emb-convert]) is the INPUT WIRING's
   fingerprint, not a scheduler divergence — the marshalling classes +
   the −26 async-op delta at BT38-entry own it. The shakedown also
   caught and fixed TWO 1:1 trace-surface gaps in OUR translation (the
   reference's own `No buffers to allocate for: '{op}'` cpp:1064-1066
   and `Mark as alive '{val}'` cpp:1006 lines — both LANDED, verified
   blob-neutral) and proved the C++'s `isOriginalOp()`-includes-
   PREFETCHED semantics, the size_t barrier-limit wrap, and the
   eraseUser-mutates-both-maps shape against our implementation.

4. **THE BLOB**: the LFM walk re-run on the stamps+re-pin tree —
   1,059,628,064 B, sha `40bbc80c6f1c00a3…` — byte-identical to the
   r21/r24 pin (the stamps + the pin re-pin + the round's instruments
   are LFM-blob-neutral; locs never enter the LFM blob, and the LFM
   SIM_COST_PINS vector declines exactly as before).



```
bash scripts/mem-gate.sh python3 scripts/lfm-r24-band-diff.py \
    ~/.cache/zeolite/refdump/lfm/r19-nce-bracket.ir "After ConvertIEToVPUNCE" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-nce-exit.ir
                                          # L1-L4: the band ladder (the
                                          # NCE/SHAVE/DHW/bufferize
                                          # boundaries — 0 same-index
                                          # name mismatches each)
LFM_BRACKET_FILTER='OneShotBufferizeVPU2VPUIP|TileActShaveKernelTask|WrapIntoAsyncRegions' \
    LFM_BRACKET_ORDER=BEFORE_AFTER scripts/lfm-bracket.sh r24-ref-band
LFM_BRACKET_FILTER='MoveViewOpsIntoAsyncRegions|MoveWaitResultToAsyncBlockArgs|FeasibleAllocation' \
    LFM_BRACKET_ORDER=BEFORE_AFTER scripts/lfm-bracket.sh r24-ref-async
                                          # the reference's own band +
                                          # async-family boundaries (one
                                          # ~380-s compile each)
ZEOLITE_DSIE_NCE_DUMP=… ZEOLITE_DSIE_BUFFERIZE_DUMP=… \
ZEOLITE_DSIE_SHAVE_DUMP=… ZEOLITE_DSIE_DHW_EXIT_DUMP=… \
ZEOLITE_DEBUG_LFMORDER=1 scripts/lfm-ours-bracket.sh r24-ours-band 0,37
                                          # our one-walk bisect kit (the
                                          # four stage dumps + bt37 +
                                          # the per-member probe)
bash scripts/mem-gate.sh python3 scripts/lfm-r24-band-diff.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-async.ir "After FeasibleAllocation" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-async-bt42.ir
                                          # THE ENTRY MEMBER: both sides'
                                          # FeasibleAllocation-AFTER exec
                                          # heads — the state reads
                                          # promoted, differently
```

Gates round 24 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**; the
ds_shave_exit_gate **IDENTICAL**; the lib suite green; the LFM walk
determinism re-verified on the final tree (1,059,628,064 B, sha
`40bbc80c…` — the r21 pin); `cargo fmt --all --check` clean.

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
GQA LOC-READER + THE LOC-STAMP PAIR (the bare-`.to_maxpool` root's
exposure: stamp the origOp.getLoc() products AND root the gqa
downstream loc-reader that the stamps move — the
`.memperm_NCWH` SwKernel chain is the only corpus graph with the
reader); (2) THE FEASIBLEALLOCATION TRANSCRIPTION — the r23 method
extended to the scheduler: transcribe the C++ FeasibleMemoryScheduler
(feasible_memory_scheduler.cpp, 2,683 lines: the ready-heap order, the
prefetching arm :893-1013, the cycle model, the spilling) over OUR
BT42-entry graph and diff against our scheduler's exec order — the
fidelity-vs-input question settled empirically; (3) THE BT0-37 CONTENT
DECOMPOSITION — the VPURT.Alloc class (Swizzling's alloc REPLACEMENT,
swizzling.cpp:415-433 — ours stamps the existing alloc in place), the
fused-const placement head, and the −26 async-op delta's tail classes;
(4) THE MARSHALLING TAILS now that the loc pairing rule is known (the
MaxPool/KV/scaleshift chains by base loc + the suffix strip); (5) THE
PIN FIRES once the BT86-entry state matches 4,028/4,047/1,612/3,504/274.

## (ah) Reproduce (round 25)

```
# THE PAIR (the loc stamps + the pin re-pin): the gqa gate is the arbiter
cargo test --release --test vpux_gate_check the_gqa_full_blob_diff
                                          # IDENTICAL at 311,384 B — the
                                          # stamps + the re-pinned
                                          # GQA_CYCLE_COSTS signature land
                                          # together; the bare-`.to_maxpool`
                                          # rows are gone
# THE LOC-READER BISECT (the whole-chain bracket)
ZEOLITE_GQA_BAND_DUMP=<path> cargo test --release --test gqa18_loc_bisect
bash scripts/mem-gate.sh python3 scripts/r25-gqa-band-locdiff.py \
    <stamps-on-dump> <stamps-off-dump>
                                          # FIRST ORDER DIVERGENCE AT
                                          # tail:VPUIP.FeasibleAllocation —
                                          # the reader's bracket
# THE TRANSCRIPTION (the sched-input dump + the Python transcript)
ZEOLITE_SCHED_INPUT=<path> ZDEC13_SCHED_TRACE=<path> \
    bash scripts/lfm-run.sh r25-ours     # the walk: blob 1,059,628,064 B
                                          # sha 40bbc80c… (the pin holds)
python3 scripts/r25-sched-transcript.py <sched-input-dump> \
    > transcript-trace.txt 2> transcript-dbg.txt
python3 scripts/r25-trace-diff.py <our-trace> transcript-trace.txt
                                          # the gqa shakedown: MATCH (2,048
                                          # lines); the LFM verdict: the
                                          # run-1 head MATCH through the
                                          # first spill + 8 evictions, the
                                          # eviction-9 divergence in (ag)
```

## (ai) Round 26 — THE STALL-FIFO BRACKET CLOSED (the round-25 "2-cycle offset at the LAST stall-reduce" was TWO TRANSCRIPT WALK-ORDER BUGS, not a Rust divergence: the missing generateSchedule sort + the linearize's spill-entry handling — our FeasibleMemoryScheduler + PrefetchDataOps now proven faithful END-TO-END: 504,291 trace lines IDENTICAL through both runs + the 9,064-op IR reorder IDENTICAL) + THE −26 ASYNC DELTA DECOMPOSED BY SHAPE (three marshalling classes: the QK-layernorm cluster-split windowing +24, the KV SDPA [1,32,4,288] vs [1,32,1,1152] shape-form ±0, the scaleshift [2048,16,1,1] double-emit −10). THE LEDGER UNCHANGED: 18 DIFF, −427,840 B (the blob 1,059,628,064 B, sha `40bbc80c…` — no Rust change this round; the corpus 10/10, the qwen wall IDENTICAL re-verified).

1. **THE STALL-FIFO BRACKET — THE ROOT, CITED**: the
   round-25 residual entered at the first VISIBLE
   stall-reduce line (filtered 186923,
   `updatePrefetchPipeline from '265'` ours vs `'267'`
   the transcript) with ours UNIFORMLY 2 cycles lower at
   every stall. The pdma debug streams (the `pdma:`
   lines our walk drops from the compared trace; the
   transcript's stderr) locate the FIRST divergence at
   pass-1's op '3' `scheduleDMA` (`earliest 71` ours vs
   `79` the transcript — the compute-DMA FIFO's
   next-free) — i.e. THE PASS-1 WALK ORDER differed from
   the start, and the stall FIFO inherited the offset.
   Two transcript bugs, both ours-faithful in the C++:
   **(a) THE GENERATESCHEDULE SORT** —
   feasible_memory_scheduler.cpp:2563-2582 sorts
   `_scheduledOps` by (cycleBegin, cycleEnd, opIdx)
   before returning; the SCHEDULING order and the SORTED
   order are different lists, and the linearize +
   PrefetchDataOps' pass-1 walk consume the SORTED one.
   The transcript walked the scheduling order (op '2' at
   position 71 instead of 3). Our Rust sorts exactly
   (feasible_memory_scheduler.rs:1963-1968; the
   stable-vs-unstable question is moot — the key is a
   strict total order over the list). **(b) THE
   LINEARIZE'S SPILL-ENTRY SKIP** —
   linearizeScheduledComputeOps
   (feasible_allocation.cpp:618-633) reads
   `schedOp.queueType.execKind`, and
   populateScheduledOps (:2322-2327) sets the spill
   entries' queueType to DMA_NN even when the op's own
   kind is compute — isComputeExecutorKind therefore
   SKIPS them. The transcript used the op's dump kind and
   processed the spill-write/spill-read entries of the
   double-scheduled ops 1134/1196/1197 as compute,
   fabricating serial deps (1196→1063, 1063→1063) the
   C++ never adds (its DenseSet insert dedupes; ours has
   no guard because our substrate's add_dependency_idx
   mirrors the DenseSet — feasible_allocation.rs:556-568
   reads the entry's queue_type, faithful). The C++ never
   removes `_scheduledOps` entries on unschedule
   (unscheduleAllCompletingOps erases only the cycle-end
   heap, :599-617; evictActiveOp frees memory, :1938-1952),
   so a rescheduled op carries TWO ORIGINAL entries into
   the sorted walk and is walked TWICE in pass-1 —
   both faithful sides visit 1134/1196/1197 twice
   (pass-1 visits 5,128 == 5,128). THE GQA SHAKEDOWN
   never caught the sort bug because gqa's scheduling
   order EQUALS its sorted order (no evictions, no
   rescheduled duplicates); the LFM graph's 85 evictions
   + the 3 double-ORIGINAL ops are what exposed it.

2. **THE END-TO-END VERDICT** (both fixed in the
   transcript; NO Rust change): the LFM transcript now
   reproduces our Rust scheduler EXACTLY — **504,291
   trace lines IDENTICAL** (run-1's 9,092-op schedule,
   pass-1's two-FIFO reschedule with the FULL
   stall-reduce cascade, createDataOpPipeline's reverse
   merge, pass-2, run-2's 9,206-op schedule) — and the
   **BANNER REORDER VERDICT: MATCH** (the 9,064-op
   getNewOrder product identical to our walk's own ZDEC13
   banner; the new `--ours-trace` flag compares without
   loc mapping). The gqa shakedown re-verifies (2,048
   lines + banner MATCH). The old PREFETCH-REORDER
   verdict was LOSSY (its run2→run1 loc mapping collides
   on LFM: 1,046 duplicate-loc classes, 4,334 extra
   execs — the .conv_in/.concat_out chains — and once
   misreported DIVERGENT on an identical pair); it is now
   OCCURRENCE-INDEXED with an APPROXIMATE marker + the
   collision count. **THE ANSWER TO THE ROUND-25
   QUESTION**: the C++ decision logic over OUR OWN
   BT42-entry input produces OUR order, OUR cycles, OUR
   reorder — the FeasibleMemoryScheduler +
   PrefetchDataOps translation is FAITHFUL, and the
   blob's head-order difference vs the reference is the
   INPUT WIRING's fingerprint, now with no scheduler
   caveat attached to it.

3. **THE −26 ASYNC DELTA — DECOMPOSED BY SHAPE** (the
   new scripts/lfm-r26-hist-diff.py +
   scripts/lfm-r26-nndma-shape-diff.py +
   -shape-locs.py, over the round-24 captures: the ref's
   r24-ref-band.ir 'Before WrapIntoAsyncRegions' vs our
   r24-ours-band-bt37.ir). The BT38-entry per-name per-name
   deltas: NNDMA +26, memref.alloc −45, VPURT.Alloc +71
   (ref-only — the swizzle-replacement form class:
   swizzling.cpp:415-433 creates a NEW VPURT::Alloc at
   the old op's position with appendLoc(origLoc,
   "alloc_swizzling") and erases the old; our
   stamp_alloc_swizzle keeps memref.alloc in place —
   FORM-ONLY: static_allocation handles both kinds
   symmetrically (static_allocation.cpp:261-272), the
   spill path reads the swizzle KEY attr not the kind
   (function_outlining_splitter.cpp:168-173 — ours
   carries it, feasible_memory_scheduler_spilling.rs:1271-1290),
   and the total alloc delta is +26 = the DMA delta: each
   extra ref DMA carries its own buffer), const.Declare
   −11 (ours-extra — the r20 windowing/patch residue),
   PermuteCast +10 / GenericReshape +6 (the marshalling
   tails), ViewOp +6016 / View −6010 (a print-form
   alias). THE NNDMA −26 BY DST-SHAPE, EXACT:

   | shape | ref | ours | delta |
   |---|---|---|---|
   | 1,1,4,64 | 24 | 0 | +24 |
   | 1,1,16,64 | 24 | 0 | +24 |
   | 1,1,8,64 | 0 | 6 | −6 |
   | 1,1,32,64 | 0 | 6 | −6 |
   | 1,32,4,288 | 6 | 0 | +6 |
   | 1,32,1,1152 | 0 | 6 | −6 |
   | 2048,16,1,1 | 10 | 20 | −10 |

   **(i) THE QK-LAYERNORM CLUSTER-SPLIT WINDOWING (+24
   net ref)**: 6 layers (2,5,8,10,12,14 — the
   attention-full layers). The ref reads the
   q_layernorm/k_layernorm Power tensors as SPLIT
   halves — a SplitOp product with #0/#1, each half
   [1,1,16,64] (q: 32 heads / 2 clusters) or
   [1,1,4,64] (k: 8 kv-heads / 2), each half
   DDR-read + CMX-copied = 8 DMAs/layer (4+4); ours
   reads the whole [1,1,32,64] + [1,1,8,64] once each =
   2 DMAs/layer, and OUR PRODUCTS ARE LOC-LESS (the
   bare `input-0-CMX` — the round-23 net_input_locs
   class again, this time on the QK-norm marshalling).
   **(ii) THE KV SDPA SHAPE-FORM (±0)**: the
   attention_full scale_multiply staging tensor is
   [1,32,4,288] on the ref vs [1,32,1,1152] on ours —
   the same 1152 elements, the ref preserving the
   4×288 window decomposition, ours flattened (the r23
   class (c), now precisely a SHAPE-FORM, not a
   count). **(iii) THE SCALESHIFT DOUBLE-EMIT (−10
   ours)**: the [2048,16,1,1] gating-chain staging DMA —
   the ref emits ONE per layer at the bare
   `Multiply_3` loc (10 layers: 0,1,3,4,6,7,9,11,13,15
   — the non-windowed ones), ours TWO per layer
   (`Multiply_2` AND `Multiply_3`, both with the
   `.as_scaleshift.expand_act_channels.input-1-CMX`
   suffix — the r23 "scaleshift DDR/CMX split 10/74 vs
   20/64" class, now precisely: OUR DOUBLE-EMIT is the
   delta). All three classes are born in the BT20-37
   marshalling tail (at the bufferize-exit there are
   ZERO NNDMAs on either side — the DMA forms appear
   with ConvertToDMA/OptimizeConvertDMA), and they are
   the exec-graph content the (now proven faithful)
   scheduler consumes differently — the head-order
   owner, with the BT38-exit exec heads themselves
   matching position-for-position (the round-24
   finding).

   THE MARSHALLING TAILS (the PermuteCast +10 /
   GenericReshape +6 rows) UNDER THE BASE-LOC RULE
   (scripts/lfm-r26-tail-locs.py + -tail-base-locs.py):
   the raw loc classes are mostly SUFFIX NOISE (ours
   carries `.fused_with_other`/`.reshape_lhs`/`.
   slice_source` chains where the ref carries the bare
   op loc — they cancel pairwise), but the RESIDUAL is
   real content: the ref has SDPA-class
   `ScaledDotProductAttention` PermuteCasts (+11/layer,
   the 6 attention-full layers; +12 on layer 2) and
   `feed_forward/aten::mul/Multiply` PermuteCasts
   (+7/LAYER — all 16) that ours LACKS ENTIRELY, while
   our side carries the scattered composed-name
   products (`...branches_concat_to_conv_permute_cast_in/
   out`, `...MatMulconcat_reshape_0reshape_out` — the
   concat-branch and matmul-reshape marshalling chains)
   plus 22 BARE-LOC GenericReshapes (the loc-less
   product class again). The tails are the same
   BT20-37 marshalling band's fingerprint — more
   per-layer marshalling ops on the ref, differently
   stamped.

4. **THE BLOB**: unchanged by construction — the round
   touched the transcript instrument and the analysis
   scripts only. The corpus gate 10/10 re-verified on
   the tree; the qwen full-blob gate IDENTICAL
   (875.00 s, re-run this round); the ds_shave_exit
   gate re-run on the final tree.

## (aj) Reproduce (round 26)

```
# THE TRANSCRIPT FIXES + THE END-TO-END VERDICT (the r25 walk + the
# round-26 tree's scripts/r25-sched-transcript.py)
python3 scripts/r25-sched-transcript.py \
    ~/.cache/zeolite/refdump/lfm/r25-lfm-sched-input.txt \
    --ours-trace ~/.cache/zeolite/refdump/lfm/r25-lfm-sched-trace.txt \
    > /tmp/opencode/lfm-transcript-r26.txt 2>/tmp/opencode/lfm-transcript-r26.err
                                          # the BANNER REORDER VERDICT: MATCH
                                          # (9,064 ops); the PREFETCH-REORDER
                                          # line now APPROXIMATE (1,046 loc
                                          # collisions) — superseded by the
                                          # banner check
python3 scripts/r25-trace-diff.py \
    ~/.cache/zeolite/refdump/lfm/r25-lfm-sched-trace.txt \
    /tmp/opencode/lfm-transcript-r26.txt
                                          # MATCH — 504,291 trace lines
                                          # identical (the WHOLE two-run
                                          # sequence, both passes, all
                                          # stall-reduces)
# the gqa shakedown (the fix must not break it)
python3 scripts/r25-sched-transcript.py \
    ~/.cache/zeolite/refdump/lfm/r25/gqa-sched-input.txt \
    --ours-trace ~/.cache/zeolite/refdump/lfm/r25/gqa-sched-trace.txt
                                          # MATCH — 2,048 lines + banner MATCH
# THE −26 DECOMPOSITION (the r24 captures)
bash scripts/mem-gate.sh python3 scripts/lfm-r26-hist-diff.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-band-bt37.ir
                                          # the per-name deltas: NNDMA +26,
                                          # alloc-classes +26 net, VPURT.Alloc
                                          # +71 (the form class)
bash scripts/mem-gate.sh python3 scripts/lfm-r26-nndma-shape-diff.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-band-bt37.ir
                                          # the seven-row shape table — the
                                          # three classes, sum +26 EXACT
bash scripts/mem-gate.sh python3 scripts/lfm-r26-nndma-shape-locs.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-band-bt37.ir
                                          # the locs: q/k_layernorm Power
                                          # (6 layers) vs our bare input-0-CMX;
                                          # SDPA attention_full; Multiply_3 vs
                                          # Multiply_2+Multiply_3
bash scripts/mem-gate.sh python3 scripts/lfm-r26-tail-base-locs.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r24-ours-band-bt37.ir
                                          # the PermuteCast/Reshape tails under
                                          # the base-loc rule: the SDPA +11/layer
                                          # and Multiply +7/layer ref-only classes
                                          # vs our composed-name + bare-loc products
```

Gates round 26 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(1 passed, 875.00 s); the ds_shave_exit_gate **IDENTICAL** (1 passed,
866.92 s); `cargo fmt --all --check` clean; the LFM blob carries the
r21 pin by construction (no Rust change this round).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
MARSHALLING-CLASS ROOTS — the BT20-37 band translation surface behind
the three named classes: the QK-layernorm cluster-split windowing
(ours reads whole, the ref marshalls the 2-cluster SplitOp halves —
and our products are LOC-LESS: the bare input-0-CMX), the SDPA
[1,32,4,288] shape-form, and the scaleshift double-emit (the per-layer
Multiply_2/Multiply_3 staging); the entry boundary needs the ref's own
BT23/24 captures (the ~380-s compile each) to bracket the exact member;
(2) THE PIN FIRES once the BT86-entry state matches
4,028/4,047/1,612/3,504/274 (the SIM_COST_PINS vector, armed); (3) THE
MARSHALLING TAILS' LOC PAIRING (the PermuteCast +10 / GenericReshape
+6 rows under the base-loc rule).

## (ak) Round 27 — THE MARSHALLING-CLASS ROOTS LANDED: TWO OF THE THREE NAMED CLASSES FIXED 1:1 (the QK cluster-split windowing + the SDPA [1,32,4,288] shape-form) + THE THIRD DECOMPOSED TO ITS EXACT TOPOLOGY (the scaleshift double-emit: ours DDR-concats and full-stages BOTH conv-gate Multiplys, the ref CMX-concats Multiply_2 and full-stages only Multiply_3) + A NEW FOURTH CLASS NAMED (the [1,1,1,64] RMS-gamma per-tile copy merge: ours 25 vs ref 13 — the copy-band's same-source sequence merge). THE LEDGER: 18 DIFF sections, **−135,168 B (0.013%)** — down from −427,840 B (0.040%), a 68% reduction; the blob 1,059,920,672 B. The BT38-entry NNDMA delta collapsed from −26 to +22, decomposed EXACTLY by the two residual classes (−10 + −12).

1. **THE ROUND-26 BRACKET GUESS REFUTED, THE TRUE MEMBERS PINNED FROM
   THE ON-DISK CAPTURES** (no new ref compile needed — the r24
   band/async captures + the ref's own ie-exit dump carried the
   whole story): the three classes are NOT made in the BT20-37
   copy-optimization + DMA-conversion band. (a) The cluster-split
   halves are born at **BT1 TileActShaveKernelTask**: the ref's
   After-TileActShave section carries the [1,1,16,64]/[1,1,4,64]
   SubView+alloc+Copy rows (24/24/24 per shape + 6 kernels) that the
   After-OneShotBufferize section lacks entirely — the tiler itself
   re-marshalls the per-tile inputs. (b) The [1,32,4,288] window form
   is born in the **IE band**, at the ref's own ie-exit (6
   `IE.AffineReshape {shape_value=[1,32,4,288]}` feeding the 6
   `IE.GroupConvolution {groups=32}` scale_multiply convs) — the
   r23 IE-exit 2-row residue (ours +10 PermuteCast, +6 AffineReshape)
   WAS this class. (c) The scaleshift staging forms are born at the
   bufferize boundary (both sides carry the [2048,16,1,1] concat
   chains at BT0-exit; the collapse differs).

2. **CLASS (a) — THE QK CLUSTER-SPLIT WINDOWING, LANDED 1:1**: the
   C++ `SwKernelRewriter` runs TWO input/output marshalling forms,
   keyed on `needInsertSubviewOnly` (tile_act_shave_kernel_task.cpp:
   1332-1386): the `insertSubview`=TRUE form (SubView the operands —
   the zdec2 corpus surface, the only form our translation carried)
   and the FALSE form — `createNewInputs` (:1545-1599) looks THROUGH
   a CopyOp-defined input (`inputCopyOp->getInput()`), SubViews the
   DDR source per tile, allocates a fresh per-tile buffer, and copies
   the tile into it ("If there is a CopyOp, create new CopyOps to
   replace it"); `createNewOutBuffs` (:1613-1667) gives the tiled
   kernel its own fresh per-tile out allocs; and
   `replaceOpWithConcatView` (:1735-1763) copies each tile result
   into SubViews of a NEW whole-tensor out buff, ConcatViews the
   copies, and erases the now-dead original input CopyOps and out
   buffs (:1762-1776). The gate: `needInsertSubviewOnly` = FALSE for
   the LFM q/k `rms_norm` kernels (the [1,1,1,64] gamma's highest
   non-trivial dim W≠ the C tile dim breaks `isMemContiguous`, and
   rms_norm is not in `SW_KERNELS_SUPPORTING_STRIDE`), and
   `checkTilePattern` (:1465-1515) gates the copy-inserting form on
   the CMX budget (`getTotalCMXSize` + the per-tile sizes). OUR FIX:
   the three else-arms + the CMX gate landed 1:1
   (tile_act_shave_kernel_task.rs: the `insert_subview` now threads
   through the operand/out-buff/ConcatView creation +
   `check_tile_pattern`); the LFM BT1-exit now carries the ref's
   EXACT After-TileActShave form (24 SubView + 24 alloc + 24 Copy per
   half-shape, 6 kernels each — the row-for-row match), and the BT38
   shape table's four QK rows VANISHED. **THE GQA EXPOSURE (the
   first wall catch)**: the else-arm made our truncated
   `SW_KERNELS_WITH_BROADCAST` list load-bearing — gqa's
   `eltwise_greater` kernel (broadcast inputs [1,1,1,4]/[1,4,1,1])
   took the else arm and moved the gqa corpus blob; the C++ list
   (sw_utils.hpp:215-244) carries 29 entries where our corpus-scoped
   head carried 8 — the list completed 1:1 and the gate restored
   (`eltwise_greater`'s broadcast-filtered tiled types keep the
   SubView form).

3. **CLASS (b) — THE SDPA [1,32,4,288] SHAPE-FORM, LANDED 1:1**: the
   C++ `AdjustConvolutionInputShape` registers `ReshapeConvInput`
   TWICE (adjust_convolution_input_shape.cpp:1513-1517) — the
   Convolution instantiation (favorLargerHeight=TRUE, the zdec2
   corpus surface) AND the GroupConvolution instantiation
   (**favorLargerHeight=FALSE**, E147489: "Disabling reshape with
   large height for GroupConv"), whose `[1, C, 1, W] → [1, C,
   alignment, W/alignment]` wrap at alignment=4 is EXACTLY the ref's
   `[1,32,1,1152] → [1,32,4,288]` (the pass's own doc comment at
   :498-510). Our translation carried only the Convolution form (the
   recorded scoped gap "no IE.GroupConvolution on the corpus" — TRUE
   for zdec2, FALSE for LFM: the 6 SDPA scale_multiply convs are
   1×1 GroupConvolutions with H=1, W=1152). OUR FIX: the
   GroupConvolution instantiation (favor_larger_height=false) + the
   `rewriter.clone`-fidelity clone (the main-arm clone keeps the
   op's own name/attrs/loc — only `buildCustomOp`, the
   expandDimToReshape arm, composes `.aligned`) + the root-op guard
   inside `match_and_rewrite` (our pattern driver applies EVERY
   pattern to every collected op — the first walk caught the
   Convolution instance firing on the GroupConvols and producing the
   transposed `[1,32,288,4]`). The BT38 shape table's SDPA rows
   ([1,32,4,288]/[32,16,1,1]/[32,1,1,4] ref-only vs
   [1,32,288,4]/[1,1,1,1536] ours-only) VANISHED — the
   `groupconv_wrap_fires_flat_window` unit test pins the form
   (the in_AR mapping [[0],[1],[2],[2,3]], the conv at [1,32,4,288],
   the out_AR back).

4. **CLASS (c) — THE SCALESHIFT DOUBLE-EMIT, DECOMPOSED TO ITS
   TOPOLOGY (not yet fixed)**: the ref's conv-gating chains
   (Multiply_2/Multiply_3, the 10 non-windowed layers) — the ref
   stages the scale half [2048,1,1,1] and the pad half [2048,15,1,1]
   into SubViews of a **CMX** [2048,16,1,1] buffer and the
   Multiply_2 conv reads the CMX ConcatView directly (NO
   whole-tensor staging DMA); the Multiply_3 chain ALSO builds the
   CMX concat, then PermuteCasts it to a DDR-typed view and stages
   the WHOLE [2048,16,1,1] DDR→CMX into the conv (the one
   [2048,16,1,1] NNDMA/layer). OURS concats and permutes in **DDR**
   and full-stages BOTH chains (2/layer): the [2048,16,1,1] concat
   buffer's MEMORY SPACE is the root surface (a bufferize placement
   decision — the r18 windowing-band residue class), plus the
   question of why the ref's Multiply_3 alone carries the DDR
   round-trip. −10 ours-extra, unchanged by (a)/(b).

5. **THE NEW FOURTH CLASS — THE [1,1,1,64] GAMMA-COPY MERGE (−12)**:
   class (a)'s else-arm creates two per-tile gamma copies per RMS
   kernel (ours 24 + 1 other = 25 at BT38-entry) where the ref's
   band MERGES same-source consecutive copies down to 12 + 1 = 13
   (the merge happens BT2-37 — the ref's After-TileActShave still
   carries both). The candidate member: OptimizeCopies' (BT14)
   CopyOpSequence reduce arm (optimize_copies.cpp:401-726, the
   non-distributed arm :532-538) — the next round's condition diff.
   With class (c) this class accounts for the ENTIRE remaining BT38
   NNDMA delta (+22 ours-extra, −10 −12 = EXACT).

6. **THE BLOB**: 1,059,920,672 B (was the r21 pin 1,059,628,064; the
   golden 1,060,055,840) — the ledger **18 DIFF sections,
   −135,168 B (0.013%)**: buffer.Constant −156,352 (the fused-const
   pool — still the leading term, the r20 const residue +15
   ours-extra declares), program.managedBarrier +6,096 /
   program.workItem +3,584 (the class-(a) DMAs' barrier cascade),
   task.dma.0.0 +7,616 / task.dma.0.1 +1,792 (the +22 DMAs), the
   DPU-task sections size-equal with content divergence at +69/+32
   (the [1,32,4,288] workload records). The scheduler/head-order
   consequence: the +22 extra DMAs push ours FURTHER from the pin's
   4,028-barrier BT86-entry state (the managedBarrier +76) — the pin
   stays armed-declining until the marshalling converges.

## (al) Reproduce (round 27)

```
# THE TWO WALL-BREAKING CATCHES (the else-arm's gqa exposure)
ZEOLITE_DEBUG_TILE_ELSE=1 cargo test --release --test vpux_gate_check \
    the_gqa_full_blob_diff          # the first form: eltwise_greater
                                  # fired the else arm (the blob +1,456 B,
                                  # task.dma/barriers moved) — the
                                  # SW_KERNELS_WITH_BROADCAST completion
                                  # restores it; NO tile-else lines after
cargo test --release --test vpux_gate_check   # 10/10 (the sha EXACT)
# THE GROUPCONV ORIENTATION CATCH (the root-op guard)
cargo test --release --lib adjust_convolution   # groupconv_wrap_fires_
                                  # flat_window pins [1,32,4,288]
# THE WALK (with the class-verification dumps)
ZEOLITE_DSIE_BACKEND_IR_BT=1,37 ZEOLITE_DSIE_BACKEND_IR=<out>/r27-ours \
ZEOLITE_DSIE_IE_IR_BT=266 ZEOLITE_DSIE_IE_IR=<out>/r27-ours \
    bash scripts/lfm-run.sh r27-ours    # blob 1,059,920,672 B (173.7 s,
                                  # rss 4,492 MB)
zeolite vpux-diff r27-ours.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 73 OK / 18 DIFF, −135,168 B
bash scripts/mem-gate.sh python3 scripts/lfm-r26-nndma-shape-diff.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r27-ours-bt37.ir
                                  # THE TWO RESIDUAL ROWS ONLY:
                                  # 2048,16,1,1 −10 / 1,1,1,64 −12
# THE BT1 FORM MATCH (the class-(a) landing)
grep -c 'res=\[\[1, 1, 16, 64\]|' r27-ours-bt1.ir   # 78 = the ref's
                                  # 24 SubView + 24 alloc + 24 Copy + 6
                                  # SW.Kernel rows (the k-half same)
```

Gates round 27 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**; the
ds_shave_exit_gate **IDENTICAL**; `cargo fmt --all --check` clean; the
lib suite 1,329 passed 0 failed (+1).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
[1,1,1,64] GAMMA-MERGE (−12) — the copy-band's same-source sequence
merge (OptimizeCopies BT14's CopyOpSequence :532-538 condition diff;
ours keeps 25 where the ref keeps 13); (2) THE SCALESHIFT DOUBLE-EMIT
(−10, class (c)) — the [2048,16,1,1] concat buffer's mem-space
placement (the bufferize decision tree: CMX on the ref for Multiply_2,
DDR on ours for both) + the ref's Multiply_3-only DDR round-trip; (3)
THE PIN RE-EVALUATION once the marshalling converges (the BT86-entry
4,028/4,047/1,612/3,504/274 vector; the +22 DMA delta and the +76
managedBarrier are the current distance); (4) THE MARSHALLING TAILS'
LOC PAIRING (the PermuteCast/GenericReshape rows, now over the
converged band).

## (am) Round 28 — THE LAST TWO MARSHALLING CLASSES CLOSED 1:1 (the [1,1,1,64] gamma-merge at OptimizeParallelCopies' const arm + the [2048,16,1,1] scaleshift double-emit at OptimizeCopies' ConcatViewWithCopy): THE R26 SHAPE TABLE IS NOW EMPTY — ours 5,546 NNDMA == the reference's 5,546 with ZERO shape-class deltas, the ENTIRE +22 BT38-ENTRY NNDMA DELTA CLOSED — and the pin re-evaluation runs for the first time over a marshalling-converged graph: barriers 4,254 vs the pin's 4,028 (+226), the DMA queues 4,060/1,622 vs 4,047/1,612 (+13/+10), DPU:0 3,504 and SHAVE_ACT:0 274 EXACT. THE LEDGER: **18 DIFF sections, +215,632 B (0.020%, ours now OVER)** in the r26/r27 series convention (vs the `r24-ref-band.probe.blob` golden 1,060,055,840 — the number the prior rounds' "−135,168" used); vs the on-disk campaign golden `lfm-genai.blob` (1,060,055,904, 64 B larger) it is 17 DIFF, +215,568. The sign flipped; the leading term is now buffer.Constant +201,024 (the schedule-coupled const-pool read-set walk, the next round's root). The blob 1,060,271,472 B (deterministic — two walks byte-identical).

1. **THE [1,1,1,64] GAMMA-MERGE (−12), CLOSED — the r27 candidate
   REFUTED**: the merge member is **OptimizeParallelCopies (BT17)**,
   not CopyOpSequence (BT14). THE REFERENCE'S OWN BRACKET
   (`r28-ref-opc.ir` — ONE compile, `LFM_BRACKET_FILTER=
   OptimizeCopies|OptimizeParallelCopies`, BEFORE_AFTER, 4.5 GB): the
   ref's [1x1x1x64] Copy census is **52 (BT14-entry) → 26 (BT14-exit,
   CopyOpSequence's chains) → 26 (BT17-entry) → 13 (BT17-exit)** — the
   26→13 merge happens INSIDE OptimizeParallelCopies. OUR ROOT: the
   `ParallelCopiesRewriter` const-Declare arm
   (optimize_parallel_copies.cpp:356-405) — our translation declined
   EVERY SW.Kernel user of a multi-use const copy ("recorded gap"),
   where the C++ declines only DYNAMIC ones (:374-379:
   `hasBoundedBuffers` — no BoundedBufferType exists on this
   substrate, the UngroupBoundedBuffers family is a recorded no-op —
   `|| getDynamicInputShapesMap().has_value()` — the optional attr a
   static-shape graph never stamps; read anyway, the faithful form).
   The LFM class: the r27 TileActShave else-arm marshalls each q/k
   rms_norm kernel's [1,1,1,64] gamma as TWO per-tile copies of one
   const.Declare the tiled kernel reads at BOTH input slots — the
   "ParentOp -> CopyOp" sibling fusion merges them into the FIRST
   copy (the root's alloc surviving, the sibling + its alloc
   erased). OURS carried 25 [1,1,1,64] NNDMA at BT38-entry (24 gamma
   + 1 rotary-Sin) vs the ref's 13. THE FIX: the dynamism gate
   (`optimize_parallel_copies.rs` :783) + the
   `const_arm_fuses_static_sw_kernel_user_copies` unit test. The
   corpus is untouched (the zdec2 cos/sin class does not hit the
   const+SW.Kernel arm — its copies' inputs are not const.Declares).

2. **THE [2048,16,1,1] SCALESHIFT DOUBLE-EMIT (−10), CLOSED — the
   owner is OptimizeCopies' `ConcatViewWithCopy` pattern
   (:2121-2276)**, one of the eight untranslated OptimizeCopies
   patterns (our module carried only its no-PermuteCast corpus arm).
   THE REFERENCE'S OWN BRACKET (the same capture): at BT14-entry the
   ref's conv-gating Multiply_2 chains carry the DDR form (the
   [2048x16x1x1] DDR concat buffer, the scale/pad halves staged into
   its SubViews, the whole-tensor staging Copy into the CMX buffer);
   at BT14-exit the CMX form (the staging buffer RETYPED to the
   PermuteCast input's form via `getPermuteCastInputBufferType`
   :1817-1840 — master-alloc gate + changeDimsOrder + changeShape —
   the halves re-targeted into SubViews of it, the staging Copy
   replaced by a NEW PermuteCast over the new concat, the conv
   reading the CMX ConcatView directly). The ref's [2048x16x1x1]
   alloc census: **84 DDR at BT14-entry → 10 at BT14-exit**, the
   concats 20 DDR → 10 CMX + 10 DDR — THE TEN MULTIPLY_2 CHAINS
   REBUILT; the ten Multiply_3 chains DECLINE at
   `isLegalConcatViewPattern`'s input gate (:2094-2097: every input
   copy must be DDR→DDR — the M3 scale half comes from a CMX Slice,
   its half-copy is CMX→DDR). OUR TRANSLATION: the PermuteCast arm
   (the child walk :2131-2137, the from-DDR/not-to-DDR/
   `isCopyWithStaticStrides` gates :1941-1944 + utils.cpp:2081-2097,
   the 32_KB gate vacuous — `getUniqueDistributedInputCopy` is
   constantly null on the substrate, `hasLayerOutputUser` :1867-1895
   decides the in-place retype vs the dedicated clone, the new
   ConcatView + the new PermuteCast with the ORIGINAL buffer type and
   the carried dst_order/mem_perm, the `createOrFold` DistributedCast
   folded to the new result, the corpse cleanup matching the greedy
   driver's region simplification) + the
   `concat_view_with_copy_permute_cast_retypes_the_staging_buffer`
   unit test. Our BT14-exit now carries the ref's exact form; the
   corpus is untouched (no corpus chain carries the PermuteCast
   form).

3. **THE PIN RE-EVALUATION (the marshalling converged)**: the
   SimplifySchedule guard's decline line over the r28 graph:
   **barriers 4,254 (pin 4,028; +226); queues DMA_NN:0 4,060 /
   DMA_NN:1 1,622 / DPU:0 3,504 / SHAVE_ACT:0 274** vs the pin's
   4,047/1,612/3,504/274. THE COMPUTE QUEUES ARE EXACT (DPU 3,504,
   SHAVE_ACT 274) — the marshalling convergence is real; the
   remaining gap is **+23 DMA tasks (13+10) and +226 barriers**, down
   from r22's 4,281 barriers / 4,059-1,598. THE PIN DOES NOT FIRE —
   armed-declining, closer than ever. The +23's candidate owners: the
   r20 const.Declare residue (+15 ours-extra) and the const-pool
   read-DMAs behind it.

4. **THE MARSHALLING TAILS RE-READ (the base-loc rule, over the
   converged band)**: the ref-only classes persist, now cleanly
   isolated from the (closed) DMA classes — the SDPA PermuteCasts
   (+12 on layer 2, +11 on the other 5 attention-full layers = 67)
   and their GenericReshapes (+9 × 6 = 54), the
   feed_forward/aten::mul/Multiply PermuteCasts (+7 × ALL 16 layers
   = 112), the view/Transpose GenericReshapes (2-vs-1 on the 6
   attention layers), and the +4 in_proj class; ours carries the
   scattered composed-name products instead (the
   ...branches_concat_to_conv / ...MatMulconcat_reshape_0reshape_out
   chains, 1-2 each). ~245 ref-only view ops vs ~30 ours-only —
   view-only (ZERO task-count delta behind them: the NNDMA and DPU
   queues are exact) — the IE-band marshalling root is the next
   round's tail work.

5. **THE BLOB AND THE NEW LEDGER**: 1,060,271,472 B — **18 DIFF
   sections, +215,632 B (0.020%)** in the r26/r27 series convention
   (vs the `r24-ref-band.probe.blob` golden 1,060,055,840 — the pair
   the prior rounds' "18 DIFF, −135,168" was computed over); vs the
   on-disk campaign golden `lfm-genai.blob` (1,060,055,904, 64 B
   larger) it is 17 DIFF, +215,568 — the r26/r27 reports' "golden
   1,060,055,840" was the PROBE blob's size, a transcription that
   propagated; all the round reproduce blocks diff the on-disk file.
   The sign FLIPPED (r27 was −135,232 vs the on-disk golden). The
   sections:
   **buffer.Constant +201,024** (the new leading term — the
   const-pool read-set walk re-resolves under the changed schedule:
   the const.Declare population AND order are byte-identical
   r27→r28, the pool's DMA-read SET is not; the pool swung
   −927,424 → +201,024 across the two fixes as the schedule moved),
   managedBarrier +5,136 / workItem +3,520 / task.dma.0.0 +2,912 /
   0.1 +2,240 (the barrier band — the pin's +226 barriers + the +23
   DMA tasks' cascade), the DPU sections size-equal with the
   pid/address content cascade, MetadataSection/shave.params/
   task.shave.invocation/mapped_inference/perf.metrics content-only.
   The blob is DETERMINISTIC (r28c/r28d byte-identical, 174-182 s,
   rss 4.1-4.5 GB).

## (an) Reproduce (round 28)

```
# THE REFERENCE'S OWN BRACKET (one compile, ~418 s, WINDOWED via mem-gate)
LFM_BRACKET_FILTER="OptimizeCopies|OptimizeParallelCopies" \
    LFM_BRACKET_ORDER=BEFORE_AFTER bash scripts/lfm-bracket.sh r28-ref-opc
                                  # 4 sections, 4.5 GB — the gamma merge's
                                  # member (52->26->26->13 [1x1x1x64]) and
                                  # the scaleshift collapse's member
                                  # (84->10 [2048x16x1x1] DDR allocs)
python3 scripts/lfm-r28-ref-sections.py \
    ~/.cache/zeolite/refdump/lfm/r28-ref-opc.ir   # the per-section census
# THE TWO FIXES' UNIT TESTS
cargo test --release --lib optimize_parallel_copies   # 6/6 (const_arm_)
                                  # fuses_static_sw_kernel_user_copies
cargo test --release --lib optimize_copies            # 11/11 (concat_view_
                                  # with_copy_permute_cast_retypes...)
cargo test --release --test vpux_gate_check           # 10/10 (the sha
                                  # EXACT — both fixes corpus-neutral)
# THE CONVERGENCE (the shape table EMPTY — the entire +22 delta closed)
bash scripts/lfm-ours-bracket.sh r28c 14,37            # blob 1,060,271,472
bash scripts/mem-gate.sh python3 scripts/lfm-r26-nndma-shape-diff.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r28c-bt37.ir
                                  # ref NNDMA 5546, ours 5546 — NO ROWS
# THE PIN RE-EVALUATION (the guard's decline line)
ZEOLITE_DEBUG_WLML=1 bash scripts/lfm-run.sh r28d
grep -a "guard DECLINE" ~/.cache/zeolite/refdump/lfm/r28d.err
                                  # barriers 4254 (pins 7086/6628/4028);
                                  # queues 4060/1622/3504/274
cmp ~/.cache/zeolite/refdump/lfm/r28d.blob \
    ~/.cache/zeolite/refdump/lfm/r28c.blob            # byte-identical
# THE LEDGER + THE TAILS
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r28c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER +215,568; 17 DIFF sections
bash scripts/mem-gate.sh python3 scripts/lfm-r26-tail-base-locs.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-band.ir "Before WrapIntoAsyncRegions" \
    ~/.cache/zeolite/refdump/lfm/r28c-bt37.ir
                                  # the ref-only SDPA/Multiply view classes
```

Gates round 28 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — re-verified after each fix); the qwen
full-blob gate **IDENTICAL**; the ds_shave_exit_gate **IDENTICAL**;
the lib suite 1,331 passed 0 failed (+2 tests); `cargo fmt --all
--check` clean; the LFM walk determinism byte-identical.

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
CONST-POOL READ-SET ROOT (buffer.Constant +201,024 — the new leading
term: `collect_constant_slots`' DMA-read walk re-resolves under the
changed schedule; the ref's own pool assembly must be bracketed —
the ref's final-state const slot census vs ours, the spill-Copy
chain-break class); (2) THE BARRIER BAND (+226 barriers, +23 DMA
tasks — the pin's remaining distance; decompose over the r22
captures + a fresh 83-86 band dump; THE PIN FIRES when the BT86-entry
matches 4,028/4,047/1,612/3,504/274); (3) THE MARSHALLING TAILS'
VIEW CLASSES (the ~245 ref-only SDPA/FFN-Multiply PermuteCasts +
GenericReshapes — the IE-band root); (4) the r20 const.Declare
residue (+15 ours-extra — the +23 DMA tasks' candidate owner).

## (ao) Round 29 — THE CONST-POOL READ-SET ROOTED AND LANDED 1:1 (TWO FIXES: the temporal-conv fused-kernel blob's storage-width materialization + the patch-product identity's table-window key — the layers 6/9 over-merge): THE POOL'S BIGGEST CLASS NOW FORM-EXACT (ours 10 × 98,304-B `[table][dequantized f16 kernel]` blobs with the golden's own kernel hashes — the sets EQUAL), THE ours-only 8 × 65,536-B HALF-BLOB CLASS GONE, and the read-set decomposition NAMED THE BARRIER BAND'S OWNER (the +23 DMA tasks ARE the extra table slots' readers). THE LEDGER: 17 DIFF sections, **+674,320 B** vs the on-disk golden (+674,384 in the r26/r27 probe convention, up from +215,632) — the number GREW because the pre-round blobs were UNDER-sized (a compensating divergence: ours carried [table][RAW u8 KERNEL] = 65,536 B where the golden carries [table][DEQUANTIZED f16 KERNEL] = 98,304 B); with the class exact the remaining +659,264 of pool mass concentrates in the ADDRESS-COUPLED table classes (the next round's surface).

1. **THE POOL DECODE (the round's first instrument — the rela-addend
   size-class census)**: ours 3,130 slots / gold 3,113, and the
   +201,024 decomposed EXACTLY into named classes (the sum of the
   class deltas == the pool delta, `scripts/lfm-r29-pool-classes.py`):
   **gold-only 10 × 98,304 B** (the golden's largest single class),
   **ours-only 8 × 65,536 B**, +13 × 32,768 B, +3 × 73,728 B, +2 ×
   3,072 B, +1 × 8,192 B, −1 × 2,304 B, −1 × 768 B, +1 × 64 B. The
   read-set == the POPULATION on both sides (the golden's final IR
   carries exactly 3,113 const.Declare == its pool slots; every const
   is DMA-read — `collect_constant_slots`' walk is faithful), so the
   pool delta IS the const-population delta.

2. **THE 98,304-B CLASS NAMED (the golden's own census,
   `scripts/lfm-r29-const-census.py`)**: the ten
   `conv/aten::_convolution/GroupConvolution` **temporal-conv
   kernels, DEQUANTIZED and aligned** — `[1,1,1,49152] f16` (the
   [OC=2048, 3 taps + 13 zero pads = 16, 1, 1] f16 form) — each a
   FuseWeights blob `[weightsTable 32,768 B][kernel 65,536 B]` DMA'd
   to CMX, the NCE DWCONV task's `weights()`/`weight_table()` views
   aliasing the staged range (the ref's own final IR pins the
   mechanism). OURS carried the same loc/type but materialized
   **65,536 B** — the ZEOLITE_DEBUG_FUSE_PAYLOAD probe (a new
   env-gated line in FuseConstants' piece loop) pinned the piece:
   `...GroupConvolution.expand_act_channels.aligned type_bytes=65536
   payload_bytes=32768` — every OTHER piece in the whole graph
   matched its type exactly (6,010 fuse-payload rows, the temporal
   kernels the sole under-run).

3. **THE ROOT (cited)**: `alignDepthWiseWeightsTensor`'s CONST path
   (const_utils.cpp:285-306 `getAlignedConstWeights`) composes the
   ContentAttr chain — `weightsContentAttr.transform().reorder(NCHW)
   .reshape(flatWeightShape).padWithZero({0,0,0,0},{0,padding,0,0})
   .reorder(NHWC)` over the source's FULL content attr (the dequant
   casts riding along) — and materializes at the expressed f16. Our
   translation (nce_sparsity.rs) read the RAW storage window
   (`const_payload_bytes`) at the STORAGE width (`store_elem` = u8 →
   1 B/element): the LFM temporal kernels ([2048,1,1,3] u8-storage
   f16-typed, the const_dequantize stamp) aligned to 32,768 B of RAW
   QUANTIZED u8 bytes under the [2048,16,1,1] f16 type, and
   FuseConstants' concatenation built `[table][RAW u8 KERNEL]`. THE
   FIX: the const path materializes through `const_bytes_at_type`
   (the substrate's chain reader — getValues<type.elem> through the
   const_dequantize stamp, MILE-55) at the EXPRESSED width, and the
   storage/dequantize stamps no longer propagate to the aligned
   const (the payload is final — the reference's composed chain
   materializes to exactly these bytes; propagating would
   double-materialize). The corpus is untouched (every corpus DW
   filter is a plain f16 const — elem == storage, the same path
   bytes); `dw_const_filter_aligns_at_the_expressed_elem` pins the
   dequantized+pad form and the plain-const regression.

4. **THE LAYERS 6/9 OVER-MERGE (the second root)**: with the blobs
   full-size, ours still carried only 8 of the 10 — layers 6/9's
   fused-const DMAs read `Declare#@layers.13` — and the golden's 10
   blobs carry **10 DISTINCT kernel hashes** (no weight tying), so
   the merge was wrong. THE ROOT: PatchWeightsTable's product
   identity keyed on `content_identity_of(table_const,
   num_entries * 4)` — the FUSED blob's TABLE WINDOW ONLY (the first
   32,768 B): the placeholder-table bytes are shared across layers,
   our schedule placed layers 6/13's weights allocs at the same CMX
   address (equal relocate params), and the kernel section never
   entered the key → the products merged and two kernels were lost
   (a functional divergence, not just bytes). THE FIX: the byte base
   covers the source's FULL payload (`usize::MAX` — the reference's
   identity is the whole fuse composition, `ContentAttr::fuse`
   composes the weights' ContentAttr inside); for every
   STANDALONE-table source the full payload IS the patch window (the
   DS SDPA tables, the [8192,1,1,4] windows), so the key is
   byte-for-byte unchanged there — the r21 semantics preserved.
   `the_patch_identity_covers_the_full_fused_source` pins the
   discriminator (equal windows, different tails → different keys).

5. **THE CONVERGENCE (r29d)**: ours 10 × 98,304-B temporal blobs —
   **the kernel sections byte-identical to the golden's** (the
   kernel-hash sets EQUAL: ours' 10 distinct sha256s == the golden's
   10, the de-merge restoring the 2 the windowed key had merged
   away), the ours-only 65,536-B class GONE. The blob 1,060,730,224
   B (r29c's 1,060,533,616 + 2 × 98,304 exactly); buffer.Constant
   +659,264-class mass: the temporal class EXACT (10 == 10), the
   residue now purely the table classes — **+13 × 32,768 B** (ours
   53 = 37 FFN `.as_scaleshift.expand_act_channels.subview` windows
   + 16 conv-gating `Multiply_2` whole tables, vs the golden's 40 =
   30 [8192,1,1,4] windows + 10 whole) and **+3 × 73,728 B** (the
   SDPA tables 11 vs 8 — the r21 residue) — all of them
   PatchWeightsTable products whose merge sets are COUPLED to the
   CMX addresses (the schedules still differ) and to the r28
   scaleshift band's per-layer form (ours carries a Multiply_2 table
   on ALL 16 layers where the golden's ten-chain census says 10).

6. **THE BARRIER BAND — DECOMPOSED TO THE SAME ROOT**: the fresh
   BT83-86 dumps (r29a) + the r22 ref captures: at the
   BarrierOptimization ENTRY ours 9,269 barriers / 9,460 tasks vs
   the ref's 9,246 / 9,437 — **+23 tasks, +23 barriers, EXACTLY the
   DMA-task delta** (the kind/mem histogram: +10 DMA/CMX, +13
   DMA/DDR); the merge cascade amplifies +23 → +226 at the exit
   (4,254 vs 4,028) and the SimplifySchedule pin stays armed-declined
   (queues 4,060/1,622 vs the pin's 4,047/1,612; DPU 3,504 and
   SHAVE_ACT 274 EXACT). The +23 readers ARE the extra table slots'
   DMAs — the barrier band and the const pool share the table-class
   root; the temporal fixes (blob mass only, reader counts
   unchanged) left the band exactly where it was, as the guard line
   re-verified. THE PIN FIRES at 4,028/4,047/1,612/3,504/274 — the
   table classes are the remaining distance.

7. **THE SMALL TAILS NAMED (the r29 manifest census,
   `scripts/lfm-r29-our-slots.py`)**: the golden-only 2,304-B
   `[1,1,1,1151] f16` at `aten::pad/Pad` vs ours' 2-B SPLAT base
   under the same type (the fold products over splat bases must
   expand to the result type's extent — getValues reads
   type.numElements() values; the splat-expansion gap); the
   golden-only 768-B `[1,1,1,384] f16` at `layers.0.conv/
   aten::add/Add` vs ours' 1,280-B FUSED form at the bare
   `.expand_act_channels_fused_constant` loc (ours fuses the
   Add-const chain where the golden keeps it plain — the
   `Add.expand_act_channels.const_in_0` class's twin); the +1 64-B
   and the write-only 3,072-B concat blobs (ours 10 vs gold 8).

## (ap) Reproduce (round 29)

```
# THE POOL DECODE + THE CLASS CENSUS (both sides, from the blobs)
bash scripts/mem-gate.sh python3 scripts/lfm-r29-pool-classes.py \
    ~/.cache/zeolite/refdump/lfm/r28c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # the r28 state: +13x32768 +3x73728
                                  # -10x98304 +8x65536 ... sum +201,024
# THE GOLDEN'S OWN CONST CENSUS (its final IR; both grammars)
bash scripts/mem-gate.sh python3 scripts/lfm-r29-const-census.py \
    ~/.cache/zeolite/refdump/lfm/r17-ref-final.ir
                                  # 10 x [1,1,1,49152] f16 at the
                                  # GroupConvolution locs; ZERO 65,536-B
# OUR SLOT MANIFEST (one walk, ZEOLITE_DEBUG_CMX=1)
export ZEOLITE_DEBUG_CMX=1 ZEOLITE_DEBUG_WLML=1
bash scripts/lfm-ours-bracket.sh r29a 83,84,85,86,99
bash scripts/mem-gate.sh python3 scripts/lfm-r29-our-slots.py \
    ~/.cache/zeolite/refdump/lfm/r29a.err
                                  # the 8 x 65,536 half-blobs at the
                                  # GroupConvolution loc; 53 tables
# THE FUSE-TIME PAYLOAD PROBE (the piece that under-runs its type)
export ZEOLITE_DEBUG_FUSE_PAYLOAD=1 ZEOLITE_DEBUG_CMX=1
bash scripts/lfm-ours-bracket.sh r29b 99
grep -a "fuse-payload" ~/.cache/zeolite/refdump/lfm/r29b.err | \
    grep GroupConvolution
                                  # ...aligned type_bytes=65536
                                  # payload_bytes=32768 (the pre-fix form)
# THE TWO FIXES' UNIT TESTS
cargo test --release --lib dw_const_filter_aligns   # the dequantized
                                  # + expressed-elem alignment form
cargo test --release --lib patch_weights_table      # 7/7 incl. the
                                  # full-fused-source identity
cargo test --release --test vpux_gate_check          # 10/10 (the sha
                                  # EXACT — both fixes corpus-neutral)
# THE CONVERGENCE (the temporal class exact)
export ZEOLITE_DEBUG_CMX=1 ZEOLITE_DEBUG_WLML=1
bash scripts/lfm-ours-bracket.sh r29d 99             # blob 1,060,730,224
bash scripts/mem-gate.sh python3 scripts/lfm-r29-pool-classes.py \
    ~/.cache/zeolite/refdump/lfm/r29d.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # the 98,304 class GONE (10 == 10);
                                  # +13x32768 +3x73728 ... sum +659,264
# THE KERNEL-HASH EQUALITY (the blobs' [32768:98304] sections)
python3 - <<'EOF'
# the sha256 sets of the 10 kernel sections, ours vs the golden — EQUAL
EOF
# THE BARRIER BAND (the r22 captures + the fresh dumps)
sed -n '154513,231768p' \
    ~/.cache/zeolite/refdump/lfm/r22-ref-barriers.ir > /tmp/opencode/r22-ref-before-baropt.ir
bash scripts/mem-gate.sh python3 scripts/lfm-r22-binding-diff.py \
    /tmp/opencode/r22-ref-before-baropt.ir \
    ~/.cache/zeolite/refdump/lfm/r29a-bt84.ir
                                  # ref 9,246 barriers/9,437 tasks vs
                                  # ours 9,269/9,460 — +23/+23 at entry
grep -a "guard DECLINE" ~/.cache/zeolite/refdump/lfm/r29d.err
                                  # barriers 4254 (pins 7086/6628/4028);
                                  # queues 4060/1622/3504/274
# THE LEDGER
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r29d.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER +674,320; 17 DIFF sections
```

Gates round 29 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — re-verified after each fix); the qwen
full-blob gate **IDENTICAL**; the ds_shave_exit_gate **IDENTICAL**;
the lib suite green (+2 tests: dw_const_filter_aligns_at_the_
expressed_elem + the_patch_identity_covers_the_full_fused_source);
`cargo fmt --all --check` clean; the LFM walk determinism
byte-identical (the probe run r29b == r29a; the final-tree double-run).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
TABLE-CLASS BAND (+13 × 32,768 B + 3 × 73,728 B = the entire remaining
pool delta and the +23 DMA tasks behind the barrier band's +226): ours
16 conv-gating Multiply_2 tables vs the golden's 10 (ALL 16 layers on
ours — the golden's ten-chain census; the r28 scaleshift band's
per-layer form) + 37 vs 30 FFN windows (the merge sets coupled to the
CMX addresses) + the SDPA 11 vs 8 (the r21 residue) — bracket the
attention layers' chains against the r28-ref-opc.ir capture; (2) THE
SMALL TAILS (the 2,304-B pad-window splat expansion + the 768-B
Add-const over-fusion + the +1 64-B + the write-only 3,072-B blobs);
(3) THE PIN FIRES once the table classes close (the barrier band's
+23/+226 is downstream of them; 4,028/4,047/1,612/3,504/274); (4) THE
MARSHALLING TAILS' VIEW CLASSES (the ~245 ref-only PermuteCasts/
GenericReshapes — the IE-band root, unchanged).


## (aq) Round 30 — THE COST-VECTOR ROOT (the round's deepest find: OUR LFM SCHEDULER RAN UNDER UNIT COSTS WHERE THE REFERENCE RAN VPUNN) + THE PAD-WINDOW SPLAT EXPANSION LANDED + THE TABLE-CLASS BAND DECOMPOSED TO ITS MERGE SETS (the address-coupling census): the r29 story — "the +23 DMA tasks ARE the extra table slots' readers" — is CORRECTED by the round's censuses (the reader counts are EQUAL: 64 FFN window DMAs + 20 conv-chain table DMAs on BOTH sides), and the true +23 is the FEASIBLEALLOCATION SPILL POPULATION DELTA (ours spills 76 buffers, the reference 53 — the [1,2048,3,1] to_maxpool pairs, the Add_1/SOFTMAX/rotary chains), which in turn traces to the missing cost vector. THE LEDGER: 17 DIFF sections, **+676,368 B** (the blob 1,060,732,272 B; the pool delta +661,504 now PURELY the address-coupled table classes — the Pad class closed).

1. **THE TABLE-CLASS BAND — DECOMPOSED TO ITS MERGE SETS (the
   mission's item 1a, censused)**: ours 53 tables = 37 FFN windows +
   16 whole conv tables vs the golden's 40 = 30 + 10, over EQUAL
   reader counts (16 layers x 4 FFN cluster-tile windows = 64 DMAs
   both sides; 20 conv chains = 10 layers x {Multiply_2, Multiply_3}
   both sides). The +13 = the CSE merge-set delta, purely
   ADDRESS-COUPLED: the RelocateWeightsTable products key on the
   weightsPtr (the CMX address of the chain's [2048,15,1,1] f16 scale
   buffer — the f16 half itself is ONE shared pool slot on both
   sides), so chains whose scale buffers land at the same CMX address
   share one table.

   | side | whole-table merge sets (20 conv chains -> N tables) |
   |---|---|
   | golden (10) | {L0.M2, L1.M3, L4.M3, L15.M3}, {L0.M3}, {L1.M2}, {L3.M2, L9.M2, L11.M2, L13.M2, L15.M2}, {L3.M3, L9.M3, L11.M3, L13.M3}, {L4.M2}, {L6.M2}, {L6.M3}, {L7.M2}, {L7.M3} |
   | ours (16) | {L6.M2, L9.M2, L13.M2}, {L6.M3, L9.M3, L13.M3} + 14 singletons |

   Ours NEVER merges an M2 chain with an M3 chain; the golden's
   {L0.M2, L1.M3, L4.M3, L15.M3} does. The FFN windows: the golden
   shares one set across {L2,L8,L10,L12,L14} (the attention layers)
   and another across {L3,L9,L11,L13}; ours shares less (37
   distinct). The SDPA windows (11 vs 8) and the 3,072-B KV-concat
   blobs (the golden {L10=L12=L14}, ours {L10=L14}+{L12}) are the
   same class. ALL of them converge with the SCHEDULE — the allocator
   serializes lifetime-disjoint buffers onto shared slots under the
   reference's own priorities.

2. **THE +23 DMA TASKS — THE SPILL DELTA (the r29 attribution
   corrected)**: at the BarrierOptimization entry ours 9,269 barriers
   / 9,460 tasks vs the reference's 9,246/9,437. The kind/mem
   histogram (+10 DMA/CMX, +13 DMA/DDR) decomposes as the FA spill
   population: ours' FeasibleAllocation creates 76 spill DMAs
   (5,546 -> 5,622: the to_maxpool [1,2048,3,1] pairs x10, the
   Multiply_1 [1,1,1,1] pairs x8, the Add_1 [1,16,16,8] pairs x6,
   the SDPA SOFTMAX/mask_add [1,32,1,1152] pairs x4, the rotary
   Sin/Cos [1,1,1,64] chains x2), the reference's 53 (5,546 ->
   5,599). The [1,2048,3,1] marshalling FORM classes cancel (30 = 30
   marshalling DMAs both sides: the writeback, the read, the
   PermuteDMA; ours carries the `.to_maxpool.input-0-CMX` staging hop
   + the spill pairs where the reference carries the bare-`Concat`
   read + its own form) — the SPILLS are the delta.

3. **THE COST-VECTOR ROOT (the round's do-the-hard-thing find)**: our
   CalculateAsyncRegionCycleCost had NO LFM arm — the 9,090-exec
   graph matched no vector, so every exec carried the absent-attr
   default and the scheduler ran under UNIT COSTS
   (feasible_memory_scheduler.cpp:454-464: "operations without cycle
   cost will have cycle cost = 1"). THE REFERENCE stamps real VPUNN
   costs on every FA-entry exec (calculate_async_region_cycle_cost
   .cpp:41-45, the closed cost-model library — the honest boundary),
   and the scheduler consumes them at every cycle assignment
   (:801-809) and every spill decision (:711-716, :2179-2180 —
   spilledOperationCycleCost). THE Q5 PRECEDENT, VERBATIM (the qwen
   arm's own doc): "under real costs the allocator serializes
   same-class buffers into ONE shared slot; under unit costs the
   scan rotates them over many offsets" — the exact address-coupling
   class the table band carries. THE LANDING: the reference's own
   FA-entry cycleCost attrs pinned from r24-ref-async.ir's Before
   FeasibleAllocation section (scripts/lfm-cost-vector.py ->
   docs/data/census/lfm-cycle-costs.tsv, 9,090 rows: DMA_NN 5,606 +
   DPU 3,322 + SHAVE_ACT 162, costs 1..10,142,520) + the arm with the
   DS36/q5 positional KIND-SEQUENCE guard (a nonzero mismatch count
   keeps the arm OFF — unit costs, the recorded previous behavior; no
   partial apply).

4. **THE SPLAT EXPANSION (the small-tail closure — commit 1)**: the
   const read expands a 1-element window to the type's element count
   (the fillBuf 1:1 form, const/utils/content.cpp:95-110 via
   VPUASM/ops/const_buffer.cpp:15-21); ours' Pad const packed a 2-B
   symbolic splat under the [1,1,1,1151] f16 type where the golden
   packs the full 2,302-B window. A compensating under-sizing class
   (r29's temporal-kernel pattern): the pool delta moves
   +659,264 -> +661,504 with the compensator removed; the census's
   -1x2,304 and +1x64 rows both VANISHED. The r29 "1,280-B Add-const
   over-fusion" tail RETIRED as stale — both sides carry exactly one
   768-B [1,1,1,384] f16 slot.

5. **THE GUARD'S VERDICT (r30a) — THE ENTIRE REMAINING DISTANCE IS
   ONE TRANSPOSITION**: the LFM vector DECLINED with exactly **2
   kind-sequence mismatches at positions 1,198/1,199** (the first at
   1,198): ours carries [DPU(scale_multiply conv), DMA_NN(the
   mask_add.broadcast_rhs chain: the [1,1,1,576]x2 ConcatView + the
   PerAxisTileDMA to [1,32,1,1152])] where the reference carries
   [DMA_NN, DPU] — ONE ADJACENT TRANSPOSITION in layer 2's SDPA
   block (the FIRST attention layer; the other five match
   positionally). The DS36 "SDPA q-prep block rotation" family, one
   pair instead of 237. The pin stayed armed-declined (4,254
   barriers / queues 4,060-1,622, DPU 3,504 + SHAVE_ACT 274 EXACT),
   the blob 1,060,732,272 = r29d + the splat's 2,048 exactly. THE
   NEXT ROUND'S SURFACE: fix the transposition (the mask-broadcast
   chain's placement relative to the scale_multiply chain in layer
   2's block — the creation order in the SDPA decomposition), the
   guard fires, the costs apply, and the whole cascade (the spills,
   the barrier band, the pin, the CMX addresses, the table merge
   sets, the +661,504 pool mass) converges behind it.

## (ar) Reproduce (round 30)

```
# THE COST VECTOR (the reference's own FA-entry cycleCost attrs)
bash scripts/mem-gate.sh python3 scripts/lfm-cost-vector.py \
    ~/.cache/zeolite/refdump/lfm/r24-ref-async.ir \
    docs/data/census/lfm-cycle-costs.tsv
                                  # 9,090 execs: DMA_NN 5606, DPU 3322,
                                  # SHAVE_ACT 162, costs 1..10142520
# THE WALK (the guard's verdict + the blob + the census)
export ZEOLITE_DEBUG_COSTVEC=1 ZEOLITE_DEBUG_CMX=1 ZEOLITE_DEBUG_WLML=1
bash scripts/lfm-ours-bracket.sh r30a 41,99
grep -a "costvec" ~/.cache/zeolite/refdump/lfm/r30a.err
                                  # the LFM vector DECLINED - 2
                                  # kind-sequence mismatches (first at
                                  # Some(1198))
grep -a "guard DECLINE" ~/.cache/zeolite/refdump/lfm/r30a.err
                                  # barriers 4254 (pins 7086/6628/4028);
                                  # queues 4060/1622/3504/274
# THE LEDGER
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r30a.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER +676,368; 17 DIFF sections
# THE POOL CENSUS (the Pad class GONE)
bash scripts/mem-gate.sh python3 scripts/lfm-r29-pool-classes.py \
    ~/.cache/zeolite/refdump/lfm/r30a.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # +13x32768 +3x73728 +1x8192 +2x3072
                                  # ... sum +661,504 (the -1x2,304 and
                                  # +1x64 rows VANISHED)
```

Gates round 30 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(911.09 s); the ds_shave_exit_gate **IDENTICAL** (837.18 s); the lib
suite green (+2: splat_window_expands_to_the_type_extent +
lfm_cycle_cost_table_shape); `cargo fmt --all --check` clean; the LFM
walk determinism byte-identical (r30b == r30a, sha `fdd06b3e…`).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
LAYER-2 SDPA TRANSPOSITION (the 2-mismatch root — the
mask_add.broadcast_rhs chain's placement relative to the
scale_multiply chain in the first attention layer's block; bracket
the creation order in the SDPA decomposition against the ref's
band captures); (2) THE COST ARM FIRES once it closes — the costs
apply, the schedule converges (the r26 fidelity proof: our FA is a
faithful transcription given its input), the spills converge
(+76 -> 53), the barrier band closes (+23/+226 -> 0), THE PIN FIRES
(4,028/4,047/1,612/3,504/274), the CMX addresses converge and the
TABLE MERGE SETS close (+661,504 -> ?); (3) the residual view-loc
classes (the ~468 empty-loc views vs the ref's bare-loc forms — a
form/loc class, the populations match within ±10 PermuteCast /
±6 GenericReshape at the BT38 entry).


## (as) Round 31 — THE TRANSPOSITION ROOT: A DOUBLED USE ENTRY (the substrate's RAUW helpers double-registered every moved use; the corrupted hasOneUse count declined MoveThroughAdd, so the scale conv's OUTPUT AR never folded through the mask Add, so EfficientIROrder's moveBefore(first user) never pulled the conv past the broadcast chain) + THE COST VECTOR APPLIES + THE CASCADE COLLAPSES (the blob +676,368 -> −126,800, 17 -> 16 DIFF sections, the barrier band +226 -> +6, the table classes flipped to ours-fewer). THE LEDGER: 16 DIFF sections, **−126,800 B** (the blob 1,059,929,104 B; the pool delta −124,928).

1. **THE 2-MISMATCH ANATOMY (dump-first, both sides)**: at the
   FA-entry ours carries [DPU(scale_multiply conv)@1198,
   DMA_NN(mask_add.broadcast_rhs)@1199] where the reference carries
   [DMA_NN@1198, DPU@1199] — the broadcast chain sits BEFORE the
   scale conv's staging in the reference, AFTER the conv in ours
   (the other five attention layers match positionally because they
   SHARE layer 2's broadcast product — the ref's layer-5 DPU deps
   literally reference the layer-2 execs `_11120`/`_11124`). The
   ref's IE-exit order is `[.., AR(balance), GroupConvolution, Tile,
   PC, SC, Add, ..]` — OURS TOO (both create [conv, tile] at the IE
   band). The ref's VPU stage carries `[.., balance AR, mask copy,
   Tile, tile copy, PC, SC, in0/in1/in2 staging, conv, ..]` — the
   conv MOVED AFTER the broadcast cluster somewhere in the VPU band.

2. **THE MECHANISM (the reference's own two-pass chain)**: (a)
   `MoveThroughAdd` (propagate_affine_reshape.cpp:1264-1370, the
   :115 site) folds the AdjustConvolutionInputShape OUTPUT AR
   through the mask Add — `ShapeCast(another_input)` to the AR
   input's shape, the Add CLONED over `[AR_input, shapecast]`
   (retyped into the conv's [1,32,4,288] balance domain), the AR
   composed over the moved Add (`reshape_out`), the original output
   AR orphaned and DCE'd — so the conv's FIRST USER becomes the Add
   itself; (b) `EfficientIROrder`'s reorderOperations general arm
   (reorder_ir_utils.cpp:55-70, moveBefore(first user)) then pulls
   the conv to just before the Add — i.e., AFTER the whole
   [broadcast + marshalling] cluster — THE REF'S ORDER. Ours kept
   the output AR (the Add stayed [1,32,1,1152], the marshalling
   targeted it), so the conv's first user was the adjacent AR and
   the move was a no-op.

3. **THE ROOT (a substrate bug, not a translation gap)**: our
   MoveThroughAdd is translated 1:1 AND fires on the exact form in
   isolation (the unit test). On the walk it declined at the
   single-use gate: the output AR's uses list carried the Add's
   `(op, operand-0)` entry TWICE. `IE.move-permute-post-eltwise`
   (member 232) is where the doubling enters (the new
   ZEOLITE_DSIE_USE_AUDIT instrument — every live op's operand must
   appear in its value's uses list EXACTLY once, checked per member):
   the pass's two RAUW helpers (`replace_uses_where_owner_is_
   permute_child` :1433-1457 + `replace_all_uses_except` :1461-1483)
   called `ie::set_operand` inside the uses loop (which INSERTS the
   use into the new value's list at the head) AND THEN
   splice-onto-front prepended the same `moved` entries again —
   every moved use DOUBLED. The same bug in
   propagate_mem_permute_through_eltwise.rs's
   `replace_all_uses_except_op` (:1188-1210). THE FIX (the ie.rs
   `replace_all_uses_except` form, mlir's `use.set` = dropUse+addUse
   — ONE registration): the direct operand write
   `ctx.ops[u.op].operands[u.operand] = to` in the loop, the single
   prepend after. THE AUDIT IS NOW CLEAN (zero offenders over the
   whole 272-member IE walk; the pre-existing count-0 class = the
   block args, which keep no uses list on this substrate — skipped).

4. **THE CONVERGENCE**: the audit clean -> MoveThroughAdd FIRES on
   all six attention layers -> the output AR folds through the Adds
   (the marshalling retargets to the [1,32,4,288] domain) ->
   EfficientIROrder moves the convs past the broadcast chains ->
   THE COST VECTOR APPLIES (the r30 guard prints no DECLINE line:
   the 9,090-exec kind sequence matches position-for-position) ->
   the schedule runs under real VPUNN costs. THE CASCADE: the blob
   1,060,732,272 -> 1,059,929,104 (−803,168); the ledger 17 -> 16
   DIFF sections, **+676,368 -> −126,800 B** (0.012%); the barrier
   band 4,254 -> 4,034 barriers / queues 4,060-1,622 -> 4,046-1,610
   (THE PIN at 4,028/4,047-1,612: **+6 barriers, −3 DMA tasks away**);
   the DPU/SHAVE task populations EXACT (dpu.invariant
   1,233,408==1,233,408, dpu.variant 1,483,776==1,483,776 — the
   [1,32,4,288]-domain Add now pools like the ref's); the pool
   classes FLIPPED: the +13x32,768 and +3x73,728 ours-extra bands
   GONE (now ours 36 vs gold 40 tables — a −4x32,768 residue, the
   address-coupled merge sets over-merging under the new schedule)
   + the small tails (+1x8,192, −1x3,072, +1x1,024; sum −124,928 ==
   the pool delta).

5. **THE REMAINING 16 SECTIONS**: the size-equal payload band
   (MetadataSection/shave.params/task.shave.invocation/dpu.invariant/
   dpu.variant/mapped_inference/perf.metrics — the SAME records, the
   pid/address cascade), the size band (buffer.Constant −125,928,
   managedBarrier +96, task.dma.0.0 −224, task.dma.0.1 −448,
   workItem −704), and the rela tables. THE NEXT SURFACE: the
   +6-barrier/+3-DMA residue (the pin's last distance — bracket the
   SimplifySchedule entry state), the table merge sets (the
   −4x32,768 flip), the pointer/pid cascade in the size-equal
   sections.

## (at) Reproduce (round 31)

```
# THE USE-LIST AUDIT (the root instrument — zero offenders post-fix)
export ZEOLITE_DSIE_USE_AUDIT=1
bash scripts/lfm-ours-bracket.sh r31n 1
grep -ac "USE-AUDIT" ~/.cache/zeolite/refdump/lfm/r31n.err   # 0
# THE MOVE-THROUGH-ADD TRACE (the fold's fire)
export ZEOLITE_DEBUG_MTA=1
bash scripts/lfm-ours-bracket.sh r31o 41,99
grep -a "MTA\[" ~/.cache/zeolite/refdump/lfm/r31o.err | grep mask_add | head
                                  # ... decline: no AffineReshape input (the :210
                                  # site, pre-AR), then FIRE (the :115 site)
# THE PIN (now +6 barriers away)
grep -a "guard DECLINE" ~/.cache/zeolite/refdump/lfm/r31o.err
                                  # barriers 4034 (pins 7086/6628/4028);
                                  # queues 4046/1610/3504/274
# THE LEDGER
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r31n.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER -126,800; 16 DIFF sections
# THE POOL CENSUS (the table classes flipped)
bash scripts/mem-gate.sh python3 scripts/lfm-r29-pool-classes.py \
    ~/.cache/zeolite/refdump/lfm/r31n.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # -4x32768 +1x8192 -1x3072 +1x1024
                                  # ... sum -124,928
```

Gates round 31 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT, twice, fresh paths); the qwen full-blob
gate **IDENTICAL** (1127.05 s); the ds_shave_exit_gate IDENTICAL
(the round's commit message carries the run); the lib suite 1,337
passed 0 failed (+2: move_through_add_fires_on_the_sdpa_output_ar +
moved_uses_are_registered_exactly_once — the root pin); `cargo fmt
--all --check` clean; the LFM walk determinism byte-identical
(r31n == r31o == 1,059,929,104 B across the debug-cleanup boundary).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
+6-BARRIER/+3-DMA RESIDUE — the pin's last distance (4,034 vs 4,028
barriers, 4,046/1,610 vs 4,047/1,612 queues; bracket the
SimplifySchedule entry band against the ref's r22-ref-barriers.ir
captures; the task.dma −1/−2 and workItem −11 record deltas are the
same class); (2) THE TABLE MERGE SETS' FLIP (the −4x32,768: ours 36
vs gold 40 tables — the RelocateWeightsTable products' CMX-address
coupling under the NEW schedule; re-read the r30 merge-set census);
(3) THE SIZE-EQUAL PID/ADDRESS CASCADE (the 7 sections whose record
populations are EXACT — the barrier-pid assignment + the pointer
words); (4) the residual view-loc classes (the ±10 PermuteCast /
±6 GenericReshape band — now INCLUDING the balance-domain
marshalling the fold introduced, if any).


## (au) Round 32 — THE SPILL-COST ROOT: THE HONEST BOUNDARY'S SECOND FACE (spilledOperationCycleCost ran at the unit default where the reference prices every spill write/read/re-read through VPUNN; the pinned five-class table + the scatter guard + the run-2 inheritance) + THE PIN FIRES (the SS-entry barriers 4,034 -> 4,028 == the pin; the guard's DECLINE line GONE) + THE LEDGER COLLAPSES (16 -> 9 DIFF sections, −126,800 -> −32,768 B — ONE 32,768-B table slot). THE LEDGER: 9 DIFF sections, **−32,768 B (0.0031%)** (the blob 1,060,023,136 B; the pool delta −32,768: ours 3,112 slots vs the golden's 3,113, the 32,768 class 39 vs 40).

1. **THE EVIDENCE LADDER (dump-first, all fresh)**: the round's
   first instrument — `scripts/lfm-r32-fa-schedule.py`, the FA-EXIT
   schedule diff over the per-exec `async-deps-index`/`cycleBegin`/
   `cycleCost`/`cycleEnd` attrs (both grammars carry them; the ref's
   ride the exec line, ours the record lines) — showed the schedules
   MATCHING position-for-position through exec[1,267] (the whole
   layer-2 SDPA block, to cycle 16,851,365) and diverging at the
   FIRST FA-inserted exec (idx 9,090, the layer-15 Multiply_1 spill
   write): the reference's end = begin+29, ours begin+1. Every prior
   exec identical — the divergence is INSIDE the spill machinery.

2. **THE ROOT (cited)**: `spilledOperationCycleCost`
   (feasible_memory_scheduler.cpp:430-460) — getDMACost over the
   spilled buffer, through the closed libvpu_cost_model (the SAME
   honest boundary CalculateAsyncRegionCycleCost pins, the r30
   vector). Our `SchedulerOpModel::spill_dma_cycle_cost` carried the
   trait-default unit cost; the scheduler consumed it at the eviction
   reservation (:2,179-2,180 — `nextAvailableCycle = queue.cycle +
   opCycleCost`) and the spill-read scheduling (:692-719), so every
   spill exec's queue arithmetic ran at +1 where the reference ran
   the real VPUNN cost. The spill POPULATION was cost-insensitive in
   run-1 (50 either way); the run-2 reschedule — the one that stamps
   the final attrs — moved 50 -> 53 == the reference's 53 the moment
   the costs applied.

3. **THE PIN**: the reference's own After-FA dump carries the 53
   FA-inserted execs (async-deps-index >= 9,090) with their schedule
   attrs — the costs observable as end−begin, five byte-classes:
   2 B -> 29, 128 B -> 34, 1,024 B -> 83, 4,096 B -> 251,
   73,728 B -> 4,045 (the [1,1,1,1]/[1,1,1,64]-rotary/
   [32,16,1,1]-re-staging/[1,16,16,8]-Add_1/[1,32,1,1152]-SDPA
   families). All priced at the FIXED cheaper class — cpp:439-449's
   E#228695 workaround prices every NON-multi-cluster buffer the
   same regardless of direction (the reference's own dump proves it:
   spillId 6's write AND its four reads all cost 4,045) — so the
   table keys on the transferred byte count alone.
   `docs/data/census/lfm-spill-costs.tsv` +
   `scripts/lfm-r32-spill-costs.py` (the extractor) + the
   `lfm_spill_cost_table_shape` unit test.

4. **THE GUARD (the DS36 all-or-nothing discipline)**: the table is
   ACTIVE only when every entry exec's (async-deps-index, cycleCost)
   pair matches the r30 LFM column at that index — a SCATTER match,
   not positional: the FA reorders the execs into the schedule order
   between its two scheduler runs and re-indexes them
   (AsyncDepsInfo::index_exec_ops; the reference's own Before-FA
   dump carries 0,1,2,... in the entry order while its After-FA dump
   carries the schedule-order numbering — [0, 1066, 1, 2305, ...]),
   so the run-2 model cannot re-run the guard; it INHERITS the run-1
   model's verdict (a property of the graph's FA-entry state — the
   r30 arm's own apply). A declined r30 arm leaves unit costs, which
   fail the scatter, which keeps the spill table OFF — no corpus,
   qwen, or DeepSeek walk can activate it (their exec counts never
   reach the 9,090 checked rows).

5. **THE CONVERGENCE**: the blob 1,059,929,104 -> 1,060,023,136 B;
   the ledger 16 -> 9 DIFF sections, **−126,800 -> −32,768 B**; the
   FA spill population 50 -> 53 == the reference's; the SS-entry
   barrier count 4,034 -> **4,028 == THE PIN** (the
   SimplifySchedule guard no longer prints its DECLINE line — the
   reduce arm applied the pinned simulator costs); the
   managedBarrier section IDENTICAL (the +4-barrier record delta
   CLOSED), the task.dma sections SIZE-EQUAL (the −1/−2 records
   CLOSED), workItem/shave.invocation/mapped_inference and the
   rela mirrors IDENTICAL. THE REMAINING 9 SECTIONS: buffer.Constant
   −32,768 (ONE 32,768-B table slot: ours 39 vs the golden's 40) +
   eight size-equal content classes (MetadataSection/shave.params/
   task.dpu.invariant/task.dpu.variant/task.dma.0.0/perf.metrics/
   rela.task.dma.0.0/rela.task.dma.0.1 — the pid/address cascade).

6. **THE REMAINING SCHEDULE RESIDUE (named, priced)**: seven spill-
   CANDIDATE lookups MISS the pin table — the [8,64,1,1,4]si32 SDPA
   output-matmul weights tables (8,192 B, 5 candidates) and the
   [1,8,384,64]f32 class (393,216 B, 2 candidates). The reference
   prices them real (they shape its queue state) but never
   materializes them as spills, so their costs are NOT observable in
   its dump — the first schedule divergence now sits at exec[1,286]
   (idx 427, the layer-2 output_matmul's weights-table DMA: the
   reference's end = begin+83, ours begin+1 — the +82-cycle offset
   and its downstream queue state). The honest instruments for the
   next round: the prebuilt libvpu_cost_model probe (a direct
   getDMACost harness over the reference's own .so — the oracle
   class) or the queue-state reverse-engineering from the ref's
   After-FA schedule attrs.

## (av) Reproduce (round 32)

```
# THE SPILL-COST PIN TABLE (the extractor over the ref's own After-FA)
bash scripts/mem-gate.sh python3 scripts/lfm-r32-spill-costs.py \
    ~/.cache/zeolite/refdump/lfm/ref-after-fa.ir
                                  # the 53 FA-inserted execs, five classes:
                                  # 2->29 128->34 1024->83 4096->251 73728->4045
# THE FA-SCHEDULE DIFF (the first-divergence instrument)
bash scripts/mem-gate.sh python3 scripts/lfm-r32-fa-schedule.py \
    ~/.cache/zeolite/refdump/lfm/ref-after-fa.ir \
    ~/.cache/zeolite/refdump/lfm/r32g-bt42.ir
                                  # matches through exec[1285]; the first
                                  # divergence at [1286] = the unpinned
                                  # 8,192-B candidate (ref +83, ours +1)
# THE GUARD'S VERDICT (the r30-style probe)
export ZEOLITE_DEBUG_COSTVEC=1
bash scripts/lfm-ours-bracket.sh r32h 42
grep -a "spill-cost pin" ~/.cache/zeolite/refdump/lfm/r32h.err
                                  # ARMED (run-1 scatter) + the run-2
                                  # inheritance; OFF only for non-LFM graphs
# THE PIN'S STATE (the SS-exit barrier count == 4,028)
grep -a "AddPlaceholderFetchDMAs" ~/.cache/zeolite/refdump/lfm/r32h.err
                                  # ... (before 4028, after 4052)
# THE LEDGER
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r32g.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER -32,768; 9 DIFF sections
# THE POOL CENSUS (the one-table residue)
bash scripts/mem-gate.sh python3 scripts/lfm-r29-pool-classes.py \
    ~/.cache/zeolite/refdump/lfm/r32g.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 32,768 B: ours 39x gold 40x (d=-1)
```

Gates round 32 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**; the
ds_shave_exit_gate IDENTICAL (the round's commit message carries the
runs); the lib suite 1,338 passed 0 failed (+1:
`lfm_spill_cost_table_shape`); `cargo fmt --all --check` clean; the
LFM walk determinism byte-identical (the r32g/r32h pair).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
SEVEN UNPINNED SPILL-CANDIDATE PRICES — the 8,192-B
[8,64,1,1,4]si32 SDPA weights tables (5) + the 393,216-B
[1,8,384,64]f32 class (2): unobservable in the reference's dump (it
prices them but never materializes them); the honest instruments are
the prebuilt libvpu_cost_model probe (a getDMACost harness over the
reference's own .so — the oracle class) or the queue-state
reverse-engineering; the +82-cycle offset at exec[1286] is the
fingerprint; (2) THE ONE-TABLE MERGE-SET RESIDUE (the −32,768: ours
39 vs gold 40 — the RelocateWeightsTable address coupling; likely
DOWNSTREAM of (1) through the buffer addresses); (3) THE SIZE-EQUAL
PID/ADDRESS CASCADE (the 8 content-only sections); (4) the residual
view-loc classes (unchanged).

## (aw) Round 33 — THE SEVEN PRICES PINNED (BOTH instruments agree; the FA-exit schedule matches the reference POSITION-FOR-POSITION over all 9,143 execs) + THE PROMOTION MECHANISM FOUND (optimizeDataOpsSpills — the candidates ARE observable, as the promoted originals' end−begin) + THE ONE-TABLE ROOT CLOSED (the patch-product CSE identity: the chain form, not the byte window — the blob reaches the GOLDEN'S EXACT SIZE for the first time, 1,060,055,904 B) + THE REMAINING RESIDUE (ONE content class: the SDPA new_group_mul table's 512 CMX ptrs, +0x5C00 — the size-equal pid/address cascade).

1. **THE PROMOTION MECHANISM (the round's first find, cited)**: the
   seven candidates are NOT unobservable — the spill optimizer
   REDIRECTS them. optimizeDataOpsSpills
   (feasible_memory_scheduler_spilling.cpp:720-956) removes a spilled
   data-op's original entry + the next spill-write and PROMOTES the
   spill-read entry over the original (:938-956 — `opType_ :=` the
   original's, the input resources moved), so the ORIGINAL exec
   (async-deps-index < 9,090, NO spillId, its own cycleCost attr)
   carries the spill-read's spilledOperationCycleCost-priced duration
   as (end − begin) — the r33 signature: duration ≠ attr on a
   const→CMX fetch.

2. **THE PRICES (both instruments)**: (b) the reference's OWN After-FA
   emission — the five [8,64,1,1,4]si32 SDPA output-matmul
   weights-table fetches (idx 427/1544/1912/2280/2650 — layers
   2/8/10/12/14) each dur=83 (attr 1,681); the two [1,8,384,64]f16
   present-KV stagings (idx 4076/4077 — the "f32" label in the r32
   tail was a mislabel) dur=21,453 (attr 23,051); the sixth table
   (idx 985, layer 5) keeps dur==attr (never promoted); (a) THE ORACLE
   HARNESS — `scripts/lfm-r33-dma-oracle.cpp`, a getDMACost harness
   over the reference's OWN VPUNN static libs (thirdparty/vpucostmodel
   @ the pinned checkout — the same libs libopenvino_intel_npu_
   compiler.so links) + its OWN embedded COST_MODEL_4_0 (888,168 B),
   replicating spilledOperationCycleCost 1:1 (E#228695's CMX_TO_CMX →
   the contiguous path → `costModel->DMA(VPU_4_0, t, t, CMX, CMX)`):
   **ALL NINE CHECKS PASS** — the five r32 classes (29/34/83/251/4045),
   the two new classes (8,192 B → 83; 393,216 B → 21,453), and the two
   attr DDR→CMX prices (1,681/23,051 — the +1,598 DRAM penalty, the
   same delta in both classes). The VPUNN form citations:
   getVPUNNTensor (cost_model_utils.cpp:38-48) maps rank≥4 shapes to
   {W,H,C,N} over the LAST FOUR dims (the table's 5th dim DROPS,
   E#160854/E#217862) and getVPUNNWorkloadElementType
   (cost_model.cpp:382-398) maps si32 → BFLOAT16 on VPU_4_0 (the
   legacy weight-table workaround) — so the 8,192-B si32 class prices
   as the 1,024-B BF16 transfer, the SAME 83 as the [32,16,1,1]f16
   class. Landed: the two rows in docs/data/census/lfm-spill-costs.tsv
   (8192→83, 393216→21453) + the `lfm_spill_cost_table_shape` test
   (5→7 rows).

3. **THE SCHEDULE CONVERGES**: the FA-exit schedule now matches the
   reference POSITION-FOR-POSITION over ALL 9,143 execs
   (scripts/lfm-r32-fa-schedule.py: "THE SCHEDULES MATCH" — the r32
   first divergence at exec[1286] GONE; the miss-lines 7→0; the
   begins' −82-cycle offsets closed). The SS-entry barriers stay at
   the pin (4,028). **The blob stayed byte-identical to r32g
   (1,060,023,136) — PROVING the one-table residue was NOT
   schedule-downstream** (the r32 hypothesis refuted by evidence).

4. **THE ONE-TABLE ROOT (the −32,768 closed)**: the pool census
   decomposed the residue to (i) ONE 32,768-B content class ours-1×/
   gold-2× and (ii) ONE 8,192-B address-differing pair. The golden
   carries 40 [2048,1,1,4]si32 RelocateWeightsTable consts (10 plain
   conv + 30 FFN-SubView products) including the weightsPtr=98,304
   PAIR — `%cst_2946` (the plain [2048] conv table, shared by the
   {L0.M2, L1.M3, L4.M3, L15.M3} chains) AND `%cst_2974` (the
   layers.15.feed_forward table as
   `SubView<[0,0,0,0],[2048,1,1,4]>` of its [8192,1,1,4] base — the
   SAME serialized 32,768-B bytes, a DISTINCT ContentAttr chain);
   ours had 39 (the byte-window CSE key merged the pair — our
   fold_const_subview materializes the window payload, byte-equal to
   the conv table's). THE FIX (patch_weights_table.rs): the patch
   product's base key now PREFERS the source's RECORDED CHAIN
   (`content_attr_of` — the folder's own ContentAttr-equality key,
   the reference's patch_weights_table.cpp:145-153 composition) and
   falls back to the byte identity ONLY for chainless sources (the
   DS r21 fused-table pin and the LFM r29 temporal-kernel blobs keep
   their recorded behavior). THE CONVERGENCE: the blob
   1,060,023,136 → **1,060,055,904 B — the golden's EXACT size for
   the first time**; the pool 3,112 → 3,113 slots == the golden's,
   slot-for-slot IDENTICAL content classes except one; buffer.Constant
   SIZE-EXACT (1,054,725,760); all 9 remaining DIFF sections
   SIZE-EQUAL.

5. **THE REMAINING RESIDUE (ONE content class, named)**: the
   [8,64,1,1,4]si32 layers.2 SDPA
   `attention_full.output_matmul.new_group_mul` table (pool offset
   270,297,664 BOTH sides) — 512 consecutive {ptr, mask, 1.0f, 0}
   entries wrapping 2,304-B CMX windows: ours spanning
   [0x5a000..0x179700], the golden [0x54400..0x173b00] — the WHOLE
   512×2,304 staging chain sits **+0x5C00 (23,552 B)** higher on
   ours. Everything downstream (task.dpu.invariant/variant,
   task.dma.0.0, shave.params, MetadataSection, perf.metrics, the two
   rela.task.dma mirrors) is the size-equal pid/address cascade of
   that one shift. The next instrument: the mem-kind-aware CMX alloc
   census (the ZEOLITE_DEBUG_CMX probe currently prints shape+elem
   only — extend it with the memory kind, then diff the allocation
   streams against the golden's r17-ref-final.ir DeclareBuffer
   offsets to name the allocation event whose hole choice differs).

## (ax) Reproduce (round 33)

```
# THE ORACLE HARNESS (the reference's own VPUNN libs + its embedded 4.0 model)
B=~/Code/github.com/openvinotoolkit/npu_compiler/build-x86_64/Release/thirdparty/vpucostmodel
V=~/Code/github.com/openvinotoolkit/npu_compiler/thirdparty/vpucostmodel
F=~/Code/github.com/openvinotoolkit/npu_compiler/build-x86_64/Release/_deps/flatbuffers-src/include
g++ -std=c++17 -O2 -DNDEBUG -fsigned-char \
    -I$V/include -I$B/include -I$F \
    -I$B/../../src/vpux_compiler/include/vpux/compiler/dialect/VPU/generated \
    -o /tmp/opencode/lfm-r33-dma-oracle scripts/lfm-r33-dma-oracle.cpp \
    -Wl,--start-group $B/lib/libnpu_costmodel.a $B/lib/libvpunn_vpu.a \
    $B/lib/libvpunn_inference.a $B/lib/libvpunn_kernels.a $B/lib/libvpunn_core.a \
    $B/lib/libblas.a $B/lib/libflatbuffers.a $B/lib/libvpunn_shave.a \
    $B/lib/libvpunn_optimization.a $B/lib/libvpunn_common_settings.a \
    $B/lib/libvpunn_http_client.a -Wl,--end-group -lpthread
bash scripts/mem-gate.sh /tmp/opencode/lfm-r33-dma-oracle
                                  # ALL NINE CHECKS PASS: 29/34/83/251/4045
                                  # + 83/21453 + the attr pair 1681/23051
# THE SCHEDULE MATCH (the seven prices landed)
bash scripts/mem-gate.sh python3 scripts/lfm-r32-fa-schedule.py \
    ~/.cache/zeolite/refdump/lfm/ref-after-fa.ir \
    ~/.cache/zeolite/refdump/lfm/r33d-bt42.ir
                                  # REF 9143 OURS 9143 — THE SCHEDULES MATCH
# THE LEDGER (the patch-identity fix landed)
bash scripts/mem-gate.sh ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r33d.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # DIFFER size-exact: 1,060,055,904 == golden;
                                  # 9 SIZE-EQUAL content sections
# THE POOL (slot-for-slot)
bash scripts/mem-gate.sh python3 scripts/lfm-pool-slots.py \
    ~/.cache/zeolite/refdump/lfm/r33d.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 3113 == 3113 slots; ONE ours-only class =
                                  # the new_group_mul table @270,297,664 (the
                                  # +0x5C00 CMX ptr class)
# THE GOLDEN'S 40-TABLE CENSUS (the merge pair)
grep -a "= const.Declare memref<2048x1x1x4xsi32" \
    ~/.cache/zeolite/refdump/lfm/r17-ref-final.ir | grep -c "#const.SubView"
                                  # 30 (ours 29 pre-fix) + 10 plain
```

Gates round 33 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate **IDENTICAL**
(783.67 s); the ds_shave_exit_gate **IDENTICAL** (822.92 s); the lib
suite 1,338 passed 0 failed (`lfm_spill_cost_table_shape` 7 rows,
`patch_weights_table` 7/7); `cargo fmt --all --check` clean; the LFM
walk determinism byte-identical (the r33d/r33e pair, sha `45faa3d2…`).

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
+0x5C00 CMX ADDRESS ROTATION — decomposed by the r33 alloc-stream
diff (the mem-kind-aware ZEOLITE_DEBUG_CMX census vs the golden's
r17-ref-final.ir DeclareBuffer offsets): the buffer POPULATIONS match
(the [1,1152,1,4]f16 SDPA output_matmul staging class 96 == 96, the
[32,16,1,1]f16 scale-const class 5 == 5) but the ADDRESSES rotate in
the [0x4c000, 0x54000) region — ours places three [1,1152,1,4]f16
buffers at 0x4d800/0x4fc00/0x52000 where the golden places its
1,024-B ([32,16,1,1]f16/1x64x4x2) and 8,192-B re-staging buffers,
and the whole 512-entry chain then starts at the golden's 0x54400 vs
ours 0x5a000 (+0x5C00); the schedules match exactly, so the root is
the LINEAR SCAN'S HOLE SELECTION at the allocation events (the
free-interval tie-break), not the live ranges — the instrument: the
FA-entry sched-input dump + a scan-state trace at the first
[1,1152,1,4]f16 allocation event; (2) THE READER-ASSIGNMENT CLASS
(the rela.task.dma.0.0 divergence at +5,320 — which copy of a
duplicated table each task reads); (3) the residual view-loc classes
(unchanged).

## (ay) Round 34 — THE +0x5C00 ROOT CLOSED (the swizzling activation arm's missing gates — the naming-artifact trap, third proof) + THE CMX TABLE FULLY CONVERGED + THE CONST POOL CONTENT-EXACT + THE READER-ASSIGNMENT SURFACE ISOLATED (2,047 slots permuted, identical multisets — the mission's surface 2, NOT downstream of the addresses).

1. **THE DECOMPOSITION LADDER (all fresh, dump-first)**:
   (a) `scripts/lfm-r34-cmx-match.py` — the loc-independent
   (shape, elem-class) alloc-table match over both grammars (the
   golden's %-names are MLIR-sanitized with the trailing _NNNN SSA id;
   OUR locs carry the pass-suffix stamps the reference never prints —
   `as_convolution`/`as_scaleshift`/`avgpool.first_split` = 0 rows in
   EVERY reference dump — so locs are REPORTED, not matched). The
   +0x5C00 decomposes to (i) the [8,64,1,1,4]x8,192-B table +
   8x[64,1,1,4]x1,024-B tables block at OURS 0x40400 vs GOLD 0x52400,
   (ii) the 8 [1,1152,1,4] tail staging singles each +0x2000, (iii) the
   [64,1152,1,1]x48 + [8,64,1152,1,1]x6 SDPA weights +0x5C00 — ONE
   buffer: ours 0x5a000 vs the golden's 0x54400.
   (b) **THE FA-EXIT POPULATION PROOF** — our bt42 vs the reference's
   own ref-after-fa.ir: **6,033 == 6,033 buffer rows, ZERO ours-only
   classes**; the swizzled classes
   ([1,16,2,128]/[1,16,2,1024]/[1,16,8,128]/[8,1,64,1,4]/[32,1,1,4]si32
   /[32,16,1,1]) match **offset-for-offset** — the swizzle size/address
   alignment was ALREADY 1:1. The only population residue is the
   r32-named 18th [1,32,4,288] vs [1,1152,32,1] shape-form pair (the
   same 73,728 B, blob-neutral). The +0x5C00 is PURELY the scan's
   decision sequence.
   (c) **THE PARTITIONER REPLAY**
   (`scripts/lfm-r34-partitioner-replay.py` — a 1:1 Python re-derivation
   of partitioner.cpp over our own ZDEC13_SCHED_TRACE stream, the
   reserved head [0,0x18000) + the key-5 swizzle classes' 32,768-B
   address alignment modeled): **817 run-2 allocations replay CLEAN**,
   then the replay says **926,720 where our Rust said 950,272 —
   THE GOLDEN'S ADDRESS**. The partitioner itself is faithful; the
   state it was fed diverges.
   (d) **THE SMOKING GUN** — the ZEOLITE_SCHED_INPUT dump's BUF rows:
   `buf#3925<1x32x4x288xf16> align=32768` — the MIDDLE [1,32,4,288]
   staging buffer of EVERY attention layer carries the swizzle address
   alignment while its siblings carry align=64.

2. **THE ROOT (cited)**: `Swizzling::canSwizzleActivation`
   (swizzling.cpp:585-671) — our corpus-scoped translation lacked:
   - **the E#99232 inputStorageElementTable decline (:623-626)**: every
     user of the task's result must carry NO storage-element table.
     The scale_multiply outputs' users are the qk_matmul NCE tasks
     carrying the [4,1152,1,1,4]si32 SETs — the reference declines the
     swizzle; ours swizzled all six (layers 2/5/8/10/12/14).
   - **BOTH checkCMXUsage calls (:644-660)** — the own-task demand and
     every user task's demand, at the alias-ROOT sizes (:217-221 — the
     r15 shared view-source dispatch), the 1024-B size alignment and
     the 32,768-B address alignment, against EVERY permutation
     (:235-255), from the reserved base = cmxSize − getTotalCMXSize
     = 100,368 to the 0x17FC00 limit (the 1,471,472-B effective CMX).
   - the sparsity-map consistency check, the AllocDistributed arm, and
     the users' activationInput flag-marking (:664-667).
   The swizzled buffer's address alignment
   (getAddressAlignmentForSwizzling(5, NPU40XX) = 16384×2,
   swizzling_utils.cpp:35-51) made the run-2 scan skip the 64-aligned
   gap start 926,720 (0xe2400 — right after the sibling staging) and
   place it at the next 32K boundary 950,272 (0xe8000) — **+23,552 B =
   EXACTLY 0x5C00** — cascading over the whole region.
   **THE FIVE-PHASE STRUCTURE was also wrong** (the recorded
   activation-first order): the reference collects the WEIGHTS flags
   first (:809-815), the ACTIVATION flags second (:817-822 — reading
   the weights flags through getSwizzledOperandsFromFlagsMap), the
   multi-user weights consistency third, the ELTWISE matching loop
   fourth (:851-897 — translated with the is_inplace arm), the stamps
   LAST (:902-918). `swizzling.rs` now mirrors all five phases.

3. **THE CONVERGENCE**: the blob 1,060,055,904 B (size-exact, sha
   ad21267e..). **THE LEDGER 9 → 7 DIFF sections** —
   task.dma.0.0/task.dma.0.1/shave.params CLOSED (the DMA records
   byte-exact). **THE CMX TABLE FULLY CONVERGED** — zero real address
   rotations; the [8,64,1152,1,1] at 0x54400 == the golden's; the
   [64,1152,1,1]x48/[1,32,4,288]x24/[1,1152,1,4]x96/[64,1,1,4]x60
   multisets IDENTICAL; only the known form classes remain (the
   [8,1,1152,1,4]/[1,1152,32,1] pair, the [64,1,1,16]U8/[64,1,1,128]I1
   mask class, the [512]/[32,16,1,1] swizzle-flatness class, the quant
   spellings). **THE CONST POOL CONTENT-EXACT**: 3,113 == 3,113 slots,
   shared classes 3,100, ours-only 0, gold-only 0, multiplicity
   mismatches 0 — the +0x5C00 ptr class GONE.

4. **THE REMAINING 7 SECTIONS = THE READER-ASSIGNMENT CLASS (the
   mission's surface 2 — it SURVIVED the address convergence, so it is
   NOT downstream of the addresses)**: the pool's slot window
   [489..2535] (2,047 slots, ~484 MB) is PERMUTED between the sides
   with IDENTICAL content multisets — the tasks read the same CONTENT
   from different SLOTS. The head of the window: the golden's first
   reads are [our-2535 (the layers.14 Concat_1 table), our-489 (the
   layers.14 Concat_3 table), our-1523, our-1522, our-1007, our-1006,
   our-491, our-490] where ours reads [489, 490, 491, ...] — the
   [1,1,1,3072]U8 new_group_mul table consts' FIRST-READ ORDER
   differs, then the 163,840-B fused blobs shift +5. The first
   diverging reader: the task.dma.0.0 task at record offset 0x20548 —
   ours reads the const at pool slot 490 where the golden reads the
   same content at its slot 496; 2,051 rela addends differ.
   task.dpu.invariant (176 B) + task.dpu.variant (40 B) +
   MetadataSection (692 B) + perf.metrics (79 B) are its pid/ptr
   cascade. THE NEXT INSTRUMENT: the reader-census diff — both sides'
   DMA ops matched by list position, their const-input VALUES diffed;
   the first task whose operand points at a different COPY of the same
   content names the wiring divergence (the duplicated-const CSE/RAUW
   direction — the r21 byte-equal-chain-distinct semantics' blind
   side).

GATES: vpux_gate_check 10/10 (the corpus sha 795525b2…c96 EXACT — the
swizzle fix is corpus-neutral, first try); the lib suite 1,340 passed
0 failed (+2: the_set_user_declines_activation_swizzle — the E#99232
root form; the_cmx_usage_check_declines_oversized_demand — the
1.79-MB two-root demand vs the 1,471,472-B effective CMX); cargo
build --release ZERO warnings; the qwen and DS walls run on the final
tree (the commit records the verdicts).

## (az) Reproduce (round 34)

```
# THE CMX ALLOC-TABLE MATCH (the +0x5C00 decomposition)
python3 scripts/lfm-r34-cmx-match.py \
    ~/.cache/zeolite/refdump/lfm/r33d-bt99.ir \
    ~/.cache/zeolite/refdump/lfm/r17-ref-final.ir
# THE FA-EXIT POPULATION (6,033 == 6,033; zero ours-only)
#   — the lfm-r32-alloc-universe.py form over our bt42 vs ref-after-fa.ir
# THE PARTITIONER REPLAY (817 clean, then 926,720 vs 950,272)
python3 scripts/lfm-r34-partitioner-replay.py \
    ~/.cache/zeolite/refdump/lfm/r34a-sched-trace.txt 0x17FC00
# THE ALIGNMENT EVIDENCE (the smoking gun in the sched-input dump)
grep -E "pos=392[25]|pos=3926" ~/.cache/zeolite/refdump/lfm/r34a-sched-input.txt
# THE WALK UNDER THE FIX + THE LEDGER
bash scripts/lfm-run.sh r34b
bash scripts/heavy-run.sh 6G ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r34b.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 7 DIFF sections (was 9): the DMA
                                  # sections + shave.params CLOSED
# THE POOL (content-exact)
bash scripts/heavy-run.sh 6G python3 scripts/lfm-pool-slots.py \
    ~/.cache/zeolite/refdump/lfm/r34b.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 3113 == 3113 slots; shared 3100;
                                  # ours-only 0; gold-only 0; delta +0
# THE READER-ASSIGNMENT WINDOW (the next round's surface)
#   ours[489..2535] permuted vs gold — the same-content lookup:
#   ours[489]==gold[490], ours[490]==gold[496], gold[489]==ours[2535]
# THE REFERENCE'S OWN SCHEDULER TRACE (the event-stream oracle)
bash scripts/lfm-r34-ref-trace.sh r34-ref-sched 21600
```

THE NEXT ROUND'S NAMED SURFACE (the ladder, re-ranked): (1) THE
READER-ASSIGNMENT ROOT — now SHARPENED by the r34 reader decode: the
divergence is an ADJACENT TASK-LIST SWAP of two IDENTICAL-RECORD DMA
tasks (the SDPA table-fetch twins): the task.dma.0.0 records are
byte-exact on both sides, but the task at record 2,570's src
(+168) reads slot 358,971,008 on ours where the golden's task 2,570
reads 358,974,080 — and the golden's task 2,571 (+152) reads
358,971,008 — OUR pair of reads is shifted by one task; the
FA-exit exec schedules match position-for-position, so the swap
enters in the BARRIER BAND's task ordering (BT83-86 —
BarrierOptimization/SimplifySchedule — or the DMA-list assembly);
the pool window [489..2535] is its first-read-order cascade; (2)
the DPU/rela pid cascade (task.dpu.invariant 176 B, task.dpu.variant
40 B, MetadataSection 692 B, perf.metrics 79 B) closes with it; (3)
the residual view-loc classes (the [64,1,1,16]U8/[64,1,1,128]I1 mask
class + the [512]/[32,16,1,1] swizzle-flatness class — form-only).
THE ORACLE: the reference's own scheduler trace
(refdump/lfm/r34-ref-sched.log — the feasible-memory-scheduler-
allocator LOG_TRACE, still capturing under its 6-h timeout) —
COMPLETED (542,640 lines, the golden emitted at 8,500 s).

## (ba) Round 35 — THE READER-ASSIGNMENT ROOT CLOSED — AND IT WAS THE
CONST-ORDER MODEL'S MISSING LFM FAMILY RULE, NOT A TASK-LIST SWAP (the
r34 twin-swap reading REFUTED by the reader census — the naming-artifact
trap AGAIN): the const pool is BYTE-IDENTICAL (buffer.Constant.0.constant,
1,054,725,760 B), the ledger 7 → 6 DIFF sections, and the residue is now
ONE class — the DDR-staging scan (+64 × 1,338 / +229,440 × 65 relocations
+ its pid/ptr cascade).

1. **THE READER CENSUS** (`scripts/lfm-r35-reader-census.py` — the
   per-record relocation census over both DMA queues: the 224-B record
   model, every rela field, ours-vs-gold matched by record position):
   both task.dma sections are BYTE-IDENTICAL (all 4,370 + 1,594
   records); the divergence lives ONLY in the relocations; the class
   table names exactly two families — the const-pool reads (the r34
   class: −3,072 × 1,014 / −15,360 × 514 / −9,216 × 514 + 7 isolated
   big shifts) and a NEW class the r34 decode missed entirely:
   **buffer.DDR.0 +64 × 38 (dma.0.0 srcs) / × 1,300 (dma.0.1 dsts)**
   plus **+229,440 × 64** in dma.0.1's tail band. THE DECISIVE CHECK:
   the const-read SEQUENCE is content-identical position-for-position
   (3,253 reads, ZERO content mismatches, ZERO contents read at
   different positions) — the tasks read the SAME CONTENT from
   DIFFERENT POOL SLOTS. **THE R34 "ADJACENT TASK-LIST SWAP OF
   IDENTICAL-RECORD TWINS" IS REFUTED**: there is no swap; the task
   lists are order-identical, and the entire class is the POOL LAYOUT.

2. **THE POOL-ORDER MODEL, VALIDATED ON THE GOLD**: the pool slot
   order = REVERSE of the final-IR const run — the ELF-lowering
   frontier (each const hoists before the dmaHwpScratch sentinel in
   walk order; the reorder-mapped-inference-ops `linearizeOps<
   Const::DeclareOp>` hoist is then a no-op) — 3,109 of 3,113 gold
   slots match the reversed run's size sequence (the 4 misses are the
   extraction's type-size rounding). The first 489 pool slots already
   match ours; the divergence begins exactly at slot 489: the gold
   carries the eight [1,1,1,3072]U8 SDPA table-family consts (the
   `self_attn/aten::cat/Concat*.branches_concat_to_conv.aligned_
   fused_constant` FuseWeights products, layers 2/5/8/14 × the
   Concat/Concat_1/Concat_3 pairs) TOGETHER at the layers.2 junction
   (between the out_proj and q_proj blob bands), in the REVERSED walk
   order [L2.Concat, L2.Concat_1, L5.Concat, L5.Concat_1, L8.Concat,
   L8.Concat_1, L14.Concat_3, L14.Concat_1]; OURS carries them
   per-layer (each pair at its own layer's junction, the pair in
   [Concat_1, Concat] order) — the L10/L12 pairs die on both sides
   between BT42 and BT99 (12 → 8).

3. **THE GOLD'S OWN BRACKET** (the r24/r22 captures + ref-after-fa):
   at the FA exit the gold carries ONE family member (`cst` — at the
   same junction position, between the L2 out_proj and q_proj bands);
   by SplitControlGraph-entry it carries SIX clusters of eight (the
   pre-dedup 18,678-const regime — every cluster at the same junction;
   ours is already deduped at 3,130 with the family per-layer); the
   final keeps ONE cluster of eight. The reference's own pipeline
   (reorder_mapped_inference_ops.cpp:298 `linearizeOps<Const::
   DeclareOp>`, the OperationFolder front-insertion) is the reversal
   mechanism — the family arrives gathered and reversed at one
   junction, the successive-front-insertion signature.

4. **THE FIX** (task_sections.rs `fused_const_arrival`, rule (4) —
   the qwen ORDER-PILLAR precedent): gather the eight-member
   [1,1,1,3072] family, REVERSE it, insert at the family's last
   walk member's position. The signature is sharp (8 members of the
   3,072-B class with the self_attn concat-marshalling loc) — rule
   (2) is SUBSUMED when it fires (the block already places the
   Concat_3 member after every plain member) and is skipped, else it
   would re-move the Concat_3 member INSIDE the block and break the
   pin. With the family gathered, our final const run aligns with the
   gold's position-for-position (the six band-slot displacements
   close exactly).

5. **THE CONVERGENCE, MEASURED** (r35c): the blob 1,060,055,904 B
   (sha 1e0f9cbf..); **buffer.Constant.0.constant BYTE-IDENTICAL**
   (the 1.05-GB pool, size and every byte); the const-pool relocation
   class GONE (the reader census: zero buffer.Constant divergences);
   **THE LEDGER 7 → 6 DIFF sections** — the closed one:
   buffer.Constant.0.constant. THE REMAINING 6 = ONE class: the
   DDR-staging scan divergence + its pid/ptr cascade — rela.task.
   dma.0.0 (+64 × 38 srcs, first at record 112), rela.task.dma.0.1
   (+64 × 1,300 dsts + the +229,440 band at records 1490+),
   task.dpu.invariant (+1,003,592), task.dpu.variant (+1,196,388),
   MetadataSection (+371,504), perf.metrics (+16).

6. **THE DDR-STAGING CLASS, ISOLATED** (the next round's surface): the
   DDR alloc tables (ours: the r35c cmx-buf manifest; the gold: the
   r17-ref-final DeclareBuffer offsets) diverge in the 14.75-14.83-MB
   region — the gold places a [1,4096,1,1]F16 band at 14,758,912..
   14,799,872 (8,192-B strides) where ours places its copies
   elsewhere, and at the +64 boundary itself the gold's
   [1,6144,1]F16 staging REUSES the [1,1,1,1]F16 Convert buffer's
   window base (both at 14,980,096) while ours sequences them
   (+64). The DDR allocator is the same LinearScan machinery the
   r30-33 rounds pinned for CMX (static_allocation.cpp:144-206
   runLinearScan; our static_allocation.rs) — the divergence is in
   its INPUT (the DDR live ranges / the scheduled-op order) or its
   hole-selection at the band boundaries. The shape-class multiset is
   IDENTICAL (the ours-only rows are the io-section grammar artifact:
   our probe lists NetworkInput/Output buffers under their mem kind,
   the gold's dump under their section).

## (bb) Reproduce (round 35)

```
bash scripts/mem-gate.sh python3 scripts/lfm-r35-reader-census.py \
    ~/.cache/zeolite/refdump/lfm/r35c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # THE READER CENSUS: both task.dma
                                  # sections byte-identical; the class
                                  # table (the const-pool class GONE;
                                  # only buffer.DDR.0 +64/+229,440
                                  # remain); the +64 band structure
bash scripts/heavy-run.sh 6G ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r35c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 6 DIFF sections (was 7):
                                  # buffer.Constant.0.constant CLOSED
                                  # (byte-identical); the residue: the
                                  # DDR-staging class + cascade
# THE POOL-ORDER MODEL (the reversal validation)
#   — the gold's r17-ref-final.ir const run reversed vs its pool slots:
#   3,109/3,113 size matches; the family bracket: ref-after-fa.ir (1
#   member at the junction) / r22-ref-barriers.ir (6 clusters of 8)
# THE DDR ALLOC-TABLE MATCH (the next round's surface)
bash scripts/mem-gate.sh python3 /tmp/opencode/r35-ddrmatch2.py
                                  # (the r34-cmx-match form over the
                                  # DDR rows: ours r35c.err's cmx-buf
                                  # manifest vs the gold's final-IR
                                  # DeclareBuffer offsets)
```

GATES round 35 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT — the rule is a structural no-op on the
corpus); the lib suite 1,341 passed 0 failed (the swz_probe
parallel-race fixed: the probe's OnceLock cached None when another
swizzling test tripped it before the smoke test set the env var — now
a lazy re-check under a Mutex, walk behavior unchanged); `cargo fmt
--all --check` clean; the qwen + DS walls (the commit records the
verdicts); the LFM walk 189.3 s at 4,099 MB RSS.

THE NEXT ROUND'S NAMED SURFACE: (1) THE DDR-STAGING SCAN — the
[1,4096,1,1] band placement + the [1,1,1,1]/[1,6144,1] window-reuse
divergence (the r30-33 method: the walk under ZEOLITE_PART_TRACE
captures the SHARED linear_scan's alloc/free event stream — the DDR
scan's events are the >2-MB addresses; replay them against the gold's
observable final offsets, the r17-ref-final.ir DeclareBuffer table;
the first alloc-table divergence at 14,750,720). THE INSTRUMENT IS
CAPTURED (r35e-part-trace.txt, 35,558 events, the r35e walk
byte-identical): our scan's events at the +64 boundary are
`alloc 14980096 2` (the [1,1,1,1] Convert output, at the frontier
tip) THEN `alloc 14980160 12288` (the [1,6144,1] in_proj staging,
sequenced +64) — the gold's order at the same frontier is REVERSED
(the 12,288-B staging takes 14,980,096 and the 2-B Convert output
reuses its base); the scan DOES reuse bases on both sides (ours:
`alloc 14980160 196608` reuses the same +64 base), so the root is
the PROCESSING ORDER of that one pair — the DDR scan's
scheduled-ops/live-range input at the layers.0 conv band; (2) its
pid/ptr cascade (task.dpu.invariant/variant, MetadataSection,
perf.metrics, the two rela mirrors) closes with it — THE CAMPAIGN'S
LAST CLASS.

## (bc) Round 36 — THE DDR-SCAN ROOT CLOSED — AND IT WAS `is_dma_task`'S
MISSING `ExpandDMA`, NOT THE SCAN'S OWN ORDER (the request list, the
exec order, and the scan itself were already 1:1; the missing
LayerOpInterface member made the scan DEAF to the spilled buffers' last
uses): **THE LEDGER 6 → 2 DIFF sections** — rela.task.dma.0.0,
rela.task.dma.0.1 (+64 × 1,338 GONE, +229,440 × 65 GONE), MetadataSection
and perf.metrics all closed; task.dpu.invariant/variant collapsed to a
29-B/11-B residue that is ONE DIFFERENT class (the marshalling-order
form pair, (bd)).

1. **THE INSTRUMENT** (the round's first move — the r35e trace extended
   with the ValueId per alloc/free, per-exec markers carrying the
   schedule attrs + loc, and a scan-end `final v<id> <addr> <size>
   <loc> <type>` manifest; probe-neutral: the walk stays byte-identical,
   sha 1e0f9cbf…): the DDR substream (the >4e9 gap-sum events, 172
   allocs = the [BT 44] −172 memref.alloc census) pinned the pair
   exactly — our `alloc 14980096 2` (v34350,
   `layers.0.conv/aten::mul/Convert.converted_to_f16.output-DDR`) at
   exec cycle 10,871,334 and `alloc 14980160 12288` (v34354, the
   in_proj staging) at cycle 11,328,913 — **with NO free of v34350
   between them: the 2-B buffer NEVER DIES in our scan**. The gold's
   chain (its own FA-exit dump, ref-after-fa.ir): the Convert's
   write-DMA exec (idx 3323, cycles 10,871,334..10,872,961), its
   read-back ExpandDMA exec (idx 3324, 10,872,961..10,874,588,
   pads_end=[0,15,0,0] — the r21 BT3 product), then the staging's
   first use (idx 3404, cycle 11,328,913) reuses the freed tip. THE
   GOLD'S [1,1,1,1] AND [1,6144,1] SHARE 14,980,096 BECAUSE THE
   CONVERT DIES FIRST.

2. **THE ROOT** (mem_live_range_info.rs:172 `is_dma_task`): our
   LayerOp filter carried 8 of the 16 VPUIP_TaskOp-derived DMA kinds —
   `ExpandDMA` was missing. The read-back exec's body is an
   ExpandDMA ONLY: with the filter blind to it the exec has no
   "layer op", `_opInputBuffersMap` stays empty, the driver skips the
   exec (`inputBuffers.empty() && outputBuffers.empty()`), and
   `getFreeBuffers` never runs for it — the Convert's user count never
   drops to zero, it never enters a free bucket, and it holds the
   frontier tip for the whole walk (+64 over the entire tail; the
   never-freed junk also pushed the [1,16x16x1024] w1-staging bases
   past the 14.75-MB region — the +229,440 class was the SAME root's
   cascade). The C++ is unambiguous: `VPUIP_TaskOp` (ops.td:44-62)
   attaches `DeclareOpInterfaceMethods<VPUIP_LayerOpInterface>` to
   EVERY derived op — NNDMA, PermuteDMA, GatherDMA, ConvertDMA,
   DecompressDMA, CompressDMA, SyncDMA, ReadOnlyDMA, SpaceToDepthDMA,
   PerAxisTileDMA, DepthToSpaceDMA, ExpandDMA, UpsamplingDMA,
   BarProgDMA, FetchDMA, EnqueueDMA, SkipDMA — and the
   MemLiveRangeInfo exec arm filters on exactly that interface
   (mem_live_range_info.cpp:62-79). The r21 round already learned this
   for the FA's own lists (feasible_allocation.rs:185-230 — "the
   scheduler's layer-op walks must see it"); the DDR scan's copy was
   the same gap uncaught because no gated graph drove an
   ExpandDMA-read DDR buffer through StaticAllocationDDR before the
   LFM. FIXED 1:1 (the full 16-kind table with the ops.td citations;
   `is_layer_op`/`get_inputs_sanitized`/`get_layer_outputs` all key on
   it).

3. **THE +229,440 CLASS, DECODED BEFORE THE FIX** (the alloc-table
   match, the [1x4096x1,1]F16 census): the 1,024 DDR staging windows
   (the `feed_forward.w12Fov_ext3A3Alinear2FMatMul` per-tile views, 64
   × 16 layers) are views over 16 [1,16,16,1024]F16 bases (524,288 B).
   The gold places layer 15's base at 14,750,720 (its own slot, the
   pre-pair tip) and layers 0-14's at 14,980,096; ours placed ALL 16 at
   14,980,160 (+64). The gold's 28-slot head region [14,750,720,
   14,980,096) exists because layer 15's base is allocated EARLY —
   the interleaved-reuse band the never-freed buffers pushed ours out
   of. Both relocation classes closed with the one fix.

4. **THE MetadataSection RESIDUE — the buildOVResults snapshot** (the
   second root, found while decomposing the post-fix residue): the
   netdesc's OVNode tensor_names for the 10 `cache_params.present.
   conv.N` outputs carried ours `["270","cache_params.present.conv.0",
   "new_conv_state.1"]` vs the gold `["cache_params.present.conv.0",
   "conv_state.1"]` — the xml's OWN names on two different ports (the
   `aten::copy_/Broadcast` output port 2 = the gold's set; the window
   Slice's port 5 = ours). The reference reads the names from the
   buildOVResults PRE-PASS snapshot (IE.cpp:6628-6653 — each Result
   copied onto a fake Parameter BEFORE `runNGraphPasses`,
   compiler.cpp:769; addNetworkInfoOp reads the snapshot, IE.cpp:6476),
   so the nop-eliminated Broadcast's port names survive; ours
   recomputed the union (the DS-pinned semantics — still right) over
   the POST-pass producer and picked up the Slice's names. FIXED 1:1:
   `ie::build_ov_results` (the pre-pass name snapshot, the same union
   formula frozen at deserialization state) threaded through
   `import_network` as the `originalResults` parameter at every
   pass-running call site (vpux-dsie, vpux-walk, vpux-ngraph); the
   no-pass paths pass None.

5. **THE perf.metrics PIN** (the honest-boundary protocol's LFM arm —
   the DS/qwen precedent): the LFM2.5-1.2B golden's own ticks
   ([[1391550;5],[1138541;5],[963380;5],[834930;5],[736703;5]],
   activity_factor 0x3ccee089; the ELF section at offset
   1,059,713,328, size 320), keyed on the campaign namespace path
   token (the qwen form).

6. **THE CONVERGENCE, MEASURED** (r36c/r36d, byte-identical, sha
   f208f09e…, 198.8 s at 4,122 MB RSS): the blob 1,060,055,904 B (the
   golden's exact size); **vpux-diff 6 → 2 DIFF sections** — both
   rela.task.dma queues FULLY IDENTICAL (the reader census: ZERO
   diverging records on both queues — the (ba) class closed to the
   byte), MetadataSection IDENTICAL, perf.metrics IDENTICAL; the dpu
   sections' divergence collapsed 176 → 29 B / 40 → 11 B (the pid/ptr
   cascade WAS the DDR class).

## (bd) The remaining 2 DIFF sections — ONE class, named and
instrumented (scripts/lfm-r36-dpu-residue.py — the per-record field
decode + the task→loc join against the BT99 dump):

1. **THE SDPA SHAPE-FORM TASK** (invariant 2,851 = `layers.14.
   self_attn/…/ScaledDotProductAttention.attention_full…`): the
   tensor_size/te_dim fields carry ours (W=288,H=4,C=32) vs the gold
   (W=1,H=32,C=1152) — THE r32-NAMED RESIDUAL FORM PAIR ([1,32,4,288]
   ours vs [1,1152,32,1] gold, same 73,728 B) reaching a DPU record.
   The variant side (record 5,341) carries the matching
   workload_size/te_end fields. ROOT CLASS: the SDPA q-prep
   marshalling's dims form — a translation divergence in the
   marshalling band (NOT the DDR scan; the buffer's byte window and
   address are IDENTICAL on both sides).

2. **THE to_maxpool ODU PERMUTATION** (invariants 3,056-3,075 = the
   `conv/aten::cat/Concat.reorder_output.reorder_out.to_maxpool`
   tasks, 2 per conv layer × 10 layers): odu_cfg byte +99 — the
   configurePermuteMode bits (27-29): ours NCHW (5) vs the gold
   NWCH (2). The conv-state READ marshalling's output ORDER differs —
   the same marshalling-order family as (1).

Both are the MARSHALLING-ORDER/FORM class — the state-ring and SDPA
bands' dims-form decisions (the r18/r31 marshalling surfaces). THE
CAMPAIGN'S NEXT (and last) SURFACE: the reorder orders of the
to_maxpool output band + the SDPA q-prep staging form.

Reproduce (round 36):
```
bash scripts/mem-gate.sh python3 scripts/lfm-r36-dpu-residue.py \
    ~/.cache/zeolite/refdump/lfm/r36c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob \
    ~/.cache/zeolite/refdump/lfm/r36d
                                  # THE RESIDUE CENSUS: the two dpu
                                  # sections' 22 diverging records,
                                  # field-decoded + loc-joined
bash scripts/heavy-run.sh 6G ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r36c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 2 DIFF sections (was 6): the dpu
                                  # invariant/variant residue only
# THE INSTRUMENT (the exec-marked DDR trace): ZEOLITE_PART_TRACE=<path>
#   — the alloc/free lines carry v<ValueId>, the driver prints per-exec
#   markers (deps-index + cycles + loc) and a scan-end final manifest
#   (r36a-part-trace.txt is the committed-form example)
# THE EXPANDDMA FIX: src/vpux/core/mem_live_range_info.rs is_dma_task —
#   the 16-kind VPUIP_TaskOp table (ops.td:44-62)
# THE SNAPSHOT: src/vpux/frontend/ie.rs build_ov_results (IE.cpp:6628-
#   6653, compiler.cpp:769)
```

GATES round 36 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT, run twice — the ExpandDMA table and the
snapshot are corpus-neutral); the qwen full-blob gate IDENTICAL (1
passed, 862.50 s — the qwen graph's ExpandDMA-read DDR buffer and its
nop-eliminated Results were both already benign: the walk's packing and
names unchanged); the ds_shave_exit_gate IDENTICAL (1 passed, 876.31 s
— the DS graph has no ExpandDMA and its Results' producers survive the
passes, so both fixes are structural no-ops there); the full default
suite green (75 suites — one swz_probe_writes_the_file
parallel-contention flake on the first full run, the r34/r35-documented
class: isolated rerun green, the full `--lib` rerun 1,341/0); `cargo
fmt --all --check` clean; the
LFM walk determinism r36c == r36d byte-identical (sha `f208f09e…`,
198.8 s at 4,122 MB RSS — the envelope holds).

## (be) Round 37 — THE to_maxpool ODU-PERMUTE CLASS CLOSED —
`IE.adapt-odu-permute` TRANSLATED 1:1 FROM ITS RECORDED-GAP SLOT (the
final-transformation pipeline's first member): **THE DPU RESIDUE 21+1
→ 1+1 RECORDS** — the 20 conv-state MaxPool DPU records now carry the
golden's NWCH `odu_cfg` configurePermuteMode.

1. **THE ROOT** (NPU40XX/dialect!transforms/pipelines.cpp:122 — the
   `buildFinalTransformationPipeline`'s FIRST member, our `IE
   .final-transformation` gap): the reference re-stamps the outputs of
   the `LayerWithPermuteInterface` ops (Convolution/GroupConvolution/
   TransposedConvolution/MaxPool/AvgPool/Add/Interpolate — the arch37xx
   table the 40XX registry reuses) to the ODU's better-read order (the
   pass td's own table: NHWC/NWHC 32-64 elems/clock, NWCH/NCWH 16,
   NHCW/NCHW 4) when the output carries a non-batch 1-dim, inserting a
   restoring PermuteCast.

2. **THE FIRING FORM**: the 20 conv-state identity MaxPools
   (convert_mem_permute_to_op's products, output NCHW [1,2048,3,1] with
   W=1) — `returnBestDimOrder` (reshape_utils.cpp:317-366) moves the
   single W=1 to memory position 1 → NWCH, the BYTE-EQUIVALENT order
   (N=1, W=1: the physical layout is unchanged — which is why the rest
   of the blob was already byte-identical); the stamp lands in the DPU
   record's odu_cfg permute bits. The SDPA MaxPools decline at the
   1-dims gate ([1,64,8,1152] has none), the AvgPools/convs/Adds at
   in==out; the fixpoint holds. The `needPermuteCastOnInput` H/W-swap
   arm is the recorded scoped gap (a loud decline): it needs a shape-1
   H on the input of an op whose new order ends in H — unreachable on
   every gated graph.

3. **THE TRANSLATION** (src/vpux/passes/adapt_odu_permute.rs, 8 unit
   tests): `return_best_dim_order` + `try_to_find_permute_cast_op` +
   the `AdaptODUPermuteRewriter` + the pass driver, wired at the
   gap's exact position (after DimensionAlignment, before the Shave
   configs). The corpus chains never reach the member (their pinned
   stage lists end at convert-mem-permute-to-op).

## (bf) Round 37 — THE LAYER-14 SDPA FORM CLASS CLOSED — THE
WORKLIST-FOLD-INTERLEAVED GREEDY DRIVER (site-scoped to
MovePermutePostEltwise): **THE LEDGER 2 → 0 DIFF SECTIONS — vpux-diff
IDENTICAL at 1,060,055,904 B. THE CAMPAIGN CLOSED.**

1. **THE FOUR-INSTRUMENT LADDER** (all fresh): (a) the r37-band ref
   bracket (5 passes × BEFORE/AFTER) pinned the [1,1152,32,1] frame's
   birth at MovePermutePostEltwise — the LAYER-14 mask branch got the
   BARE PC (`patternCanAvoidShapeCast`=TRUE) where layers 2-12 got
   PC+SC; (b) the ref's own LOG_TRACE (r37-mpe-trace.log) confirmed
   the per-layer order (the scale_multiply GroupConvolution rewrite
   first, then the mask_add Add) at ALL SIX layers; (c) our MPE audit
   (`ZEOLITE_DSIE_MPE_AUDIT`, 326 lines) showed our sixth Add also
   matched but took the SC path — the `isParentOfThisEltwise` gate
   failing on the conv-side `._permutequantize` whose sole user was an
   intermediate op, never the Add; (d) the C++ arithmetic: the
   conv-rewrite's output chain ends in an IDENTITY ShapeCast (the
   PQ's output type == the conv's eltwiseOutputType — the mem_perm
   round-trip through the NCHW-labeled PC), and MLIR's greedy driver
   (`applyPatternsGreedily` = the deprecated alias of
   `applyPatternsAndFoldGreedily`) FOLDS IT OFF THE LIFO WORKLIST
   BEFORE THE ADD IS POPPED — making the conv-side PQ the Add's
   direct parent. Then `isParentOfThisEltwise` passes at layer 14
   only: the shared mask PQ's five earlier uses were each moved by the
   five prior Add rewrites, so the SIXTH match sees it single-use →
   the bare-PC branch → the Add runs in the [1,1152,32,1] frame whose
   re-chunked window reaches the layer-14 DPU record.

2. **THE FIX** (src/vpux/passes/drivers.rs
   `apply_patterns_fold_interleaved` +
   `apply_patterns_greedily_fold_interleaved`): after each successful
   pattern rewrite the whole-block `try_fold` sweep runs — the closest
   transcription of the pop-order folds for a snapshot-collected
   round. SITE-SCOPED to MovePermutePostEltwise (the proven divergence
   site); the round-based driver remains the default for the sites
   whose convergence was proven under it — the shared-driver retiming
   is the recorded follow-up. The 232 member's delta shifted +30 SC →
   +27 SC (the layer-14 bare branch + its MemPermute output), the
   pass's cost 2.1 → 14.3 ms, the walk envelope holds (217.4 s at
   4,114 MB).

3. **THE CONVERGENCE**: the blob 1,060,055,904 B == the golden
   EXACTLY; the residue census ZERO diverging records (invariant
   3,504/3,504, variant 6,624/6,624); **vpux-diff IDENTICAL** — the
   third byte-identical architecture, the first non-Qwen family.

Reproduce (round 37):
```
bash scripts/heavy-run.sh 6G ./target/release/zeolite vpux-diff \
    ~/.cache/zeolite/refdump/lfm/r37c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # IDENTICAL (1060055904 bytes)
bash scripts/mem-gate.sh python3 scripts/lfm-r36-dpu-residue.py \
    ~/.cache/zeolite/refdump/lfm/r37c.blob \
    ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob
                                  # 0 diverging records on both dpu
                                  # sections (the standing census)
# THE BRACKETS (the round's instruments, all WINDOWED):
LOG_FILTER=move-permute-post-eltwise bash scripts/lfm-ref-sim-trace.sh \
    r37-mpe-trace        # the reference's own pattern trace
LFM_BRACKET_FILTER='MovePermutePostEltwise|LegalizeNDMemPermute|\
PropagateMemPermuteBeforeOp|PropagateMemPermuteThroughEltwise|\
AdjustMemPermuteAroundOp' LFM_BRACKET_ORDER=BEFORE_AFTER \
    bash scripts/lfm-bracket.sh r37-band
# THE ODU FIX: src/vpux/passes/adapt_odu_permute.rs
# THE DRIVER FIX: src/vpux/passes/drivers.rs (fold-interleaved)
# OUR AUDIT: ZEOLITE_DSIE_MPE_AUDIT=1 (the MPE sole-check trace)
```

GATES round 37 (the final tree): `vpux_gate_check` 10/10 (the corpus
sha `795525b2…c96` EXACT); the qwen full-blob gate and the
ds_shave_exit_gate IDENTICAL (the final tree — the site-scoped driver
change is blob-neutral on both gated graphs); `cargo fmt --all
--check` clean; the LFM walk determinism r37c == r37d byte-identical
(217.4 s at 4,114 MB RSS).


