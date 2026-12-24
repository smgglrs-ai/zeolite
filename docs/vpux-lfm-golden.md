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

## (e) THE FIRST LEDGER — PENDING (the walk's first stop stands in: [130], the conv floor-mode/kernel class above)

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
