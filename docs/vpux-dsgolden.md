# The DeepSeek genai golden (stage38-dsgolden) — the compilable real-LLM corpus entry

The sixth corpus entry: **DeepSeek-R1-Distill-Qwen-1.5B in the form the
reference npu_compiler actually accepts** — the OpenVINO NPU genai export.
This replaces the honest-negative golden (the as-shipped HF export, REJECTED
for dynamic KV dimensions) as the FUTURE equivalence target; the negative
entry stays in the corpus as the rejection golden.

## (a) The export method

The compilable form is not a different model — it is the SAME stateful
optimum export run through the OpenVINO NPU plugin's own LLM model
preparation ("NPUW LLM", the graph prep `LLMPipeline(..., "NPU")` performs
before handing subgraphs to this very compiler). Replicated 1:1 by
`scripts/dsgolden-export.py` (venv: `~/.cache/zeolite/venvs/dsgolden`, the
OpenVINO Python wheel; the system python is 3.15 so PyPI openvino
**2026.5.0** was used — one minor release newer than the cached 2026.4.1
wheel; the emitted IR is v11, the same version the pinned compiler's
deserializer accepts, proven by the compile below):

1. **`stateful_to_stateless_transformation`**
   (ov-src `src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp:947`,
   `ov::pass::StatefulToStateless`): the stateful optimum export (4 params,
   56 ReadValue/Assign KV variables, 1 result) becomes a stateless model —
   **59 params** (input_ids, attention_mask, position_ids + 56 past-KV
   `past_key_values.{0..27}.{key,value}`) and **57 results** (logits + 56
   present-KV). NB: the `beam_idx` input is consumed by the conversion
   (4 - 1 + 56 = 59).
2. **The static reshape** (`reshape_to_static.cpp:16-160`, the GENERATE
   form, `llm_compiled_model.cpp:1052-1058`; knobs from
   `npuw_option_defs.inc:60-64` defaults): `input_size = 1`
   (MAX_GENERATION_TOKEN_LEN), `kvcache_size = 1152` (MAX_PROMPT_LEN 1024 +
   MIN_RESPONSE_LEN 128):
   - `input_ids` `[?,?]` → `[1,1]`, `position_ids` → `[1,1]`
   - `attention_mask` `[?,?]` → `[1,1152]`
   - every past-KV param `[?,2,?,128]` → `[1,2,1151,128]`
     (batch_dim 0 → 1, seq_len_dim 2 → kvcache_size − input_size)
3. Serialize to `~/.cache/zeolite/deepseek-r1-1.5b-genai/openvino_model.{xml,bin}`
   (IR v11; the 1,143,694,176-byte bin rides the cache dir — never /tmp).

The GENERATE form was chosen over the prefill form deliberately: the
prefill form's past-KV inputs collapse to seq_len **0** and the plugin then
DELETES them (`RemoveEmptyKVInputs`, llm_compiled_model.cpp:1168) — a graph
surgery not expressible through the public Python API. The generate form is
parameter-deletion-free and exercises the identical conversion+reshape
chain.

**Plugin passes NOT replicated** (honest scope — each is a no-op for this
model class or an opt-in runtime optimization, NOT part of compilability):
`PatchSlidingWindowMask` (qwen2 has no SWA layers), `RemoveTokenTypeIds`
(no token_type_ids), `AddPositionIdsParam` (position_ids exists),
`ConvertPrecision(bf16→f16)` (the int4-gq export is f16; no bf16 layers),
`check_and_cut_lm_head` (shared-lm-head off by default),
`OptimizeValueTensors`/`RedirectNewKvToOutput`/`InsertVocabSub128`/LoRA/
prefix-caching/SWA-shrink/generate-pyramid (all opt-in plugin features,
default off). What the genai export changes vs the HF IR: the KV cache
moves from internal dynamic ReadValue states to explicit upper-bounded
static past/present KV inputs/outputs, and beam_idx disappears — no weight
or numerics change (the bin is byte-identical content, positionally
re-serialized).

## (b) The reference's verdict + the golden

**ACCEPTED.** `zeolite vpux-golden` (the vcl oracle, NPU40XX 0x643E,
compiler id fb82376a2ea, options ""):

```
vpux-golden: 1530478744 bytes, compile 25.890 s (api 7.10)
```

- The old rejection ("Missing upper bound for dynamic dimension(s) of
  'Broadcast' node 'Broadcast_86441'...") is GONE.
- Peak RSS **7.09 GB** (/usr/bin/time) — the harness's default 6 GB
  address-space cap fails with `std::bad_alloc`; the entry runs under
  `ulimit -v 16000000` (recorded in `scripts/vpux-golden.sh`).
- Byte-stable: two independent runs produce identical sha256 (below).

| item | value |
|---|---|
| entry | `deepseek-genai` |
| xml sha256 | `bbd3d129db8ce361ade5e9154d5720d6423c242b428c8cf02cd6f8960ebbbfc3` |
| bin sha256 | `94a77c663e11b938f13cbb9b2fdea78b60cfc07af0a29cb11c3f80fa06a4a411` |
| blob size | 1,530,478,744 B |
| blob sha256 | `27e67e8cdccaa8027dceee433f15f3c1c8fe97f3afe0d57e1eb63e69549c661e` (5 compiles total: 2 manual + 3 via the harness — ALL identical) |
| compile (median of 3) | 32.0 s (runs 61.4/32.0/25.1 — cold/warm page cache) |

The golden lives at `~/.cache/zeolite/compiler-goldens/deepseek-genai.blob`
+ `.result.json` (manifest entry via `scripts/vpux-golden.sh --only
deepseek-genai`; the five existing entries are untouched — corpus policy:
new entries only ADD).

## (c) Our chain's walk (`zeolite vpux-walk`) — THE IMPORT NOW COMPLETES

`zeolite vpux-walk <xml> <bin>` — runs OUR wave-2 frontend
(`deserialize_ir_model_base` + `import_network`) and names the stop plus
the uncovered-op owner table. Results:

| stage | old entry (stateful HF export) | deepseek-genai |
|---|---|---|
| deserialize (ov_ir) | PASS — 5012 layers, 4 params, 1 result | **PASS** — 4559 layers, 59 params, 57 results (the v11 `Const` spelling normalized, ov_ir.rs:375) |
| IE import (wave 2) | stop: `ShapeOf_86426` (opset3) | **COMPLETE — 4787 ops** (was: stop at `Convert_106764`, layer 61) |

The stop table across the stage38-dsimport increments (each landed op
family advances the stop; the importer dispatches every layer type):

| increment | stop before | stop after |
|---|---|---|
| (start) | `Convert_106764` (layer 61, opset1 Convert) | — |
| the parseNode surface (Convert, Concat, Unsqueeze, Squeeze, Broadcast, Power/Divide/Subtract/LessEqual/BitwiseAnd, Sqrt/Sin/Cos, Swish, Select, SDPA, ReduceMean/ReduceProd, ShapeOf) | `Convert_106764` (61) | the embedding Gather's **i32** axis constant (layer 70) |
| integer constants read as i64 (`getSplatValue<int64_t>` semantics — i32 axes/shapes) | Gather axis (70) | the first `Slice` (opset8, layer 121) |
| SliceToStridedSlice + the ConstantFolding shape-chain evaluator + Range + the chained Reshape shapes | `Slice` (121) | **COMPLETE — 4787 ops** |

The uncovered-op owner table that drove the work (whole-model counts in
the RAW deserialized graph): Convert 543, Slice 113, Concat 117,
Unsqueeze 69, Broadcast 58, ReduceMean/Power/Divide/Sqrt 57 each,
ScaledDotProductAttention 28, Swish 28, Squeeze 2, Subtract 2,
BitwiseAnd 2, Range 3, ShapeOf 5, Sin 1, Cos 1, Select 1, LessEqual 1,
ReduceProd 1 — 1203 of 4559 layers, all now dispatched.

## (d) The importer surface (per-op citations, IE.cpp @0ce4ad625)

Every parser is a 1:1 transcription in `src/vpux/frontend/ie.rs`, each
citing its IE.cpp lines: Convert 1278-1293, Concat 3190-3206, Unsqueeze
2338-2355 (the reference's "Squeeze" error-string quirk kept verbatim),
Squeeze 2700-2736 (static path), Broadcast v3 2432-2468 +
importBroadcastMode 5321-5333, the binary elementwise family
Power/Divide/Subtract/LessEqual/BitwiseAnd 1398/1752/3701/4134/4221 (the
Add/Multiply shape, per-op error spellings), the unary family
Sqrt/Sin/Cos 2806/2779/2792, Swish 3453-3472, Select 3766-3782, SDPA
3944-3992 (the 5/6-input scalar-mask drop: a totalSize≤1 4th input means
"no mask"), ReduceMean/ReduceProd 2507/2567 + `getReduceAxes`
(dialect/IE/utils/reduce_infer.cpp:228-243 — the axes constant is folded,
negative-normalized, sorted), ShapeOf 4943-4959, Range 4868-4905 +
`calRangeOutputAttr` (utils/cal_range_data.hpp:19-31 — the f32 loop; the
const.Declare WINS the value map because `addOutputs` uses
`_importedVals.emplace`, IE.cpp:5289-5292, so the emitted IE.RangeOp is
dead — both are emitted, 1:1).

Two ops have NO IE.cpp parser — the reference converts them in the
nGraph pre-passes (`runNGraphPasses`, IE.cpp:6272-6345) and imports the
CONVERTED nodes. Our reader keeps the raw graph, so the importer
performs the conversions in place, each citing its ov-src pass:

- **Slice (opset8)** — `ov::pass::SliceToStridedSlice`
  (convert_slice_to_strided_slice.cpp:56-135): start/stop/step/axes via
  `get_constant_from_source`, negative axes normalized against the data
  rank, `axes_to_mask` begin/end masks, and the UNALIGNED
  `align_indices` fill (0/0/1 at non-sliced axes) folded into synthesized
  `const.Declare`s (`IeAttr::OwnedContent` — values computed at import;
  all 113 corpus Slices take this path: single non-prefix axes).
- **ShapeOf (opset3)** — `ov::pass::ConvertShapeOf3`
  (convert_shapeof3.cpp:26-56): a non-i64 output_type emits IE.ShapeOf
  (i64) + IE.Convert with the def on the Convert — the two nodes the
  reference imports post-pass.

The third reprise is the **ConstantFolding shape-chain evaluator**
(`src/vpux/frontend/shape_eval.rs`): the shape-computation chains
(ShapeOf→Gather→Reshape/Squeeze→Add, Concat of constants, Split of
shapes — the 73-layer closure over the constant-requiring inputs) are
evaluated on demand, memoized, at exactly the inputs where the
reference's parsers read folded constants (Gather axis, Reshape shape,
getReduceAxes, `get_constant_from_source`, Range's
`getParentNodeAs<Constant>`). `ShapeOf` short-circuits on the
SERIALIZED input-port dims (for a static graph they are the evaluated
shapes the OV deserializer's inference produced) — the
weight-decompression f32/f16 chains are never value-evaluated.

## (e) The IR census (the next miles' foundation)

`vpux-walk` prints the census on success: the op inventory + the
param/result types (full listing in the walk output):

- **Ops (4787 total)**: const.Declare 2129, IE.Multiply 509,
  IE.Convert 545, IE.Reshape 369, IE.Add 257, IE.MatMul 198,
  IE.Transpose 113, IE.StridedSlice 113, IE.Concat 117, IE.Unsqueeze 69,
  IE.Broadcast 58, IE.ReduceMean 57, IE.Power 57, IE.Divide 57,
  IE.Sqrt 57, IE.SDPA 28, IE.Swish 28, IE.Gather 6, IE.ShapeOf 5,
  IE.Range 3, IE.Subtract 2, IE.Squeeze 2, IE.BitwiseAnd 2,
  IE.Sin/Cos/LessEqual/ReduceProd/Select/Split 1 each.
  (const.Declare 2129 = 1787 raw + 3×113 Slice-aligned indices + 3 Range
  folds; IE.Convert 545 = 543 raw + 2 ConvertShapeOf3-inserted — the
  census arithmetic closes.)
- **Params (59)**: input_ids [1,1] i64, attention_mask [1,1152] i64,
  position_ids [1,1] i64, 56 past-KV `[1,2,1151,128]` f32.
- **Results (57)**: logits + 56 present-KV.

## (f) Honest scope + the next-mile entry points

- **The raw-graph import**: our module carries the shape-computation ops
  the reference's nGraph passes fold AWAY before import — the reference's
  imported graph is smaller (its ConstantFolding replaces the chains with
  Constants; our StridedSlice/Range/Reshape operands point at the raw
  chain ops where the reference's point at folded Constants). The import
  SURFACE (the values the parsers consume) is preserved; the
  blob-equivalence contract will additionally need the pass-pipeline
  translation (next mile).
- Recorded gaps kept (error strings name them): the dynamic-shape paths
  (DynamicReshape/DynamicBroadcast bounds need OV partial-shape
  re-inference), the runtime-ScatterUpdate arm of SliceToStridedSlice,
  the opset1 Broadcast axes-mapping i64 Convert.
- **Next-mile entry points**: (1) the nGraph pass pipeline walk on the
  LLM graph — which of `runNGraphPasses`' passes (IE.cpp:6272-6345) fire
  on the genai model and what they rewrite (ConstantFolding's full
  surface, MarkDequantization/KeepConstPrecision on the int4-gq
  decompression, SharedOpOptimization, MOCTransformations); (2) the
  IE-dialect pass pipeline (the SDPA/Swish decompositions the golden
  doc's owner table noted); (3) the blob-side NETDESC comparison of the
  4787-op census against the reference's imported module shape.

## (g) Original first-mile characterization (superseded by (c)-(e))

The old stateful HF export stops at `ShapeOf_86426` (opset3) — the
stateful->stateless conversion restructures the graph head. The walk
reproduces the reference's own error-string contract ("[NOT IMPLEMENTED]
Unsupported operation ..."). Exit 0 always: the walk is a
characterization, not a gate.

UPDATE (stage38-dsimport): with the wave-4 surface the OLD entry's stop
ADVANCED TOO — `ReadValue_85904` (opset6): the 56 stateful
ReadValue/Assign KV ops are all that remains uncovered (the stateful KV
machinery the genai export's stateful→stateless conversion removes;
112 of 4682 layers). The genai entry itself imports COMPLETE (see (c)).

## (d) Honest scope (the stage38-dsgolden state — see (f) for dsimport)

- The blob is a **compile target, not an execution gate**: 1.5 GB of
  NPU40XX workload for the 1152-token static-window generate step of the
  real 1.5B model (28 layers, GQA 12Q/2KV, int4-gq weights with 282
  in-graph decompression ops). No hardware execution claim is made here.
- The equivalence contract for this entry is the same as the others: our
  translated compiler must produce a **byte-identical blob** on this input
  (and still reproduce the OLD entry's rejection verbatim).
- The export's own reproducibility: `scripts/dsgolden-export.py` is
  deterministic (no RNG); re-running it re-serializes the same graph. The
  serialized XML/bin are inputs, pinned by sha256 in the manifest.
- Not replicated from the plugin chain: the opt-in/prefill-only passes
  listed in (a) — a future `deepseek-genai-prefill` entry would need
  `RemoveEmptyKVInputs` (parameter deletion) first.

Gates: `cargo test` 1087+ green (the five byte gates unchanged), fmt clean,
`zeolite blob` sha256 `795525b2…c96` unchanged, goldens read-only except
the ADDITIVE new entry.
