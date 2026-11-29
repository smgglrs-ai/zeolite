# vpux-frontend wave 2 — the OV IR reader + IE-dialect import

Session: 2026-11-29, branch `stage20-vpux2` (worktree of zeolite), base
commit `7e434e0` (wave 1, docs/vpux-leaf-report.md).
Reference: npu_compiler @ 0ce4ad625 ("UD2026.44 RC3") — `src/vpux_compiler/
src/frontend/` (8.4k l: IE.cpp 6653, xml_deserializer.cpp 329, ...) with the
OV-core IR reader (ov-src @ ~/.cache/zeolite/ov-src, `src/core/xml_util/src/
xml_deserialize_util.cpp`, 1427 l) as the delegated layer underneath.

Scope of this wave (docs/vpux-translation.md §5 wave 2, frontend half):
parse the corpus OV IR (.xml/.bin) and import it into vpux-IR IE-dialect
ops, with behavior-equivalence gates against the reference. The vcl ABI
shell's import path is wired to it. NOT in this wave: the compile pipeline
(passes, backends, ELF emit) and the vcl shell's compile step — still
honest `VCL_RESULT_ERROR_UNSUPPORTED_FEATURE`.

## (a) Translation status with citations

All code under `src/vpux/frontend/`:

| Rust module | Reference | Status |
|---|---|---|
| `xml.rs` | pugixml (third-party infra, NOT translated — same rule as rustc/libc) | the element/attr/text DOM subset the IR exercises; entity decode, comments, `<??>`, CDATA |
| `ov_ir.rs` | npu_compiler `frontend/xml_deserializer.cpp:76-169` (`deserializeIrModelBase`) + ov-src `xml_deserialize_util.cpp:930-1089` | COMPLETE for the corpus: vcl-stream split (all the isInRange validations + exact error strings), layer/edge/DFS-order walk, `parse_generic_params` (:1145-1202), `translate_type_name` (:1206-1216), Const weights windows (the weights-provider semantics, npu_compiler xml_deserializer.cpp:297-319), `read_meta_data` (:1091-1111) |
| `ie.rs` | npu_compiler `frontend/IE.cpp` (NGraphImporter) | COMPLETE for the corpus opset (below); `importNetwork` (:6544-6603) module/NetworkInfo shape, `buildMainFunc` (:822-965) parameter-args + ordered-op dispatch + func.return, per-op `parseNode` with citations |
| `ir_ext.rs` | (frontend-local extensions pending the wave-3 substrate) | `TensorType`/`IeAttr`/`Content`/`DataInfo`/`IeOp`/`IeModule` + the substrate lowering + an MLIR-shaped dump; each item carries a `// WAVE-3 RECONCILE:` note |

Per-op `parseNode` coverage (the corpus opset, each cited in-code):

| xml type (version) | IE op | IE.cpp lines | notes |
|---|---|---|---|
| Const (opset1) | const.Declare | 1189-1275 | buffer-size check (:1219-1223), zero-copy `.bin` window content |
| Add / Multiply (opset1) | IE.Add / IE.Multiply | 1734-1750 / 1414-1430 | auto_broadcast → `importBroadcastType` (:5308-5319) |
| MatMul (opset1) | IE.MatMul | 1431-1445 | transpose_a/b |
| SoftMax (opset8) | IE.SoftMax | 1308-1324 | axis |
| ReLU (opset1) | IE.ReLU | 1366-1378 | |
| Sigmoid (opset1) | IE.Sigmoid | 2666-2679 | |
| Split (opset1) | IE.Split | 1380-1396 | num_splits |
| Convolution (opset1) | IE.Convolution | 1446-1484 | + SAME_UPPER → explicit pads (`tryConvertSameUpperToExplicitPads`, :189-235) |
| MaxPool (opset8) | IE.MaxPool8 | 1652-1676 | + `importRoundingType` (:5334-5347) |
| Gather (opset8) | IE.Gather | 1833-1858 | + `IE::Gather::parseAxis` (dialect/IE/IR/ops/gather.cpp:23-51): the axis constant is folded IN THE FRONTEND; the axis operand is dropped, exactly as the reference creates the op |
| Reshape (opset1) | IE.Reshape | 2177-2237 | + `IE::Reshape::parseOutShape` (dialect/IE/IR/ops/reshape.cpp:25-87): special_zero/-1 resolution against the input shape; dynamic path is a recorded gap (below) |
| Transpose (opset1) | IE.Transpose | 2737-2762 | order stays an operand |
| RoPE (ie_internal_opset) | IE.RoPE | 3928-3942 | + `importRoPEMode` (:5556-5570); `cos_sin_ndims` is not serialized (ov default 0, rotary_positional_embeddings.hpp:38) → the corpus RoPEs import as INTERLEAVED |
| GroupQueryAttention (extension) | IE.GroupQueryAttention | 4016-4064 | optional-input prefix mapping + the full attr set |
| Parameter / Result | (none) | 391-392 (parseEmpty) | block args / func.return operands |

Constant folding / shape inference appears ONLY where the reference does it
in the frontend (Gather axis, Reshape shape, Conv SAME_UPPER pads) — no
extra passes, no reordering. The unsupported-op throw reproduces the
reference's exact VPUX_THROW string (IE.cpp:899-907) — pinned by test.

The vcl wiring (`src/vcl/compiler.rs::import_network`): the model bytes now
take the real path (stream split → read_model → import_network); after a
successful import the compile step still returns
`VCL_RESULT_ERROR_UNSUPPORTED_FEATURE` with the honest reason in the log
handle; import failures surface the frontend's message as
`VCL_RESULT_ERROR_INVALID_ARGUMENT`. `tools/zeolite-vcl`:
`import_dump` (bin) drives xml+bin or a marshalled stream end-to-end and
dumps the IR; `smoke.c` gained the corpus-import drive (marshals a real
.xml/.bin, expects UNSUPPORTED_FEATURE at compile, checks the log).

## (b) The gate table — per-corpus IR characterization vs the reference

Gate test: `cargo test --test vpux_frontend_check` (4 tests). Ground truth
from three sources (see the test header): the xml census (one IE op per
non-Parameter/Result layer), the GOLDEN BLOBS' NETDESC sections (the real
compiler's own IO record, read through the 1:1 vpux_hpi deserializer), and
the .bin bytes.

| entry | IE ops (inventory match) | inputs vs NETDESC | outputs vs NETDESC | consts vs .bin |
|---|---|---|---|---|
| zattn-rope | IE.RoPE ×1 — MATCH | 3/3 names+shapes+f16 (input, cos [1,1,1,128], sin) | output [1,1,1,256] "rope" (NETDESC "output") MATCH | — (empty bin) |
| zattn-gqa-rot | IE.GroupQueryAttention ×1 — MATCH | 9/9 names+shapes (query…sin_cache) | [1,4,128] MATCH | — |
| zattn-m4 | const.Declare + IE.MatMul — MATCH | input [4,128] f16 | [4,8] "mm_m4" (NETDESC "output") MATCH | window [0,2048) byte-identical |
| zdec2 | 85 ops: Add 4, Gather 1, MatMul 17, Multiply 4, Reshape 8, RoPE 4, Sigmoid 2, SoftMax 2, Split 2, Transpose 8, const.Declare 33 — MATCH | 3/3 (input_ids [8] i64, cos/sin_cache [8,32] f16) | logits [8,96] MATCH | all 33 windows byte-identical; window multiset == the xml decls (OV shares buffers — 639,480 B of windows over a 639,136 B bin) |
| mnist-12 | 20 ops: Add 3, Convolution 2, MatMul 1, MaxPool8 2, ReLU 2, Reshape 2, const.Declare 8 — MATCH | Input3 [1,1,28,28] f32 | [1,10] (NETDESC "Plus214_Output_0/sink_port_0") MATCH | all 8 windows byte-identical |
| deepseek-r1-1.5b | xml parses: 4682 layers, 4 params, 1 result, 56 Assign sinks; import stops at the first op outside the corpus opset (ShapeOf) with the reference's NOT-IMPLEMENTED string | — | — | the 1.1 GB .bin is NEVER read (parse-only, empty weights buffer) |

Attribute spot-checks (pinned in the gate): mnist convs SAME_UPPER 5×5/stride 1
→ pads (2,2)/(2,2); zdec2 RoPE mode INTERLEAVED; the embedding Gather axis
folded to 0 with the operand dropped; every Reshape's folded shape attr ==
its serialized output dims; the GQA 9-operands/3-results/attr set.

Plus the vcl-stream gate: marshal → split → read → import gives identical
op counts, and a wrong API version yields the exact
"Unsupported IR API version! Val: 8.5" message.

## (c) The reconcile list for wave 3

Every extension is in `src/vpux/frontend/ir_ext.rs` with a
`// WAVE-3 RECONCILE:` header; the list:

1. `TensorType` → the core NDTypeInterface type system (shape, elemType,
   bounds — `Core::BoundedTensorType`, IE.cpp:747-760) + the real
   `mlir::RankedTensorType`.
2. `IeAttr` → the mlir attribute universe (BoolAttr/IntegerAttr/ArrayAttr/
   FloatAttr/StringAttr/TypeAttr + the IE enum attrs from .td).
3. `IeOp`/`IeModule` → the real Operation/ModuleOp (use-lists, regions);
   `ValueId` is already shared with the substrate and stays.
4. `DataInfo` → `net::DataInfoOp` fields (IE.cpp:6398-6433).
5. `Loc` → the LayerLocation attribute (utils/locations.cpp).
6. The `to_substrate()` lowering (opaque payloads) is deleted once the
   substrate carries the real types/attrs.
7. `Content` (the const.ContentAttr carrier) → the const dialect's data-flow
   content setup (`Const::ContentSetup`, IE.cpp:1258-1271) — including the
   sub-byte conversion chain the reference applies for i4/u4 constants
   (not exercised by this corpus's f16/f32/i64 consts).

## (d) Honest gaps

1. **OV ngraph re-inference is not translated.** The reference's OV reader
   re-runs `visit_attributes` + `constructor_validate_and_infer_types`
   (xml_deserialize_util.cpp:1293-1299); we carry the SERIALIZED
   `<output><port>` dims. For the five static corpus entries these are the
   evaluated shapes (proven by the NETDESC gate), but for dynamic graphs
   they are NOT what the reference computes.
2. **The DeepSeek rejection is NOT yet reproduced verbatim.** The reference
   rejects the model at Broadcast_86441 with "Missing upper bound for
   dynamic dimension(s) ... '[?,2,0,128]'" (IE.cpp:786 via the Broadcast
   parser's bounds path). Reproducing it needs (a) the remaining DeepSeek
   opset (Broadcast, Concat, Convert, Slice, Unsqueeze/Squeeze, ShapeOf,
   Range, Select, SDPA, Swish, ReadValue/Assign, ReduceMean/Prod, Power,
   Divide, Subtract, LessEqual, BitwiseAnd, Sin, Cos, Sqrt — the xml census
   is in the gate test) AND (b) gap 1 (the broadcast's dynamic target shape
   `[?,2,0,128]` is only derivable through ngraph partial-shape inference
   over the ShapeOf→Slice→Concat chain — the SERIALIZED dims say
   [1,2,0,128]). This is the recorded wave-2 follow-up; the corpus entry's
   golden stays the rejection itself (docs/vpux-corpus.md).
3. **The nGraph pre-import passes** (`NGraphPasses::runNGraphPasses`,
   IE.cpp:6572) are not translated — for this corpus they are believed
   inert (the entries are minimal exported graphs), but that belief is
   unverified against the reference; the first debug_level-5 op-graph
   comparison (the original wave-2 gate definition) will settle it.
4. **Sparsity statistics** (`addSparsityStatistics`, IE.cpp:6498-6520) —
   only fires with the `activation_sparsity_statistic` rt_info key, absent
   from the corpus; not translated.
5. **Reshape dynamic path** (IE.DynamicReshapeOp + the output-bounds
   arithmetic, IE.cpp:2190-2236) — needs gap 1; the corpus Reshapes are all
   static.
6. **GQA optional inputs are assumed to be a PREFIX** of the fixed
   GQAInputs order (true for the corpus: 9 present = query…sin_cache).
   Interleaved absence (e.g. no past_key but position_ids present) is not
   representable yet — wave 3's null-operand modeling covers it.
7. `isAbsentInputConstant` (IE.cpp:657-659, Constants with no output) is
   not implemented — not exercised by the corpus.

## Test counts

- 558 lib + 4 `vpux_frontend_check` + 6 `vpux_leaf_check` + 1 = **569
  green** (wave 1 ended at 544+6; the +19 = 10 frontend unit tests, 4 gate
  tests, 2 new vcl compiler tests, net −1 from the smoke restructure, plus
  the leaf-check restructure), 0 failures; `cargo fmt` clean.
- No-regression gates: `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  unchanged; `cargo test --test vpux_leaf_check` green (the vcl lifecycle
  test now drives a real model through the frontend import).
- Host-side only; nothing written to /tmp beyond the smoke binary (16 kB);
  the DeepSeek .bin never read.

Commits: 463a2ee (reader + import + gate), + this wiring/report commit.
