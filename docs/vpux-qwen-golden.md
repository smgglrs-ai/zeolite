# The Qwen genai golden (stage53-q1) — the QWEN campaign, round 1

The replacement LLM byte-equivalence target after the 2026-12-08
regulatory halt on DeepSeek (TRANSLATION_PLAN.md, the halt entry):
**Qwen2.5-1.5B-Instruct** (Apache-2.0, `Qwen/Qwen2.5-1.5B-Instruct`,
consumed via the OpenVINO export `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov`,
repo sha `4d14c299…`). Same class as the halted target — Qwen2 arch,
28 layers, 2 KV heads, head_dim 128, hidden 1536 — so the DS campaign's
~50 miles of compiler fixes (all model-agnostic, gated by the five
non-DeepSeek corpus gates) apply directly, and the export recipe
transfers unchanged. This doc mirrors the dsgolden structure
(docs/vpux-dsgolden.md); the methodology (genai export golden → IE
import → nGraph passes → IE pipeline → NCE/SHAVE/DHW/bufferize exits →
backend chain → blob → vpux-diff) is that campaign's, not repeated here.

Campaign namespace: `~/.cache/zeolite/qwen25-1.5b/` (source export),
`~/.cache/zeolite/qwen25-1.5b/genai/` (the golden export + blob),
`~/.cache/zeolite/refdump/qwen/` (the reference dumps + our walks +
the census stubs). NOTHING lives in the dormant DS namespaces; the
`ds_*` gate tests stay dormant; the deepseek corpus entries are
SKIP-guarded in `scripts/vpux-golden.sh`.

Runbook: `scripts/qwen-export.py` (the export),
`scripts/qg-oracle.sh golden|canon|ie-exit|tree` (the reference side),
`scripts/qg-walk.sh` (our full-chain walk + blob).

## (a) The export method

Identical to the DS recipe (docs/vpux-dsgolden.md (a)):
`scripts/qwen-export.py` (venv `~/.cache/zeolite/venvs/dsgolden`,
openvino wheel 2026.5.0, IR v11):

1. **`stateful_to_stateless_transformation`** — the stateful optimum
   export (4 params, 56 ReadValue/Assign KV variables, 1 result) becomes
   stateless: 59 params (input_ids, attention_mask, position_ids + 56
   `past_key_values.{0..27}.{key,value}`) and 57 results (logits + 56
   present-KV). Qwen2.5-1.5B carries exactly the DS model's KV shape
   (`[?,2,?,128]` f32, 28 layers × 2).
2. **The static reshape** (GENERATE form, reshape_to_static.cpp:16-160,
   knobs at npuw_option_defs.inc:60-64 defaults): `input_size = 1`,
   `kvcache_size = 1152` (MAX_PROMPT_LEN 1024 + MIN_RESPONSE_LEN 128) —
   `input_ids`/`position_ids` → `[1,1]`, `attention_mask` → `[1,1152]`,
   every past-KV param `[?,2,?,128]` → `[1,2,1151,128]`.
3. Serialize under the campaign namespace (the 909,864,688-byte bin
   rides the cache dir — never /tmp).

The same plugin passes are NOT replicated (the same honest scope: all
no-ops for the qwen2 class or opt-in runtime features — see
dsgolden (a)).

**Byte-stable (frozen, READ-ONLY)**: two independent export runs
produce identical sha256s:

| item | value |
|---|---|
| xml | 2,785,312 B — `fec3d71ae9a4aacb13d1bd196624a4f962c88089d20dba7967a68e8419f818b9` |
| bin | 909,864,688 B — `899784f4be62fd26e359fcc535116e1aa2bd9708528ab9dcbc6cd770bcf26f70` |
| source xml (HF) | `1a63bd4be7ae756e5780ba4aa3b686bef24dd953a2e268e0a8688251146287a5` |
| source bin (HF) | `c06a0c7346e6cad8dea0cdf3f0e11f4f5d3dbc49fa79366b867d17cba7a1c73d` |

## (b) The oracle run — ACCEPTED, frozen

`scripts/qg-oracle.sh` (mem-gated, `ulimit -v 16000000`):

| instrument | result |
|---|---|
| **golden blob** (release wheel, vcl C ABI) | **1,530,556,736 B**, sha256 `9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13` — byte-stable across two runs, FROZEN read-only at `~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob`; compile 21.2/21.5 s |
| **canonical dump** (dev build, `NPU_SERIALIZE_CANONICAL_MODEL`) | `refdump/qwen/Model0_canonical.{xml,bin}` — 3,869 layers post-nGraph (the mile-2 gate target) |
| **IE-exit dump** (`IE_NPU_IR_PRINTING_FILTER=ConvertIEToVPUNCE`) | `refdump/qwen/qwen-ie-exit.BEFORE.ir` (706 MB) — **12,433 ops** at the IE exit |
| **tree probe** (`IE_NPU_IR_PRINT_TO_FILE_TREE`) | `refdump/qwen/qwen-tree` (27 GB, 83 boundary files, canonicalizer+c2v-NCE) — the round-2+ attribution instrument. The FULL 16-pass filter is deferred (disk-bound: the minimal tree alone is 27 GB); the minimal-filter direct invocation is recorded in the session log |
| corpus entry | `qwen-genai` added to `scripts/vpux-golden.sh` (the deepseek entries SKIP-guarded — halt compliance) |

## (c) The nGraph gate — CLOSED EXACT (round 1, the headline)

`zeolite vpux-ngraph <export> Model0_canonical.xml`:
**census EXACT (3869 = 3869, zero type deltas) + FOLD-SOUNDNESS PASS +
IE import COMPLETE (3753 ops)**. The qwen2 attention-mask idiom
(`triu` GreaterEqual + Select, `aten::gt` Greater, `Maximum` over
shape-arith, the `expand/Broadcast` mask, `Slice_5` — all-static
chains the DS graph never exercised) needed four ConstantFolding
evaluator arms + five importer parsers, all landed this round:

- **fold evaluators** (ngraph_passes.rs): the comparison family
  Greater/GreaterEqual/Equal; **Maximum — INT-PRESERVING** (the i64
  shape-index max; a float fold fails `write_elems`' type check — the
  first-attempt bug, caught by the census); Select (numpy-broadcast
  choose); the **opset8 Slice arm** (slice.cpp:124, the
  reference::slice coordinate walk) — `Slice_5` folds to a named
  Constant BEFORE UselessSliceEraser (the canonical's own form;
  `slices_erased` 3 → 1).
- **importer parsers** (ie.rs): the Equal/Greater/GreaterEqual/Maximum
  binary arms (IE.cpp:452/520/529/530, per-op error spellings) +
  ScatterNDUpdate opset4/15 (IE.cpp:2093-2126, the reduction-NONE
  check).

## (d) Our first walk — THE FULL CHAIN, blob emitted

`scripts/qg-walk.sh` (the DS gate's own knob set — NCE/SHAVE/DHW/
bufferize/backend legs + `ZEOLITE_DSIE_BLOB`): the walk runs
deserialize → nGraph → IE import (3753 ops) → the FULL pinned IE
pipeline (member 251, no stop) → NCE → SHAVE → DHW → bufferize → the
backend tail → **BLOB EMITTED 1,530,664,728 bytes** (99.5 s, RSS
5,730 MB — under the reference's own 7.09 GB). Three more qwen-fresh
miles landed on the way (each the next stop):

1. **`clampF16` non-splat** (convert_precision_to_fp.rs,
   convert_precision_to_fp.cpp:71-90): the qwen mask const feeding the
   masked_fill Select is a NON-SPLAT overflow-sensitive f32 — the
   elementwise f64-domain clamp (the realized-value form of
   `transform().clamp(f16Lowest, f16Max)`), unconditional per the
   reference (the isinf skip is the splat fast path only).
2. **The multi-user Dequantize arm** (propagate_and_fuse_quantize_
   dequantize.rs, hpp:236-243 + :250-310): the TIED lm_head/embedding
   weight is 2-user (Gather + AffineReshape) — every valid user gets an
   INDEPENDENT ONE-HOP propagation (lastUser stays null → isToInsert
   always true), invalid users keep the original Dequantize.
3. **`IE.dequantize-const`** (NEW pass, dequantize_const.cpp:74-124,
   pipeline member 173 was a GAP): the residual `Dequantize(const)`
   (the Gather side of the tied weight) folds into the const — the
   realized `#const.Dequantize` (storage → `(v - zp) * scale` at the
   expressed element, per-axis; `dequantize_values`). Plus the
   ConvertLayers2VPU comparison-family renames (Less/LessEqual/
   GreaterEqual/Maximum/Equal/NotEqual — createEltwiseOp,
   convert_layers_to_VPU.td:1063-1155) + ScatterNDUpdate (:1777-1781),
   and their bufferize/SW-kernel arms (bufferize_sw_ops_interface.cpp
   :361/:451; sw_kernel.cpp :1604/:1764 — `eltwise_equal`,
   `scatter_nd_update`).

**The IE-exit census: ours 12,439 vs the reference dump's 12,433** —
the 6-op delta decomposes to: our extra Dequantize is GONE (folded);
the remaining deltas (`ScatterNDUpdate` +1, `GroupConvolution` −1,
`Add`/`AffineReshape`/`const.Declare` +1 each) map onto the three
UN-TRANSLATED tail members (247 `IE.optimize-slice-op`, 248
`IE.dimension-alignment`, 249 `IE.final-transformation`) — the recorded
gaps, not regressions.

## (e) THE FIRST LEDGER (vpux-diff ours vs the golden)

`docs/data/census/q1-blob-diff.txt` — ours 1,530,664,728 B vs golden
1,530,556,736 B (**+107,992 B ≈ 0.007%**): **23 DIFF / 136 OK** of 158
sections. For scale: the DS campaign's mile-1 first ledger was a
similar shape, and ~50 miles converged it to 13-21 sections on a
1.53-GB blob; this round starts at 23 WITH the DS miles inherited.

The top diff sections, decomposed to named owners (dump-first, per the
campaign discipline):

| section | delta | owner (the round-2 entry) |
|---|---|---|
| `buffer.Constant.0.constant` | **+97,472 B** (0.0064%; the round-2 (f) correction — this row originally read "+9,747,992 B (0.64%)", a 100× misprint) | the const-marshalling class: our realized dequantize-const + the un-translated members (the op-census delta ripples into the constant pool) — the biggest single lever |
| `task.dpu.invariant/variant.0.0` | −352 / −3,808 B | the DPU task records downstream of the tail-gap task-graph divergence |
| `task.dma.0.0/0.1` | +10,304 / +4,704 B | the DMA task set (the same tail-gap ripple + the DS campaign's known scheduler-fidelity surface) |
| `program.workItem` | **−11,200 B** (ours SMALLER) | fewer work items — the un-translated tail members' task generation |
| `program.managedBarrier` | +2,976 B | barrier topology — the control-graph/scheduler surface (the DS miles-46-50 class, fresh instances) |
| `shave.text/params/range/invocation` | +4,096/+256/+40/+96 B | the SW kernel population (the Equal/ScatterND kernels landed this round; the tail gaps shift the slice/const population) |
| `program.bootstrap/mapped_inference/perf.metrics` | bit-level | the entry-point structures + the perf counter block (fields of the above) |
| the 8 `rela.*` mirrors | small | relocations of the above sections |

## (f) The round-2 report — THE CENSUS CONVERGES TO −1 (the attribution REVERSED, dump-first)

Round 2 (`q2-*` probes under `~/.cache/zeolite/refdump/qwen/`, all
mem-gated): the round-1 attribution of the 6-op IE-exit census delta to
the three tail GAP members was **WRONG** — the per-(op,loc) census
(`scripts/q2-loc-census.py`, our `ZEOLITE_DSIE_DUMP` walk vs the
reference `qwen-ie-exit.BEFORE.ir`) + single-pass reference probes
(`scripts/q2-probe.sh`, the ds-ie-probe instrument pointed at the qwen
namespace) decomposed the delta to TWO un-translated members, neither
of them in the tail:

1. **`IE.adapt-shapes-for-scale-shift` (member 97, AdjustShape tail)**
   — the model-root attention-mask Add
   (`__module.model/aten::add/Add_1`). The reference's
   `TransposeEltwiseRewriter<Add>` (adapt_shapes_for_scale_shift.cpp
   :324-433) fires on `Add(Convert[1,1,1,1152], const[1,1,1,1152])` —
   the const's one non-one dim is W and matches the activation's W
   (isPotentialScaleShift :404-430): both inputs transposed (0,3,1,2)
   to [1,1152,1,1], the Add retyped in place, the output transposed
   back (0,2,3,1). Probe `q2-asfss-{before,after}`: exactly **+2
   IE.Transpose, +1 const.Declare** (the const-side transpose folds
   into the const as #const.Transpose). Downstream this is the
   prerequisite for member 118's ScaleShift conversion and member
   141's DW GroupConvolution — the round-1 ledger's
   `IE.GroupConvolution −1` row. TRANSLATED 1:1
   (`src/vpux/passes/adapt_shapes_for_scale_shift.rs`: the
   Transpose/MultiNonTrivialDim/Broadcast rewriter set + the
   partial-conversion driver; our member 97 fires the probe-exact
   `[+2 IE.Transpose, +1 const.Declare]`).
2. **`IE.convert-scatter` (inside member 124's
   adjust-for-vpu.legalizations, pipelines.cpp:387 — the 6th of the
   flattened legalizations block)** — the stateless-export mask
   `ScatterNDUpdate` (`SliceAssign_488/ScatterNDUpdate`): const base
   [1152], const identity indices [1152,1] si32, updates [1152].
   `ConvertScatterNDUpdateToStridedConcat` (convert_scatter.cpp
   :92-338) in its FULL-COVERAGE IDENTITY arm — dimsToScale EMPTY, the
   `for (axisIndex : dimsToScale)` loop never runs,
   `replaceOp(origOp, origOp.getUpdates())` is a pure passthrough.
   Probe `q2-scatter-{before,after}`: ScatterNDUpdate 1→0, Reshape_6
   rewired to Reshape_5, the two dead consts DCE'd; the reference's IE
   exit carries ZERO ScatterNDUpdate. TRANSLATED 1:1 on the firing
   surface (`src/vpux/passes/convert_scatter.rs`: the full ToStrided-
   Concat guard chain + the passthrough arm; the non-empty dimsToScale
   Upsampling/StridedSlice/Concat arms and the seven sibling patterns
   are LOUD — no such shape exists on the corpus). Our member 125
   fires `[-2 const.Declare, -1 IE.ScatterNDUpdate]`.

**THE LEDGER, before/after** (`docs/data/census/q2-blob-diff.txt`):
ours 1,530,664,728 → **1,530,659,120 B** vs the frozen golden
1,530,556,736 B — the byte gap +107,992 → **+102,384 B**; the section
ledger **23 DIFF / 136 OK → 18 DIFF / 138 OK** (five sections closed:
`shave.text` — the ScatterNDUpdate/Equal SW-kernel population,
`task.shave.range.0.0`, and three `rela.*` mirrors). The IE-exit census
**12,439 → 12,432 vs the reference's 12,433** (the live post-round-1
delta was +4 op-units: ScatterNDUpdate +1, Add +1, ShapeCast +2,
const.Declare +1, GroupConvolution −1; both translated members fired
their probe-pinned deltas on the real walk).

## (f.5) THE ROUND-2 SECOND HALF — THE IE-EXIT CENSUS EXACT (12,433 = 12,433)

The −1 remainder's root landed the same night: **our pinned member
list was missing FIVE members of
`buildConvertToEfficientOpsPipeline`** (pipelines.cpp:474-500,
citation-pinned): the **:479 canonicalizer** ("Canonicalizer required
after ConvertShapeTo4DPass" — THE load-bearing one: its
`ConvertTrivialTransposeToReshape` (transpose.cpp:290-330) + the
Reshape→AR fold turn the member-97 transposes into the AR chain
BEFORE the first swap), the :487 + :496 canonicalizers, and the :492
+ :500 second/third swap-operations sites (we ran ONE swap where the
reference runs THREE). With the AR-parent form, the :486 swap
DECLINES provably — alignConstant's AffineReshape backtrace
(swap_operations.cpp:97-137, `candidates.front() != C` for the
dim_mapping [[0],[0],[0],[1,2,3]]) — the reference's own path.
Two more qwen-fresh stops landed behind it:
- **the ScaleShift segment bug** (convert_scaleshift_to_depthwise.rs):
  the biases operand read `operands[2]` blindly — the ELIDED-weights
  form [1, 0, 1] (the Add-bias route's product) puts the biases at
  operand 1 (the reference's getBiases() is segment-aware); index
  panic on the 29th ScaleShift.
- **the weights-less DW arm TRANSLATED**
  (convert_scaleshift_to_depthwise.cpp:107-123 — the [C,1,1,1]
  splat-1.0 weights const + the artificial input-FQ wrap; a recorded
  loud no-corpus-path gap that qwen's model-root product now reaches).
**THE RESULT**: the IE-exit census is **EXACT — 12,433 = 12,433**,
every type row closed (member 148 fires `[-29 IE.ScaleShift, +29
IE.GroupConvolution]` — the 29th DW GroupConv is the model-root
Add's); the only residue is a ±2 LayoutCast/PermuteCast KIND-swap at
the layer-0 q/k/v Adds (mixed with loc-skew — the ref spells the
`lcast_in1`/`reorder_out` products at the base `linear/Add` loc).
The blob: 1,530,680,288 B (**17 DIFF / 139 OK** — `task.shave.range`
and `shave.params` closed; the gap +123,552 B — the census-exact
graph's DOWNSTREAM task/const mass now diverges more than the
pre-fix form: the divergence has moved fully into the
scheduler/task-graph + const-marshalling surface, the DS campaign's
own recorded last surface). The walk log `qwen-ours-r2b.log`.

**A round-1 correction**: the ledger table's `buffer.Constant` row
read "+9,747,992 B (0.64%)" — a 100× misprint. The actual section
delta is **+97,472 B** (1,522,314,368 − 1,522,216,896, 0.0064%). The
`ds33-const-band` decomposition on the r2 pair: common prefix 515 B,
common suffix 393,228 B, the whole 1.52-GB window byte-divergent at
4-KB granularity — an early-pool INSERTION class (the tail realigns
only from the section end), i.e. the const-side ripple of the
remaining graph divergence, not a packing/alignment/marshalling-form
bug. The per-const attribution instrument (the ds34 vpuasm-probe +
manifest port) is the round-3 tool.

## (g) THE DIFF STATE — NOT IDENTICAL, the remainder downstream

The IE-exit census is **EXACT (12,433 = 12,433, every type row)**;
the remaining census residue is a ±2 LayoutCast/PermuteCast kind-swap
at the layer-0 q/k/v Adds (loc-skew-adjacent). The blob is NOT
IDENTICAL: 1,530,680,288 vs the golden 1,530,556,736 (+123,552 B,
**17 DIFF / 139 OK**) — with the graph census closed, the divergence
lives fully DOWNSTREAM: the task-graph/scheduler surface (task.dma
+10,304/+4,480 B, workItem −11,712 B, the barrier topology) and the
const-marshalling band (buffer.Constant +114,624 B — the
early-pool insertion class, see (f)).

**The round-3 entry points (ranked)**:
1. **The NCE/SHAVE/DHW boundary censuses** — with the IE exit EXACT,
   the next boundary dumps (the reference's own
   ConvertIEToVPUNCE.AFTER + the SHAVE/DHW legs) localize where the
   task mass diverges; the qwen census stubs
   (`refdump/qwen/census/*.txt`) get filled here.
2. **The per-const band instrument** — the ds34 vpuasm-probe +
   const-manifest port to qwen (the +114,624-B insertion band's
   per-const owners).
3. **The scheduler-fidelity surface** (the DS miles-46-50 playbook,
   fresh instances — task.dma/workItem/managedBarrier).
4. The ±2 LayoutCast/PermuteCast kind-swap + the loc-naming skew
   (the `lcast_in1`/`reorder_out` base-loc spellings).
5. The three tail GAP members (247/248/249) — census-neutral on
   qwen (proven this round); translate for completeness or record
   the no-fire proofs.

## (h) Reproduce (round 1)

```
scripts/qwen-export.py                                   # the export (frozen)
scripts/qg-oracle.sh golden                              # the reference blob (x2, frozen)
scripts/qg-oracle.sh canon                               # + the nGraph gate
zeolite vpux-ngraph …/genai/openvino_model{.xml,_model.bin} \
    ~/.cache/zeolite/refdump/qwen/Model0_canonical.xml   # census EXACT + soundness PASS
scripts/qg-walk.sh qwen-ours-r1                          # the full chain + our blob
zeolite vpux-diff ~/.cache/zeolite/refdump/qwen/qwen-ours-r1.blob \
    ~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob   # the ledger (23 DIFF)
```

Gates round 1: `cargo test --release` **1343/0** (the five corpus
byte gates green; the ds_* tests untouched/dormant), fmt clean,
`zeolite blob` sha256 `795525b2…c96` EXACT (twice, fresh paths).

## (i) Reproduce (round 2)

```
# the attribution instruments (all mem-gated)
scripts/q2-probe.sh AdaptShapesForScaleShift q2-asfss-before   # + ORDER=AFTER …after
scripts/q2-probe.sh ConvertScatter q2-scatter-before          # + ORDER=AFTER …after
python3 scripts/q2-loc-census.py <our ZEOLITE_DSIE_DUMP> \
    ~/.cache/zeolite/refdump/qwen/qwen-ie-exit.BEFORE.ir       # the per-(op,loc) delta
ZEOLITE_DSIE_TRACE_LOC=model/aten::add/Add_1 … vpux-dsie …     # the Add_1 chain trace
scripts/qg-walk.sh qwen-ours-r2                               # the walk (fires both members)
zeolite vpux-diff ~/.cache/zeolite/refdump/qwen/qwen-ours-r2.blob \
    ~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob         # the ledger (18 DIFF)
# the second half (the five ConvertToEfficientOps members + the DW arm)
scripts/qg-walk.sh qwen-ours-r2b                              # the IE-exit census EXACT (12,433)
zeolite vpux-diff ~/.cache/zeolite/refdump/qwen/qwen-ours-r2b.blob \
    ~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob         # the ledger (17 DIFF)
```

Gates round 2: `cargo test --release` **1350+/0** (the five corpus
byte gates green; the ds_* tests untouched/dormant; +8 tests: the two
new passes' unit suites, the member-97-product ScaleShift repro, and
the weights-less DW GroupConv repro), fmt clean, `zeolite blob`
sha256 `795525b2…c96` EXACT (twice, fresh paths),
`docs/data/census/demand-passes.tsv` regenerated (the round-1 entries
had not been re-committed; the translated rows now include
`IE.adapt-shapes-for-scale-shift` at member 97, `IE.convert-scatter`
at member 125, and the five ConvertToEfficientOps fidelity members).
