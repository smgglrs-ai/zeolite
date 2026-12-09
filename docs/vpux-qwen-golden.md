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
| `buffer.Constant.0.constant` | **+9,747,992 B** (0.64%) | the const-marshalling class: our realized dequantize-const + the three tail GAP members (the 6-op IE-exit census delta ripples into the constant pool) — the biggest single lever |
| `task.dpu.invariant/variant.0.0` | −352 / −3,808 B | the DPU task records downstream of the tail-gap task-graph divergence |
| `task.dma.0.0/0.1` | +10,304 / +4,704 B | the DMA task set (the same tail-gap ripple + the DS campaign's known scheduler-fidelity surface) |
| `program.workItem` | **−11,200 B** (ours SMALLER) | fewer work items — the un-translated tail members' task generation |
| `program.managedBarrier` | +2,976 B | barrier topology — the control-graph/scheduler surface (the DS miles-46-50 class, fresh instances) |
| `shave.text/params/range/invocation` | +4,096/+256/+40/+96 B | the SW kernel population (the Equal/ScatterND kernels landed this round; the tail gaps shift the slice/const population) |
| `program.bootstrap/mapped_inference/perf.metrics` | bit-level | the entry-point structures + the perf counter block (fields of the above) |
| the 8 `rela.*` mirrors | small | relocations of the above sections |

## (f) The round-2 entry points (ranked)

1. **The three tail GAP members** — `IE.optimize-slice-op`,
   `IE.dimension-alignment`, `IE.final-transformation` (the 6-op
   IE-exit census delta + the workItem/DMA/const mass): the census
   gate at the IE exit closes when they land.
2. **The qwen boundary-dump census stubs** — fill
   `refdump/qwen/census/*.txt` from fresh dev-build boundary dumps
   (the same `IE_NPU_IR_PRINTING_FILTER` bisection the DS campaign
   used) so the NCE/SHAVE/DHW/bufferize legs gate against the
   reference's own counts.
3. **The buffer.Constant ledger decomposition** — per-const diff of
   the marshalled pool (the DS `ds33-const-band`-class instrument)
   over the qwen blob pair.
4. **The full-filter tree probe** (disk permitting — prune the
   27-GB minimal tree first).
5. The barrier/workItem scheduler-fidelity surface (the DS
   miles-46-50 playbook, fresh instances).

## (g) Reproduce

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

Gates this round: `cargo test --release` **1343/0** (the five corpus
byte gates green; the ds_* tests untouched/dormant), fmt clean,
`zeolite blob` sha256 `795525b2…c96` EXACT (twice, fresh paths).
