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
`~/.cache/zeolite/refdump/qwen/` (the reference dumps). NOTHING lives in
the dormant DS namespaces; the `ds_*` gate tests stay dormant; the
deepseek corpus entries are SKIP-guarded in `scripts/vpux-golden.sh`.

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

## (b) The oracle run

`scripts/qg-oracle.sh golden|canon|ie-exit|tree` — the reference-side
runbook. TODO(round-1): the measured verdicts.

## (c) Our first walk

TODO(round-1): `zeolite vpux-walk` / `vpux-dsie` over the export.

## (d) The first ledger

TODO(round-1): `zeolite vpux-diff` ours vs the golden.

## (e) The first attribution

TODO(round-1).
