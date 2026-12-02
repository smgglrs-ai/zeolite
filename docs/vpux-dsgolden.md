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

## (c) Our chain's first-mile walk (`zeolite vpux-walk`)

New subcommand: `zeolite vpux-walk <xml> <bin>` — runs OUR wave-2 frontend
(`deserialize_ir_model_base` + `import_network`) and names the stop plus
the uncovered-op owner table. Results:

| stage | old entry (stateful HF export) | deepseek-genai |
|---|---|---|
| deserialize (ov_ir) | PASS — 5012 layers, 4 params, 1 result | **PASS** — 4559 layers, 59 params, 57 results (the v11 `Const` spelling normalized, ov_ir.rs:375) |
| IE import (wave 2) | stop: `ShapeOf_86426` (opset3) | **stop: `Convert_106764` (layer id 61, opset1)** |

The uncovered layer types past the stop (the wave-4+ owners, whole-model
counts): Convert 543, Slice 113, Concat 117, Unsqueeze 69, Broadcast 58,
ReduceMean 57, Power 57, Divide 57, Sqrt 57, ScaledDotProductAttention 28,
Swish 28, Squeeze 2, Subtract 2, BitwiseAnd 2, Range 3, ShapeOf 5, Sin 1,
Cos 1, Select 1, LessEqual 1, ReduceProd 1 — **1203 of 4559 layers**. Every
name is a `dialect/IE` op + `IE.cpp` parser entry (wave 4), except
SDPA/Swish which the reference decomposes in the IE passes. The walk
reproduces the reference's own error-string contract ("[NOT IMPLEMENTED]
Unsupported operation ...").

## (d) Honest scope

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
