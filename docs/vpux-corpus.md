# The vpux compiler-equivalence corpus (frozen 2026-11-29; the
# deepseek-genai entry ADDED 2026-12-02, stage38-dsgolden — corpus policy:
# new entries only ADD)

The fixed model corpus defining "done" for the npu_compiler translation
(docs/vpux-translation.md §2). Inputs stay where they are (never copied
to /tmp; the OV IR pairs live under
`~/.cache/zeolite/compiler-goldens/corpus/`); blobs + manifest live in
`~/.cache/zeolite/compiler-goldens/`. Regenerate goldens with
`scripts/vpux-golden.sh`; every sha256 below must reproduce.

Target: NPU40XX (device_id 0x643E, revision 0xFFFF, 1 tile), compiler id
`fb82376a2ea` (npu_compiler 0ce4ad625, "UD2026.44 RC3", the
linux-npu-driver 1.39.1 compiler), options "" (the default-hw-mode
pipeline), vcl API 7.10 / model-serializer 8.5.

## Inputs

| entry | xml (sha256) | bin (sha256) | generator |
|---|---|---|---|
| zattn-rope | c828731f6525…616f3a3 | (empty) | `zoracle_attn 0` |
| zattn-gqa-rot | cb22cd091362…d883307 | (empty) | `zoracle_attn 1` |
| zattn-m4 | 38746a5da204…747ef477 | 17fba892805e…dd18a2c | `zoracle_attn 2` |
| zdec2 | 35c93c60d1bc…ff25fe47 | e2ff5154515e…ce6285b | `scripts/zoracle_gen_dec.cpp` (seeded LCG, seq 8, hidden 128, 2 q/1 kv heads, FFN 256, vocab 96, 2 layers, 89 ops) |
| mnist-12 | acd6435b1a31…aca6f6333 | 35f2cca36816…a260b7 | `scripts/zoracle_ir.cpp` over `~/.cache/zeolite/models/mnist-12.onnx` (22 ops, real trained weights) |
| deepseek-r1-1.5b | 4d423f601986…56b66009 | 4df6e15be6bb…5900765 | in place at `~/.cache/zeolite/deepseek-r1-1.5b/` (1,143,694,157 B bin — read positionally, never staged) |
| deepseek-genai | (manifest: bbd3d129…bbbfc3) | (manifest: 94a77c66…a4a411) | `scripts/dsgolden-export.py` over `~/.cache/zeolite/deepseek-r1-1.5b/` — the NPU genai export (stateful→stateless + static KV window [1,2,1151,128], generate form); in place at `~/.cache/zeolite/deepseek-r1-1.5b-genai/` |

The `zattn-*` entries are the OV IR transformer subgraphs (single
internal RoPE / GQA+RoPE / M>1 MatMul); `zdec2` is the multi-layer
transformer-decoder entry; `mnist-12` is the CNN entry.

## Goldens (baseline 2026-11-29, median of 5, debug build of the driver —
the DRIVER time is excluded; the number is vclExecutableCreate wall time
inside the real compiler)

| entry | blob size | blob sha256 | compile (median) |
|---|---|---|---|
| zattn-rope | 66,224 | 337be24e4956ad9a15fc29df242e7cfc208df13e385dfcc8370c2d0d3761802c | 0.049 s |
| zattn-gqa-rot | 311,384 | c1b6e6e29cd9e67f2e3bed668902c001738d1e729071f7d58f88bcc3fc59b32a | 0.089 s |
| zattn-m4 | 32,528 | 846728e631789b26216628d202fa1ebb871786180a631aa2e0a394370b9d2ade | 0.065 s |
| zdec2 | 852,248 | c205f108abf4917d4f60e35ad05b3917ce9ac1c7bbd9e83c4dc516a5d74bdcad | 0.103 s |
| mnist-12 | 86,000 | d4b93d01d9bbc69ca79a9a87b1af0f4981f85cd5ef3aedc1869a39100ec7daef | 0.067 s |
| deepseek-r1-1.5b | — | — | REJECTED by the real compiler (see below) |
| deepseek-genai | 1,530,478,744 | 27e67e8cdccaa8027dceee433f15f3c1c8fe97f3afe0d57e1eb63e69549c661e | 32.0 s (median of 3; peak RSS ~7.1 GB — runs under ulimit -v 16000000) |

## The DeepSeek genai entry (the COMPILABLE real-LLM golden)

The full report: **docs/vpux-dsgolden.md**. The OpenVINO NPU genai export
of DeepSeek-R1-Distill-Qwen-1.5B — the stateful HF/optimum export run
through the NPU plugin's own model prep (`StatefulToStateless` + the
static KV-window reshape, generate form: input 1 token, KV window
1151+1 = MAX_PROMPT_LEN 1024 + MIN_RESPONSE_LEN 128), replicated by
`scripts/dsgolden-export.py`. The real compiler ACCEPTS it: a 1.53 GB
blob, compile ~26 s. This is the FUTURE equivalence target (wave 8);
our chain's first-mile stop today is `IE.ConvertOp` (543 instances —
`zeolite vpux-walk` names the full owner table).

## The DeepSeek entry (honest negative golden)

The full DeepSeek-R1-Distill-Qwen-1.5B HF export (int4-gq, OV IR) is
REJECTED by the real compiler as-shipped:

```
vclExecutableCreate = 0x78000004
Missing upper bound for dynamic dimension(s) of 'Broadcast' node
'Broadcast_86441' output with shape '[?,2,0,128]'. Provide an explicit
upper bound (e.g. via model reshape) before compilation.
```

The KV cache is internal to the graph (no past-KV inputs), so a plain
`reshape({input_ids: [1,128], attention_mask: [1,128], position_ids:
[1,128], beam_idx: [1]})` — recorded, tried — still fails deeper in
(`to_shape was called on a dynamic shape`). The compilable full-LLM
golden is NOW IN THE CORPUS as `deepseek-genai` (the OpenVINO NPU genai
export — see above and docs/vpux-dsgolden.md); this entry stays as the
REJECTION golden: the translation must return the same
vcl_result_t and error string on this input.

## Harness usage

```sh
cargo build --release
scripts/vpux-golden.sh                 # regenerate goldens + manifest.json (1 run each)
scripts/vpux-golden.sh --runs 5        # perf baseline (median of 5)
scripts/vpux-golden.sh --only mnist-12
zeolite vpux-diff ours.blob mnist-12.blob   # THE GATE (exit 1 on any diff)
zeolite vpux-emit golden.blob out.blob && \
  zeolite vpux-diff golden.blob out.blob    # the emit-substrate round-trip
scripts/vpux-perf.sh compare ours.json ~/.cache/zeolite/compiler-goldens/manifest.json
```

Note: the harness needs
`LD_LIBRARY_PATH=~/.cache/zeolite/ov-libs/wheel/openvino/libs` (the
loader's inner dlopen of `libopenvino_intel_npu_compiler.so` needs
`libtbb.so.12`) — `scripts/vpux-golden.sh` sets it.
