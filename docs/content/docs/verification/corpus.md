+++
title = "The corpus"
description = "The frozen model corpus defining done: inputs, goldens, harness usage."
weight = 31
template = "docs/page.html"

[extra]
toc = true
+++

The fixed model corpus defining "done" for the npu_compiler translation
(docs/vpux-translation.md §2). Inputs stay where they are — never
copied to /tmp; the OV IR pairs live under
`~/.cache/zeolite/compiler-goldens/corpus/`, blobs + manifest in
`~/.cache/zeolite/compiler-goldens/`.

Target: NPU40XX (device_id 0x643E, revision 0xFFFF, 1 tile), compiler
id `fb82376a2ea` (npu_compiler 0ce4ad625, "UD2026.44 RC3", the
linux-npu-driver 1.39.1 compiler), options "" (the default-hw-mode
pipeline), vcl API 7.10 / model-serializer 8.5.

## Goldens

| entry | blob size | blob sha256 | compile (median) |
|---|---|---|---|
| zattn-rope | 66,224 | `337be24e4956…61802c` | 0.049 s |
| zattn-gqa-rot | 311,384 | `c1b6e6e29cd9…59b32a` | 0.089 s |
| zattn-m4 | 32,528 | `846728e63178…9d2ade` | 0.065 s |
| zdec2 | 852,248 | `c205f108abf4…74bdcad` | 0.103 s |
| mnist-12 | 86,000 | `d4b93d01d9bb…0ec7daef` | 0.067 s |
| qwen-1.5B | **1,530,556,736** | **`9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13`** | 21.2 s (oracle) |

Full input sha256s, generators and the corpus policy are tracked in
[docs/vpux-corpus.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-corpus.md)
— the authoritative, sha-complete copy. The corpus entries are
regenerated deterministically (`zoracle_attn`, seeded-LCG generators,
the frozen OpenVINO exports) so every sha256 must reproduce.

## The entries

- **zattn-rope / zattn-m4 / zattn-gqa-rot** — the transformer
  subgraphs: a single internal RoPE, an M>1 MatMul, GQA+RoPE in the
  chunked-prefill form. Small enough to diff in seconds, diverse
  enough (attention, GEMM chains, SW kernels) to catch class-level
  transcription errors.
- **zdec2** — a 2-layer static transformer decoder: embedding, QKV
  GEMM, RoPE, QK^T/softmax/PV, SwiLU FFN, lm_head (89 ops). The first
  entry to cross the whole pipeline to a full-blob byte-identity (all
  46 sections, stage 36-zdec18).
- **mnist-12** — the CNN entry: 22 ops, real trained weights.
- **qwen-1.5B** — **the full Qwen2.5-1.5B-Instruct int4-ov export**
  (Apache-2.0; 28 layers, 56 KV states, the OpenVINO NPU genai export
  shape with a static 1152 KV window). The 1.5-GB finish-line target —
  see [the campaign](campaign).

## The honest negative golden

A corpus contains rejections, not just acceptances: the full
DeepSeek-R1 HF export is REJECTED by the real compiler as-shipped
("Missing upper bound for dynamic dimension(s) of 'Broadcast' node
…Provide an explicit upper bound before compilation") — and
reproducing THAT rejection (the same `vcl_result_t` + error string
through our vcl shell) is part of equivalence.

## Harness usage

```sh
cargo build --release
scripts/vpux-golden.sh                 # regenerate goldens + manifest.json
scripts/vpux-golden.sh --runs 5        # perf baseline (median of 5)
zeolite vpux-diff ours.blob mnist-12.blob    # THE GATE (exit 1 on any diff)
zeolite vpux-emit golden.blob out.blob && \
  zeolite vpux-diff golden.blob out.blob     # the emit round-trip
scripts/vpux-perf.sh compare ours.json manifest.json
```

## The perf requirement

"Same perf" = (1) output blob byte-identical ⇒ identical device
performance by construction, and (2) compile time within ±20% of the
C++ compiler per corpus entry (N=5, median, same machine). The budget
allows allocator/hash-map differences while forcing the same
algorithmic class.
