+++
title = "The CLI"
description = "zeolite subcommands: compile, walk, diff, execute, census."
weight = 11
template = "docs/page.html"

[extra]
toc = true
+++

The `zeolite` binary carries three families of subcommands: the
workload/exec family (the pre-compiler-era NPU execution harnesses), the
vpux-* compiler family (the byte-equivalence instrument set), and the
bench family. The complete dispatch lives in
[`src/main.rs`](https://github.com/smgglrs-ai/zeolite/blob/main/src/main.rs);
these are the ones this site documents.

## Compile + diff

| command | what it does |
|---|---|
| `zeolite blob <xml> <bin> --out <blob>` | compile an OpenVINO IR pair to an NPU workload ELF blob |
| `zeolite vpux-diff <a.blob> <b.blob>` | **the gate**: strict byte-diff (identical or exit 1), structure-aware — per-ELF-section decomposition, header-vs-payload, first divergent offsets |
| `zeolite vpux-emit <golden.blob> <out.blob>` | parse a real compiler blob with the 1:1 reader, re-emit through the 1:1 writer (the emit-substrate round-trip check) |
| `zeolite vpux-golden <xml> <bin> -o <blob>` | the oracle: dlopen the REAL Intel compiler through the vcl C ABI and compile an OV IR pair (reference goldens only; the Rust chain does not use it) |

## The instrumented chain

| command | what it does |
|---|---|
| `zeolite vpux-ngraph <xml> <canonical.xml>` | our nGraph pass pipeline vs the reference's canonical export — the op-census gate |
| `zeolite vpux-ie-walk <xml> <bin>` (alias `vpux-dsie`) | the full pinned IE pipeline with per-pass census — where every stop/owner is named |
| `zeolite vpux-walk` | the deeper instrumented walk (post-IE legs) |
| `zeolite vpux-census`, `zeolite vpux-pipeline` | boundary op-census + pipeline-member inspection |
| `zeolite vpux-foldgate` | the constant-folding soundness gate |

## Execute on the NPU

| command | what it does |
|---|---|
| `zeolite exec <blob>` | run a blob on `/dev/accel/accel0` through the 1:1 translated stack (`Graph::initialize` → `HostParsedInference` → `VpuInferenceExecute`) and verify the copy back |
| `zeolite exec-dpu`, `exec-rope`, `exec-softmax`, `exec-attn`, … | the ladder rungs: per-kernel hardware harnesses from the pre-compiler era (DMA copy → DPU conv → RoPE → softmax → the attention block) |
| `zeolite bench <suite>` | NPU 4000 characterization (suites: `dma`, `dpu`, `latency`, `memory`, `scaling`) |

## Scripts

The corpus runner and reproducers live in `scripts/`:

```sh
scripts/vpux-golden.sh            # regenerate goldens + manifest.json
scripts/vpux-golden.sh --runs 5   # the perf baseline (median of 5)
scripts/vpux-perf.sh compare ours.json manifest.json
scripts/qg-walk.sh                # the recorded full-chain qwen walk
```

The campaign reproducers (oracle runs, boundary dumps, probes) are
recorded inline in the ledger — see
[the campaign page](/docs/verification/campaign/).
