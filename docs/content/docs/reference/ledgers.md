+++
title = "Session ledgers"
description = "The raw round-by-round reports, committed with the code, and the long-form pages carved from them."
weight = 42
template = "docs/page.html"

[extra]
toc = true
+++

zeolite develops against committed evidence: every session lands with a
report in `docs/`, and the census/diff artifacts land in
`docs/data/census/`. This page indexes the raw material and links the
long-form pages carved out of the still-accurate ones on this site.

## The primary ledgers

- [TRANSLATION_PLAN.md](https://github.com/smgglrs-ai/zeolite/blob/main/TRANSLATION_PLAN.md) —
  the stage-by-stage translation record: every UMD stage's gate
  definition, the beyond-the-plan compute stages (DPU/NCE, SHAVE
  act-kernels, the LLM ladder rungs), the vpux0 wave plan, the
  regulatory-halt note, and the campaign entries through the round-20
  finish line.
- [docs/vpux-qwen-golden.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-qwen-golden.md) —
  the campaign ledger: (a)–(g) + (f.1)–(f.23) round reports, each with
  its reproduce block.
- [docs/vpux-translation.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-translation.md) —
  the compiler translation plan: the measured reference, the harness,
  the MLIR substrate decision, the wave decomposition, the equivalence
  protocol (§7).
- [docs/vpux-corpus.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-corpus.md) —
  the frozen corpus: inputs, goldens, sha256s, harness usage.
- [docs/vpux-mem3-report.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-mem3-report.md) —
  the memory campaign.
- [docs/vpux-coverage-census.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-coverage-census.md) —
  the pass/op coverage census (972/972 registered; 131/972 modeled).
- [docs/vpux-dsgolden.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-dsgolden.md) —
  the predecessor campaign (halted 2026-12-08; kept for the record).

## The wave/mile reports

The vpux-wave*, vpux-zdec*, vpux-gqa*, vpux-mnist*, vpux-ds* and
vpux-dump-round* files in
[docs/](https://github.com/smgglrs-ai/zeolite/tree/main/docs) are the
per-session reports in the same discipline — each names what landed,
what remains and the next ranked entry. The byte-gate crossing
sessions worth starting with:

- `vpux-gate-report.md` — the first corpus gate crossed (zattn-rope).
- `vpux-zdec18-report.md` naming the zdec2 full-blob IDENTICAL
  (852,248 = 852,248, all 46 sections) — the first whole-model gate.
- `vpux-leaf-report.md`, `vpux-fin-report.md`, `vpux-opt38-report.md` —
  the leaf crates, the backend finalization, the compile-perf campaign.

## Long-form pages on this site

Carved from the still-accurate long-form docs, each marked with the
date of its underlying measurement:

- [Hardware benchmarks](hardware-benchmarks) — the NPU 4000
  characterization (DMA/latency/DPU suites, zeolite-vs-real-driver
  submission latency).
- [The attention window](attention-window) — the pre-compiler-era
  ladder rungs: hand-derived kernel ABIs and hardware findings, the
  substrate the compiler campaign later replaced.

Anything superseded by the campaign is not reproduced here — the raw
file stays in the repo exactly as committed, with its date.
