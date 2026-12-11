+++
title = "Reference"
description = "The driver surface, pointers into the source, and the raw ledgers."
weight = 40
template = "docs/section.html"

[extra]
toc = true
+++

Keep-it-brief pointers; the source is the documentation.

- **The CLI** — [getting-started/cli](/docs/getting-started/cli/):
  compile, walk, diff, execute, census, bench; the dispatch table
  lives in
  [`src/main.rs`](https://github.com/smgglrs-ai/zeolite/blob/main/src/main.rs).
- **The L0 driver surface** — [the L0 surface](l0-surface): what
  `libze_intel_npu.so.1` exports and the drop-in contract it holds.
- **The raw ledgers** — [session ledgers](ledgers): the committed
  round-by-round reports and the long-form notes pages carved out of
  them.
