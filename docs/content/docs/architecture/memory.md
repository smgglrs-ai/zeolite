+++
title = "The memory campaign"
description = "17.3 GB → 5.5 GB peak RSS on the full LLM compile — below the reference's 7.09 GB, byte-neutral by gate."
weight = 23
template = "docs/page.html"

[extra]
toc = true
+++

Byte-identical output is only useful if the compiler fits on real
hardware. The reference compiler compiles the 1.5B LLM at ~7.09 GB peak
RSS; our first full-chain walk ran at 17.3 GB — unusable on a 16 GB
Lunar Lake / Meteor Lake laptop. The memory campaign closed the gap in
two phases, with the emitted blob sha-identical before and after.

Full report:
[docs/vpux-mem3-report.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-mem3-report.md).

## Phase 1 — the allocation profile (the missing diagnosis)

A `#[global_allocator]` profiler (`ZEOLITE_ALLOC_PROFILE`: per-callsite
live/peak/total for every allocation ≥ 32 KiB, per-size-class census,
per-member dumps) plus an IR-arena structural census
(`ZEOLITE_DSIE_IR_CENSUS`). The profiled LLM walk: **peak live 20.5 GB,
429 M allocations, 284 GB cumulative flow** — and the top mass holders
were not the graph:

| rank | class | peak live |
|---|---|---|
| 1 | the canonicalizer's **CSE identity key strings** | **11.4 GB** (n=2407, avg 4.75 MB) |
| 2–5 | the Attribute/BTreeMap clones carrying those keys | **7.3 GB** (67 GB churn) |
| 6–8 | the model `.bin`, the emission TaskSections, misc | ≤1.8 GB each |

The 85k-op graph itself was ~300 MB. **The mass was the keys**: the
CSE identity key was `format!("{base_key:?}|{transform}")` with
transforms embedding full type-Debug strings; on per-axis-quantized
LLM weights one type Debug is ~200 KB, and fold chains compound each
child key with its parent's ENTIRE key.

## Phase 2 — the giant-key fix

The keys exist only for equality. An insertion-ordered type-interning
pool (`type_token(ty)`, injective on distinct types by construction)
replaced the embedded Debug strings with bounded tokens — the key
equality partition preserved EXACTLY (the partition-preservation
argument is recorded in the report); the blob gates arbitrated the
construction.

## The after-measurement

| metric | before | after | |
|---|---|---|---|
| peak RSS (VmHWM) | ~17.3 GB | **5,490 MB** | **below the reference's 7.09 GB target** |
| member-time sum | 339 s | 82 s | **~4× faster** |
| allocation flow | 284 GB / 429 M allocs | 57 GB / 342 M | churn collapsed |
| **blob** | 1,530,471,000 B | **sha256 IDENTICAL** | byte-neutral |

The residual peak is the known world — the model `.bin`, the import,
the const population, the single-copy emission TaskSections, the arena
— with no unexplained mass. The phase-3 disk-spool design was recorded
and deliberately NOT built (not needed at this mass; the entry point
stands if a larger model class re-approaches the 16 GB line).
