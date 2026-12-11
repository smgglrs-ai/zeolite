+++
title = "Verification"
description = "The byte-equivalence method: the frozen corpus, the vcl oracle, dump-first attribution, honest ledgers."
weight = 30
template = "docs/section.html"

[extra]
toc = true
+++

## Why byte-identity

Numeric "close enough" equivalence can hide semantic divergence well
below noise: a wrongly-tiled bit-mask that flips only at scale, a
scheduler tie-break that reorders barriers, a use-list move that
reverses an entire weights table. Byte-identity is the strongest
possible statement about a translation — either you reproduce the
reference artifact exactly, or you can name the exact byte where you
don't. zeolite's development model made every bug a *nameable byte*,
and the campaign ledger reads as a result: 20 rounds from 23 differing
sections to 0.

## The oracle

The acceptance arbiter is the REAL compiler, not a spec:
`zeolite vpux-golden` dlopens Intel's
`libopenvino_intel_npu_compiler_loader.so` through the vcl C ABI
(NPU40XX, device 0x643E, 1 tile — the exact 1.39.1 release-wheel
compiler, id `fb82376a2ea`) and compiles an OV IR pair. The golden
blobs it produces are frozen read-only; every sha256 in the ledger
must reproduce across runs.

## The corpus (frozen)

| entry | input | blob | verdict |
|---|---|---|---|
| zattn-rope | internal RoPE, [1,1,1,256] f16 | 66,224 B | IDENTICAL |
| zattn-m4 | [4,128]×[128,8] MatMul | 32,528 B | IDENTICAL |
| zattn-gqa-rot | internal GQA + RoPE, chunked-prefill form | 311,384 B | IDENTICAL |
| zdec2 | 2-layer static transformer decoder (89 ops) | 852,248 B | IDENTICAL |
| mnist-12 | the MNIST-12 ONNX classifier (22 ops, real trained weights) | 86,000 B | IDENTICAL |
| qwen-1.5B | **the full Qwen2.5-1.5B-Instruct int4-ov export** | **1,530,556,736 B** | **IDENTICAL** |

Full input/output sha256s and the harness usage:
[the corpus page](corpus). Policy: the corpus only ever ADDs entries —
changing one re-baselines everything, so it never changes silently.

## The method

- **Dump-first attribution.** When a gate fails, the first move is
  never a fix — it is the reference's OWN boundary dumps, traces and
  probes (IE-exit dumps, per-pass LOG_TRACES, boundary census files).
  Nothing is inferred where it can be measured. More than once the
  dump-first discipline REVERSED the previous round's attribution —
  including round-19's fix-surface guess, reversed with citations at
  round 20.
- **Honest-milestone ledgers.** Every round lands with a committed
  report: what converged, what remains, the ranked next entry, the
  reproduction block, and the refuted theories kept in place. A
  shrink can be honest news: one campaign round's diff *grew*
  (+7744 → +50808 B) because a correctness fix (the Bool8 mask import)
  exposed the real scheduler-fidelity surface behind it — recorded,
  not hidden.
- **Six byte gates in the suite.** The five corpus full-blob diff
  tests plus the 1.5-GB qwen gate —
  [the test page](/docs/getting-started/testing/) has the inventory.
- **Boundary censuses exact.** At every pipeline stage boundary the op
  population is counted per type and matched against the reference's
  own dump: nGraph-exit 3,869 = 3,869, IE-exit 12,433 = 12,433, and
  all ten boundaries on the qwen target.
- **Unexplained sections fail review.** For every ELF section that
  differs, the owner must be named. The ledger for every change names
  what moved and why.

The twenty-round story — including the shipped-binary-vs-source MLIR
semantics, the SmallSet substrate and the VPUNN cost boundary — is on
[the campaign page](campaign). The protocol for future
output-CHANGING optimizations (class A/B/C) is on
[the protocol page](protocol).
