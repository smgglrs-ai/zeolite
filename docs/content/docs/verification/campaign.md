+++
title = "The campaign"
description = "Twenty rounds from a 23-section diff to zero: the byte-equivalence campaign on Qwen2.5-1.5B-Instruct."
weight = 32
template = "docs/page.html"

[extra]
toc = true
+++

The byte-equivalence campaign is the story of how the compiler reached
IDENTICAL on a real 1.5B-parameter LLM. Target: **Qwen2.5-1.5B-Instruct**
(Apache-2.0, the OpenVINO int4-ov export) — compiled by zeolite and by
Intel's own release-wheel compiler, byte-compared at every round. The
complete ledger, round by round with reproductions, is
[docs/vpux-qwen-golden.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-qwen-golden.md);
this page is the guided tour.

## The bootstrap (round 1)

- **The export, frozen** against the OpenVINO NPU genai recipe:
  stateful→stateless transformation + the static reshape (GENERATE form,
  KV window 1152) — byte-stable across two runs, sha-pinned.
- **The oracle, frozen**: the REAL compiler accepts the export — golden
  blob **1,530,556,736 B**, sha256 `9ad746…fd13`, byte-stable across two
  runs, read-only. The reference's own boundary dumps (the 3,869-layer
  canonical, the 706 MB IE-exit dump with 12,433 ops, the 27 GB
  probe tree) captured as the attribution instruments.
- **The nGraph gate closed EXACT on the first LLM: 3,869 = 3,869** ops,
  fold-soundness PASS — after four new constant-folding evaluator arms
  and five importer parsers for the qwen2 attention-mask idioms.
- **The full chain walked to a blob on the first try** (99.5 s, RSS
  5,730 MB — already under the reference's 7.09).
- **The first ledger: 23 DIFF / 136 OK** of 158 sections, gap +107,992 B
  ≈ 0.007% — inherited good shape from ~50 miles of model-agnostic
  fixes banked during the predecessor campaign.

## The arc

| round | ledger | the round's headline |
|---|---|---|
| 2 | 23 → 18 DIFF | attribution REVERSED dump-first: two real un-translated pass members found (the round-1 guess was wrong) |
| 2b | 18 → 17, **IE-exit census 12,433 = 12,433** | five missing pipeline members found; the canonicalizer BEFORE the first swap was the load-bearing one |
| 5 | task.dma size-exact | **the VPUNN cycle-cost boundary** pinned: a closed prebuilt cost model; the whole scheduler silently defaulting to unit costs, pinned from the golden's own perf.metrics |
| 6–7 | the [2,1152] class converged | the shared tiled mask's SEVERED live range — one missing alias edge put 29 users on a mask with no allocation; an ±352-word DPU invariant root closed by translating SplitLargeInvariants |
| 8–10 | the workItem population | the boundary-task wiring decomposed to four roots; the legalizer's missing dependency filter |
| 11 | **the blob is the EXACT golden size** | the enqueue-split chain (GroupExecutionOps + SplitEnqueueOps) 1:1: workItem 2,759 = 2,759, `program.workItem` IDENTICAL |
| 18 | 7 → 6 DIFF | **the shipped binary is not its source**: the reference prebuilt's `replaceAllUsesWith` moves use blocks ORDER-PRESERVING; its public checkout's vendored MLIR REVERSES them. Measured directly on the shipped VCL at both uniquify sites via its own `Create new Slice` trace (3,976 lines classified) |
| 19 | 6 → **1 DIFF / 157 OK** | 1248 → 1 differing word in 382,447,808 (99.99999974%); the perf pin re-keyed (it had fired the wrong session's ticks: Qwen2.5-1.5B and the predecessor target share an io signature — the distill IS a Qwen2.5-1.5B) |
| 20 | **IDENTICAL** | the last word closed: `width_dst` 0xc00 vs 0x800 on record 157 — the root was neither of round-19's guesses; it was ResolveDMAWithSwizzling's input-keyed re-typing, citation-diffed |

## The interesting finds

These are the ones worth reading for their own sake — each one is a
lesson about what "translate the reference exactly" actually means.

### The shipped binary is not its source {#shipped-binary}

Round 18's measurement: the reference's own release-wheel VCL binary
(top-hat `f45de31`) moves use blocks under `replaceAllUsesWith`
**order-preserving**. The public checkout's vendored MLIR
(`thirdparty/llvm-project`, head-insert in `IROperandBase::insertInto`)
**reverses** them. The translation had modeled the reversal since an
earlier campaign — and the divergence was a 12-slice band recreated in
the wrong order. The capture instrument: uniquify_branches' own
`Create new Slice` LOG_TRACE lines, whose order IS the use-list
direction, measured at both slots on the shipped prebuilt. The
translation follows the binary, not the source. (Ledger: (f.21).)

### The SmallSet substrate

A scheduler permutation traced to **`llvm::SmallSet<size_t,16>`** —
insertion-ordered push-back, not the ordered set its name suggests.
MLIR/LLVM infrastructure behavior is observable in output bytes; the
translation now carries a faithful SmallSet port (insert/erase/len/iter
+ the push-back tie-break), and a probe that once looked like a
scheduler-semantics divergence was REFUTED by it. (Ledger: (f.6)/(f.7)
region, stage50-ds48.)

### The VPUNN cost boundary {#vpunn}

Round 5: a whole scheduler was silently defaulting to **unit cycle
costs** at a closed prebuilt boundary — `libvpu_cost_model` is not
shipped as source, so the default fired for every op. The honest
boundary: pin from the reference's OWN emission for THAT network — the
golden's `perf.metrics` ELF section carries the ticks (extracted by the
section walk), and the pin is keyed on the campaign namespace, not the
io signature (round 19 found the io-signature key colliding across two
same-class models). (Ledger: (f.8), (f.22).)

### The halt {#the-halt}

The campaign's predecessor target was DeepSeek-R1-Distill-Qwen-1.5B.
All work on DeepSeek models ceased 2026-12-08 by user directive
(regulatory halt, mid-mile-51): disk artifacts left read-only, the
`ds_*` gate tests left dormant in-tree (`--ignored`, not run), the halt
commit + STOPNOTE preserving the mile-51 state on its branch. All ~50
miles of compiler fixes remained — model-agnostic code, gated by the
five non-DeepSeek corpus gates — and the campaign continued on the
compliant replacement target, Qwen2.5-1.5B-Instruct (Apache-2.0). The
Qwen distill shares the Qwen2 architecture class, so the banking
transferred.

## The finish line

Round 20's sole residue was ONE word in 382,447,808 —
`task.dma.0.0` record 157's `width_dst` (ours 0xc00, golden 0x800) on
a DW-scaleshift sparsified-weights staging DMA. The root, resolved
dump-first with citations: **ResolveDMAWithSwizzling** computes ONE
`newShape` from the INPUT's total allocation size and stamps it on
BOTH sides of the DMA (`resolve_dma_with_swizzling.cpp:120-152`); ours
had derived the output side from the DST's own extent and skipped the
record entirely. Fixed 1:1, mutation-checked (the dst-keyed form fails
the new pin at [1536] vs [1024] — tried, then reverted).

**The verdict** (`docs/data/census/q20-blob-diff.txt`, committed):

- `vpux-diff` **IDENTICAL — 0 differing words in 382,447,808**
- blob the exact golden size, 1,530,556,736 B, 158 sections
- ours' sha256 **== the frozen golden's**
  `9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13`
- **the gate landed as a test and run twice** — 817.07 s + 878.11 s,
  both PASS, both sha-exact
- all ten boundary censuses exact; the IE-exit census 12,433 = 12,433
- final suite state: `cargo test --release` **1373/0** over 73 suites

## The ledgers

Every round's full report is in the repo — the primary sources:

- [docs/vpux-qwen-golden.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-qwen-golden.md) — (a)–(g), (f.1)–(f.23), the reproduce blocks (h)–(cc)
- [TRANSLATION_PLAN.md](https://github.com/smgglrs-ai/zeolite/blob/main/TRANSLATION_PLAN.md) — the stage53-* campaign entries, the halt note, the finish line
- [docs/data/census/](https://github.com/smgglrs-ai/zeolite/tree/main/docs/data/census) — the committed diff/census evidence
- [docs/vpux-dsgolden.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-dsgolden.md) — the predecessor campaign's ledger (halted)
