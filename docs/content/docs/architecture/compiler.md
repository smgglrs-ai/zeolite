+++
title = "The compiler"
description = "The whole nGraph → IE → VPU → VPUIP → WLM → ELF chain, from scratch in Rust, on a hand-written MLIR-shaped IR."
weight = 22
template = "docs/page.html"

[extra]
toc = true
+++

The second pillar: translate the ENTIRE Intel NPU compiler
(`openvinotoolkit/npu_compiler` @ 0ce4ad625, "UD2026.44 RC3", compiler
id `fb82376a2ea` — the exact revision the linux-npu-driver 1.39.1
release ships) into Rust, with the same methodology that produced the
1:1 UMD translation: **100% equivalence with the real compiler —
byte-identical blobs on a fixed corpus.**

The reader side of the compiler's output was already translated 1:1 and
hardware-validated (the whole UMD stack parses blobs). The compiler work
covers the writer side: model in → blob out.

## The reference, measured

| Component | Lines | What it is |
|---|---|---|
| `vpux_compiler/src` | 550,539 | the compiler proper (MLIR dialects + passes) |
| `vpux_compiler/tblgen` | 76,537 | MLIR dialect definitions (.td) |
| `dialect/IE` | 157,047 | the OV-IR-facing dialect |
| `dialect/VPU` | 140,708 | the scheduler-facing dialect (allocation, sparsity, CMX, tiling, cost models) |
| `dialect/VPUIP` | 82,153 | the inference-pipeline dialect (tasks, per-arch lowering) |
| `core` | 23,314 | **the schedulers** — feasible-memory, concurrent, spilling |
| conversion + NPU40XX + frontend + ShaveCodeGen + support | ~100k | IE→VPU/VPU→VPUIP patterns, the first target arch, the xml deserializer, kernel selection |

Current coverage state: 236 of the reference's 533 pipeline passes
translated (the ones real models demand — the rest are gated census
work), **972/972 dialect op mnemonics registered** across all 22
dialects (each citing its .td def + semantic .cpp; 131/972 fully
modeled), **42/42 serializer forms** — and the emitted output is
byte-identical end-to-end on a real 1.5B LLM (see
[verification](/docs/verification/)).

## The MLIR substrate decision

vpux_compiler is built ON MLIR — and zeolite does **not** translate
LLVM/MLIR itself (2M lines, a moving target, unverifiable payoff, and
MLIR is *infrastructure*, not semantics: the blob encodes the RESULT of
the passes). Instead:

- A **hand-written Rust IR** mirroring the ~6 MLIR core structures the
  compiler relies on — `Operation / Region / Block / Value / Type /
  Attribute`. The vpux dialects' ops are transcribed from their tablegen
  definitions into a `DialectRegistry`, each entry citing BOTH the .td
  def AND the semantic .cpp.
- A **pass manager** with MLIR's shape: ordered pass lists over nested
  OpPassManagers, option structs, registration.
- **Pattern-rewrite infrastructure** shaped like MLIR's
  `RewritePattern`/`PatternRewriter` (fold/canonicalize/benefit
  ordering).

Reusing `melior`/`mlir-sys` was rejected — it drags in the LLVM build
and a second binary trust root. A "clean" from-scratch IR was rejected
too: the reference's in-memory shapes (MLIR's stable use-lists, sort
quirks in symbol finalization) are **observable in output bytes**.

That last point stopped being theoretical during the campaign — the
shipped binary's `replaceAllUsesWith` semantics and an
`llvm::SmallSet` tie-break both produced byte-level divergences that
had to be measured on the prebuilt. Read the
[campaign page](/docs/verification/campaign/).

## The pipeline

The chain, exactly as the reference orders it (no pass reordering — a
reordered-but-equivalent pipeline FAILS the byte gate by construction,
per `pipeline_strategies.cpp:45-56`):

```
OV IR xml+bin → frontend deserialization → nGraph passes
→ IE dialect import (IE.cpp) → the IE pass pipeline
→ ConvertIEToVPUNCE / ConvertLayers2VPU → VPU dialect
→ arch40xx DefaultHW pipeline → OneShotBufferizeVPU2VPUIP
→ VPUIP lowering → the schedulers (feasible-memory)
→ WLM enqueue model (ConvertVPUIP2VPUMI40XX) → ELF sections → blob
```

The ten boundary censuses (nGraph-exit, IE-exit, NCE-exit, SHAVE-exit,
DHW-exit, bufferize-exit, backend-exit, …) are each gated EXACT against
the reference's own boundary dumps on the qwen target — the op
population at every stage boundary is counted and must match,
type-row by type-row.

## The emit side

The 1:1 `vpux_elf` writer (translated in the UMD campaign) is the emit
side. Wave-0 proof: all five corpus goldens round-trip byte-identically
(parse a real compiler blob with the 1:1 reader, re-emit through the
1:1 writer) — section order, the writer's header quirks, binding-sorted
symbol tables, relocation sections, DMA symbol tables, logical
no-file-space CMX sections. The remaining emit risk was therefore only
CONTENT, never container.

## Performance

Byte-identical output means identical device performance **by
construction** — the same bytes run the same on the NPU. Compile-time is
gated at ±20% of the C++ compiler per corpus entry; the memory campaign
([next page](memory)) additionally brought the FULL LLM compile's peak
RSS below the reference's own, with the emitted blob sha-identical.

The full wave-by-wave plan lives in
[docs/vpux-translation.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-translation.md)
(§1 the reference, §2 the harness, §3 the substrate decision, §5 the
waves, §7 the output-changing-optimization protocol).
