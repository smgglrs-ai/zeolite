+++
title = "The equivalence protocol"
description = "What an optimization that changes the output bytes must prove instead — class A/B/C."
weight = 33
template = "docs/page.html"

[extra]
toc = true
+++

Every optimization landed to date is in the strongest equivalence
class: **byte-identical blobs** — the compiler's observable behavior
cannot change because its output does not change by a single byte.
That class is the default bar: an optimization that keeps all six gates
IDENTICAL is proven behavior-preserving BY CONSTRUCTION.

The next phase (recorded, not yet needed) is optimizations that CHANGE
the emitted bytes — a better scheduler order, a different barrier
assignment, a fused task the reference does not emit. The protocol
defining what those must prove instead lives in
[docs/vpux-translation.md §7](https://github.com/smgglrs-ai/zeolite/blob/main/docs/vpux-translation.md);
this page summarizes it.

## The class taxonomy

| class | output bytes | required proof | example |
|---|---|---|---|
| **A. byte-identical** | unchanged | the six corpus gates (this is the whole proof) | the memory campaign's giant-key fix |
| **B. device-equivalent** | changed | the device differential + the section ledger + the frozen invariants | a scheduling-order change emitting a different but dataflow-equal task graph |
| **C. numerics-envelope** | changed | class B + a DECLARED per-entry ulp envelope on every network output | a kernel-level fusion reordering an accumulation |

An output-changing optimization must ALSO keep every OTHER corpus
entry in class A where it does not fire — the regression discipline:
an entry whose blob stays byte-identical proves the optimization
declined on that graph.

## The device differential

zeolite EXECUTES blobs on the real NPU through its own 1:1 driver
stack (`Graph::initialize` → `HostParsedInference` →
`VpuInferenceExecute` on `/dev/accel/accel0`) — that is the class-B
instrument (`zeolite vpux-devdiff`):

1. **Deterministic seeded inputs** per corpus entry (≥3 seeds — one
   seed can be blind to an uninitialized-memory bug), shapes and
   generator recorded for bit-exact reproduction.
2. **Both blobs on the same device context**, same input BOs, golden
   first; job status must be 0 for both.
3. **Every output buffer compared BIT-EXACTLY** (class B) — a mismatch
   names the first divergent (argument, byte offset, both values).
4. **Determinism cross-check**: both blobs run twice; a candidate
   whose own runs differ is rejected before comparison.
5. **Negative control**: the golden diffed against ITSELF through the
   full execute-compare path once per corpus — a harness bug making
   every comparison vacuous is caught.

Class C replaces the bit-exact comparison with the declared envelope
(max |Δ|, ulp histogram, non-finite count, and the semantic prediction
where the entry has one — mnist-12's digit, the decoder's argmax
token) plus the reason the envelope is what it is.

## The section ledger + frozen invariants

A class-B/C change lands with a LEDGER: for every ELF section that
differs, the owner and the reason. Sections that changed for no
documented reason fail review exactly as an unexplained gate regression
does.

Whatever the optimization does, these sections stay BYTE-IDENTICAL
because the CONSUMER (the 1:1 UMD stack, the L0 driver, the firmware)
depends on them structurally:

- `io.*` — the network argument tables the L0 graph extension parses
  field-for-field (l0diff-pinned); a change breaks the drop-in contract.
- `meta.PlatformInfo`, `compatibility_string` (the producing-compiler
  hash question is recorded with explicit options in §7.5).
- `.strtab`/`.symstrtab` and every symtab/rela section the loader
  resolves by NAME (the ELF container contract).
- The logical no-file-space section inventory — changing WHICH sections
  exist is a format change, not an optimization.

## Why this is sound

Class A proves the compiler did not change its output; the differential
proves the changed output computes the same function ON THE HARDWARE
through the full firmware path — including every behavior the blob
encoding has that our models do not. It is the same trust ladder as
the whole project: the only trusted components are the firmware and
the kernel driver, and the differential runs both candidates through
exactly those.
