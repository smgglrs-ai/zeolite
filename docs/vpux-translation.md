# The npu_compiler 1:1 translation plan (stage 19 — vpux0)

Goal: translate the ENTIRE Intel NPU compiler
(`~/Code/github.com/openvinotoolkit/npu_compiler` @ 0ce4ad625, "UD2026.44
RC3", compiler id `fb82376a2ea` — the exact revision the linux-npu-driver
1.39.1 release ships) into Rust, with the same methodology that produced
the 1:1 UMD translation (l0diff-validated): **100% equivalence with the
real compiler — byte-identical blobs on a fixed corpus — at the same
compile-time performance. Optimization only after equivalence is proven.**

The reader side of the compiler's output is ALREADY translated 1:1 and
hardware-validated (ElfParser, BlobContainer, HostParsedInference — the
whole UMD stack). This plan covers the writer side: model in → blob out.

## 1. The reference, measured

| Tree | C++ lines | What it is |
|---|---|---|
| `src/vpux_compiler/src` | 550,539 | the compiler proper |
| `src/vpux_compiler/include` | 75,205 | headers |
| `src/vpux_compiler/tblgen` | 76,537 (.td) | MLIR dialect definitions |
| `src/vpux_utils` | 13,118 | logging, error, string utils, JSON |
| `src/vm_runtime` | 8,436 | target-side runtime structures (shave runtime, inference request shapes) |
| `src/npu_bytecode_utils` | 4,688 | the shave bytecode/act-kernel metadata |
| `src/vpux_driver_compiler` | 7,679 | the vcl C ABI (`vcl_compiler.cpp`, `vcl_executable.cpp`, `vcl_bridge.cpp`) — the public entry a drop-in Rust compiler must expose |
| `src/vpux_elf` | (tests only) | the ELF writer/reader lives in the npu_compiler_elf repo — **already translated 1:1** (`src/elf/`, Stage 5) |

vpux_compiler/src breakdown (the wave map keys):

| Subtree | Lines | Role |
|---|---|---|
| `dialect/IE` | 157,047 | the OV-IR-facing dialect (frontend target + IE passes) |
| `dialect/VPU` | 140,708 | the scheduler-facing dialect (allocation, sparsity, CMX, tiling, cost models) |
| `dialect/VPUIP` | 82,153 | the inference-pipeline dialect (tasks, per-arch lowering) |
| `dialect/VPURT` | 11,752 | the runtime dialect (tasks + barriers — what the blob encodes) |
| `dialect/const` | 9,829 | the constant-folding/data-flow dialect |
| `dialect/VPUMI40XX` | 6,581 | NPU40XX register-mapped mapped-inference ops |
| `dialect/{bytecode,ELF,HostExec,Shave,VPUASM,VPUIPDPU,VPURegMapped,VPUMI37XX,ELFNPU37XX,net,config,core}` | ~23,000 | support dialects |
| `conversion` | 24,413 | IE→VPU and VPU→VPUIP conversion patterns |
| `core` | 23,314 | **the schedulers**: `feasible_memory_scheduler{,_control_edges,_spilling}.cpp`, `concurrent_scheduler.cpp`, barrier/allocation info, cost models |
| `NPU40XX` | 7,385 | the first target arch's pipeline strategy + arch passes |
| `NPU{37,50,60}XX` | 26,235 | later arches (translate AFTER 40XX equivalence) |
| `ShaveCodeGen` | 6,406 | SHAVE kernel code generation/selection |
| `frontend` | 8,367 | OV IR xml deserializer + IE import (`IE.cpp`, `xml_deserializer.cpp`) |
| `pipelines` + `utils` + `bitc` + rest | ~14,000 | pipeline strategies, options, bitcode container |
| `dynamic_rewriter`, `locverif`, `verifiers`, `init`, `tools` | ~1,700 | support |

Total: ~450k C++ + 76k .td in the compiler, ~34k in the support crates.
For scale: the UMD translation (Stages 1-7) was ~45k C++ and took ~7
focused sessions. **This is an order of magnitude larger — the honest
estimate is 30-60 focused sessions, which is why the wave gates below are
non-negotiable: no wave proceeds without its byte-equivalence gate.**

## 2. The equivalence harness (DONE this session — the definition of "done")

Everything lives under `~/.cache/zeolite/compiler-goldens/`; the tooling is
in the repo:

- `zeolite vpux-golden <xml> <bin> -o <blob>` — the ORACLE: dlopens the
  REAL compiler (`libopenvino_intel_npu_compiler_loader.so`) through the
  vcl C ABI (NPU40XX, device 0x643E, 1 tile) and compiles an OV IR pair.
  The Rust driver's marshalling + blob output is verified byte-identical
  to the C++ reverse-engineering harness (`zoracle_attn`) on the three
  zattn IRs.
- `scripts/vpux-golden.sh [--runs N] [--only NAME]` — the corpus runner:
  one model at a time, `ulimit -v 6000000` + `timeout 300`, nothing over
  10 MB in /tmp, models never copied; writes blobs + per-entry
  `*.result.json` (input sha256s, blob sha256, MEDIAN compile wall time)
  and rolls up `manifest.json`.
- `zeolite vpux-diff <a.blob> <b.blob>` — the GATE: strict
  (byte-identical or exit 1), structure-aware (per-ELF-section
  decomposition: which sections differ, header-vs-payload, first
  divergent offsets). Falls back to raw byte diff on non-ELF input.
- `scripts/vpux-perf.sh baseline <N>` / `compare <ours.json> <base.json>`
  — the compile-time comparison runner (ratio table, ±20% gate).

### The corpus (FIXED — changing an entry re-baselines everything)

| entry | input | blob | sha256 (blob) | compile (median of 5) |
|---|---|---|---|---|
| zattn-rope | internal RoPE, [1,1,1,256] f16 | 66,224 B | 337be24e4956…61802c | 0.049 s |
| zattn-gqa-rot | internal GQA + RoPE, chunked-prefill form | 311,384 B | c1b6e6e29cd9…59b32a | 0.089 s |
| zattn-m4 | [4,128]×[128,8] MatMul | 32,528 B | 846728e63178…9d2ade | 0.065 s |
| zdec2 | 2-layer static transformer decoder (embedding + QKV GEMM + RoPE + QK^T/softmax/PV + SwiLU FFN + lm_head, 89 ops) | 852,248 B | c205f108abf4…74bdcad | 0.103 s |
| mnist-12 | the MNIST-12 ONNX classifier (22 ops, real trained weights) | 86,000 B | d4b93d01d9bb…0ec7daef | 0.067 s |
| deepseek-r1-1.5b | the full DeepSeek-R1-Distill-Qwen-1.5B OV IR (in place at `~/.cache/zeolite/deepseek-r1-1.5b/`) | — | — | — |

The DeepSeek entry is an HONEST FAILED golden: the real compiler REJECTS
the HF export as-shipped ("Missing upper bound for dynamic dimension(s)
of 'Broadcast' node 'Broadcast_86441'... Provide an explicit upper bound
(e.g. via model reshape) before compilation") — its KV cache is internal
and dynamic; plain `reshape({input_ids:[1,128],...})` does not make it
static ("to_shape was called on a dynamic shape"). Reproducing THIS
rejection (same vcl_result_t + same error string) is part of equivalence.
A compilable full-LLM golden needs the OpenVINO NPU genai export (static
cache window) — recorded as wave-8 corpus work, needs a network download.
**DONE (2026-12-02, stage38-dsgolden): the `deepseek-genai` corpus entry** —
the genai export (stateful→stateless + static KV-window reshape, generate
form; `scripts/dsgolden-export.py`; report docs/vpux-dsgolden.md) is
ACCEPTED by the real compiler (1.53 GB blob, ~26 s, peak RSS ~7.1 GB).
It is the wave-8 equivalence target; our chain's first-mile stop today is
IE.ConvertOp (`zeolite vpux-walk` names the owner table).

The corpus INPUTS (OV IR xml+bin) are regenerated deterministically:
`zattn-*` by `~/.cache/zeolite/oracle/zoracle_attn <mode> <blob> <prefix>`,
`zdec2` by `scripts/zoracle_gen_dec.cpp` (seeded LCG weights),
`mnist-12` by `scripts/zoracle_ir.cpp` over `~/.cache/zeolite/models/mnist-12.onnx`
(the openvino wheel's `libopenvino.so`, `LD_LIBRARY_PATH` needed for TBB).
Their sha256s are pinned in `manifest.json` / the table in
`docs/vpux-corpus.md`.

### The perf requirement, defined

"Same perf" =
1. output blob **byte-identical** ⇒ identical device performance by
   construction (the same bytes run the same on the NPU), and
2. compile time within **±20%** of the C++ compiler per corpus model.

Measurement protocol (scripts/vpux-perf.sh): same machine, warm page
cache (the harness loads the model fresh each run; the .so stays resident
across entries in one manifest pass — noted), N=5 runs, MEDIAN, the
baseline recorded above. The ±20% budget allows allocator/hash-map
differences while forcing the same algorithmic class (no accidental
O(n²) pass rewriting, no quadratic serialization). MLIR's pass manager is
NOT translated, so the biggest perf risk is our IR utilities (dense op
lists vs MLIR's use-lists) — the wave-3 gate includes a compile-time
budget on the zdec2 corpus entry from the first end-to-end run onward.

## 3. The MLIR substrate decision

vpux_compiler is built ON MLIR: dialects via tablegen (.td), DAG-to-DAG
pattern rewrites, a pass manager with nesting, an analysis manager. We do
**NOT** translate LLVM/MLIR itself (that is ~2M lines and a moving
target; nobody can byte-validate it; and MLIR is *infrastructure*, not
semantics — the blob encodes the RESULT of the passes, not the framework).

Instead (implemented as the wave-0 scaffold in `src/vpux/`):

- **A hand-written Rust IR** mirroring the ~6 MLIR core structures the
  compiler relies on — `Operation / Region / Block / Value / Type /
  Attribute` (`src/vpux/ir/`). The vpux dialects' OPS are translated from
  their tablegen definitions into a `DialectRegistry`: each entry cites
  BOTH the .td def (`tblgen/vpux/**`) AND the semantic .cpp (ops,
  verifiers, builders, canonicalizations). The reference's codegen step
  (mlir-tblgen → C++ Op classes) becomes a hand-transcription whose
  fidelity is gated by the byte-diff — a mis-transcribed op eventually
  changes emitted bytes, and the corpus is diverse enough (RoPE, GQA,
  GEMM chains, CNN, transformer) to catch class-level errors.
- **A pass manager** with MLIR's SHAPE (`src/vpux/passes/`): ordered pass
  lists over nested OpPassManagers, option structs, registration — the
  reference passes' structure (nested pm targets, grab-before/after
  instrumentation) is load-bearing for 1:1 transcription.
- **Pattern-rewrite infrastructure** shaped like MLIR's
  `RewritePattern`/`PatternRewriter` (fold/canonicalize/benefit ordering,
  the `dynamic_rewriter/` + `conversion/` patterns translate onto it).

Rationale for rejection of alternatives:
- *Translate MLIR*: 2M lines, unverifiable payoff, and the .td→C++
  generation means much of the "MLIR" in the tree is already
  vpux-specific generated code we transcribe anyway.
- *Reuse melior/mlir-sys (bind to real MLIR)*: drags in the LLVM build
  (the exact thing the no-C-beyond-libc rule forbids), and the C++ MLIR
  version is pinned to the compiler's thirdparty pin — a binding would
  be a second binary trust root.
- *A "clean" Rust IR designed from scratch*: violates 1:1 fidelity — the
  reference's in-memory shapes (e.g. MLIR's stable use-lists, the sort
  quirks in SymbolSection::finalize) are observable in output bytes.

## 4. The emit-side contract (PROVEN this session)

Our UMD translation already PARSES the compiler's ELF output 1:1. The
compiler side must EMIT that exact format. The 1:1 vpux_elf Writer
(`src/elf/`, Stage 5) is the emit side; `src/vpux/elf_out::roundtrip_emit`
parses a real compiler blob with the 1:1 reader and re-emits it through
the writer.

**Gate result (wave 0): ALL FIVE corpus goldens round-trip
byte-identically** (plus the hardware-validated golden conv blob,
`model.blob`, pinned by a unit test). This proves the writer reproduces
the real compiler's ELF container — section order, the writer's header
quirks (.strtab/.symstrtab at 1/2, e_shstrndx=1, shdr table at 64), symbol
tables (binding-sorted, add-order indices), relocation sections, DMA
symbol tables, logical (no-file-space) CMX sections — from structured
content. The remaining emit risk is therefore only CONTENT (the bytes of
each section), not container.

Wave-1 note: the one substantive find en route — CMX metadata/workspace
sections are EmptySection-with-custom-type
(`create_logical_section.cpp:56-63`: `addEmptySection` + `setType` +
`setSize`; reader.hpp:76-79 "does not contain data in the binary file").

## 5. The wave decomposition

Each wave ends GREEN (cargo test + fmt + no-regression battery) and lands
with its own equivalence gate. Estimates are honest focused-session
counts (1 session ≈ the work of a stage-18-tempura-style day).

### Wave 0 — harness + scaffold + plan (DONE, this session)
- The corpus + goldens + baselines (§2), `vpux-diff`, `vpux-golden`,
  `vpux-perf`, the IR/pass-manager scaffold, the round-trip slice (§4).
- Gate: all corpus goldens byte-stable across two harness runs; the five
  blobs round-trip byte-identically; 397 tests green.

### Wave 1 — leaf crates (~22k C++, 3-4 sessions)
- `vpux_utils` (13k: logging, error, string_ref, formatv, JSON — the
  Error/VPUX_THROW discipline the passes use), `npu_bytecode_utils`
  (4.7k), `vm_runtime` (8.4k — the runtime structures the blob's MI/nnrt
  sections encode; we already have 1:1 structs for these in
  `src/workload.rs` — audit + move into `src/vpux/vm_runtime/` rather
  than duplicating).
- Gate: unit fidelity tests (C++-generated reference vectors for the
  bytecode utils); no blob output yet.

### Wave 2 — the vcl ABI shell + frontend (~16k C++, 4-6 sessions)
- `vpux_driver_compiler` (7.7k): `vcl_compiler.cpp` /
  `vcl_executable.cpp` / `vcl_bridge.cpp` — the C ABI surface a drop-in
  `libopenvino_intel_npu_compiler_loader.so` replacement must export
  (our L0 compiler.cpp Stage-7b translation is the consumer-side twin).
- `frontend/` (8.4k): the xml deserializer (the marshalling format is
  ALREADY pinned — `src/vpux/frontend::marshal_ov_ir`) + `IE.cpp` — OV IR
  xml → IE dialect ops.
- Gate: the DESERIALIZE side of the corpus — our frontend produces the
  same IE op graph (op names/attrs/order) as the reference's log at
  debug_level 5; the DeepSeek rejection reproduced verbatim (same
  vcl_result_t + error string through our vcl shell).

### Wave 3 — IR substrate + core types (~40k C++, 6-10 sessions)
- The full `ir/` fill-out (types, attributes, use-lists, the const
  dialect's data-flow), `dialect/core`, `dialect/config`, `dialect/net`,
  `utils/` (9.7k), `locverif`, `verifiers`.
- Gate: IR round-trip (parse → print → parse stable) on the corpus'
  IE graphs; the pass manager runs the phase skeleton end-to-end with
  zero passes translated (instrumentation counts).

### Wave 4 — the IE dialect + IE passes (~157k C++, 15-25 sessions — the biggest wave)
- `dialect/IE` ops + transforms (opset coverage driven by the corpus:
  what MNIST + zdec2 + zattn need first, then the full opset), the
  debatcher, `conversion` IE→VPU patterns (24k).
- Gate: golden byte-diff at the VPU-dialect boundary is NOT possible
  (no reference dump) — so the gate is structural: the post-IE-pipeline
  op inventory (names + counts + attributes) matches the reference's
  debug dump for each corpus entry.

### Wave 5 — the VPU dialect: allocation, cost models, the schedulers (~165k C++, 15-25 sessions)
- `dialect/VPU` (141k), `core/` (23k) — barrier graph construction,
  allocation, sparsity, tiling, vertical fusion, and THE SCHEDULER:
  `feasible_memory_scheduler{,_control_edges,_spilling}.cpp` +
  `concurrent_scheduler.cpp`. This is where the 88-chunk FFN boundary
  behavior of our hand-rolled streaming grafts actually comes from — the
  real answer to any "why does the compiler place/tile this way" question
  lives here.
- Gate: structural match of the scheduled task/barrier graph per corpus
  entry (task counts, barrier counts, op→engine assignment).

### Wave 6 — VPUIP + NPU40XX backend + VPURT (~115k C++, 10-20 sessions)
- `dialect/VPUIP` (82k), `VPURT` (11.8k), `VPUMI40XX` (6.6k),
  `NPU40XX` (7.4k), `dialect/ELF` + `VPUASM` (the export path).
- Gate: **end-to-end byte-equivalence on zattn-m4 FIRST** (the smallest
  corpus entry — a MatMul), then zattn-rope, then the rest.

### Wave 7 — ShaveCodeGen + act kernels (~11k C++ + kernel selection, 4-8 sessions)
- `ShaveCodeGen` (6.4k) + `npu_bytecode_utils` consumers; the shave
  kernel payloads themselves are data (closed-toolchain builds of the
  Apache-2.0 sw_runtime_kernels — byte-copy, do not regenerate).
- Gate: byte-equivalence on zdec2 + mnist-12 (which need SW stages).

### Wave 8 — end-to-end + the full corpus (2-4 sessions)
- Full-corpus byte-equivalence (all OK entries), the perf gate (±20%),
  the DeepSeek rejection golden, the NPU37/50/60XX arch trees (26k —
  mechanical after 40XX), the host-compile/WS pipeline variants.
- Gate: `scripts/vpux-golden.sh` green with the RUST engine
  (`zeolite vpux-golden --engine rust`), `scripts/vpux-perf.sh compare`
  all-PASS, and — the ultimate integration — the L0 driver's Stage-7b
  compiler path dlopening OUR loader and producing byte-identical blobs.

Total: **59-102 focused sessions** of translation work after wave 0. The
number is what it is; the wave gates mean every session ends with an
honest, measurable increment.

## 6. Hard rules (inherited from TRANSLATION_PLAN.md, compiler-side)

1. **No stand-ins.** The existing hand-rolled workload emitters
   (`workload_*.rs`) are NOT part of this translation and stay
   (byte-generating fixtures for the UMD gates); no new compiler code may
   reuse their logic — the translation reads the reference .cpp and
   transcribes it.
2. **Line citations.** Every translated function carries
   `// file.cpp:NNN` for itself and its non-obvious branches.
3. **No pass reordering** vs the reference pipeline
   (`pipeline_strategies.cpp:45-56` — pinned in
   `src/vpux/passes::DEFAULT_HW_PHASES`): a reordered-but-equivalent
   pipeline FAILS the byte gate by construction.
4. **Byte-diff gates at every boundary** (§2 harness).
5. **Green at every commit**; judgment calls (ownership, callback
   plumbing, trait boundaries) reported with their C++ lines.
6. **The corpus is frozen.** New corpus entries only ADD (a new arch
   target, a new op class) — never silently change an existing entry.

## 7. The equivalence protocol for OUTPUT-CHANGING optimizations (stage38-opt, 2026-12-02)

The five corpus byte gates prove the STRONGEST equivalence class:
byte-identical blobs. Every optimization landed to date is in that
class — the compiler's observable behavior cannot change because its
output does not change by a single byte. That class is now the
DEFAULT bar: an optimization that keeps all five gates IDENTICAL is
proven behavior-preserving BY CONSTRUCTION (device behavior is a pure
function of the blob bytes + the network inputs) and needs nothing
else.

This section defines what an optimization that CHANGES the output
blob must prove instead — the protocol for the next phase (the
mission-documented follow-up: optimizations that alter emitted bytes,
e.g. a better scheduler order, a different barrier assignment, a
fused task the reference does not emit).

### 7.1 The class taxonomy

| class | output bytes | required proof | example |
|---|---|---|---|
| **A. byte-identical** | unchanged | the five corpus gates (this is the whole proof) | the stage38-opt content-key memo, the zdec9 odometers |
| **B. device-equivalent** | changed | §7.2 device differential + §7.3 section ledger + §7.4 frozen invariants | a scheduling-order change that emits a different but dataflow-equal task graph |
| **C. numerics-envelope** | changed | class B + a DECLARED, per-entry ulp envelope on every network output (the stage17-realweights precedent: no non-finite, ≥90% within N ulp, argmax/prediction agreement where the corpus entry has a semantic output) | a kernel-level fusion that reorders an accumulation |

An output-changing optimization must ALSO keep every OTHER corpus
entry in class A where it does not fire (the regression discipline:
the change is gated per entry; an entry whose blob stays
byte-identical proves the optimization declined on that graph).

### 7.2 The device differential (the class-B gate)

zeolite EXECUTES blobs on the real NPU through its own 1:1 driver
stack (`Graph::initialize` → `HostParsedInference` →
`VpuInferenceExecute` on `/dev/accel/accel0`, the `run_blob` /
`zeolite exec` path, hardware-validated since Stage 4). That is the
differential instrument:

```
zeolite vpux-devdiff <golden.blob> <candidate.blob> [--entry NAME]
```

1. **Input generation (deterministic)**: per corpus entry, a seeded
   input set derived from the entry's io sections — every
   `io.NetworkInput` argument shape filled with a seeded PRNG pattern
   in the argument's declared precision (the zdec2/zattn fixtures
   already pin input shapes; the seed and generator are recorded in
   the harness so a failure reproduces bit-exactly). Multiple seeds
   (≥3) — one seed can be blind to an uninitialized-memory bug.
2. **Execution**: BOTH blobs run on the SAME device context, same
   input BOs, one after the other (the golden first — the reference
   blob is the ground truth by definition of the corpus), job status
   must be 0 for both. The harness reuses the exec-shave pattern for
   graph-input JIT binding (the profiling-BO requirement for
   SHAVE-carrying blobs is part of that pattern).
3. **Output comparison**: every `io.NetworkOutput` buffer compared
   BIT-EXACTLY (class B) — copy both back through the DMA_MEM path
   and memcmp. Any mismatch = exit 1 with the first divergent
   (argument, byte offset, both values).
4. **Determinism cross-check**: both blobs run TWICE; a blob whose
   own two runs differ is rejected before the comparison (a
   nondeterministic candidate cannot be gated).
5. **The negative control**: the harness self-checks once per
   corpus by diffing the golden against ITSELF through the full
   execute-compare path (must pass) — this catches harness drift
   (e.g. an input-binding bug that makes every comparison vacuous).

Class C replaces step 3 with the declared envelope (max |Δ|, ulp
histogram, non-finite count, and — where the entry has one — the
semantic prediction: mnist-12's digit, zdec2's argmax token) and adds
the reason the envelope is what it is (which accumulation order
changed, the cancellation analysis — the bench-probe-q6k
cancellation-aware-gate precedent).

### 7.3 The section-level diff ledger

`zeolite vpux-diff` already decomposes a divergence per ELF section.
A class-B/C change lands with a LEDGER: for every section that
differs, the owner and the reason (the same discipline the zdec16-18
sessions used to drive zdec2 to byte-identity, now read in the
opposite direction — not "why do we differ from the golden" but
"what did we deliberately change and why it is equivalent"). The
ledger lives in the landing commit message and the session report;
sections that changed for no documented reason fail review exactly
as an unexplained gate regression does.

### 7.4 The frozen invariants (byte-identical even under class B/C)

Whatever the optimization does to task/barrier/constant sections,
these sections must stay BYTE-IDENTICAL because the CONSUMER (the
1:1 UMD stack, the L0 driver, the firmware) depends on them
structurally, not semantically:

- `io.*` — the network argument tables (names, shapes, precisions,
  layouts, order): the L0 graph-extension surface parses these
  field-for-field (l0diff-pinned); a change here breaks the
  drop-in contract.
- `meta.PlatformInfo`, `compatibility_string`, `info.compiler.hash`
  aside (which records the PRODUCING compiler id — a class-B
  candidate is by definition not the reference compiler; see 7.5).
- `.strtab`/`.symstrtab` and every symtab/rela section that the
  loader resolves by NAME (the ELF container contract; §4).
- The logical (no-file-space) section inventory — a change to WHICH
  sections exist is a format change, not an optimization.

### 7.5 The compiler-hash question (recorded, unresolved)

The golden blobs carry `info.compiler.hash` = the reference
compiler's build id. A class-B candidate has three options: (a) keep
emitting the reference's hash (dishonest about the producer but
byte-compatible with anything that pins it), (b) emit its own
(identity-splitting — the UMD stack treats it as an opaque string,
but a future cache-key consumer could diverge), (c) gate it. The
protocol REQUIRES choosing explicitly and recording the choice in
the ledger; the default until a consumer is shown to care is (a)
with a `// OPT:` comment at the emit site.

### 7.6 Why this protocol is sound

The device differential closes the loop the byte gates open: class A
proves the compiler did not change its output; the differential
proves the changed output computes the same function ON THE HARDWARE
through the full firmware path — including every behavior the blob
encoding has that our models do not (the stage18-ffncrack barrier
geometry, the OOO DMA semantics, the WLM page player). It is the
same trust ladder as the UMD translation: the only trusted
components are the firmware and the kernel driver, and the
differential runs both candidates through exactly those.

**The gates this session (stage38-opt) are all class A** — the
device differential is DESIGNED here (the harness is the recorded
follow-up; the corpus blobs' io sections and the exec path it needs
are already in the tree), not yet built.
