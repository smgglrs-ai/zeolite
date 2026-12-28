# The forward path — executing compiled blobs on the NPU (the #3 design)

*Design note, 2026-12-28. The record: zeolite's compiler produces blobs
byte-identical to Intel's own compiler for three transformer architectures
(Qwen2.5-1.5B, DeepSeek-R1-1.5B, LFM2.5-1.2B) and the five corpus chains —
but no vpux-pipeline blob has ever been executed on the NPU. This document
designs the execution path: what already exists, what must be built, the
smallest-first ladder, the verification oracle, and the risks. Design-first
per the org's new-subsystem law; the evidence quoted was collected on the
laptop's Lunar Lake NPU (device 0x643E, NPU 4000) on 2026-12-28.*

## 0. The reframing finding (read this first)

The #3 framing ("the value prop terminates at a hash"; "the executed-workload
record is 4-KB DMA copies and one fixed tiny conv") understates what the
repo holds. The driver/L0/loader workstream is **DONE and hardware-proven**
(`README.md` workstream table; `docs/benchmarks.md`): the full UMD
translation — `elf_parser::Graph` → HPI → `VPUXLoader::load` →
`VpuInferenceExecute` → `VpuJob` → command queue → KMD — runs on
`/dev/accel/accel0` today, validated differentially against Intel's driver
by the l0diff harness (return codes, struct bytes, DMA payloads) and
benchmarked against it (`bench/l0bench.c`). On hardware, today: DMA copies,
NCE convs bit-exact vs CPU, SHAVE Convert bit-exact vs CPU, GEMV chains
incl. the int4 KG format (`zeolite exec-dpu-mm`), softmax/attn/rope gates.

What has NEVER happened — the actual gap:

1. **No vpux-pipeline blob** (the byte-identity campaign products) has been
   through the exec path. The synthetic `workload_*` blobs are tiny
   instances of the same section vocabulary, and `zeolite compile --exec`
   uses the old `onnx::compile` front-end, not the vpux pipeline.
2. **No generic I/O plumbing**: `run_blob` (src/main.rs:11347) hardcodes
   4096-B pattern buffers and copy-equality — a real blob's user buffers
   must be sized from the blob's own argument metadata, and there are real
   inputs to stage and real outputs to read back.
3. **No differential verification at model scope**: the l0diff class (same
   workload through Intel's driver and ours) has never been applied to a
   full compiled model's *outputs*.

So the arc is NOT "build a runtime" — the runtime exists. The arc is:
**point the existing, translated, hardware-proven exec path at the real
compiled blobs, and prove the execution bit-identical against Intel's
stack.**

## 1. What Intel provides vs what zeolite implements

| layer | Intel's stack | zeolite's status |
|---|---|---|
| L0 loader (`libze_loader`) | MIT, optional middleware | not translated — used as-is (the `oneapi-analysis.md` verdict) |
| UMD (`libze_intel_npu.so.1.39.1`) | the DDI over `/dev/accel` | **translated 1:1** (`src/l0/`, 22k lines; graph ext in `src/l0/graph.rs`), l0diff-validated |
| Blob ingestion (ELF → sections → NPU memory) | `elf_parser.cpp` + `vpux_hpi.cpp` + `vpux_loader.cpp` | **translated** (`src/elf_parser.rs`, `src/vpux_hpi.rs`, `src/vpux_loader.rs`) — exercised on hardware only by synthetic blobs |
| Inference execution | `VPUInferenceExecute` + mapped inference (firmware walks the task graph) | **translated** (`src/vpu/command/inference_execute.rs`); the host submits ONE command; the DMA/DPU/SHAVE dispatch, barriers, wait-items are all in the blob + firmware |
| Model IO binding | `zeGraphSetArgumentValue` → `applyInputOutputs` JIT relocations | **translated**; the missing piece is only the *harness* that sizes/stages buffers from `GraphArgumentProperties` (elf_parser.rs:279 — dims, network/device precision, layout, quant params all parsed) |
| LLM runtime (OV GenAI) | plugin-owned KV buffers, static window, in-graph masking (`llm-npu-gap.md` §2) | **nothing to translate** — the blob is stateless; the driver has no state mechanism (verified by grep over the UMD sources) |
| NPU firmware / LRT | binary | **the trusted seam** (closed by design) |

The blobs themselves carry everything: the const pools (weights), the
prebuilt SHAVE act-kernel ELFs, the barrier tables, the work items — the
byte-identity campaigns proved all of it byte-exact against Intel's
compiler output.

## 2. The verification design (the two-oracle law, applied to execution)

The blobs are already byte-identical; what this arc verifies is the
**execution**. The oracle discipline:

- **Arm A — the reference**: the SAME blob bytes through Intel's own stack
  (`libze_loader` + Intel's `libze_intel_npu.so.1.39.1`), driven through
  the L0 graph extension (`ZE_GRAPH_FORMAT_NATIVE`), exactly the
  `l0bench.c` pattern. Intel's UMD is the behavioral cross-check.
- **Arm B — zeolite**: the same blob bytes through zeolite's translated
  exec path (`zeolite exec-graph`, the generalized `run_blob`).
- **The diff**: identical input bytes (staged at *device* precision,
  replayed from a captured file) → both arms → output files byte-diffed.
  Both arms drive the same firmware on the same device, so **bit-exactness
  is the required verdict**; any diff is a named divergence class.
- **Arm C — value sanity** (per chain, once): the same xml/bin through
  OpenVINO **CPU**, compared with tolerance (the f16-MAC class — the NPU's
  DPU computes f16 internally even for f32-IO blobs; measured 0.0026 max
  abs diff on mnist-12). Arm C proves the outputs are *correct*, not
  merely *identical*.

The input-conversion trap is designed out: inputs are generated **at
device precision** (the blob declares it — mnist-12: `dev FP32`), so no
arm performs any conversion. The OpenVINO `import_model` path is NOT used
as an arm: it demands OV's wrapped-blob format (the `MAGIC_BYTES` check),
which the raw VCL ELF does not carry — the L0 graph extension is the true
seam (proven below).

## 3. Evidence collected (the rung-0 probes, 2026-12-28)

All on the laptop's NPU (`/dev/accel/accel0`), Intel UMD 1.39.1 extracted
from the staged debs + ov-src loader 1.33; harness: `l0run.c` (the
l0bench generalization — repo copy lands with rung 1):

| blob | graph create | args | cold exec | note |
|---|---|---|---|---|
| mnist-12 (86 KB, 44 sections) | 0.1 ms | 2 (in `[1,1,28,28]` f32, out `[1,10]` f32) | 38.8 ms → 56.4 ms (two runs) | **executes; values CPU-verified** (max abs diff 0.0026, argmax equal); reference bytes captured |
| zattn-m4 | 0.1 ms | 2 | 11.7 ms | executes |
| zattn-rope / zdec2 | 0.1 ms | 4 (3 in, 1 out) | — | **loads**; exec pending the multi-argument binding (the probe bound arg indices 0/1 by position — the real harness binds by role) |

Interpretation: Intel's UMD accepts the campaign blobs in the NATIVE
format without qualification — the reference arm is real, cheap (0.1 ms
graph create), and already produces reference bytes for the first corpus
entry.

## 4. The ladder (smallest first, each rung gated)

**Rung 0 — done (this document's evidence).** Reference-arm bring-up:
Intel UMD extracted, NPU enumerated, the mnist-12 blob executed and
CPU-verified.

**Rung 1 — the first real execution through zeolite.** `zeolite
exec-graph <blob>`: generalize `run_blob` into a harness that (a) prints
every `GraphArgumentProperties`, (b) allocates user IO buffers from the
declared dims/device precision (`create_mem_alloc` CachedDma — the
existing path), (c) stages the input from a file (or a documented
deterministic pattern), (d) runs ONE execute through
Graph→parser_initialize→allocate_graph_execute_command→VpuJob→queue,
(e) dumps the output bytes to a file. **Gate**: `zeolite exec-graph
mnist-12.blob` output **bit-identical** to arm A's captured reference,
double-run deterministic. This single rung exercises, for the first time
on hardware: the real OV-IR MetadataSection parse, const-pool staging
(`buffer.Constant` → DDR), managed barriers, SHAVE invocation, DPU
invariant/variant descriptors, work items, SP/JIT relocations — the whole
compiled-blob surface, in an 86-KB package.

**Rung 2 — the corpus ladder + characterization.** The remaining chains
through the same gate: `zattn-m4` (GEMM), `zattn-rope` (RoPE SHAVE
kernel), `zattn-gqa-rot` (attention), `zdec2` (12-layer decoder, 852 KB).
Multi-IO binding lands here (role-aware argument wiring). Plus: warm/cold
latency per chain (the `benchmarks.md` methodology), determinism
double-runs, and — if a diff appears — the divergence ledger discipline
(the byte-identity campaigns' method applied to *outputs*).

**Rung 3 — the transformer forward.** The LFM2.5-1.2B genai blob (1.06 GB,
`~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob`, the golden's own
sha256): the stateless static-window form (24 params / 23 results per the
export recipe; kvcache_size 1152). Host-side KV roundtrip is just IO
binding — the blob is stateless by construction. **The mem-gate
discipline is mandatory**: the load stages >1 GB of const pools through
BOs (mmap-dominated, `benchmarks.md` §5: ~135 ms/MB churn — buffers are
allocated once, never churned); expected host RSS ≈ blob size + BO
mmaps; nothing else heavy on the laptop. **Gate**: bit-identical vs arm A
on a fixed (position_ids, KV-prefilled) input; then the per-step latency
measurement (the prefill/decode split the issue names as the interesting
number).

**Rung 4 — tempura #26 handoff.** The ppl-gate NPU arm: teacher-forced
perplexity through the zeolite exec path (the org's ppl-over-token-agreement
law). Requires rung 3 + a batch/walk driver over the LFM blob. Recorded
as the cross-reference; its design belongs to tempura.

## 5. Risks (named, with mitigations)

- **Loader fidelity at compiled-blob complexity.** The translated loader
  has only met synthetic blobs on hardware. Mitigation: it is a 1:1
  translation of the loader Intel runs on these exact blobs daily; the
  inputs are byte-identical to Intel's compiler output; arm A isolates
  any divergence to OUR stack (the diff discipline).
- **Multi-argument IO wiring.** The LFM blob carries ~47 IO descriptors
  vs 2 today. The probe already showed the trap (positional binding).
  Mitigation: role-aware binding + per-arg buffers sized from metadata;
  the corpus rungs (4-arg) shake it out before the LLM rung.
- **Dynamic-shape blobs.** The DS/qwen goldens were compiled from
  dynamic-sequence IRs; their io dims must be read at rung-3 entry. If
  dynamic (dims 0), the shape-specialization path (the translated
  `compiler.rs` VCL seam) is the route — the LFM genai export (static
  window by construction) is the primary rung-3 target precisely to
  avoid this; DS/qwen follow only if their dims resolve static.
- **Scale**: >1-GB BO staging on the laptop. Mitigation: mem-gate
  (`scripts/mem-gate.sh`), single-process discipline, no BO churn, the
  ≥4-GiB DMA window already proven (`benchmarks.md` §5).
- **Timing classes**: the rare ~50-ms firmware outliers (`benchmarks.md`
  §3) and the 100-ms autosuspend wake. The gates are correctness gates
  (bit-exact outputs), not timing gates; latency is reported
  separately with the documented warm/cold/idle protocol.
- **The change-acceptance law (org practice 18)**: the compiler is NOT
  touched by this arc — the blob byte gates (`vpux_gate_check`,
  `vpux_qwen_full_blob_gate`, `ds_shave_exit_gate`) must stay green at
  every commit; any compiler-side temptation the arc uncovers is filed,
  not fixed in-flight.

## 6. What lands where

- `zeolite exec-graph` (src/main.rs, the run_blob generalization) + the
  role-aware multi-arg IO plumbing.
- `scripts/l0run.sh`-adjacent: the `l0run.c` reference arm + the captured
  input/reference fixtures under `tests/data/` (tiny; the corpus blobs
  themselves stay in `~/.cache/zeolite/compiler-goldens/` — the CI-runnable
  gates stay mocked to fixtures, the hardware gates are NPU-host-gated per
  AGENTS.md).
- A hardware gate test in the l0diff class (`tests/forward_path_gate.rs`,
  `#[ignore]`-class, run on the NPU host): mnist-12 zeolite-vs-reference
  bit-identity.
- The docs: this file, `docs/status/current.md` entries, the #3 comments
  per rung, the tempura #26 cross-reference.

The honest scope note: this arc makes the NPU execute the blobs and proves
the execution correct — it does not make the NPU *fast* for LLM decode
(`benchmarks.md` §7's bandwidth verdict stands; the interesting numbers
are the prefill/encoder split and the verified-driver seam).

## 7. The results (the rungs as landed, 2026-12-28)

Every gate below is the bit-identity verdict: the same blob bytes, the
same input bytes, the same NPU — zeolite's stack vs Intel's
`libze_intel_npu.so.1.39.1` — **all outputs byte-equal**, twice-run
deterministic.

| rung | target | result |
|---|---|---|
| 1 | mnist-12 (86 KB, the first compiled blob through the translated stack) | BIT-IDENTICAL; gate `tests/forward_path_gate.rs` |
| 2 | the corpus ladder: zattn-m4 (GEMM), zattn-rope (SHAVE RoPE), zattn-gqa-rot (attention DMA, 9 inputs), zdec2 (12-layer decoder) | ALL BIT-IDENTICAL (2 runs each) |
| 3 | **LFM2.5-1.2B genai** (1.06 GB, 25 in / 23 out, the static-window stateless form) | **ALL 23 OUTPUTS BIT-IDENTICAL** (default-fill and semantic forms); warm p50 **19.7 ms/step ≈ 50.8 tok/s** |
| 3b | **Qwen2.5-1.5B genai** (1.53 GB, 116 args — the frozen golden sha `9ad746749e…`) | **ALL 56 OUTPUTS BIT-IDENTICAL**; warm p50 **29.65 ms/step ≈ 33.7 tok/s** |

The DeepSeek blob is NOT executed — the 2026-12-08 regulatory halt
("never run them") is honored; its goldens stay frozen on disk.

**The measured physics** (the §7 prediction confirmed): both transformers
stream their weights at ~52 GB/s effective (1.06 GB / 19.7 ms, 1.53 GB /
29.65 ms) — the DMA engine's measured ceiling band. Decode is
weight-stream-bound exactly as `benchmarks.md` §7 projected; the NPU
shares the LPDDR with the CPU and offers no decode-bandwidth advantage
(the tempura CPU's 36 tok/s BitNet sits in the same class). The value is
the verified-driver seam and the offload, not raw decode speed.

**The structural-correctness evidence** (LFM semantic form): the KV
append lands at exactly the window's last slot (one nonzero KV position,
norm ~11, the past zeros preserved), the conv state rolls correctly
(2048/6144 nonzero — one time-slice), all outputs finite.

**The honest residues** (recorded, not blockers):
- The OV-CPU free-run logits comparison is NOT a gate (the org's
  token-agreement law — near-tie argmax trajectories live at the edge of
  chaos); the CPU arm agrees at the f16-MAC class on mnist-12 (0.0026)
  and on the transformer's default-fill form (2.46 max) but the
  semantic-form convention (mask alignment × causal frontier × position)
  is runtime plumbing that belongs to tempura #26's ppl arm, not to this
  arc.
- The gqa-rot chain's full-window semantics (`seqlens_k =
  total_sequence_length = 8`) is a compiled-constant fact of that blob,
  now pinned by its fixtures.
- Cold exec ≈ 56-86 ms includes the deferred section staging; the warm
  p50 is the per-step number the serving story consumes.

