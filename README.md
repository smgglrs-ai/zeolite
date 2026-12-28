# zeolite — an Intel NPU stack written in Rust

[![CI](https://github.com/smgglrs-ai/zeolite/actions/workflows/ci.yml/badge.svg)](https://github.com/smgglrs-ai/zeolite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange)](Cargo.toml)

**zeolite is an open-source software stack for Intel NPUs — the AI
accelerator built into Intel Core Ultra laptops (Lunar Lake, Meteor
Lake). It replaces Intel's proprietary NPU toolchain with Rust code you
can read, audit and build on, and it proves the replacement correct by
matching Intel's own tools byte for byte.**

The name: Level Zero's `ze` API prefix + the mineral family next to
rust's iron oxide.

## What zeolite gives you

1. **An NPU compiler, written from scratch in Rust.** It takes OpenVINO
   IR or ONNX models and emits the ELF workload blobs the NPU actually
   executes — the full nGraph → IE → VPU → VPUIP → WLM → ELF pipeline.
   Its output is **byte-identical** to the blobs produced by Intel's own
   NPU compiler, a claim verified by deterministic tests that run on
   every commit.
2. **A drop-in Level Zero driver.** zeolite ships
   `libze_intel_npu.so.1` (145 exported symbols), a 1:1, line-cited
   Rust translation of Intel's user-mode driver (UMD). A differential
   harness (`l0diff`) runs identical workloads through Intel's driver
   and ours and compares every return code, struct byte and DMA
   payload.

No Intel compiler, no Level Zero runtime, no driver UMD is needed in the
serving path: pure zeolite over `/dev/accel` (the `intel_vpu` kernel
driver).

## The headline result: a real LLM, zero differing bytes

Compiling **Qwen2.5-1.5B-Instruct** (int4 OpenVINO export):

```
$ zeolite vpux-diff zeolite.blob intel-golden.blob
IDENTICAL (1530556736 bytes)
```

A 1.5 GB blob — 158 ELF sections, 382,447,808 machine words — with
**zero differing bytes**: sha256-equal to the frozen golden blob
produced by Intel's own release-wheel NPU compiler. This is not a
cherry-picked demo: it is the
[landed, deterministic test](tests/vpux_qwen_full_blob_gate.rs) that
guards every commit, plus five smaller corpus models (attention-only
RoPE, M-GEMM, an MNIST CNN, GQA, a 12-layer decoder) gated the same
way.

And it fits in real memory — better than Intel's compiler itself:

| | zeolite | Intel NPU compiler |
|---|---|---|
| Peak RSS, full 1.5B compile | **5.5 GB** | 7.09 GB |
| Compile wall time | **82 s** | 4× slower |

That is 16 GB Meteor Lake territory, not just server boards.

## Why byte-identity matters

A compiler translation that is merely "numerically close" can hide
semantic divergence well below noise: a wrongly-tiled bit-mask that only
flips at scale, a scheduler tie-break that reorders barriers, a use-list
move that scrambles a weights table. Byte-identity is the strongest
possible statement about a translation — either you reproduce the
reference artifact exactly, or you can name the exact byte where you
don't. zeolite's development made every bug a *nameable byte*: a
twenty-round equivalence campaign took the Qwen blob from 23 differing
ELF sections to 0, using the reference compiler's own traces as the
arbiter — and the
[campaign ledger](docs/vpux-qwen-golden.md) keeps every round,
reproduction and refuted theory (including a case where Intel's shipped
binary `replaceAllUsesWith` ordering differs from its own public
source).

## Quickstart

```sh
git clone https://github.com/smgglrs-ai/zeolite
cd zeolite
cargo build --release
cargo test --release          # 1373 tests, incl. the byte-identity gates
./target/release/zeolite      # opens /dev/accel/accel0 (intel_vpu driver)
```

**Hardware:** validated on Intel Lunar Lake (NPU 4000); Meteor
Lake-class hardware in reach. The compiler chain runs on any host and is
hardware-independent up to the ELF you would submit; the driver path
needs the `intel_vpu` kernel device.

Compile, inspect and byte-diff NPU blobs:

```sh
# compile an OpenVINO model to an NPU blob
zeolite blob model.xml model.bin --out model.blob
# walk the IE pipeline with per-pass census (the instrumented chain)
zeolite vpux-ie-walk model.xml model.bin
# byte-diff two blobs (ours vs a reference golden)
zeolite vpux-diff ours.blob golden.blob
```

## Architecture

```
OpenVINO IR / ONNX
        │
   zeolite compiler (Rust, from scratch)
   nGraph passes → IE dialect → VPU dialect → VPUIP lowering
   → WLM work-item/enqueue model → ELF blob
        │                              │
        │         byte-diff gate ──────┘  (IDENTICAL vs Intel's compiler)
        ▼
   NPU device (/dev/accel, intel_vpu)
        ▲
   zeolite driver: libze_intel_npu.so.1  (drop-in, l0diff-validated
   against Intel's UMD — every call, struct and payload)
```

- **Compiler:** 168 of the reference's 533 supply passes translated
  (31.5%; 45.6% covered in some form incl. no-op proofs — the ones real
  models demand; the rest are loud, census-classified gaps), 972 dialect
  ops, all 42 serializer forms covered.
- **Verification-first:** every claim above is a gate in the test suite —
  six byte-identity blobs, layout `static_assert` pins for every C
  struct, boundary censuses exact at every pipeline stage.
- **Honest negatives:** the ledgers keep every refuted theory. The gates
  have caught the project's own wrong fixes mid-round more than once —
  that is the point.

## Line-cited provenance

Every module cites the C/C++ source it was translated from. Reference
checkouts of Intel's own open components:

- [`intel/linux-npu-driver`](https://github.com/intel/linux-npu-driver) — kernel driver
- [`openvinotoolkit/npu_compiler`](https://github.com/openvinotoolkit/npu_compiler) — the NPU compiler front/mid-end
- [`openvinotoolkit/npu_compiler_elf`](https://github.com/openvinotoolkit/npu_compiler_elf) — the ELF writer/reader and VPU extensions

| Rust module | C/C++ reference | ~lines |
|---|---|---|
| `src/uapi.rs` | `linux/include/uapi/drm/ivpu_accel.h` | 260 |
| `src/fw.rs` | `firmware/include/api/vpu_jsm_job_cmd_api.h` | 170 |
| `src/elf` | `npu_compiler_elf/core` (ELF writer/reader + VPU ext) | 400 |
| `src/workload*.rs` | 40xx firmware headers + golden blob field archaeology | 1000 |
| `src/elf_parser.rs` | `elf_parser.cpp` (driver blob ingestion) | 1450 |
| `src/vpux_hpi.rs` | `vpux_hpi.cpp` + `hpi_4000.cpp` (gates, HPI synthesis) | 2400 |
| `src/vpux_loader.rs` | `vpux_loader.cpp` (sections, relocations, entry) | 3700 |
| `src/device.rs`, `src/bo.rs`, `src/cmd.rs` | `drm_helpers`, `kmd_test`, `command_buffer.cpp` | 700 |

## Documentation

- **[The docs site](https://smgglrs-ai.github.io/zeolite)** — getting
  started, architecture, verification protocol
- [The campaign ledger](docs/vpux-qwen-golden.md) — the full 20-round
  byte-equivalence story with reproductions
- [The memory campaign](docs/vpux-mem3-report.md) — 17.3 GB → 5.5 GB
  with the output sha-identical
- [Benchmarks](docs/benchmarks.md) — driver-level latency, DMA,
  scaling numbers
- [Translation plan & hard rules](TRANSLATION_PLAN.md)
- [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md)

## Roadmap to done

**Done** means (`TRANSLATION_PLAN.md`'s end state): the *entire* Intel
NPU user-space stack translated 1:1 to Rust — a drop-in
`libze_intel_npu.so` where the only trusted binaries are the NPU
firmware and the kernel driver.

Where each workstream stands:

| Workstream | State |
|---|---|
| Driver, Level Zero, loader — translated & hardware-proven (l0diff) | **DONE** — closed seams: NPU firmware; SHAVE kernel sources (prebuilt binaries are Apache-2.0) |
| Forward path — compiled blobs EXECUTED on the NPU (issue #3) | **DONE through rung 3** — the corpus ladder + **LFM2.5-1.2B and Qwen2.5-1.5B forwards, all outputs bit-identical to Intel's own UMD** (`zeolite exec-graph` vs `bench/l0run.c`; warm 19.7/29.65 ms per step — the DMA-ceiling weight streaming the §7 projection named); [the design + results](docs/forward-path.md) |
| Qwen2.5-1.5B byte-identity | **DONE** — [a landed CI gate](tests/vpux_qwen_full_blob_gate.rs) |
| DeepSeek-R1-1.5B byte-identity | **DONE** (round 10: the whole 1.5-GB blob byte-identical to the golden — root 2 was SimplifySchedule's SKIPPED reduce arm, its pinned-qwen-only simulator cost guard declining the LLM graph; the DeepSeek cost pin landed from the reference's own InferenceExecutionSimulator trace and the boundary bracket proved the merge machinery converged all along — the ledger 6 → 0, sha256 `27e67e8c…c661e`); ledger: [docs/vpux-dsgolden.md](docs/vpux-dsgolden.md), report: [docs/vpux-ds56-report.md](docs/vpux-ds56-report.md) |
| LFM2.5-1.2B byte-identity | **DONE** (round 27: the 1.06-GB blob byte-identical to the golden — the THIRD byte-identical architecture and the first non-Qwen family; the last two classes were the ODU-permute adaptor's missing NWCH stamp on the conv-state MaxPools and the greedy driver's worklist fold timing that sets the layer-14 SDPA frame — `IE.adapt-odu-permute` translated 1:1 from its recorded-gap slot and the fold-interleaved greedy driver landed site-scoped; the ledger 2 → 0, `vpux-diff IDENTICAL` at 1,060,055,904 B); ledger: [docs/vpux-lfm-golden.md](docs/vpux-lfm-golden.md) |
| Pass coverage | 168 of the pipeline's 533 supply passes translated (31.5%; 45.6% covered in some form incl. no-op proofs) — buildAdjustForVU + buildConvertToEfficientOps FULLY closed, lit-arbitrated; the machine-derived audit: [docs/vpux-coverage-census.md](docs/vpux-coverage-census.md) |
| Lit-test portability | 51.6% parse-ok on the 13,950-case lit corpus — the climb: [docs/vpux-lit-round6-report.md](docs/vpux-lit-round6-report.md) |

The live, ranked next-steps ladder is the `NEXT:` entries at the tail
of [TRANSLATION_PLAN.md](TRANSLATION_PLAN.md) — updated every round.
This table changes only at workstream boundaries. Agents and
contributors: start from [AGENTS.md](AGENTS.md).

## License

MIT — see [LICENSE](LICENSE).
