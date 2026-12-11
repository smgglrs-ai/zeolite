+++
title = "Getting Started"
description = "Build zeolite, open the NPU device, run the byte gates."
weight = 10
template = "docs/section.html"

[extra]
toc = true
+++

## Prerequisites

- Rust (edition 2021; the CI matrix uses stable toolchains)
- Linux with the `intel_vpu` kernel driver — the device node is
  `/dev/accel/accel0`
- Hardware: **Intel Lunar Lake (NPU 4000)** — `device_id 0x643e`, 6 NCE
  tiles, core clock 1950 MHz, firmware MI 11.4.10

The compiler chain is hardware-independent: it runs on any host and needs
no NPU up to the ELF blob it emits. Only the driver path
(`zeolite exec`, `l0diff`, the benches) needs the actual device.

## Build

```sh
git clone https://github.com/smgglrs-ai/zeolite
cd zeolite
cargo build --release
```

The crate is deliberately not a workspace: the root bin/lib plus the
standalone `tools/zeolite-l0` cdylib (the `libze_intel_npu.so.1` Level
Zero driver) build separately:

```sh
cargo build --manifest-path tools/zeolite-l0/Cargo.toml --release
```

## Smoke

```sh
cargo test --release          # 1373 tests, incl. the byte-identity gates
./target/release/zeolite      # opens /dev/accel/accel0
```

The 1373-test suite is pure where it can be: layout pins, fixture bytes,
encode/decode roundtrips and the six byte-identity gates run with no
`/dev/accel` required. The hardware gates (`zeolite exec`/`exec-dpu`,
`l0diff`) cannot run on CI runners and stay manual (see
[the test suite](testing)).

## Compile a model

```sh
# an OpenVINO IR pair to an NPU blob
zeolite blob model.xml model.bin --out model.blob

# byte-diff two blobs — ours vs a reference golden
zeolite vpux-diff ours.blob golden.blob
```

The full CLI is on the [CLI page](cli); the equivalence harness and the
frozen corpus are documented under [Verification](/docs/verification/).

## Where to read next

- [Architecture](/docs/architecture/) — the two pillars: the UMD
  translation and the from-scratch compiler.
- [The byte-equivalence method](/docs/verification/) — the oracle, the
  corpus, the gates.
- [The campaign](/docs/verification/campaign/) — twenty rounds from a
  23-section diff to zero, on a real 1.5B LLM.
