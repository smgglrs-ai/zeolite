+++
title = "Architecture"
description = "Two pillars: the 1:1 UMD translation and the from-scratch NPU compiler."
weight = 20
template = "docs/section.html"

[extra]
toc = true
+++

zeolite is two independently verified artifacts bound by one method —
translate the reference exactly, then let a byte-diff arbitrate every
judgment call:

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

- **No Intel compiler, no Level Zero runtime, no driver UMD in the
  serving path.** Pure zeolite over `/dev/accel`; the only trusted
  binaries are the NPU firmware and the kernel driver.
- **Line-cited everywhere.** Every translated function carries
  `// file.cpp:NNN` on itself and its non-obvious branches; every C
  struct with a `static_assert` gets a Rust size/offset pin.
- **Byte gates at every boundary.** Where the C++ produces bytes,
  byte-diff them. Where it runs on the NPU, run it.

Read the pillars:

- [The UMD translation](umd-driver) — the drop-in Level Zero driver.
- [The compiler](compiler) — the whole chain in Rust, byte-identical.
- [The memory campaign](memory) — 17.3 GB → 5.5 GB, output sha-identical.
