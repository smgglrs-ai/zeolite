+++
title = "The UMD translation"
description = "A 1:1, line-cited Rust translation of Intel's user-mode driver, validated by the l0diff differential harness."
weight = 21
template = "docs/page.html"

[extra]
toc = true
+++

The first pillar predates the compiler: translate the ENTIRE Intel NPU
user-space stack below the Level Zero API to Rust, 1:1, with no
stand-ins, no simplifications, no gaps. The end state — reached at
Stage 7b, 2026-11-26 — is a drop-in replacement for
`libze_intel_npu.so` where the only trusted binaries are the NPU
firmware and the kernel driver.

Reference checkouts (read-only): `intel/linux-npu-driver` (the UMD) and
`openvinotoolkit/npu_compiler_elf` (the ELF writer/reader + the loader).

## The layers

~45k lines of C++ total, translated strictly sequentially — each stage
gating the next:

| Layer | Source | Rust state |
|---|---|---|
| uapi + fw cmds | `ivpu_accel.h`, `vpu_jsm_job_cmd_api.h` | translated, value-pinned |
| driver api / os / device / BO | `vpu_driver/source/{os_interface,device,memory}` | translated 1:1 (Stage 1) |
| command layer | `command/*` — command buffers, jobs, inference execute | translated 1:1 (Stage 2) |
| context + queues | `vpu_device_context`, `vpu_command_queue` | translated 1:1 (Stage 3) |
| vpux_elf core | `ELF/core` (3,129 l), reader/writer/accessor | translated 1:1 (Stage 5) |
| vpux_hpi + vpux_loader | `hpi_component`, `vpux_loader.cpp` | translated 1:1 (Stage 4 deleted the stand-ins) |
| L0 api + source | 18,440 l non-trace — ze_driver…zex* | translated 1:1 (Stages 7a/7b) |

The hardware-validated `zeolite blob` baseline
(sha256 `795525b2…c96`, 7808 bytes) is pinned across every stage: a
translation that changed it by one byte FAILED.

## The Level Zero surface (the product)

`tools/zeolite-l0` builds the cdylib with soname
`libze_intel_npu.so.1` exporting only the `ze*`/`zes*`/`zet*`
ProcAddrTables — **145 symbols**, the export surface enforced by
rustc's anonymous version script. The full core surface
(driver/device/context/memory/cmdqueue/cmdlist incl. immediate,
event/eventpool/fence), the graph extension (compile through the vcl
ABI, query_network, profiling data, disk cache + cityhash), the zet
metric surface, the zes sysman surface and the private `zex*`
functions are all translated.

## The differential gate: l0diff

The ultimate gate is not a unit test — it is the real loader driving
our library in place of Intel's:

```
l0diff (dlopen libze_loader.so.1 + ZE_ENABLE_ALT_DRIVERS
        pointing at our cdylib installed as libze_intel_npu.so.1)
```

- Our blob → `zeGraphCreate → 0x0`, arguments parsed with
  names/dims/precisions/layouts IDENTICAL to the real
  `libze_intel_npu.so.1.39.1` — `job done; copy VERIFIED`.
- The golden profiling blob → `job done; copy MISMATCH` (expected — it
  computes a conv), with the profiling pool/query path exercised and no
  job error.
- Both outputs field-identical to the real driver's runs of the same
  blobs.

The wire-value differential earned its keep immediately: it exposed a
Stage-4 defect where internal `ZeGraphArgumentPrecision/Layout` enums
used sequential discriminants instead of the C ABI values
(`ze_graph_ext.h`) — fixed with `to_wire()` pins.

## The hard rules (the bug ledger)

Each rule is a bug already paid for:

1. **No stand-ins.** If a 1:1 translation exists, USE IT. (The vpux_hpi
   internal loader stand-in cost us the final bug hunt.)
2. **Line citations** on every function and non-obvious branch.
3. **Pin every layout** — size/offset test per `static_assert`d struct,
   value test per enum constant.
4. **No KMD-call reordering.** (destroy-before-wait aborted our jobs.)
5. **Gates at every boundary.**
6. **Green at every commit.**
7. **Judgment calls get reported** with the C++ line they came from.

The full plan with every stage's gate definition lives in
[TRANSLATION_PLAN.md](https://github.com/smgglrs-ai/zeolite/blob/main/TRANSLATION_PLAN.md).
