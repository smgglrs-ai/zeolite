# zeolite

Rust-native Intel NPU stack. Named for Level Zero's `ze` API prefix and the
mineral family next to rust's iron oxide — the Intel-silicon counterpart of
cuda-oxide.

**Phase A works**: pure-Rust submission to the NPU over the `intel_vpu`
kernel driver (`/dev/accel`), translated from Intel's
[linux-npu-driver](https://github.com/intel/linux-npu-driver) validation
suite. No OpenVINO, no Level Zero, no C linked beyond libc.

```
$ cargo run --release
opened /dev/accel/accel0 (driver intel_vpu, version 1.0)
  device_id      0x643e (Lunar Lake NPU 4000)
  ...
  copy+fence: 4096 B, 12.6ms end-to-end, fence=0x1
legacy submit (DRM_IOCTL_IVPU_SUBMIT): PASS
managed cmdq submit (CMDQ_SUBMIT):     PASS

SPIKE PASS: NPU DMA copy + fence round-trip, zero C beyond libc.
```

## What is proven

- The ioctl layer (`src/uapi.rs`, mirror of `linux/include/uapi/drm/ivpu_accel.h`)
  with struct sizes pinned by tests — the ABI the kernel checks.
- The firmware command layer (`src/fw.rs`, mirror of
  `firmware/include/api/vpu_jsm_job_cmd_api.h`): batch-buffer header,
  `VPU_CMD_COPY` with a 40xx copy descriptor in a descriptor heap, and
  `VPU_CMD_FENCE_SIGNAL` — the NPU writes the fence value itself, so the
  device demonstrably executed our hand-built command stream.
- Both submission paths: legacy context-based `DRM_IOCTL_IVPU_SUBMIT` and the
  managed `CMDQ_CREATE`/`CMDQ_SUBMIT` route (default on NPU 40xx) with a
  dedicated preemption buffer, as the production UMD does.
- Job completion via `DRM_IOCTL_IVPU_BO_WAIT` with status checking.

First-run copy latency is ~80 ms (firmware wake from autosuspend); steady
state ~13-16 ms for a 4 KB copy + fence round-trip.

## Translation provenance (the ggml playbook)

Every module cites its C source. Reference checkout:
`~/Code/github.com/intel/linux-npu-driver`

| Rust | C reference |
|---|---|
| `src/uapi.rs` | `linux/include/uapi/drm/ivpu_accel.h` |
| `src/fw.rs` | `firmware/include/api/vpu_jsm_job_cmd_api.h` |
| `src/device.rs` | `validation/test-app-lib/drm_helpers.cpp`, `validation/kmd-test/kmd_test.cpp` (KmdContext) |
| `src/bo.rs` | `kmd_test.cpp` MemoryBuffer + `buf_usage_to_flags` |
| `src/cmd.rs` | `kmd_test.cpp` CmdBuffer |

## Roadmap

- **Phase A (done)**: raw ioctl submission, DMA copy + fence.
- **Phase B**: `zeolite-elf` — emit a minimal workload blob (one-DMA graph
  ELF) from Rust, cross-validated byte-for-byte against
  `vpux-translate --export-ELF` from
  [npu_compiler](https://github.com/openvinotoolkit/npu_compiler)
  (`tests/lit/NPU/dialect/NPUReg40XX/one_dma_elf_export_roundtrip.mlir`).
- **Phase C**: end-to-end — submit our own hand-emitted blob through this
  submission path (`VPU_CMD_INFERENCE_EXECUTE` + HPI), validated against
  `validation/models/add_abc/add_abc.bin`.
- **Phase D**: verification harness (Kani on the ELF writer's offset/size
  arithmetic, Verus on buffer-lifetime invariants) and a submission-latency
  probe vs the stock UMD.

Known closed seams (documented, not blocking): NPU firmware, and the SHAVE
kernel sources / MoviTools toolchain (prebuilt `.4000xx.elf` kernels are
Apache-2.0 and directly usable).
