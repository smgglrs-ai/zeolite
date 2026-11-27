# zeolite

[![CI](https://github.com/smgglrs-ai/zeolite/actions/workflows/ci.yml/badge.svg)](https://github.com/smgglrs-ai/zeolite/actions/workflows/ci.yml)

Rust-native Intel NPU stack. Named for Level Zero's `ze` API prefix and the
mineral family next to rust's iron oxide — the Intel-silicon counterpart of
cuda-oxide.

**Phase B+C COMPLETE**: the NPU executes workload blobs authored entirely in
Rust — no Intel compiler, no Level Zero, no driver UMD. Pure zeolite over
`/dev/accel` (the `intel_vpu` kernel driver):

```
$ cargo run --release
opened /dev/accel/accel0 (driver intel_vpu, version 1.0)
  device_id      0x643e (Lunar Lake NPU 4000)
  ...
copy+fence: 4096 B, 12.6ms end-to-end, fence=0x1
legacy submit (DRM_IOCTL_IVPU_SUBMIT): PASS
managed cmdq submit (CMDQ_SUBMIT):     PASS
  blob: loaded via translated stack, HPI at 0x...
  inference: 4096 B DMA via own blob, 17.0ms end-to-end, status 0, copied=true
own-emitted blob (INFERENCE_EXECUTE): PASS

SPIKE PASS: NPU DMA copy + fence + own-blob inference, zero C beyond libc.
```

## What is proven

1. **Phase A** — pure-Rust submission: ioctls, firmware commands, both the
   legacy and managed command-queue paths.
2. **Phase B** — the one-DMA WLM workload blob, emitted from Rust: ELF64 with
   the VPU extensions, NetworkMetadata, version notes, VpuMappedInference +
   VpuManagedMappedInference (workload management), work items, barrier
   configs, and the JIT relocations for user IO.
3. **Phase C** — end-to-end execution: our translated loader stack
   (HostParsedInference gates + load + relocations), our command buffer
   (CommandHeader layout, api_version, trailing command), our
   VPU_CMD_INFERENCE_EXECUTE submission, BO_WAIT completion.
4. **Differential validation** — the same blob is independently accepted and
   executed by the REAL Level Zero stack (libze_loader 1.36 +
   libze_intel_npu 1.39.1): zeGraphCreate SUCCESS, copy VERIFIED.

## Hard-won firmware contracts (all discovered on hardware)

- 1D DMA length lives in `width`; the `dim_size_1` slot aliases `list_size`
  (nonzero = gather list = firmware abort)
- `task_storage_counts` are storage CLASSES (64/16/64/128/64/64), not counts
- `nn_slice_length` = available CMX − reserved (~1.34 MB on NPU4000)
- The KMD's `TILE_CONFIG` is a fuse-off mask: `~param & 0x3F` = enabled tiles
- Modern firmware requires the WLM structure (managed inference, work items,
  barrier maps with a terminal `cons=0` barrier, initial barriers, nnrt config)
- User IO buffers must be `CachedDma` (the DMA_MEM range)
- Destroy a command queue only AFTER BO_WAIT — the KMD aborts in-flight jobs
- MI note 11.4.10 / ABI note 1.4.0 / batch-header api_version (4<<16)|17

## Translation provenance (the ggml playbook)

Every module cites its C/C++ source. Reference checkouts:
`~/Code/github.com/{intel/linux-npu-driver,openvinotoolkit/npu_compiler,openvinotoolkit/npu_compiler_elf}`

| Rust | C/C++ reference | ~lines |
|---|---|---|
| `src/uapi.rs` | `linux/include/uapi/drm/ivpu_accel.h` | 260 |
| `src/fw.rs` | `firmware/include/api/vpu_jsm_job_cmd_api.h` | 170 |
| `src/elf.rs` | `npu_compiler_elf/core` (ELF writer/reader + VPU ext) | 400 |
| `src/workload.rs` | 40xx firmware headers + golden blob field archaeology | 1000 |
| `src/elf_parser.rs` | `elf_parser.cpp` (driver blob ingestion) | 1450 |
| `src/vpux_hpi.rs` | `vpux_hpi.cpp` + `hpi_4000.cpp` (gates, HPI synthesis) | 2400 |
| `src/vpux_loader.rs` | `vpux_loader.cpp` (sections, relocations, entry) | 3700 |
| `src/device.rs`, `src/bo.rs`, `src/cmd.rs` | `drm_helpers`, `kmd_test`, `command_buffer.cpp` | 700 |

## Roadmap

- **DONE (stage 10): the ONNX model compiler** — `zeolite compile model.onnx -o blob
  [--exec]`: zero-dependency protobuf/ONNX parser -> model IR -> shape inference ->
  OIYX-to-NCE weight swizzle + KG descriptors (byte-exact vs the golden blob) ->
  parameterized DPU codegen (all 60 NCE register fields derived from the
  open-source compiler's own computation code, cited) -> WLM blob -> NPU execution,
  bit-exact vs a CPU reference. Supported envelope today: single or chained Conv
  nodes (see stage 11 work), f16, NCHW, C_in <= 4 or multiple of 16, output tile
  <= 16x16, constant weights + per-channel bias. Every DPU field derivation is
  documented in docs/dpu-field-derivation.md; the SHAVE decode in
  docs/shave-golden-decode.md; benchmarks in docs/benchmarks.md.

- **DPU (NCE) tasks — DONE (2026-11-26)**: `zeolite exec-dpu` runs a
  VpuDPUInvariant/VpuDPUVariant pair (the golden conv network's eltwise +
  2x2 conv) on the NCE engines and verifies the computed f16 output
  bit-exactly against a CPU reference conv. Field-by-field decode of the
  compiler's DPU descriptors: `docs/dpu-golden-decode.md`.
- **Multi-DMA graphs** — barriers chaining multiple transfers.
- **Verification harness** — Kani on the ELF writer's offset arithmetic,
  Verus on buffer-lifetime invariants, the tempura discipline.
- **Submission-latency probe** — zeolite vs the stock UMD.

Known closed seams: NPU firmware; SHAVE kernel sources / MoviTools
(prebuilt `.4000xx.elf` kernels are Apache-2.0 and usable).
