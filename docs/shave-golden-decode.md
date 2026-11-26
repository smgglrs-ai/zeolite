# The golden blob's SHAVE path — field-by-field decode

Source: `npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob`
(sections `shave.text` 22048 B, `shave.data` 128 B, `shave.params` 296 B,
`shave.runtime` 9408 B, `task.shave.range.0.0` 40 B,
`task.shave.invocation.0.0` 96 B, the mapped-inference
`act_kernel_ranges`/`act_kernel_invocations` TaskReferences and
`shv_rt_configs`), cross-referenced with
`linux-npu-driver/firmware/include/api/{vpu_nnrt_shavert.h,
vpu_nnrt_api_40xx.h, vpu_nnrt_wlm.h}` and the compiler emitters
(`npu_compiler src/NPU40XX/dialect/NPUReg40XX/ops/{act_kernel_invo,
act_kernel_range,act_shave_rt,nnrt_config,mapped_inference}.cpp`,
`src/dialect/VPUASM/ops/kernel_params.cpp`,
`src/conversion/rewriters/VPUIP2VPUMI40XX/sw_kernel_rewriter.cpp`,
`sw_runtime_kernels/kernels/inc/common_types.h`).

This completes the compute-graph triad decode: the golden network is
DMA in -> eltwise DPU -> conv DPU -> **shave Convert (f16 -> u8)** -> DMA
out (the DPU pair is decoded in `docs/dpu-golden-decode.md`).

## The task sections

`task.shave.range.0.0` (40 B = VpuActKernelRange, vpu_nnrt_shavert.h:89):

| field | value | meaning |
|---|---|---|
| `type` | 0 | VpuActWLType::WL_KERNEL |
| `kernel_entry` | `0x1d000000` | the kernel ELF's link address — an offset into the text window whose base is `text_window_base` (the prebuilt act_shave_bin ELFs link `.text` at exactly 0x1d000000) |
| `text_window_base` | 0 (reloc) | patched to the **shave.text** section address |
| `code_size` | `0x55a0` = 21920 | code bytes inside the 22048 B section (tail zero-padded) |
| `kernel_invo_count` | 0 | unused — the count lives in the MI's `act_kernel_ranges` TaskReference |

`task.shave.invocation.0.0` (96 B = VpuActKernelInvocation,
vpu_nnrt_shavert.h:104):

| field | value | meaning |
|---|---|---|
| `range` | `0x402108d8` | the CMX copy of the range (DMA'd there by dma0.0[0]) |
| `kernel_args` | 0 (reloc) | patched to the **shave.params** section address |
| `data_window_base` | 0 (reloc) | patched to the **shave.data** section address |
| `perf_packet_out` | `0x40218000` | raw CMX scratch (the 64 B before the activation lines) |
| `barriers.wait_mask_lo` | `0x20` | waits b5 (the conv-out -> shave-in DMA) |
| `barriers.post_mask_lo` | `0x40` | posts b6 (shave done) |
| `barriers.deprecated_pad` | `0x2001` | cloned verbatim |
| `barriers_sched`, `invo_*`, `next_aki_wl_addr` | 0 | single invocation, no chain |

Both sections are DMA'd from their DDR sections to CMX by the first two
descriptors of the DDR DMA list (dma0.0[0] -> 0x402108d8, dma0.0[1] ->
0x402119a0); the SHAVE work item's `wi_desc_ptr` is the CMX invocation
address (0x402119a0), exactly like the DPU work item points at the CMX
variant list.

## The work item

`program.workItem` wi[3] (vpu_nnrt_wlm.h:46-121): `type = 2` (SHV),
`unit = 0` (tile 0), `sub_unit = 0` — per wlm.h:75-83 a sub_unit of zero
means the compiler lets the scheduler pick any shave of the tile
(non-zero would encode tile-local-id + 1). It is enqueued together with
the DPU work item by `managedBarrier[0] = {work_item_idx: 2,
enqueue_count: 2}` ("enqueue_count consecutive workitems from the
work_items array", wlm.h:158-166) when the bootstrap tick produces b0.

## shv_rt_configs (VpuNNShaveRuntimeConfigs, vpu_nnrt_shavert.h:28-75)

Byte-identical 96-B blobs inline in BOTH the mapped inference (MI+0x630)
and the nnrt config (offset 0):

| field | value | meaning |
|---|---|---|
| `runtime_entry` | `0x1c000000` | the nnActEntry runtime's link address — offset 0 into the act-runtime window (prebuilt nnActEntry ELFs link at 0x1c000000) |
| `act_rt_window_base` | 0 (reloc) | patched to the **shave.runtime** section address |
| `stack_frames` | 0 | no blob-supplied stacks — the firmware's default CMX shave stacks (api_ver 11.12: 7.5 kB per shave) |
| `deprecated1` | `0x2440` | (was code_window_buffer_size) |
| `perf_metrics_mask` | `0x1800e006` | profiling counters on (this is the profiling test blob) |
| `runtime_version` | `0x00010009` | v1.0.9 |
| `use_schedule_embedded_rt` | 1 | LNL PV firmware flag (api_ver 11.14.2) |
| `deprecated2` | 3 | (was dpu_perf_mode) |

The profiling side is wired through TWO hwp slots, both JIT-patched to
the profiling output buffer at +280 (0x280): the mapped inference's
`hwp_workpoint_cfg_addr` (MI+0x690, reloc in
`rela.program.mapped_inference.symtab.io.ProfilingOutput`) AND the nnrt
config's `hwp_workpoint_cfg_addr` (offset 0x68, reloc in
`rela.program.nnrt_config.symtab.io.ProfilingOutput`). The DMA hwp log
address is `0x4037fa00` (CMX, both structures).

## shave.params — the kernel argument blob (296 B)

The pre-compiled-kernel parameter format (VPUASM::KernelParamsOp ->
`sw_params::MemRefData` array + appended shape arrays): **two 36-byte
MemRefData** (the golden's compiler build predates the current 40-B
common_types.h layout — the reloc offsets pin it):

| offset | field | memref[0] (input) | memref[1] (output) |
|---|---|---|---|
| +0x00 | `dataAddr` u32 | `0x40218040` | `0x40218080` |
| +0x04 | `isStatic` | 1 | 1 |
| +0x08 | `numDims` | 4 | 4 |
| +0x0c | `dimsAddr` u32 | reloc -> params+72 | reloc -> params+120 |
| +0x10 | `stridesAddr` u32 | reloc -> params+88 | reloc -> params+136 |
| +0x14 | `dataType` | 2 = NN_FP16 | 7 = NN_U8 |
| +0x18 | `dimsOrder` u64 | `0x2431` = NHWC | `0x2431` |
| +0x20 | `location` | 2 = NN_CMX | 2 = NN_CMX |

The four R_VPU_32 self-relative relocations (offsets 0xc/0x10/0x30/0x34,
addends 72/88/120/136 — NOTE readelf prints addends in hex) point at the
appended arrays: input dims i32[4] = [4,1,1,1] @+72, input strides
i64[4]-in-bits = [16,64,64,64] @+88, output dims [4,1,1,1] @+120, output
strides [8,32,32,32] @+136. The 128-B zero tail is the
maxNumReleaseDesc release-descriptor area (none). The `dataAddr` values
are RAW CMX addresses (no relocation) — the shave input is the conv ODU
output copied to 0x40218040 by dma0.1[2], and the output overwrites the
conv output region 0x40218080 in place, from which dma0.1[4] copies the
4-B u8 result to the user output.

The kernel carries NO scale/zero-point attributes (everything after the
strides arrays is zero) — the Convert is a plain saturating cast.

## The kernel payloads

`shave.text` (22048 B) is the compiler's build of the Apache-2.0
`convert` activation kernel (sw_runtime_kernels/kernels/prebuild/
act_shave_bin/convert.4000xx.elf family); `shave.runtime` (9408 B) is the
nnActEntry management runtime (rt_kernel/prebuild/nnActEntry.4000xx.elf
family). The SHAVE toolchain is closed (see the zeolite README's known
closed seams), so the section bytes are copied verbatim from the golden
blob into our emitter, pinned by fixture tests. Cross-check against the
checked-out prebuilds: same kernel family, same link conventions
(`convert` @ 0x1d000000, nnActEntry @ 0x1c000000), but a DIFFERENT BUILD
— the prebuilt convert .text is 0x5600 B vs the golden's 0x5620 B and
shares no byte alignment; the checked-out prebuild revision does not
bit-match the blob's build.

## The memory pool (the decisive find)

The shave sections' ELF flags are `ALLOC | VPU_SHF_PROC_SHAVE`
(0x0040000x — shave.data adds WRITE), NOT `PROC_DMA` like the task
sections (readelf renders both as "Ap"/"WAp", which is how the
difference was initially missed). This is load-bearing:
`DriverBufferManager::get_buffer_type` (elf_parser.cpp:74-82) maps
PROC_SHAVE to `WRITE_COMBINE_SHAVE`, which allocates from the
0x8000_0000+ device-memory pool — the range the shave cores can fetch
code and parameters from. With PROC_DMA the sections land in the DMA
pool (0x1000_xxxxx) and the job hangs on the SHV work item (the runtime
can never fetch its code; the KMD eventually times the job out and
reports status 256). The task sections (range/invocation) stay
PROC_DMA — the WLM and DMA engine read them, not the shaves.

## The dataflow (golden barriers, minus the two profiling DMAs)

```
dma[6] tick --b0--> dma[7] (input swizzle) ... --b1--> var0 (eltwise)
var0 --b3--> dma0.1[0] (reorder) --b2--> var1 (conv) --b4-->
dma0.1[2] (conv out 0x40218080 -> shave in 0x40218040) --b5-->
SHAVE Convert (f16 -> u8, in place at 0x40218080) --b6-->
dma0.1[4] (4-B u8 result -> user output) --b7 (terminal)-->
```

## The zeolite re-emission

`src/workload_shave.rs` re-emits the FULL chain — DMA in, eltwise DPU,
conv DPU (byte-identical DPU task pair), shave Convert, DMA out — as
`build_shave_blob`, plus the profiling output the act-shave path
requires (io.ProfilingOutput.0 NOBITS section + PROFOUTPUT symtab + the
two hwp JIT relocs to ProfilingOutput+280; `exec-shave` attaches an
untracked BO as the profiling query exactly like the L0
createProfilingPool path). `zeolite blob-shave` dumps it; `zeolite
exec-shave` executes it and verifies the shave-computed u8 output
against `convert_reference` (the CPU reference conv + the decoded
convert semantics).

## The Convert semantics (empirically pinned on hardware)

The f16 -> u8 convert is a **truncating** saturating cast:
`u8 = clamp(trunc(v), 0, 255)`. Pinned with three input patterns:
a single 0.75 input gives conv outputs 0.75/12.75/24.75/36.75 and the
hardware returns 0/12/24/36 (round-to-nearest would give 1/13/25/37);
the pseudorandom pattern produces 161.5 -> 161 (round-half-even would
also give 162); all-half and sequential (integer) patterns agree with
every rounding mode. NaN maps to 0.
