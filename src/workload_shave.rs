//! SHAVE (act-kernel) compute workload: the golden conv network's FULL task
//! chain — DMA in, eltwise DPU, conv DPU, **shave Convert (f16 -> u8)**, DMA
//! out — completing the compute-graph triad (DMA + DPU + SHAVE) the real
//! compiler emits.
//!
//! Struct layouts from the DRIVER's firmware header
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_shavert.h
//!     (VpuActKernelRange 40 B, VpuActKernelInvocation 96 B,
//!      VpuNNShaveRuntimeConfigs 96 B — static_asserts)
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_api_40xx.h
//!     (VpuMappedInference.act_kernel_ranges / act_kernel_invocations /
//!      shv_rt_configs), vpu_nnrt_wlm.h:75-83 (SHV work-item encoding).
//!
//! Every field value was decoded byte-by-byte from the golden blob's shave
//! sections (task.shave.range.0.0 = 40 B, task.shave.invocation.0.0 = 96 B,
//! shave.text 22048 B, shave.data 128 B, shave.params 296 B, shave.runtime
//! 9408 B, the mapped-inference shv_rt_configs and the wi[3] SHV work item)
//! and cross-referenced with the compiler emitters
//! (npu_compiler src/NPU40XX/dialect/NPUReg40XX/ops/{act_kernel_invo,
//! act_shave_rt,nnrt_config}.cpp, src/dialect/VPUASM/ops/kernel_params.cpp,
//! src/conversion/rewriters/VPUIP2VPUMI40XX/sw_kernel_rewriter.cpp and
//! sw_runtime_kernels/kernels/inc/common_types.h). See
//! docs/shave-golden-decode.md for the full field-by-field analysis.
//!
//! The kernel payloads (shave.text / shave.runtime) are the compiler's build
//! of the Apache-2.0 sw_runtime_kernels (the `convert` activation kernel and
//! the nnActEntry management runtime); the SHAVE toolchain that produced them
//! is closed, so the section bytes are copied verbatim from the golden blob
//! (the checked-out prebuild revision is a different build of the same
//! kernels — see the decode doc). They are pinned byte-exact by fixture
//! tests.
//!
//! Task graph (virtual barrier ids; identity real-id map) — the golden
//! dataflow minus the two profiling-output DMAs:
//!   list 0.0 (DDR DMA engine, wi[0]):
//!     d0: shave range (40 B)     -> CMX 0x402108d8
//!     d1: shave invocation (96 B)-> CMX 0x402119a0
//!     d2: invariants (704 B)     -> CMX 0x40206540
//!     d3: variants (448 B)       -> CMX 0x4020ca40
//!     d4: zero-width tick, PRODUCES b0 (enqueues the DPU work item wi[2]
//!         AND the SHAVE work item wi[3] via managedBarrier[0]
//!         {work_item_idx = 2, enqueue_count = 2} — the golden encoding)
//!     d5: user input (32 B)      -> 8 x 4 B act lines (CONSUMES b0)
//!     d6: 224 B zeros            -> 8 x 28 B pad halves (PRODUCES b1)
//!     d7: weight data (512 B)    -> 0x40218240
//!     d8: KG table (256 B)       -> 0x40218440 (PRODUCES b2)
//!   DPU work item wi[2] (variant list at 0x4020ca40):
//!     var0 eltwise: CONSUMES b1, PRODUCES b3
//!     var1 conv:    CONSUMES b2, PRODUCES b4
//!   list 0.1 (CMX DMA engine, wi[1]):
//!     e0: 2 x 16 B @ stride 128 eltwise ODU out -> conv act lines
//!         (CONSUMES b3, PRODUCES b2)
//!     e1: conv output (8 B f16) 0x40218080 -> shave input 0x40218040
//!         (CONSUMES b4, PRODUCES b5) — golden dma0.1[2]
//!   SHAVE work item wi[3] (invocation list at CMX 0x402119a0):
//!     the Convert kernel: reads f16 [1,4,1,1] at 0x40218040, writes u8
//!     [1,4,1,1] at 0x40218080 (CONSUMES b5, PRODUCES b6)
//!     e2: result (4 B u8) 0x40218080 -> user output
//!         (CONSUMES b6, PRODUCES b7 = final barrier) — golden dma0.1[4]

#![allow(dead_code)]

use crate::elf::*;
use crate::workload::{
    build_network_metadata, build_platform_info, build_version_note, DmaDescriptor40xx, TensorRef,
    VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap, VpuWorkItem,
    BLOB_MI_VERSION, DTYPE_FP16, DTYPE_U8, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{
    build_constant_data, conv_invariant, conv_reference, conv_variant, eltwise_invariant,
    eltwise_variant, f16_bits_to_f32, VpuTaskBarrierDependency, VpuTaskSchedulingBarrierConfig,
    ACT_LINES_CMX_ADDR, CONV_OUT_CMX_ADDR, CONV_WT_DATA_CMX_ADDR, CONV_WT_KGTAB_CMX_ADDR,
    DMA_CFG_1D_COPY_GOLDEN, DMA_CFG_1D_KGTAB, DMA_CFG_1D_WT_DATA, DMA_CFG_2D_ACT_SWIZZLE,
    DMA_CFG_2D_PAD_SCATTER, DMA_CFG_2D_REORDER, DMA_CFG_B0_TICK, DPU_INVARIANT_CMX_ADDR,
    DPU_VARIANT_CMX_ADDR, ELTWISE_OUT_CMX_ADDR,
};

// --- CMX address map (golden-blob field archaeology; see module docs) ----------

/// Where the firmware expects the VpuActKernelRange (golden: dma0.0[0] dst;
/// the invocation's `range` pointer).
pub const SHAVE_RANGE_CMX_ADDR: u64 = 0x4021_08d8;
/// Where the invocation list lands in CMX (golden: dma0.0[1] dst;
/// wi[3].wi_desc_ptr for the SHAVE work item; 32-B aligned).
pub const SHAVE_INVOCATION_CMX_ADDR: u64 = 0x4021_19a0;
/// Shave input buffer = the activation-lines region (golden dma0.1[2] dst;
/// shave.params MemRefData[0].dataAddr).
pub const SHAVE_IN_CMX_ADDR: u64 = ACT_LINES_CMX_ADDR; // 0x40218040
/// Shave output buffer = the conv ODU output region, overwritten in place by
/// the u8 result (golden shave.params MemRefData[1].dataAddr; dma0.1[4] src).
pub const SHAVE_OUT_CMX_ADDR: u64 = CONV_OUT_CMX_ADDR; // 0x40218080
/// The shave runtime's profiling-packet scratch (golden invocation
/// perf_packet_out; the 64 B before the activation lines are free CMX).
pub const SHAVE_PERF_PACKET_CMX_ADDR: u64 = 0x4021_8000;

/// Golden dma0.1[2] (conv out -> shave in) config word.
pub const DMA_CFG_1D_SHAVE_IN: u64 = 0x000D_0000_BFFF_F000;
/// Golden dma0.1[4] (shave u8 result -> user output) config word.
pub const DMA_CFG_1D_SHAVE_OUT: u64 = 0x000F_0000_BFFF_F000;

// --- firmware structs (vpu_nnrt_shavert.h) --------------------------------------

/// vpu_nnrt_shavert.h:76-79 — the SHAVE code-window entry convention: the
/// kernel entry is an offset into the text window whose base is
/// VpuActKernelRange.text_window_base. The golden kernel's ELF header
/// e_entry is window offset 0 (base 0x1d000000 — the same convention the
/// prebuilt act_shave_bin ELFs use for their .text vaddr).
pub const SHAVE_KERNEL_ENTRY: u64 = 0x1d00_0000;
/// vpu_nnrt_shavert.h:33 — the nnActEntry runtime entrypoint, an offset into
/// the act-runtime window whose base is shv_rt_configs.act_rt_window_base
/// (the shave.runtime section). Golden: window offset 0 (base 0x1c000000).
pub const SHAVE_RUNTIME_ENTRY: u64 = 0x1c00_0000;

/// vpu_nnrt_shavert.h:87-103 — 40 bytes (static_assert).
#[repr(C, packed)]
pub struct VpuActKernelRange {
    /// VpuActWLType: WL_KERNEL = 0.
    pub type_: u8,
    pub use_ram_barriers: u8,
    pub pad0: [u8; 6],
    /// VpuPtr<actKernelEntryFunction> — SHAVE_KERNEL_ENTRY.
    pub kernel_entry: u64,
    /// VpuPtr<void> — relocated to the shave.text section address.
    pub text_window_base: u64,
    pub code_size: u32,
    pub deprecated: [u8; 4],
    /// Golden: 0 — the invocation count lives in the mapped inference's
    /// act_kernel_ranges TaskReference.
    pub kernel_invo_count: u32,
    pub pad1: [u8; 4],
}

/// vpu_nnrt_shavert.h:105-121 — 96 bytes (static_assert).
#[repr(C, packed)]
pub struct VpuActKernelInvocation {
    /// VpuPtr<VpuActKernelRange> — the CMX copy at SHAVE_RANGE_CMX_ADDR.
    pub range: u64,
    /// VpuPtr<void> — relocated to the shave.params section address.
    pub kernel_args: u64,
    /// VpuPtr<void> — relocated to the shave.data section address.
    pub data_window_base: u64,
    /// VpuPtr<void> — raw CMX scratch (golden: 0x40218000).
    pub perf_packet_out: u64,
    pub barriers: VpuTaskBarrierDependency,
    pub barriers_sched: VpuTaskSchedulingBarrierConfig,
    pub invo_index: u32,
    pub invo_tile: u32,
    pub kernel_range_index: u32,
    pub next_aki_wl_addr: u32,
}

/// The golden's VpuNNShaveRuntimeConfigs (vpu_nnrt_shavert.h:28-75, 96 B),
/// byte-identical in both the mapped inference and the nnrt config:
///   runtime_entry = 0x1c000000, act_rt_window_base = 0 (relocated to the
///   shave.runtime section), stack_frames = 0 (none), stack_size = 0,
///   deprecated1 = 0x2440, perf_metrics_mask = 0x1800e006, runtime_version =
///   0x00010009, use_schedule_embedded_rt = 1, deprecated2 = 3.
pub fn golden_shv_rt_configs() -> [u8; 96] {
    let mut c = [0u8; 96];
    c[8..16].copy_from_slice(&SHAVE_RUNTIME_ENTRY.to_le_bytes());
    let put32 =
        |c: &mut [u8; 96], off: usize, v: u32| c[off..off + 4].copy_from_slice(&v.to_le_bytes());
    put32(&mut c, 0x4c, 0x2440); // deprecated1
    put32(&mut c, 0x50, 0x1800_e006); // perf_metrics_mask
    put32(&mut c, 0x54, 0x0001_0009); // runtime_version
    c[0x58] = 1; // use_schedule_embedded_rt
    c[0x59] = 3; // deprecated2 (dpu_perf_mode)
    c
}

/// The golden's task.shave.range.0.0 (text_window_base = 0 in the file,
/// patched by the .rlt to the shave.text section address).
fn golden_act_kernel_range() -> VpuActKernelRange {
    VpuActKernelRange {
        type_: 0, // WL_KERNEL
        use_ram_barriers: 0,
        pad0: [0; 6],
        kernel_entry: SHAVE_KERNEL_ENTRY,
        text_window_base: 0,
        code_size: 0x55a0, // 21920 B of code in the 22048 B shave.text
        deprecated: [0; 4],
        kernel_invo_count: 0,
        pad1: [0; 4],
    }
}

/// The golden's task.shave.invocation.0.0 (kernel_args / data_window_base
/// patched by the .rlt to the shave.params / shave.data section addresses;
/// barriers wait b5 / post b6 — the golden's shave stage in the dataflow).
fn golden_act_kernel_invocation() -> VpuActKernelInvocation {
    VpuActKernelInvocation {
        range: SHAVE_RANGE_CMX_ADDR,
        kernel_args: 0,
        data_window_base: 0,
        perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
        barriers: VpuTaskBarrierDependency {
            wait_mask_hi: 0,
            wait_mask_lo: 0x20, // b5: conv-out -> shave-in DMA done
            post_mask_hi: 0,
            post_mask_lo: 0x40,     // b6: shave done
            deprecated_pad: 0x2001, // golden verbatim (bytes 01 20)
        },
        barriers_sched: VpuTaskSchedulingBarrierConfig {
            start_after: 0,
            clean_after: 0,
        },
        invo_index: 0,
        invo_tile: 0,
        kernel_range_index: 0,
        next_aki_wl_addr: 0,
    }
}

// --- the shave blob ---------------------------------------------------------------

pub struct ShaveConfig {
    pub input_name: &'static str,
    pub output_name: &'static str,
}

pub const SHAVE_INPUT_BYTES: usize = 32; // [1,4,2,2] f16
/// The profiling output buffer size (golden io.ProfilingOutput.0, 704 B) —
/// the LNL firmware's act-shave path requires the hwp workpoint config
/// (MI.hwp_workpoint_cfg_addr, patched to ProfilingOutput+280) to point at
/// a real buffer; found by bisecting the golden blob (see
/// docs/shave-golden-decode.md).
pub const SHAVE_PROFILING_BYTES: usize = 704;
pub const SHAVE_OUTPUT_BYTES: usize = 4; // [1,4,1,1] u8

/// The CPU reference for the shave stage: the conv output (f16) converted to
/// u8 the way the `convert` activation kernel does — a truncating saturating
/// cast to [0, 255]. The kernel carries no scale/zero-point attributes (the
/// params tail after the strides arrays is all zeros), so this is a plain
/// cast-and-clamp; the truncation (NOT round-to-nearest) was pinned
/// empirically on hardware: 0.75 -> 0, 12.75 -> 12, 161.5 -> 161 (see
/// docs/shave-golden-decode.md).
pub fn convert_reference(input_f16: &[u16; 16]) -> [u8; 4] {
    let conv = conv_reference(input_f16);
    let mut out = [0u8; 4];
    for (o, h) in conv.iter().enumerate() {
        out[o] = f16_to_u8_sat(*h);
    }
    out
}

fn f16_to_u8_sat(h: u16) -> u8 {
    let f = f16_bits_to_f32(h);
    if f.is_nan() {
        return 0;
    }
    f.trunc().clamp(0.0, 255.0) as u8
}

/// Emits the full-chain blob: DMA in -> eltwise DPU -> conv DPU -> shave
/// Convert -> DMA out (the golden topology minus the profiling outputs).
pub fn build_shave_blob(cfg: &ShaveConfig) -> Vec<u8> {
    // --- task sections ---------------------------------------------------------
    let invariants = [eltwise_invariant(), conv_invariant()];
    let variants = [eltwise_variant(), conv_variant()];
    let invariant_bytes =
        unsafe { std::slice::from_raw_parts(invariants.as_ptr() as *const u8, 704) }.to_vec();
    let variant_bytes =
        unsafe { std::slice::from_raw_parts(variants.as_ptr() as *const u8, 448) }.to_vec();

    let constant_bytes = build_constant_data();

    let range = golden_act_kernel_range();
    let range_bytes =
        unsafe { std::slice::from_raw_parts(&range as *const _ as *const u8, 40) }.to_vec();
    let invocation = golden_act_kernel_invocation();
    let invocation_bytes =
        unsafe { std::slice::from_raw_parts(&invocation as *const _ as *const u8, 96) }.to_vec();

    // Shave kernel payloads: the golden blob's sections, verbatim.
    let shave_text: Vec<u8> = golden_fixture::TEXT.to_vec();
    let shave_data: Vec<u8> = golden_fixture::DATA.to_vec(); // 128 B of zeros
    let shave_params: Vec<u8> = golden_fixture::PARAMS.to_vec();
    let shave_runtime: Vec<u8> = golden_fixture::RUNTIME.to_vec();

    // DMA list 0.0 (9 x 224 B): the two shave-task copies the golden puts at
    // the head of the list, then the DPU-stage descriptors unchanged.
    let mk = |cfg_word: u64,
              w_src: u32,
              w_dst: u32,
              src: u64,
              dst: u64,
              prod: u64,
              cons: u64,
              d1: (u32, u32),
              st1: (u32, u32)|
     -> DmaDescriptor40xx {
        DmaDescriptor40xx {
            cfg: cfg_word,
            width_src: w_src,
            width_dst: w_dst,
            src_word: src,
            dst_word: dst,
            barrier: [prod, cons, 0, 0],
            dim_size_1_src: d1.0,
            dim_size_1_dst: d1.1,
            stride_src_1: st1.0,
            stride_dst_1: st1.1,
            ..Default::default()
        }
    };
    let dma00 = [
        mk(
            DMA_CFG_1D_COPY_GOLDEN,
            40,
            40,
            0,
            SHAVE_RANGE_CMX_ADDR,
            0,
            0,
            (0, 0),
            (0, 0),
        ), // d0
        mk(
            DMA_CFG_1D_COPY_GOLDEN,
            96,
            96,
            0,
            SHAVE_INVOCATION_CMX_ADDR,
            0,
            0,
            (0, 0),
            (0, 0),
        ), // d1
        mk(
            DMA_CFG_1D_COPY_GOLDEN,
            704,
            704,
            0,
            DPU_INVARIANT_CMX_ADDR,
            0,
            0,
            (0, 0),
            (0, 0),
        ), // d2
        mk(
            DMA_CFG_1D_COPY_GOLDEN,
            448,
            448,
            0,
            DPU_VARIANT_CMX_ADDR,
            0,
            0,
            (0, 0),
            (0, 0),
        ), // d3
        mk(DMA_CFG_B0_TICK, 0, 0, 0, 0, 1, 0, (0, 0), (0, 0)), // d4
        mk(
            DMA_CFG_2D_ACT_SWIZZLE,
            32,
            4,
            0,
            ACT_LINES_CMX_ADDR,
            0,
            1,
            (0, 7),
            (0, 32),
        ), // d5
        mk(
            DMA_CFG_2D_PAD_SCATTER,
            224,
            28,
            0,
            ACT_LINES_CMX_ADDR + 4,
            2,
            0,
            (0, 7),
            (0, 32),
        ), // d6
        mk(
            DMA_CFG_1D_WT_DATA,
            512,
            512,
            0,
            CONV_WT_DATA_CMX_ADDR,
            0,
            0,
            (0, 0),
            (0, 0),
        ), // d7
        mk(
            DMA_CFG_1D_KGTAB,
            256,
            256,
            0,
            CONV_WT_KGTAB_CMX_ADDR,
            4,
            0,
            (0, 0),
            (0, 0),
        ), // d8
    ];
    let dma01 = [
        mk(
            DMA_CFG_2D_REORDER,
            16,
            32,
            ELTWISE_OUT_CMX_ADDR,
            ACT_LINES_CMX_ADDR,
            4,
            8,
            (1, 0),
            (128, 0),
        ), // e0
        mk(
            DMA_CFG_1D_SHAVE_IN,
            8,
            8,
            CONV_OUT_CMX_ADDR,
            SHAVE_IN_CMX_ADDR,
            0x20,
            0x10,
            (0, 0),
            (0, 0),
        ), // e1
        mk(
            DMA_CFG_1D_SHAVE_OUT,
            4,
            4,
            SHAVE_OUT_CMX_ADDR,
            0,
            0x80,
            0x40,
            (0, 0),
            (0, 0),
        ), // e2
    ];
    let mut dma_bytes = |list: &[DmaDescriptor40xx]| -> Vec<u8> {
        let mut v = Vec::new();
        for d in list {
            v.extend_from_slice(unsafe {
                std::slice::from_raw_parts(d as *const _ as *const u8, 192)
            });
            // VpuDmaTask: descriptor (192) + barriers_sched (8) + pad (24).
            v.extend_from_slice(&[0u8; 32]);
        }
        v
    };
    let dma00_bytes = dma_bytes(&dma00);
    let dma01_bytes = dma_bytes(&dma01);

    // Managed barriers (identity real-id map). b0 enqueues BOTH the DPU and
    // SHAVE work items (golden managedBarrier[0]: wi_idx=2, enqueue_count=2).
    let bm = |prod: u16, cons: u16, real_id: u8, wi_idx: u32, enq: u32| VpuTaskBarrierMap {
        next_same_id: u32::MAX,
        producer_count: prod,
        consumer_count: cons,
        real_id,
        pad0: [0; 3],
        work_item_idx: wi_idx,
        enqueue_count: enq,
        reserved: 0,
    };
    let managed_barriers = [
        bm(1, 1, 0, 2, 2), // b0: tick -> input DMA; enqueue wi[2] (DPU) + wi[3] (SHV)
        bm(1, 1, 1, 0, 0), // b1: pads -> eltwise
        bm(2, 1, 2, 0, 0), // b2: KG table + eltwise-out reorder -> conv
        bm(1, 1, 3, 0, 0), // b3: eltwise -> reorder DMA
        bm(1, 1, 4, 0, 0), // b4: conv -> conv-out DMA
        bm(1, 1, 5, 0, 0), // b5: conv-out DMA -> shave
        bm(1, 1, 6, 0, 0), // b6: shave -> result DMA
        bm(1, 0, 7, 0, 0), // b7: result DMA -> final barrier (terminal)
    ];
    let mut mb_bytes = Vec::new();
    for b in &managed_barriers {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // Work items: wi[0] DMA/DDR, wi[1] DMA/CMX, wi[2] DPU, wi[3] SHV.
    // vpu_nnrt_wlm.h:75-83: SHV unit = tile number, sub_unit = 0 means the
    // compiler lets the scheduler pick any shave of the tile.
    let work_items = [
        VpuWorkItem {
            wi_desc_ptr: 0, // patched by .rlt.workItems -> task.dma.0.0
            type_: 1,
            unit: 0,
            sub_unit: 0, // FROM_DDR
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: 0, // patched by .rlt.workItems -> task.dma.0.1
            type_: 1,
            unit: 0,
            sub_unit: 1, // FROM_CMX
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: DPU_VARIANT_CMX_ADDR, // hardcoded CMX address
            type_: 0,                          // DPU
            unit: 0,
            sub_unit: 0,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: SHAVE_INVOCATION_CMX_ADDR, // hardcoded CMX address
            type_: 2,                               // SHV
            unit: 0,                                // tile 0
            sub_unit: 0,                            // any shave on the tile
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
    ];
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }

    let initial_barriers: Vec<u8> = [0u32, 1, 2, 3, 4, 5, 6, 7]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();

    // NNRT config: the golden's shv_rt_configs (act_rt_window_base patched
    // by the .rlt to the shave.runtime section address).
    let mut nnrt_config = VpuNNRTConfig::default();
    nnrt_config.shv_rt_configs = golden_shv_rt_configs();
    // Golden: the DMA hardware-profiling log lands at this CMX address
    // (vpu_cmx_info_40xx.h profiling region; cloned verbatim).
    nnrt_config.logaddr_dma_hwp = 0x4037_fa00;
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = 7;
    mmi.work_items.count = 4;
    mmi.task_configs.count = 8;
    mmi.initial_barriers.count = 8;
    mmi.nnrt_config.count = 1;
    mmi.actshv_used = 1;
    mmi.dpu_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0; // LEGACY
    mmi.bootstrap_workitems_count = 2; // wi[0], wi[1]

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    // Golden: the DMA hardware-profiling log address (same CMX address as
    // the nnrt config's).
    mi.logaddr_dma_hwp = 0x4037_fa00;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = 9;
    mi.dma_tasks_cmx[0].count = 3;
    mi.invariants[0].count = 2;
    mi.variants[0].count = 0; // golden quirk: not enumerated in the MI
    mi.act_kernel_ranges[0].count = 1;
    mi.act_kernel_invocations[0].count = 1;
    mi.media_tasks.count = 1; // golden: count 1 with a null address
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // Metadata: input [1,4,2,2] f16, output [1,4,1,1] u8 (the convert tail).
    let input = {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [1, 4, 2, 2, 0, 0, 0, 0];
        t.dimensions_size = 4;
        t.strides = [32, 8, 4, 2, 0, 0, 0, 0, 0];
        t.strides_size = 4;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let n = cfg.input_name.len().min(255);
        t.name[..n].copy_from_slice(&cfg.input_name.as_bytes()[..n]);
        t
    };
    let output = {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [1, 4, 1, 1, 0, 0, 0, 0];
        t.dimensions_size = 4;
        t.strides = [4, 1, 1, 1, 0, 0, 0, 0, 0];
        t.strides_size = 4;
        t.order = 0;
        t.data_type = DTYPE_U8;
        let n = cfg.output_name.len().min(255);
        t.name[..n].copy_from_slice(&cfg.output_name.as_bytes()[..n]);
        t
    };
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-shave-convert");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer ------------------------
    let mut writer = Writer::new();

    let mut add_data_section =
        |writer: &mut Writer, name: &str, ty: u32, flags: u64, align: u64, size: u64| -> usize {
            let sec = writer.add_binary_data_section::<u8>(name, ty);
            writer.section_mut(sec).set_flags(flags);
            writer.section_mut(sec).set_addr_align(align);
            writer.section_mut(sec).set_size(size);
            sec
        };

    // Metadata sections.
    let note_abi_sec = add_data_section(
        &mut writer,
        "note.LoaderABIVersion",
        SHT_NOTE,
        0,
        4,
        note_abi.len() as u64,
    );
    let note_mi_sec = add_data_section(
        &mut writer,
        "note.MIVersion",
        SHT_NOTE,
        0,
        4,
        note_mi.len() as u64,
    );
    let netdesc_sec = add_data_section(
        &mut writer,
        "meta.NetworkMetadata",
        VPU_SHT_NETDESC,
        0,
        8,
        netdesc.len() as u64,
    );
    let plat_sec = add_data_section(
        &mut writer,
        "meta.PlatformInfo",
        VPU_SHT_PLATFORM_INFO,
        0,
        8,
        platform_info.len() as u64,
    );

    // Shave sections (golden flags 0x0040000x: ALLOC|VPU_SHF_PROC_SHAVE —
    // data additionally WRITE). PROC_SHAVE is what routes the allocation
    // through DriverBufferManager::get_buffer_type -> WRITE_COMBINE_SHAVE,
    // the 0x8000_0000+ device-memory range the shave cores can access
    // (with PROC_DMA the sections land in the DMA pool and the shaves
    // cannot fetch code/params — the job hangs; found by diffing the
    // patched section addresses against the golden run). The task sections
    // stay ALLOC|EXECINSTR|PROC_DMA (golden 0x2000_0006) like the DPU ones.
    // The act kernel requirement is 1 kB text / runtime alignment, 64 B
    // params.
    let text_sec = add_data_section(
        &mut writer,
        "shave.text",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        shave_text.len() as u64,
    );
    let sdata_sec = add_data_section(
        &mut writer,
        "shave.data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | VPU_SHF_PROC_SHAVE,
        1024,
        shave_data.len() as u64,
    );
    let params_sec = add_data_section(
        &mut writer,
        "shave.params",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        64,
        shave_params.len() as u64,
    );
    let rt_sec = add_data_section(
        &mut writer,
        "shave.runtime",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        shave_runtime.len() as u64,
    );
    let range_sec = add_data_section(
        &mut writer,
        "task.shave.range.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        range_bytes.len() as u64,
    );
    let invo_sec = add_data_section(
        &mut writer,
        "task.shave.invocation.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        invocation_bytes.len() as u64,
    );

    // Task/data sections (DPU stage identical to the DPU blob).
    let const_sec = add_data_section(
        &mut writer,
        "buffer.Constant.0.constant",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        constant_bytes.len() as u64,
    );
    let inv_sec = add_data_section(
        &mut writer,
        "task.dpu.invariant.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        invariant_bytes.len() as u64,
    );
    let var_sec = add_data_section(
        &mut writer,
        "task.dpu.variant.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        variant_bytes.len() as u64,
    );
    let dma00_sec = add_data_section(
        &mut writer,
        "task.dma.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        dma00_bytes.len() as u64,
    );
    let dma01_sec = add_data_section(
        &mut writer,
        "task.dma.0.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        dma01_bytes.len() as u64,
    );
    let mb_sec = add_data_section(
        &mut writer,
        "program.managedBarrier",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mb_bytes.len() as u64,
    );
    let wi_sec = add_data_section(
        &mut writer,
        "program.workItem",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        wi_bytes.len() as u64,
    );
    let ib_sec = add_data_section(
        &mut writer,
        "program.bootstrap",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        initial_barriers.len() as u64,
    );
    let mi_sec = add_data_section(
        &mut writer,
        "program.mapped_inference",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mi_bytes.len() as u64,
    );
    let nc_sec = add_data_section(
        &mut writer,
        "program.nnrt_config",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        nnrt_config_bytes.len() as u64,
    );

    // Symbol table. Indices (relocation targets):
    //   1 constant, 2 dma00, 3 dma01, 4 invariant, 5 variant, 6 shave range,
    //   7 shave invocation, 8 shave text, 9 shave data, 10 shave params,
    //   11 shave runtime, 12 entry (MappedInference), 13 managed inference
    //   (@1728), 14 managedBarrier, 15 workItems, 16 bootstrap, 17 nnrtConfig.
    let symtab = writer.add_symbol_section(".symtab");
    writer.section_mut(symtab).set_flags(0);
    writer.section_mut(symtab).set_addr_align(8);

    let mut add_sym = |writer: &mut Writer,
                       symtab: usize,
                       name: &str,
                       type_: u8,
                       related: Option<usize>,
                       value: u64,
                       size: u64|
     -> crate::elf::SymbolRef {
        let r = writer.add_symbol_entry(symtab, name);
        writer.symbol_mut(r).set_binding(STB_GLOBAL as u32);
        writer.symbol_mut(r).set_type(type_ as u32);
        if let Some(sec) = related {
            writer.symbol_set_related_section(r, sec);
        }
        writer.symbol_mut(r).set_value(value);
        writer.symbol_mut(r).set_size(size as usize);
        r
    };

    let s_const = add_sym(
        &mut writer,
        symtab,
        "symConstantSection",
        STT_OBJECT,
        Some(const_sec),
        0,
        0,
    );
    let s_dma00 = add_sym(
        &mut writer,
        symtab,
        "symDma00Section",
        STT_OBJECT,
        Some(dma00_sec),
        0,
        0,
    );
    let s_dma01 = add_sym(
        &mut writer,
        symtab,
        "symDma01Section",
        STT_OBJECT,
        Some(dma01_sec),
        0,
        0,
    );
    let s_inv = add_sym(
        &mut writer,
        symtab,
        "symDpuInvariantSection",
        STT_OBJECT,
        Some(inv_sec),
        0,
        0,
    );
    let s_var = add_sym(
        &mut writer,
        symtab,
        "symDpuVariantSection",
        STT_OBJECT,
        Some(var_sec),
        0,
        0,
    );
    let s_range = add_sym(
        &mut writer,
        symtab,
        "symShaveRangeSection",
        STT_OBJECT,
        Some(range_sec),
        0,
        0,
    );
    let s_invo = add_sym(
        &mut writer,
        symtab,
        "symShaveInvocationSection",
        STT_OBJECT,
        Some(invo_sec),
        0,
        0,
    );
    let s_text = add_sym(
        &mut writer,
        symtab,
        "symShaveTextSection",
        STT_OBJECT,
        Some(text_sec),
        0,
        0,
    );
    let s_sdata = add_sym(
        &mut writer,
        symtab,
        "symShaveDataSection",
        STT_OBJECT,
        Some(sdata_sec),
        0,
        0,
    );
    let s_params = add_sym(
        &mut writer,
        symtab,
        "symShaveParamsSection",
        STT_OBJECT,
        Some(params_sec),
        0,
        0,
    );
    let s_rt = add_sym(
        &mut writer,
        symtab,
        "symShaveRuntimeSection",
        STT_OBJECT,
        Some(rt_sec),
        0,
        0,
    );
    add_sym(
        &mut writer,
        symtab,
        "MappedInference",
        VPU_STT_ENTRY,
        Some(mi_sec),
        0,
        0,
    );
    let s_mmi = add_sym(
        &mut writer,
        symtab,
        "symManagedInference",
        STT_OBJECT,
        Some(mi_sec),
        1728,
        704,
    );
    let s_mb = add_sym(
        &mut writer,
        symtab,
        "symManagedBarrier",
        STT_OBJECT,
        Some(mb_sec),
        0,
        0,
    );
    let s_wi = add_sym(
        &mut writer,
        symtab,
        "symWorkItems",
        STT_OBJECT,
        Some(wi_sec),
        0,
        0,
    );
    let s_ib = add_sym(
        &mut writer,
        symtab,
        "symBootstrap",
        STT_OBJECT,
        Some(ib_sec),
        0,
        0,
    );
    let s_nc = add_sym(
        &mut writer,
        symtab,
        "symNnrtConfig",
        STT_OBJECT,
        Some(nc_sec),
        0,
        0,
    );
    writer.symbol_section_set_info(symtab, 18);

    let inputs_symtab = writer.add_symbol_section(".symtab.inputs");
    writer
        .section_mut(inputs_symtab)
        .set_flags(VPU_SHF_USERINPUT);
    writer.section_mut(inputs_symtab).set_addr_align(8);
    let s_in = add_sym(
        &mut writer,
        inputs_symtab,
        cfg.input_name,
        STT_OBJECT,
        None,
        0,
        SHAVE_INPUT_BYTES as u64,
    );
    writer.symbol_section_set_info(inputs_symtab, 2);
    let outputs_symtab = writer.add_symbol_section(".symtab.outputs");
    writer
        .section_mut(outputs_symtab)
        .set_flags(VPU_SHF_USEROUTPUT);
    writer.section_mut(outputs_symtab).set_addr_align(8);
    let s_out = add_sym(
        &mut writer,
        outputs_symtab,
        cfg.output_name,
        STT_OBJECT,
        None,
        0,
        SHAVE_OUTPUT_BYTES as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

    // The profiling output (golden io.ProfilingOutput.0: SHT_NOBITS,
    // WRITE|ALLOC|PROC_DMA|PROFOUTPUT; its symtab carries JIT|PROFOUTPUT).
    let prof_sec = add_data_section(
        &mut writer,
        "io.ProfilingOutput.0",
        SHT_NOBITS,
        SHF_WRITE | SHF_ALLOC | VPU_SHF_PROC_DMA | VPU_SHF_PROFOUTPUT,
        64,
        SHAVE_PROFILING_BYTES as u64,
    );
    let prof_symtab = writer.add_symbol_section(".symtab.profiling");
    writer
        .section_mut(prof_symtab)
        .set_flags(VPU_SHF_JIT | VPU_SHF_PROFOUTPUT);
    writer.section_mut(prof_symtab).set_addr_align(8);
    let s_prof = add_sym(
        &mut writer,
        prof_symtab,
        "ProfilingOutput",
        STT_OBJECT,
        Some(prof_sec),
        0,
        SHAVE_PROFILING_BYTES as u64,
    );
    writer.symbol_section_set_info(prof_symtab, 2);

    let mut add_rela_section =
        |writer: &mut Writer, name: &str, flags: u64, patch: usize, symtab: usize| -> usize {
            let r = writer.add_relocation_section(name);
            writer.section_mut(r).set_flags(flags);
            writer.section_mut(r).set_addr_align(8);
            writer.relocation_set_section_to_patch(r, patch);
            writer.relocation_set_special_symbol_table(r, symtab as u32);
            r
        };
    let mut add_reloc =
        |writer: &mut Writer, sec: usize, offset: u64, sym: crate::elf::SymbolRef, addend: u64| {
            let e = writer.add_relocation_entry(sec);
            writer.relocation_mut(sec, e).set_offset(offset);
            writer.relocation_mut(sec, e).set_type(R_VPU_64);
            writer.relocation_mut(sec, e).set_addend(addend as i64);
            writer.relocation_mut(sec, e).set_symbol(sym);
        };
    let mut add_reloc32 =
        |writer: &mut Writer, sec: usize, offset: u64, sym: crate::elf::SymbolRef, addend: u64| {
            let e = writer.add_relocation_entry(sec);
            writer.relocation_mut(sec, e).set_offset(offset);
            writer.relocation_mut(sec, e).set_type(R_VPU_32);
            writer.relocation_mut(sec, e).set_addend(addend as i64);
            writer.relocation_mut(sec, e).set_symbol(sym);
        };

    // .rlt.mappedInference — every TaskReference.address in the MI + MMI,
    // plus shv_rt_configs.act_rt_window_base (MI offset 0x640, inside the
    // 96-B config at 0x630).
    let rlt_mi = add_rela_section(
        &mut writer,
        ".rlt.mappedInference",
        SHF_INFO_LINK,
        mi_sec,
        symtab,
    );
    for (offset, sym) in [
        (88u64, s_dma00), // MI.dma_tasks_ddr[0].address
        (328, s_dma01),   // MI.dma_tasks_cmx[0].address
        (568, s_inv),     // MI.invariants[0].address
        (808, s_var),     // MI.variants[0].address
        (1048, s_range),  // MI.act_kernel_ranges[0].address
        (1288, s_invo),   // MI.act_kernel_invocations[0].address
        (1568, s_mb),     // MI.barrier_configs.address
        (1600, s_rt),     // MI.shv_rt_configs.act_rt_window_base
        (1712, s_mmi),    // MI.managed_inference.address
        (1760, s_wi),     // MMI.work_items.address
        (1800, s_mb),     // MMI.task_configs.address
        (2080, s_ib),     // MMI.initial_barriers.address
        (2120, s_nc),     // MMI.nnrt_config.address
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }

    // .rlt.mappedInference.profiling — MI.hwp_workpoint_cfg_addr ->
    // ProfilingOutput + 280 (the golden's hardware-profiling workpoint
    // config slot inside the profiling output buffer).
    let rlt_mip = add_rela_section(
        &mut writer,
        ".rlt.mappedInference.profiling",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_PROFOUTPUT,
        mi_sec,
        prof_symtab,
    );
    add_reloc(&mut writer, rlt_mip, 0x690, s_prof, 280);

    // .rlt.workItems — the two DMA work items' descriptor pointers (the DPU
    // and SHV items carry raw CMX pointers).
    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0); // wi[0] -> list 0.0
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0); // wi[1] -> list 0.1

    // .rlt.task.shave.range.0.0 — text_window_base -> shave.text.
    let rlt_range = add_rela_section(
        &mut writer,
        ".rlt.task.shave.range.0.0",
        SHF_INFO_LINK,
        range_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_range, 0x10, s_text, 0);

    // .rlt.task.shave.invocation.0.0 — kernel_args -> shave.params,
    // data_window_base -> shave.data (act_kernel_invo.cpp:36-88).
    let rlt_invo = add_rela_section(
        &mut writer,
        ".rlt.task.shave.invocation.0.0",
        SHF_INFO_LINK,
        invo_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_invo, 0x8, s_params, 0);
    add_reloc(&mut writer, rlt_invo, 0x10, s_sdata, 0);

    // .rlt.shave.params — the MemRefData dimsAddr/stridesAddr fields, u32
    // self-relative pointers into the params blob (kernel_params.cpp:229-287;
    // golden addends: input dims @+72 (i32[4]), input strides @+88 (i64[4],
    // bits), output dims @+120, output strides @+136 — the 36-B memrefs end
    // at 72 and the arrays follow; the 128-B zero tail is the
    // maxNumReleaseDesc release-descriptor area).
    let rlt_params = add_rela_section(
        &mut writer,
        ".rlt.shave.params",
        SHF_INFO_LINK,
        params_sec,
        symtab,
    );
    add_reloc32(&mut writer, rlt_params, 0x0c, s_params, 72);
    add_reloc32(&mut writer, rlt_params, 0x10, s_params, 88);
    add_reloc32(&mut writer, rlt_params, 0x30, s_params, 120);
    add_reloc32(&mut writer, rlt_params, 0x34, s_params, 136);

    // .rlt.program.nnrt_config — shv_rt_configs.act_rt_window_base ->
    // shave.runtime (nnrt_config.cpp), and hwp_workpoint_cfg_addr ->
    // ProfilingOutput + 280 (the golden's nnrt_config profiling reloc).
    let rlt_nc = add_rela_section(
        &mut writer,
        ".rlt.program.nnrt_config",
        SHF_INFO_LINK,
        nc_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_nc, 0x10, s_rt, 0);
    let rlt_ncp = add_rela_section(
        &mut writer,
        ".rlt.program.nnrt_config.profiling",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_PROFOUTPUT,
        nc_sec,
        prof_symtab,
    );
    add_reloc(&mut writer, rlt_ncp, 0x68, s_prof, 280);

    // .rlt.task.dma.0.0 — link chain + section-relative sources.
    let rlt_d00 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.0",
        SHF_INFO_LINK,
        dma00_sec,
        symtab,
    );
    for i in 0..8u64 {
        add_reloc(&mut writer, rlt_d00, i * 224, s_dma00, (i + 1) * 224);
    }
    add_reloc(&mut writer, rlt_d00, 0 * 224 + 40, s_range, 0); // d0 <- shave range
    add_reloc(&mut writer, rlt_d00, 1 * 224 + 40, s_invo, 0); // d1 <- shave invocation
    add_reloc(&mut writer, rlt_d00, 2 * 224 + 40, s_inv, 0); // d2 <- invariants
    add_reloc(&mut writer, rlt_d00, 3 * 224 + 40, s_var, 0); // d3 <- variants
    add_reloc(&mut writer, rlt_d00, 4 * 224 + 40, s_const, 0x400); // d4 tick scratch
    add_reloc(&mut writer, rlt_d00, 4 * 224 + 48, s_const, 0x400);
    add_reloc(&mut writer, rlt_d00, 6 * 224 + 40, s_const, 0x0); // d6 <- zeros
    add_reloc(&mut writer, rlt_d00, 7 * 224 + 40, s_const, 0x200); // d7 <- weights
    add_reloc(&mut writer, rlt_d00, 8 * 224 + 40, s_const, 0x100); // d8 <- KG table

    // .rlt.task.dma.0.1 — link chain + the result DMA's destination.
    let rlt_d01 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.1",
        SHF_INFO_LINK,
        dma01_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_d01, 0, s_dma01, 224);
    add_reloc(&mut writer, rlt_d01, 224, s_dma01, 448);

    // .rlt.inputs / .rlt.outputs — user IO (JIT).
    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(&mut writer, rlt_in, 5 * 224 + 40, s_in, 0); // d5.src <- user input
    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    add_reloc(&mut writer, rlt_out, 2 * 224 + 48, s_out, 0); // e2.dst <- user output

    // Backend flow: size, allocate, emit, write payloads.
    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    writer
        .section_mut(note_abi_sec)
        .append_data_bytes(&note_abi)
        .unwrap();
    writer
        .section_mut(note_mi_sec)
        .append_data_bytes(&note_mi)
        .unwrap();
    writer
        .section_mut(netdesc_sec)
        .append_data_bytes(&netdesc)
        .unwrap();
    writer
        .section_mut(plat_sec)
        .append_data_bytes(&platform_info)
        .unwrap();
    writer
        .section_mut(text_sec)
        .append_data_bytes(&shave_text)
        .unwrap();
    writer
        .section_mut(sdata_sec)
        .append_data_bytes(&shave_data)
        .unwrap();
    writer
        .section_mut(params_sec)
        .append_data_bytes(&shave_params)
        .unwrap();
    writer
        .section_mut(rt_sec)
        .append_data_bytes(&shave_runtime)
        .unwrap();
    writer
        .section_mut(range_sec)
        .append_data_bytes(&range_bytes)
        .unwrap();
    writer
        .section_mut(invo_sec)
        .append_data_bytes(&invocation_bytes)
        .unwrap();
    writer
        .section_mut(const_sec)
        .append_data_bytes(&constant_bytes)
        .unwrap();
    writer
        .section_mut(inv_sec)
        .append_data_bytes(&invariant_bytes)
        .unwrap();
    writer
        .section_mut(var_sec)
        .append_data_bytes(&variant_bytes)
        .unwrap();
    writer
        .section_mut(dma00_sec)
        .append_data_bytes(&dma00_bytes)
        .unwrap();
    writer
        .section_mut(dma01_sec)
        .append_data_bytes(&dma01_bytes)
        .unwrap();
    writer
        .section_mut(mb_sec)
        .append_data_bytes(&mb_bytes)
        .unwrap();
    writer
        .section_mut(wi_sec)
        .append_data_bytes(&wi_bytes)
        .unwrap();
    writer
        .section_mut(ib_sec)
        .append_data_bytes(&initial_barriers)
        .unwrap();
    writer
        .section_mut(mi_sec)
        .append_data_bytes(&mi_bytes)
        .unwrap();
    writer
        .section_mut(nc_sec)
        .append_data_bytes(&nnrt_config_bytes)
        .unwrap();

    blob
}

/// The golden blob's nnActEntry runtime section (9408 B), verbatim — the
/// act-shave management runtime this emitter reuses (runtime_version
/// 0x00010009, the same version as the current prebuild nnActEntry;
/// hardware-proven on our exec path via exec-shave).
pub fn golden_runtime() -> &'static [u8; 9408] {
    golden_fixture::RUNTIME
}

/// Golden-blob fixtures (the shave sections, extracted from
/// npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob).
mod golden_fixture {
    pub const TEXT: &[u8; 22048] = include_bytes!("shave_golden_text.bin");
    pub const DATA: &[u8; 128] = include_bytes!("shave_golden_data.bin");
    pub const PARAMS: &[u8; 296] = include_bytes!("shave_golden_params.bin");
    pub const RUNTIME: &[u8; 9408] = include_bytes!("shave_golden_runtime.bin");
    pub const RANGE: &[u8; 40] = include_bytes!("shave_golden_range.bin");
    pub const INVOCATION: &[u8; 96] = include_bytes!("shave_golden_invocation.bin");
    pub const RTCFG: &[u8; 96] = include_bytes!("shave_golden_rtcfg.bin");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workload_dpu::{f32_to_f16_bits_generic_pub, f32_to_f16_bits_pub};
    use std::mem::size_of;

    // Size pins against the C static_asserts (vpu_nnrt_shavert.h:101, 121).
    #[test]
    fn shave_struct_sizes() {
        assert_eq!(size_of::<VpuActKernelRange>(), 40);
        assert_eq!(size_of::<VpuActKernelInvocation>(), 96);
    }

    // Field-offset sentinels: the relocation math depends on these.
    #[test]
    fn shave_struct_field_offsets() {
        let mut r = golden_act_kernel_range();
        r.kernel_entry = 0x1d00_0000;
        r.text_window_base = 0xaaaa_bbbb_cccc_dddd;
        let bytes = unsafe { std::slice::from_raw_parts(&r as *const _ as *const u8, 40) };
        assert_eq!(
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            0x1d00_0000
        ); // kernel_entry @8
        assert_eq!(
            u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            0xaaaa_bbbb_cccc_dddd
        ); // text_window_base @0x10
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            0x55a0
        ); // code_size @0x18

        let i = golden_act_kernel_invocation();
        let bytes = unsafe { std::slice::from_raw_parts(&i as *const _ as *const u8, 96) };
        assert_eq!(
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            SHAVE_RANGE_CMX_ADDR
        ); // range @0
        assert_eq!(
            u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()),
            SHAVE_PERF_PACKET_CMX_ADDR
        ); // perf_packet_out @0x18
        assert_eq!(
            u64::from_le_bytes(bytes[0x28..0x30].try_into().unwrap()),
            0x20
        ); // barriers.wait_mask_lo @0x28 (b5)
        assert_eq!(
            u64::from_le_bytes(bytes[0x38..0x40].try_into().unwrap()),
            0x40
        ); // barriers.post_mask_lo @0x38 (b6)
    }

    // Byte-exact pins of the shave task sections, the shv_rt_configs and the
    // kernel payloads against the golden blob
    // (npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob).
    #[test]
    fn shave_task_sections_match_golden() {
        let r = golden_act_kernel_range();
        let rb = unsafe { std::slice::from_raw_parts(&r as *const _ as *const u8, 40) };
        assert_eq!(rb, golden_fixture::RANGE);
        let i = golden_act_kernel_invocation();
        let ib = unsafe { std::slice::from_raw_parts(&i as *const _ as *const u8, 96) };
        assert_eq!(ib, golden_fixture::INVOCATION);
        assert_eq!(&golden_shv_rt_configs()[..], golden_fixture::RTCFG);
    }

    #[test]
    fn shave_kernel_payloads_pinned() {
        // The payloads are the golden bytes verbatim (FNV-1a checksum pins so
        // a regenerated fixture cannot silently drift).
        fn fnv(data: &[u8]) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in data {
                h ^= *b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h
        }
        assert_eq!(fnv(golden_fixture::TEXT), 0x7f0f_3c70_d2b3_3dde);
        assert_eq!(fnv(golden_fixture::RUNTIME), 0x1aac_1cd6_b42a_bb81);
        assert_eq!(fnv(golden_fixture::PARAMS), 0x4175_1d0e_5872_d988);
        assert!(golden_fixture::DATA.iter().all(|&b| b == 0));
        assert_eq!(golden_fixture::TEXT.len(), 22048);
        assert_eq!(golden_fixture::RUNTIME.len(), 9408);
        assert_eq!(golden_fixture::PARAMS.len(), 296);
    }

    // The reference convert: sequential input 1..16 gives conv outputs
    // 1360/3536/5712/7888 -> all saturate to u8 255; a fractional input
    // exercises the rounding path.
    #[test]
    fn reference_convert_values() {
        let mut input = [0u16; 16];
        for (k, v) in input.iter_mut().enumerate() {
            *v = f32_to_f16_bits_pub((k + 1) as f32);
        }
        assert_eq!(convert_reference(&input), [255, 255, 255, 255]);

        // The truncating cast: conv of all-half input gives
        // 60.0/188.0/316.0/444.0 (exact integers, unchanged); a single
        // 0.75 at position 1 gives 0.75/12.75/24.75/36.75 -> truncated.
        for (k, v) in input.iter_mut().enumerate() {
            *v = f32_to_f16_bits_generic_pub(0.5);
        }
        assert_eq!(convert_reference(&input), [60, 188, 255, 255]);
        for v in input.iter_mut() {
            *v = 0;
        }
        input[1] = f32_to_f16_bits_generic_pub(0.75);
        assert_eq!(convert_reference(&input), [0, 12, 24, 36]);
    }

    // Structural round-trip of the emitted blob.
    #[test]
    fn shave_blob_roundtrip() {
        let blob = build_shave_blob(&ShaveConfig {
            input_name: "result.1",
            output_name: "Conv_0",
        });
        let elf = ElfFile::parse(&blob).unwrap();
        // The shave sections carry VPU_SHF_PROC_SHAVE (the
        // WRITE_COMBINE_SHAVE allocation pool) — the decisive flag found by
        // the hardware bisect.
        assert_eq!(
            elf.find("shave.text").unwrap().shdr.sh_flags,
            SHF_ALLOC | VPU_SHF_PROC_SHAVE
        );
        assert_eq!(
            elf.find("shave.data").unwrap().shdr.sh_flags,
            SHF_ALLOC | SHF_WRITE | VPU_SHF_PROC_SHAVE
        );
        assert_eq!(
            elf.find("shave.params").unwrap().shdr.sh_flags,
            SHF_ALLOC | VPU_SHF_PROC_SHAVE
        );
        assert_eq!(
            elf.find("shave.runtime").unwrap().shdr.sh_flags,
            SHF_ALLOC | VPU_SHF_PROC_SHAVE
        );
        assert_eq!(elf.find("shave.text").unwrap().data.len(), 22048);
        assert_eq!(elf.find("shave.data").unwrap().data.len(), 128);
        assert_eq!(elf.find("shave.params").unwrap().data.len(), 296);
        assert_eq!(elf.find("shave.runtime").unwrap().data.len(), 9408);
        assert_eq!(elf.find("task.shave.range.0.0").unwrap().data.len(), 40);
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            96
        );
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 9 * 224);
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 3 * 224);
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            8 * 24
        );
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 4 * 64);
        assert_eq!(elf.find("program.bootstrap").unwrap().data.len(), 32);
        assert_eq!(
            elf.find("program.mapped_inference").unwrap().data.len(),
            2432
        );
        assert_eq!(elf.find("io.ProfilingOutput.0").unwrap().data.len(), 0); // NOBITS

        // Kernel payload byte-exactness inside the emitted blob.
        assert_eq!(elf.find("shave.text").unwrap().data, golden_fixture::TEXT);
        assert_eq!(
            elf.find("shave.params").unwrap().data,
            golden_fixture::PARAMS
        );
        assert_eq!(
            elf.find("shave.runtime").unwrap().data,
            golden_fixture::RUNTIME
        );
        assert_eq!(
            elf.find("task.shave.range.0.0").unwrap().data,
            golden_fixture::RANGE
        );
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data,
            golden_fixture::INVOCATION
        );

        // Mapped inference counts: the act kernel references are enumerated.
        let mi = elf.find("program.mapped_inference").unwrap();
        let cnt = |off: usize| u64::from_le_bytes(mi.data[off..off + 8].try_into().unwrap());
        assert_eq!((cnt(96), cnt(336), cnt(576), cnt(816)), (9, 3, 2, 0));
        assert_eq!(cnt(1056), 1); // act_kernel_ranges[0].count
        assert_eq!(cnt(1296), 1); // act_kernel_invocations[0].count

        // shv_rt_configs at MI+0x630 (runtime_entry at +8); the hwp
        // workpoint config slot (MI+0x690) is JIT-patched to the profiling
        // buffer (+280).
        assert_eq!(
            u64::from_le_bytes(mi.data[0x638..0x640].try_into().unwrap()),
            SHAVE_RUNTIME_ENTRY
        );
        assert_eq!(mi.data[0x690..0x698], [0u8; 8]); // patched at load

        // MMI: final barrier 7, bootstrap 2, actshv_used + dpu_used.
        let m = &mi.data[1728..];
        assert_eq!(u32::from_le_bytes(m[4..8].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(m[696..700].try_into().unwrap()), 2);
        assert_eq!(m[408], 1); // actshv_used
        assert_eq!(m[409], 1); // dpu_used

        // Work items: wi[3] is SHV (type 2) with the CMX invocation pointer.
        let wi = elf.find("program.workItem").unwrap();
        assert_eq!(
            u64::from_le_bytes(wi.data[3 * 64..3 * 64 + 8].try_into().unwrap()),
            SHAVE_INVOCATION_CMX_ADDR
        );
        assert_eq!(wi.data[3 * 64 + 8], 2); // type = SHV
        assert_eq!(wi.data[3 * 64 + 9], 0); // unit = tile 0
        assert_eq!(wi.data[3 * 64 + 10], 0); // sub_unit = any shave

        // Relocation offsets in .rlt.mappedInference (incl. the two act
        // kernel refs and the shv_rt_configs window base).
        let rlt = elf.find(".rlt.mappedInference").unwrap();
        let relas = elf.relas(rlt);
        let offs: Vec<u64> = relas.iter().map(|r| r.r_offset).collect();
        assert_eq!(
            offs,
            vec![88, 328, 568, 808, 1048, 1288, 1568, 1600, 1712, 1760, 1800, 2080, 2120]
        );

        // The shave params self-relative u32 relocations.
        let rlt_p = elf.find(".rlt.shave.params").unwrap();
        let relas = elf.relas(rlt_p);
        let pairs: Vec<(u64, i64)> = relas.iter().map(|r| (r.r_offset, r.r_addend)).collect();
        assert_eq!(pairs, vec![(0xc, 72), (0x10, 88), (0x30, 120), (0x34, 136)]);

        // DMA barriers: e1 (conv out -> shave in) b4->b5, e2 (result) b6->b7.
        let d01 = elf.find("task.dma.0.1").unwrap();
        assert_eq!(
            u64::from_le_bytes(d01.data[224 + 64..224 + 72].try_into().unwrap()),
            0x20
        ); // e1 produces b5
        assert_eq!(
            u64::from_le_bytes(d01.data[224 + 72..224 + 80].try_into().unwrap()),
            0x10
        ); // e1 consumes b4
        assert_eq!(
            u64::from_le_bytes(d01.data[2 * 224 + 64..2 * 224 + 72].try_into().unwrap()),
            0x80
        ); // e2 produces b7
        assert_eq!(
            u64::from_le_bytes(d01.data[2 * 224 + 72..2 * 224 + 80].try_into().unwrap()),
            0x40
        ); // e2 consumes b6

        // managedBarrier[0] enqueues wi[2] + wi[3].
        let mb = elf.find("program.managedBarrier").unwrap();
        assert_eq!(u32::from_le_bytes(mb.data[12..16].try_into().unwrap()), 2); // work_item_idx
        assert_eq!(u32::from_le_bytes(mb.data[16..20].try_into().unwrap()), 2); // enqueue_count
    }
}
