//! DPU (NCE) compute workload: a blob whose task list contains a
//! VpuDPUInvariant + VpuDPUVariant pair executed by the NCE compute engines —
//! the first real compute on the NPU (every prior blob was a DMA copy).
//!
//! Struct layouts from the DRIVER's vendored firmware headers:
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_api_40xx.h  (VpuDPUInvariant 352 B,
//!     VpuDPUVariant 224 B — static_asserts)
//!   linux-npu-driver/firmware/include/api/vpu_nce_hw_40xx.h    (register blocks:
//!     VpuDPUInvariantRegisters 288 B, VpuDPUVariantRegisters 192 B)
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_common.h    (VpuTaskBarrierDependency 40 B,
//!     VpuTaskSchedulingBarrierConfig 8 B)
//!
//! Every field value below was decoded byte-by-byte from the golden
//! compiler-emitted blob
//!   npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob
//! (sections task.dpu.invariant.0.0 = 2 x 352 B and task.dpu.variant.0.0 =
//! 2 x 224 B) and cross-referenced with the compiler emitters
//! (npu_compiler src/NPU40XX/dialect/NPUReg40XX/ops/dpu.cpp,
//! VPUMI40XX/passes/resolve_WLM_task_locations.cpp,
//! VPUIPDPU/transforms/passes/expand_dpu_config/*). See
//! docs/dpu-golden-decode.md for the full field-by-field analysis.
//!
//! The compute proven by this blob (the golden network, minus its shave
//! Convert tail): a 2x2 convolution, 4 input channels -> 4 output channels,
//! f16 activations and weights — the first conv of the resnet-320-pytorch
//! test model. Weights are the test pattern W[o][i][y][x] = o*16 + i*4 +
//! y*2 + x (0..63), input [1,4,2,2] f16, output [1,4,1,1] f16 (the golden
//! feeds this through a shave f16->u8 Convert; we DMA the f16 result out
//! directly and verify it against a CPU reference conv in this module).

#![allow(dead_code)]

use crate::elf::*;
use crate::workload::{
    build_network_metadata, build_platform_info, build_version_note, DmaDescriptor40xx, TensorRef,
    VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap, VpuWorkItem,
    BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};

// --- CMX address map (vpu_cmx_info_40xx.h + golden-blob field archaeology) ------

/// VPU_VIRTUAL_CMX0_BASE + workspace offset (vpu_cmx_info_40xx.h:43-45;
/// set_cmx_symbol_value.cpp workspaceAddr = CMX_BASE_ADDR + 0x200000).
/// Every activation/weight offset in the DPU register blocks is relative to
/// this base (verified: inv1.act_offset[0] 0x18040 -> 0x40218040 = the
/// activation lines; var1.weight_start 0x18440 -> 0x40218440 = the KG table).
pub const VPU_WORKSPACE_BASE: u64 = 0x4020_0000;
/// Where the firmware expects the DPU invariant list (golden: dma dst of the
/// task.dpu.invariant.0.0 copy; the variants' invariant_ pointers and the
/// >>5-encoded invar_ptr fields both reference it).
pub const DPU_INVARIANT_CMX_ADDR: u64 = 0x4020_6540;
/// Where the variant list lands in CMX (golden: dma dst of the
/// task.dpu.variant.0.0 copy; wi[2].wi_desc_ptr for the DPU work item).
pub const DPU_VARIANT_CMX_ADDR: u64 = 0x4020_ca40;
/// Activation lines: 8 x 32 B, each [4 B real activation | 28 B zero pad]
/// (the NCE Z=16 line format; 2 real f16 channels per line).
pub const ACT_LINES_CMX_ADDR: u64 = VPU_WORKSPACE_BASE + 0x18040;
/// Eltwise (PermuteQuantize/reorder) ODU output, 256 B.
pub const ELTWISE_OUT_CMX_ADDR: u64 = VPU_WORKSPACE_BASE + 0x18140;
/// Conv weight DATA (512 B: the swizzled weights + zero pad).
pub const CONV_WT_DATA_CMX_ADDR: u64 = VPU_WORKSPACE_BASE + 0x18240;
/// Conv weight-table KG descriptors (16 x 16 B).
pub const CONV_WT_KGTAB_CMX_ADDR: u64 = VPU_WORKSPACE_BASE + 0x18440;
/// Conv ODU output (f16 [1,4,1,1], 8 B).
pub const CONV_OUT_CMX_ADDR: u64 = VPU_WORKSPACE_BASE + 0x18080;

/// The eltwise weight-table / tensor_start encoding is (cmx_addr >> 4) &
/// 0xFFFF (dpu.cpp:236-241: ELTWISE weight_start uses R_VPU_LO_21_RSHIFT_4).
pub const ELTWISE_PTR_FIELD: u32 = ((ACT_LINES_CMX_ADDR >> 4) & 0xFFFF) as u32; // 0x1804
/// The conv weight_start encoding is the direct low-21-bit CMX offset
/// (dpu.cpp:228-235, R_VPU_LO_21_SUM).
pub const CONV_WT_START_FIELD: u32 = (CONV_WT_KGTAB_CMX_ADDR & 0x1F_FFFF) as u32; // 0x18440

// --- golden DMA config words (vpu_dma_hw_40xx.h DmaConfigFields bitfields,
//     values decoded from the golden blob's task.dma.* sections) -------------------

/// 1D in-list-ordered copy (golden dma0.0[0..3]): num_dim=0, bursts 15/15,
/// qos 255, ord=1, barrier_en, atp_en, hwp_id_en; no rwf/rws.
pub const DMA_CFG_1D_COPY_GOLDEN: u64 = 0x0001_0000_AFFF_F000;
/// Zero-width memset "tick" that produces barrier 0 (golden dma0.0[6]:
/// memset_en set — the skip-DMA chain head that triggers the DPU work-item
/// enqueue via managedBarrier[0].work_item_idx).
pub const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
/// 2D activation swizzle (golden dma0.0[7]): num_dim=1 + rwf_en (remote
/// width fetch — 32 B source split into 8 x 4 B rows).
pub const DMA_CFG_2D_ACT_SWIZZLE: u64 = 0x0003_0000_BFFF_F001;
/// 2D zero-pad scatter (golden dma0.0[8]): num_dim=1 + rws_en (remote width
/// store — 224 B source split into 8 x 28 B rows).
pub const DMA_CFG_2D_PAD_SCATTER: u64 = 0x0005_0000_BFFF_F001;
/// 1D weight-data copy (golden dma0.0[9]).
pub const DMA_CFG_1D_WT_DATA: u64 = 0x0007_0000_BFFF_F000;
/// 1D KG-table copy (golden dma0.0[10]).
pub const DMA_CFG_1D_KGTAB: u64 = 0x000B_0000_BFFF_F000;
/// 2D eltwise-output reorder (golden dma0.1[0]): 16 B rows gathered at
/// stride 128 into a contiguous 32 B.
pub const DMA_CFG_2D_REORDER: u64 = 0x0009_0000_BFFF_F001;
/// 1D result copy out (golden dma0.1[1] with ord=1).
pub const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;

// --- firmware structs (vpu_nce_hw_40xx.h) ----------------------------------------
//
// The C uses per-field bitfield unions; where a field is a bitfield union we
// keep the raw u32 (named after the union) with the bit layout documented
// and the value pinned to the decoded golden blob.

/// vpu_nce_hw_40xx.h:19-333 — 288 bytes, pack(1), all u32 members.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuDPUInvariantRegisters {
    pub cmx_slice0_low_addr: u32, // 0
    pub cmx_slice1_low_addr: u32, // 4
    pub cmx_slice2_low_addr: u32, // 8
    pub cmx_slice3_low_addr: u32, // 12
    pub cmx_slice_size: u32,      // 16
    pub se_addr: u32,             // 20
    pub sparsity_addr: u32,       // 24
    pub se_size: u32,             // 28
    /// se_z_split:4 | num_ses_in_z_dir:9 | cm_sp_pattern:16 |
    /// npo2_se_z_split_enable:1 | rsvd:1 | addr_format_sel:1
    pub z_config: u32, // 32
    /// mpe_assign:1 | pad_{right,left,bottom,top}_en:4 | kernel_y:4 |
    /// kernel_x:4 | wt_plt_cfg:2 | act_dense:1 | wt_dense:1 | stride_y_en:1 |
    /// stride_y:3 | dynamic_bw_en:1 | dw_wt_sp_ins:1 | layer1_wt_sp_ins:1 |
    /// layer1_cmp_en:1 | pool_opt_en:1 | unused1:3 | sp_se_tbl_segment:1 |
    /// rst_ctxt:1 | unused2:1
    pub kernel_pad_cfg: u32, // 36
    /// tensor_size_x:14 | tensor_size_y:14 | unused:4
    pub tensor_size0: u32, // 40
    /// tensor_size_z:14 | npo2_se_size:9 | tensor_cmp_size:4 |
    /// tensor_cmp_offset:4 | unused:1
    pub tensor_size1: u32, // 44
    pub tensor_start: u32,        // 48
    /// wmode:4 | amode:4 | stride:3 | zm_input:1 | dw_input:1 | cm_input:1 |
    /// workload_operation:2 | pad_value:16 — pad_value doubles as the
    /// encoded invariant pointer (dpu.cpp:187-193,
    /// R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16: (invariant_cmx_addr >> 5) &
    /// 0xFFFF, the preemption workaround #E-97614).
    pub tensor_mode: u32, // 52
    pub elops_sparsity_addr: u32, // 56
    pub elops_se_addr: u32,       // 60
    /// elop_wload:1 | seed_wload:1 | fifo_wr_wload:1 | elop_wload_type:1 |
    /// pool_wt_data:16 | unused1:6 | pool_wt_rd_dis:1 | elop_operation:3 |
    /// repeat_dis:1 | unused2:1
    pub elops_wload: u32, // 64
    pub act_offset: [u32; 4],     // 68..84
    pub base_offset_a: u32,       // 84
    /// base_offset2:9 | base_offset3:9 | dw_opt_offset:6 | dw_opt_en:1 |
    /// dw_3x3s1_opt_dis:1 | wt_dense_opt_en:1 | small_hw_opt_en:1 |
    /// idu_cmx_mux_mode:2 | reserved_0:2
    pub base_offset_b: u32, // 88
    pub wt_offset: u32,           // 92
    /// dtype:3 | wcb_ac_mode:1 | wcb_sp_mode:1 | sp_value:8 | sp_out_en:1 |
    /// cmx_port_muxing_disable:1 | write_sp:1 | write_pt:1 | write_ac:1 |
    /// mode:2 | grid:1 | swizzle_key:3 | wl_bp_on_start_en:1 | nthw:2 |
    /// permutation:3 | wcb_stall_avoidance:1 | wcb_bypass:1
    pub odu_cfg: u32, // 96
    pub odu_be_size: u32,         // 100
    pub odu_be_cnt: u32,          // 104
    pub odu_se_size: u32,         // 108
    /// te_dim_y:13 | te_dim_z:13 | unused:6
    pub te_dim0: u32, // 112
    /// te_dim_x:13 | unused:19
    pub te_dim1: u32, // 116
    pub pt_base: u32,             // 120
    pub sp_base: u32,             // 124
    /// mpe_wtbias:8 | mpe_actbias:8 | mpe_mode:3 | mpe_dense:1 |
    /// mrm_weight_dense:1 | mrm_act_dense:1 | mpe_daz:1 | mpe_ftz:1 | unused:8
    pub mpe_cfg: u32, // 128
    pub mpe_bus_data_sel: u32,    // 132
    /// elop_scale_b:16 | elop_scale_a:16
    pub elop_scale: u32, // 136
    /// ppe_g8_bias_c:9 | ppe_g8_bias_b:9 | ppe_g8_bias_a:9 | unused:5
    pub ppe_cfg: u32, // 140
    pub ppe_bias: u32,            // 144
    /// unused:2 | ppe_scale_shift:6 | unused1:2 | ppe_scale_round:2 |
    /// unused2:4 | ppe_scale_mult:16
    pub ppe_scale: u32, // 148
    /// ppe_scale_override:1 | ppe_fp_scale_override:1 | unused:30
    pub ppe_scale_ctrl: u32, // 152
    /// unused:8 | ppe_prelu_shift:5 | unused1:3 | ppe_prelu_mult:11 | unused2:5
    pub ppe_prelu: u32, // 156
    pub ppe_scale_hclamp: u32,    // 160
    pub ppe_scale_lclamp: u32,    // 164
    /// ppe_mode:2 | ppe_rnd_fd:2 | ppe_rnd_int:2 | ppe_fp16_ftz:1 |
    /// ppe_fp16_clamp:1 | ppe_i32_convert:2 | ppe_sb_dtype:2 |
    /// ppe_mult2_mode:1 | unused:19
    pub ppe_misc: u32, // 168
    pub ppe_fp_bias: u32,         // 172
    pub ppe_fp_scale: u32,        // 176
    pub ppe_fp_prelu: u32,        // 180
    /// ppe_fp_convert:3 | ppe_fp_bypass:1 | ppe_bf16_round:1 |
    /// ppe_fp_prelu_en:1 | unused:26
    pub ppe_fp_cfg: u32, // 184
    /// unused:4 | ac_base:28
    pub odu_ac_base: u32, // 188
    /// hwp_en:1 | hwp_stat_mode:3 | local_timer_en:1 | local_timer_rst:1 |
    /// rsvd:10 | unique_id:16
    pub hwp_ctrl: u32, // 192
    /// mem_addr:27 | rsvd:5
    pub hwp_cmx_mem_addr: u32, // 196
    pub odu_cast: [u32; 3],       // 200..212
    pub tensor2_start: u32,       // 208
    /// ppe_lut_ptr:16 | unused_1:2 | ppe_lut_ptr_force:1 | unused_2:13
    pub ppe_lut_ptr: u32, // 212
    pub nvar_tag: u32,            // 216
    pub pallet: [u32; 8],         // 220..252
    pub se_addr1: u32,            // 252
    pub sparsity_addr1: u32,      // 256
    pub se_addr2: u32,            // 260
    pub sparsity_addr2: u32,      // 264
    pub se_addr3: u32,            // 268
    pub sparsity_addr3: u32,      // 272
    pub se_sp_size1: u32,         // 276
    pub se_sp_size2: u32,         // 280
}

impl Default for VpuDPUInvariantRegisters {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_common.h:155-162 — 40 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskBarrierDependency {
    pub wait_mask_hi: u64,
    pub wait_mask_lo: u64,
    pub post_mask_hi: u64,
    pub post_mask_lo: u64,
    /// deprecated_[2] + pad_[6] — the golden blob carries small non-zero
    /// values here (0x201 / 0x401); cloned verbatim.
    pub deprecated_pad: u64,
}

/// vpu_nnrt_common.h:148-151 — 8 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskSchedulingBarrierConfig {
    pub start_after: u32,
    pub clean_after: u32,
}

/// vpu_nnrt_api_40xx.h:52-61 — 352 bytes (static_assert pins the size).
#[repr(C, packed)]
pub struct VpuDPUInvariant {
    pub registers: VpuDPUInvariantRegisters,            // 0..288
    pub barriers: VpuTaskBarrierDependency,             // 288..328
    pub barriers_sched: VpuTaskSchedulingBarrierConfig, // 328..336
    pub deprecated0: [u8; 8],                           // 336..344
    pub variant_count: u16,                             // 344
    pub cluster: u8,                                    // 346
    pub deprecated1: [u8; 2],                           // 347..349
    pub pad: [u8; 3],                                   // 349..352
}

impl Default for VpuDPUInvariant {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nce_hw_40xx.h:380-539 — 192 bytes, pack(1).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuDPUVariantRegisters {
    /// invar_ptr:16 | var_tag:16 — invar_ptr = (invariant CMX addr >> 5) &
    /// 0xFFFF (dpu.cpp:245-250, R_VPU_16_LSB_21_RSHIFT_5), var_tag must
    /// match the invariant's nvar_tag.
    pub invar_ptr: u32, // 0
    /// workload_size_x:14 | workload_size_y:14 | unused:4
    pub workload_size0: u32, // 4
    /// workload_size_z:14 | pad_count_up:3 | pad_count_left:3 |
    /// pad_count_down:3 | pad_count_right:3 | unused:6
    pub workload_size1: u32, // 8
    /// workload_start_x:14 | workload_start_y:14 | unused:4
    pub workload_start0: u32, // 12
    /// workload_start_z:14 | unused:18
    pub workload_start1: u32, // 16
    /// nthw_ntk:2 | bin_cfg:1 | conv_cond:1 | dense_se:1 | idx_quad:1 |
    /// swizzle_key:3 | idu_mrm_clk_en:1 | odu_clk_en:1 | mpe_clk_en:1 |
    /// ppe_clk_en:1 | odu_stat_en:1 | idu_stat_en:1 | noc_clk_en:1 |
    /// odu_stat_clr_mode:1 | idu_stat_clr_mode:1 | se_only_en:1 |
    /// shave_l2_cache_en:1 | idu_dbg_en:2 | sb_read_en:1 |
    /// tensor2_act_dense:1 | reserved_2:3 | wt_swizzle_key:3 |
    /// wt_swizzle_sel:1 | gif_clk_en:1
    pub offset_addr: u32, // 20
    /// wload_id:16 | rsvd:16
    pub hwp_wload_id: u32, // 24
    /// reserved_0:8 | invar_lut_rd_en:1 | invar_line_cnt_en:1 |
    /// invar_line_cnt_cnt:4 | invar_lptr_force:1 | next_sram_job_valid:1 |
    /// next_sram_job_addr:16 — the DPU chains workloads: var[0].var_cfg
    /// links to var[1]'s CMX slot ((addr >> 5) & 0xFFFF), var[1] terminates
    /// (valid=0).
    pub var_cfg: u32, // 28
    pub cbarrier_lo: u64,      // 32
    pub cbarrier_hi: u64,      // 40
    pub pbarrier_lo: u64,      // 48
    pub pbarrier_hi: u64,      // 56
    pub halo_region: [u8; 96], // 64..160 (6 x halo_region_t, 16 B each)
    /// workload_start_odu:1 | workload_start_idu:1 | workload_prm_sel:1 |
    /// workload_valid:1 | workload_shad_odu:1 | workload_shad_idu:1 |
    /// workload_idu_auto_upd_0:1 | workload_idu_auto_upd_1:1 |
    /// workload_odu_auto_upd:1 | cfg_Reserved_0..2:3 | rst_ctxt_new:1 |
    /// cfg_Reserved_3..4:2 | odu_stat_clr:1 | idu_stat_clr:1 |
    /// cfg_Reserved_5:1 | cfg_Reserved_6:14 — bits 16..31 double as the
    /// encoded own-variant pointer (dpu.cpp:253-258,
    /// R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM: (own CMX addr >> 5) & 0xFFFF).
    pub dpu_cfg: u32, // 160
    /// te_beg_y:13 | te_beg_z:13 | unused:6
    pub te_beg0: u32, // 164
    /// te_beg_x:13 | unused:19
    pub te_beg1: u32, // 168
    /// te_end_y:13 | te_end_z:13 | unused:6
    pub te_end0: u32, // 172
    /// te_end_x:13 | unused:19
    pub te_end1: u32, // 176
    pub weight_size: u32,      // 180 (4-byte units: KG data extent)
    pub weight_num: u32,       // 184 (KG descriptor count)
    pub weight_start: u32,     // 188 (KG table CMX offset, see CONV_WT_START_FIELD)
}

impl Default for VpuDPUVariantRegisters {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_api_40xx.h:68-74 — 224 bytes (static_assert pins the size).
#[repr(C, packed)]
pub struct VpuDPUVariant {
    pub registers: VpuDPUVariantRegisters, // 0..192
    /// VpuPtr<VpuDPUInvariant>: the invariant's DDR-side CMX copy address
    /// (golden: 0x40206540 / 0x402066a0 = DPU_INVARIANT_CMX_ADDR + 352*i).
    pub invariant_: u64, // 192
    pub invariant_index: u32,              // 200
    pub deprecated: [u8; 13],              // 204..217
    pub pad: [u8; 7],                      // 217..224
}

impl Default for VpuDPUVariant {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

// --- the golden DPU task pair ------------------------------------------------------
//
// invariant[0]/variant[0] = the compiler-inserted ELTWISE "PermuteQuantize /
// reorder_in" pass: reads the user activation lines (Z-swizzled, 2 real
// channels per 32-B line, Z padded to 16) and rewrites them in the conv's
// expected layout. invariant[1]/variant[1] = the real 2x2 convolution
// (kernel_y=kernel_x=2, act/wt dense, Z=16 padded channels, fp16 ODU output).

/// The eltwise invariant (golden task.dpu.invariant.0.0[0], field-by-field).
pub(crate) fn eltwise_invariant() -> VpuDPUInvariant {
    let mut r = VpuDPUInvariantRegisters::default();
    // cmx_slice*_low_addr: the per-slice CMX bases (slice 0 of each tile).
    r.cmx_slice0_low_addr = 0x0400_0000;
    r.cmx_slice1_low_addr = 0x0400_0000;
    r.cmx_slice2_low_addr = 0x0400_0000;
    r.cmx_slice3_low_addr = 0x0400_0000;
    r.cmx_slice_size = 0x0001_8000;
    // z_config: addr_format_sel=1 (vpu_cmx_info_40xx.h address format).
    r.z_config = 0x8000_0000;
    // kernel 1x1, act_dense + wt_dense, dynamic_bw_en, rst_ctxt.
    r.kernel_pad_cfg = 0x4021_8220;
    // input tensor (X=2, Y=4, Z=16): the 8 activation lines.
    r.tensor_size0 = 0x0001_0002; // x=2, y=4
    r.tensor_size1 = 0x0000_0010; // z=16
                                  // tensor_start: the act lines, >>4-encoded (0x40218040 >> 4 = 0x1804).
    r.tensor_start = ELTWISE_PTR_FIELD;
    // tensor_mode: zm_input=1 + pad_value = the encoded invariant pointer
    // ((0x40206540 >> 5) & 0xFFFF = 0x32a).
    r.tensor_mode = 0x032a_0800;
    // elop_wload=1: this is an ELTWISE workload.
    r.elops_wload = 0x1;
    // operand offsets: B-side operands at the act lines (>>4-encoded).
    r.act_offset[1] = 0x0001_8040;
    r.act_offset[2] = 0x0001_8040;
    r.act_offset[3] = 0x0001_8040;
    r.base_offset_a = 0x200;
    // odu: dtype=4 (FP16 out), write_ac, mode=1, nthw=2, permutation=2.
    r.odu_cfg = 0x1406_0004;
    // tensor-executor window: y=3, z=15 / x=1 (inclusive ends).
    r.te_dim0 = 0x0001_e003;
    r.te_dim1 = 0x0000_0001;
    // eltwise scales: a=b=1.0.
    r.elop_scale = 0x0001_0001;
    // PPE: identity integer scale, fp scale override, prelu mult=1.
    r.ppe_scale = 0x0001_0000;
    r.ppe_scale_ctrl = 0x3;
    r.ppe_prelu = 0x0001_0000;
    r.ppe_scale_hclamp = 0x7fff_ffff;
    r.ppe_scale_lclamp = 0x8000_0000;
    r.ppe_misc = 0x80;
    r.ppe_fp_scale = 0x3f00_0000;
    r.ppe_fp_cfg = 0x1;
    // ODU accumulator output at 0x40218140 (>>4-irrelevant: direct offset).
    r.odu_ac_base = 0x0001_8140;
    r.hwp_ctrl = 0x7; // hwp_en + stat_mode 3 (golden profiling config)
    r.hwp_cmx_mem_addr = 0x0200_0c00;
    r.nvar_tag = 0x1;

    let mut inv = VpuDPUInvariant::default();
    inv.registers = r;
    // barriers: wait on b1 (pads written), post b3 (eltwise done).
    inv.barriers.wait_mask_lo = 0x2;
    inv.barriers.post_mask_lo = 0x8;
    inv.barriers.deprecated_pad = 0x201;
    inv.variant_count = 1;
    inv
}

/// The conv invariant (golden task.dpu.invariant.0.0[1], field-by-field).
pub(crate) fn conv_invariant() -> VpuDPUInvariant {
    let mut r = VpuDPUInvariantRegisters::default();
    r.cmx_slice0_low_addr = 0x0400_0000;
    r.cmx_slice1_low_addr = 0x0400_0000;
    r.cmx_slice2_low_addr = 0x0400_0000;
    r.cmx_slice3_low_addr = 0x0400_0000;
    r.cmx_slice_size = 0x0001_8000;
    // z_config: addr_format_sel=1, cm_sp_pattern=30.
    r.z_config = 0x8001_e000;
    // kernel 2x2 (the real convolution), layer1 compare, dense act+wt.
    r.kernel_pad_cfg = 0x41a1_8440;
    // input tensor (X=2, Y=2, Z=16).
    r.tensor_size0 = 0x0000_8002; // x=2, y=2
    r.tensor_size1 = 0x0000_0010; // z=16
                                  // tensor_mode pad_value = encoded invariant pointer (0x402066a0 >> 5).
    r.tensor_mode = 0x0335_0800;
    // activation from the reordered eltwise output at the act lines.
    r.act_offset[0] = 0x0001_8040;
    r.act_offset[1] = 0x0001_8040;
    r.act_offset[2] = 0x0001_8040;
    r.act_offset[3] = 0x0001_8040;
    r.base_offset_a = 0x200;
    // weight-table base: KG data offsets are relative to 0x40218000.
    r.wt_offset = 0x0001_8000;
    // odu: dtype=4 (FP16 out), write_ac, nthw=3.
    r.odu_cfg = 0x0602_0004;
    r.te_dim0 = 0x0001_e000; // y=0, z=15
    r.ppe_scale = 0x0001_0000;
    r.ppe_scale_ctrl = 0x1;
    r.ppe_prelu = 0x0001_0000;
    r.ppe_scale_hclamp = 0x7fff_ffff;
    r.ppe_scale_lclamp = 0x8000_0000;
    r.ppe_misc = 0x80;
    r.ppe_fp_cfg = 0x1;
    // ODU accumulator output at 0x40218080 (f16 [1,4,1,1]).
    r.odu_ac_base = 0x0001_8080;
    r.hwp_ctrl = 0x7;
    r.hwp_cmx_mem_addr = 0x0200_0c00;
    r.nvar_tag = 0x2;

    let mut inv = VpuDPUInvariant::default();
    inv.registers = r;
    // barriers: wait on b2 (weights + act ready), post b4 (conv done).
    inv.barriers.wait_mask_lo = 0x4;
    inv.barriers.post_mask_lo = 0x10;
    inv.barriers.deprecated_pad = 0x401;
    inv.variant_count = 1;
    inv
}

/// The eltwise variant (golden task.dpu.variant.0.0[0], field-by-field).
pub(crate) fn eltwise_variant() -> VpuDPUVariant {
    let mut r = VpuDPUVariantRegisters::default();
    // invar_ptr=(0x40206540>>5)&0xFFFF=0x32a, var_tag=1 (matches nvar_tag).
    r.invar_ptr = 0x0001_032a;
    r.workload_size0 = 0x0001_0002; // x=2, y=4
    r.workload_size1 = 0x0000_0010; // z=16
                                    // offset_addr: dense_se, odu/idu stat enable, wt_swizzle_sel.
    r.offset_addr = 0x4000_6010;
    // var_cfg: links to var[1]'s CMX slot ((0x4020cb20 >> 5) & 0x7FF? no —
    // next_sram_job_addr = (addr >> 5) & 0xFFFF = 0x659) with valid=1.
    r.var_cfg = 0x0659_c000;
    // consumes b1, produces b3.
    r.cbarrier_lo = 0x2;
    r.pbarrier_lo = 0x8;
    // dpu_cfg: start_odu+start_idu+idu_auto_upd_0, bits 16..31 = own
    // encoded variant pointer ((0x4020ca40 >> 5) & 0xFFFF = 0x652).
    r.dpu_cfg = 0x0652_0043;
    r.te_end0 = 0x0001_e003; // y=3, z=15
    r.te_end1 = 0x0000_0001; // x=1
    r.weight_size = 0x80; // 512 B in 4-byte units
    r.weight_num = 0x10;
    // eltwise weight table: the act lines, >>4-encoded (0x1804).
    r.weight_start = ELTWISE_PTR_FIELD;

    let mut v = VpuDPUVariant::default();
    v.registers = r;
    v.invariant_ = DPU_INVARIANT_CMX_ADDR;
    v.invariant_index = 0;
    v
}

/// The conv variant (golden task.dpu.variant.0.0[1], field-by-field).
pub(crate) fn conv_variant() -> VpuDPUVariant {
    let mut r = VpuDPUVariantRegisters::default();
    // invar_ptr=(0x402066a0>>5)&0xFFFF=0x335, var_tag=2.
    r.invar_ptr = 0x0002_0335;
    r.workload_size0 = 0x0000_8002; // x=2, y=2
    r.workload_size1 = 0x0000_0010; // z=16
                                    // nthw_ntk=3 (IDU_NTHW_NTK_16_4), dense_se, stat enables.
    r.offset_addr = 0x4000_6013;
    r.hwp_wload_id = 0x1;
    // var_cfg: end of the workload chain (next_sram_job_valid=0).
    r.var_cfg = 0x0000_4000;
    // consumes b2, produces b4.
    r.cbarrier_lo = 0x4;
    r.pbarrier_lo = 0x10;
    // own encoded variant pointer ((0x4020cb20 >> 5) & 0xFFFF = 0x658).
    r.dpu_cfg = 0x0658_4043;
    r.te_end0 = 0x0001_e000; // y=0, z=15
    r.weight_size = 0x40; // 256 B in 4-byte units
    r.weight_num = 0x10;
    // KG table at 0x40218440 (direct low-21-bit CMX offset).
    r.weight_start = CONV_WT_START_FIELD;

    let mut v = VpuDPUVariant::default();
    v.registers = r;
    v.invariant_ = DPU_INVARIANT_CMX_ADDR + 352;
    v.invariant_index = 1;
    v
}

// --- the network constant data (buffer.Constant.0.constant, 1024 B) ---------------
//
// Layout decoded from the golden blob's constant section:
//   +0x000: 224 B of zeros — the Z-pad halves of the 8 activation lines
//           (28 B per line, DMA-scattered at act_line+4).
//   +0x100: 256 B — the conv weight-table KG descriptors, 16 x 16 B:
//           {u32 data_offset (from 0x40218000); u32 sparsity 0x00ffffff;
//            f32 scale 1.0; u32 0}. KG k covers output channel k and points
//            at 0x40218240 + 32*k (KG[0..3] hold the real weights; the
//            padded output channels 4..15 read the zero tail).
//   +0x200: 512 B — the conv weight DATA: 64 f16 weights in NCE order
//           [o][2y+x][i] (position p = 16*o + 4*(2y+x) + i holds
//           W[o][i][y][x]), zero-padded to 512 B.
//   +0x400: scratch (the b0-tick DMA's src/dst point here; zero-width).

/// W[o][i][y][x] = o*16 + i*4 + y*2 + x — the golden network's conv weights.
pub fn conv_weight(o: usize, i: usize, y: usize, x: usize) -> u16 {
    debug_assert!(o < 4 && i < 4 && y < 2 && x < 2);
    (o * 16 + i * 4 + y * 2 + x) as u16
}

/// Public f32 -> f16 bits helper for the exec path (integer-exact values).
pub fn f32_to_f16_bits_pub(v: f32) -> u16 {
    f32_to_f16_bits(v)
}

/// Public generic f32 -> f16 bits (round to nearest even).
pub fn f32_to_f16_bits_generic_pub(v: f32) -> u16 {
    f32_to_f16_bits_generic(v)
}

/// Builds the 1024-B constant section (see the layout comment above).
pub(crate) fn build_constant_data() -> Vec<u8> {
    let mut c = vec![0u8; 1024];
    // KG table at +0x100.
    for k in 0..16u32 {
        let off = 0x100 + 16 * k as usize;
        let data_offset: u32 = 0x240 + 0x20 * k; // -> 0x40218240 + 32*k
        c[off..off + 4].copy_from_slice(&data_offset.to_le_bytes());
        c[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
        c[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
        c[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
    }
    // Weight data at +0x200: position p = 16*o + 4*(2y+x) + i holds
    // W[o][i][y][x] as f16.
    for o in 0..4usize {
        for y in 0..2usize {
            for x in 0..2usize {
                for i in 0..4usize {
                    let p = 16 * o + 4 * (2 * y + x) + i;
                    let w = conv_weight(o, i, y, x) as f32;
                    let bits = f32_to_f16_bits(w);
                    c[0x200 + 2 * p..0x200 + 2 * p + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }
    c
}

/// f32 -> f16 bits (round to nearest even), for the constant weights and the
/// reference: the values we emit are small integers, exactly representable.
pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
    // The weights are integers in 0..=63 — exact in f16.
    debug_assert!(v >= 0.0 && v <= 63.0 && v.fract() == 0.0);
    let m = v as u32; // mantissa+exponent for 0..=63: 2^5 <= 64
    if m == 0 {
        return 0;
    }
    let e = (32 - m.leading_zeros()) as i32 - 1; // exponent
    let mant = ((m as u32) << (10 - e)) & 0x3ff; // top 10 bits after the implicit 1
    (((e + 15) as u16) << 10) | mant as u16
}

/// f16 bits -> f32 (exact).
pub fn f16_bits_to_f32_pub(h: u16) -> f32 {
    f16_bits_to_f32(h)
}

pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        // subnormal: value = mant * 2^-24 exactly (mant fits 10 bits and
        // 2^-24 is a power of two, so the f32 product is exact). Found by
        // the MNIST trunk gate (stage11-poolconv): the old normalize-
        // and-rebuild path added an implicit leading 1, mis-decoding e.g.
        // 0x80BF as -0.0933 instead of -1.138e-05.
        let v = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return f32::from_bits(v.to_bits() | (sign << 31));
    }
    if exp == 31 {
        // inf patterns decode to inf (0x7C00/0xFC00); only nonzero
        // mantissas are NaN — the layer's causal mask carries f16
        // -inf sentinels through this path
        if mant == 0 {
            return if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return f32::NAN;
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

/// CPU reference of the golden network's compute: the 2x2 conv
/// out[o] = sum_{i,y,x} W[o][i][y][x] * in[i][y][x], f32 accumulation
/// (the NCE MPE accumulates in higher precision and the PPE converts once
/// at the output), input NCHW f16 bits, output f16 bits.
pub fn conv_reference(input_f16_bits: &[u16; 16]) -> [u16; 4] {
    let mut out = [0u16; 4];
    for o in 0..4usize {
        let mut acc = 0.0f32;
        for i in 0..4usize {
            for y in 0..2usize {
                for x in 0..2usize {
                    let w = conv_weight(o, i, y, x) as f32;
                    let v = f16_bits_to_f32(input_f16_bits[i * 4 + y * 2 + x]);
                    acc += w * v;
                }
            }
        }
        out[o] = f32_to_f16_bits_generic(acc);
    }
    out
}

/// Generic f32 -> f16 bits with round-to-nearest-even (used by the reference
/// for arbitrary accumulator values).
fn f32_to_f16_bits_generic(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 31) & 1) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        return (sign << 15) | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127;
    if e > 15 {
        return (sign << 15) | 0x7c00; // overflow -> inf
    }
    if e >= -14 {
        // normal
        let half = 0x1000u32; // half of the f32 mantissa drop (13 bits)
        let mut m = mant;
        let mut e2 = e;
        let round = (m & half) != 0 && ((m & (half - 1)) != 0 || (m & (half << 1)) != 0);
        m >>= 13;
        if round {
            m += 1;
        }
        if m == 0x400 {
            m = 0;
            e2 += 1;
            if e2 > 15 {
                return (sign << 15) | 0x7c00;
            }
        }
        return (sign << 15) | (((e2 + 15) as u16) << 10) | (m as u16);
    }
    // subnormal: the f16 value is units of 2^-24; units = s * 2^(e+1)
    // where s = the 24-bit f32 significand (found by the MNIST trunk
    // gate, stage11-poolconv: the old path shifted one bit too many,
    // halving every subnormal result — e.g. -2.2847e-05 -> 0x80BF
    // instead of the RNE-correct 0x817F).
    if e < -25 {
        return sign << 15; // underflow to zero (with sign)
    }
    let shift = (-e - 1) as u32; // 14..=24 for e in -15..=-25
    let s = (mant | 0x80_0000) as u64; // the 24-bit significand
                                       // units = RNE(s / 2^shift); shift <= 24 and s < 2^24, so exact long
                                       // division with a tie-to-even decision.
    let div = 1u64 << shift;
    let q = s / div;
    let r = s % div;
    let half = div / 2;
    let mut units = q;
    if r > half || (r == half && (q & 1) == 1) {
        units += 1;
    }
    (sign << 15) | units as u16
}

// --- the DPU blob --------------------------------------------------------------------

pub struct DpuConfig {
    pub input_name: &'static str,
    pub output_name: &'static str,
}

pub const DPU_INPUT_BYTES: usize = 32; // [1,4,2,2] f16
pub const DPU_OUTPUT_BYTES: usize = 8; // [1,4,1,1] f16

/// Emits the DPU compute workload blob: the golden conv network's DPU
/// subgraph (eltwise reorder + 2x2 conv), minus the shave Convert tail —
/// the f16 conv result is DMA'd to the user output directly.
///
/// Task graph (virtual barrier ids; identity real-id map):
///   list 0.0 (DDR DMA engine, wi[0]):
///     d0: invariants section  -> CMX 0x40206540 (704 B)
///     d1: variants section    -> CMX 0x4020ca40 (448 B)
///     d2: zero-width tick, PRODUCES b0 (triggers the DPU work-item enqueue
///         via managedBarrier[0].work_item_idx = 2)
///     d3: user input (32 B)   -> 8 x 4 B act lines @ 0x40218040 (CONSUMES b0)
///     d4: 224 B zeros         -> 8 x 28 B pad halves @ 0x40218044 (PRODUCES b1)
///     d5: weight data (512 B) -> 0x40218240
///     d6: KG table (256 B)    -> 0x40218440 (PRODUCES b2)
///   DPU work item wi[2] (variant list at 0x4020ca40):
///     var0 eltwise: CONSUMES b1, PRODUCES b3
///     var1 conv:    CONSUMES b2, PRODUCES b4
///   list 0.1 (CMX DMA engine, wi[1]):
///     e0: 2 x 16 B @ stride 128 from the eltwise ODU output 0x40218140
///         -> conv act lines 0x40218040 (CONSUMES b3, PRODUCES b2)
///     e1: conv output (8 B) @ 0x40218080 -> user output
///         (CONSUMES b4, PRODUCES b5 = final barrier)
pub fn build_dpu_blob(cfg: &DpuConfig) -> Vec<u8> {
    // --- task sections ---------------------------------------------------------
    let invariants = [eltwise_invariant(), conv_invariant()];
    let variants = [eltwise_variant(), conv_variant()];
    let invariant_bytes =
        unsafe { std::slice::from_raw_parts(invariants.as_ptr() as *const u8, 704) }.to_vec();
    let variant_bytes =
        unsafe { std::slice::from_raw_parts(variants.as_ptr() as *const u8, 448) }.to_vec();

    let constant_bytes = build_constant_data();

    // DMA list 0.0 (7 x 224 B). Link words are patched by relocations
    // (addend = byte offset of the next descriptor in the same section).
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
            // DmaBarrierCfg: prod_mask_lower, cons_mask_lower, prod_mask_upper,
            // cons_mask_upper (vpu_dma_hw_40xx.h:213-223).
            barrier: [prod, cons, 0, 0],
            dim_size_1_src: d1.0,
            dim_size_1_dst: d1.1,
            stride_src_1: st1.0,
            stride_dst_1: st1.1,
            ..Default::default()
        }
    };
    // src words are 0 in the file and patched by relocations (section symbols
    // for the constant/weight copies, JIT user-input symbols for d3); the
    // CMX-source list 0.1 carries raw CMX addresses instead.
    let dma00 = [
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
        ), // d0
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
        ), // d1
        mk(DMA_CFG_B0_TICK, 0, 0, 0, 0, 1, 0, (0, 0), (0, 0)), // d2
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
        ), // d3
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
        ), // d4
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
        ), // d5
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
        ), // d6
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
            DMA_CFG_1D_RESULT,
            8,
            8,
            CONV_OUT_CMX_ADDR,
            0,
            0x20,
            0x10,
            (0, 0),
            (0, 0),
        ), // e1
    ];
    let mut dma00_bytes = Vec::new();
    for d in &dma00 {
        dma00_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(d as *const _ as *const u8, 192)
        });
        // VpuDmaTask: descriptor (192) + barriers_sched (8) + pad (24).
        dma00_bytes.extend_from_slice(&[0u8; 32]);
    }
    let mut dma01_bytes = Vec::new();
    for d in &dma01 {
        dma01_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(d as *const _ as *const u8, 192)
        });
        dma01_bytes.extend_from_slice(&[0u8; 32]);
    }

    // Managed barriers (VpuTaskBarrierMap per virtual id; identity real map).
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
        bm(1, 1, 0, 2, 1), // b0: tick -> input DMA; enqueue the DPU work item wi[2]
        bm(1, 1, 1, 0, 0), // b1: pads -> eltwise
        bm(2, 1, 2, 0, 0), // b2: KG table + eltwise-out reorder -> conv
        bm(1, 1, 3, 0, 0), // b3: eltwise -> reorder DMA
        bm(1, 1, 4, 0, 0), // b4: conv -> result DMA
        bm(1, 0, 5, 0, 0), // b5: result DMA -> final barrier (terminal)
    ];
    let mut mb_bytes = Vec::new();
    for b in &managed_barriers {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // Work items: wi[0] DMA/DDR, wi[1] DMA/CMX, wi[2] DPU (CMX variant list).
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
    ];
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }

    // Initial barriers: the virtual ids programmed at inference start.
    let initial_barriers: Vec<u8> = [0u32, 1, 2, 3, 4, 5]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();

    let nnrt_config = VpuNNRTConfig::default();
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();

    // Mapped inference + managed mapped inference (same WLM layout as the
    // one-DMA blob; golden task-list counts).
    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = 5;
    mmi.work_items.count = 3;
    mmi.task_configs.count = 6;
    mmi.initial_barriers.count = 6;
    mmi.nnrt_config.count = 1;
    mmi.dpu_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0; // LEGACY
    mmi.bootstrap_workitems_count = 2; // wi[0], wi[1]

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = 7;
    mi.dma_tasks_cmx[0].count = 2;
    mi.invariants[0].count = 2;
    // Golden quirk: the variant list is NOT enumerated in the mapped
    // inference (count 0) — the DPU finds it through the work item's CMX
    // descriptor pointer.
    mi.variants[0].count = 0;
    mi.media_tasks.count = 1; // golden: count 1 with a null address
    mi.barrier_configs.count = 0; // golden: barrier configs via MMI.task_configs
    mi.managed_inference.count = 1;
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // Metadata: input [1,4,2,2] f16, output [1,4,1,1] f16.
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
        t.strides = [8, 2, 2, 2, 0, 0, 0, 0, 0];
        t.strides_size = 4;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let n = cfg.output_name.len().min(255);
        t.name[..n].copy_from_slice(&cfg.output_name.as_bytes()[..n]);
        t
    };
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-dpu-conv");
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

    // Task/data sections (golden section flags: DPU task sections carry
    // VPU_SHF_PROC_DMA, DMA task sections WRITE|ALLOC|EXECINSTR|PROC_DMA).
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
    //   1 constant, 2 dma00, 3 dma01, 4 invariant, 5 variant, 6 entry
    //   (MappedInference), 7 managed inference (@1728), 8 managedBarrier,
    //   9 workItems, 10 bootstrap, 11 nnrtConfig.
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
    writer.symbol_section_set_info(symtab, 12);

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
        DPU_INPUT_BYTES as u64,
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
        DPU_OUTPUT_BYTES as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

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

    // .rlt.mappedInference — every TaskReference.address in the MI + MMI.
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
        (1568, s_mb),     // MI.barrier_configs.address
        (1712, s_mmi),    // MI.managed_inference.address
        (1760, s_wi),     // MMI.work_items.address
        (1800, s_mb),     // MMI.task_configs.address
        (2080, s_ib),     // MMI.initial_barriers.address
        (2120, s_nc),     // MMI.nnrt_config.address
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }

    // .rlt.workItems — the two DMA work items' descriptor pointers.
    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0); // wi[0] -> list 0.0
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0); // wi[1] -> list 0.1

    // .rlt.task.dma.0.0 — link chain + section-relative sources.
    let rlt_d00 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.0",
        SHF_INFO_LINK,
        dma00_sec,
        symtab,
    );
    // Link chain (golden: each descriptor's link_address <- the next
    // descriptor's offset; the last stays 0 = terminate).
    for i in 0..6u64 {
        add_reloc(&mut writer, rlt_d00, i * 224, s_dma00, (i + 1) * 224);
    }
    // Sources: d0 <- invariants, d1 <- variants, d2 (tick) src+dst <- the
    // constant scratch tail, d3 <- user input (JIT), d4 <- zeros, d5 <-
    // weights, d6 <- KG table.
    add_reloc(&mut writer, rlt_d00, 0 * 224 + 40, s_inv, 0);
    add_reloc(&mut writer, rlt_d00, 1 * 224 + 40, s_var, 0);
    add_reloc(&mut writer, rlt_d00, 2 * 224 + 40, s_const, 0x400);
    add_reloc(&mut writer, rlt_d00, 2 * 224 + 48, s_const, 0x400);
    add_reloc(&mut writer, rlt_d00, 4 * 224 + 40, s_const, 0x0);
    add_reloc(&mut writer, rlt_d00, 5 * 224 + 40, s_const, 0x200);
    add_reloc(&mut writer, rlt_d00, 6 * 224 + 40, s_const, 0x100);

    // .rlt.task.dma.0.1 — link chain + the result DMA's destination.
    let rlt_d01 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.1",
        SHF_INFO_LINK,
        dma01_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_d01, 0, s_dma01, 224);

    // .rlt.inputs / .rlt.outputs — user IO (JIT).
    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(&mut writer, rlt_in, 3 * 224 + 40, s_in, 0); // d3.src <- user input
    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    add_reloc(&mut writer, rlt_out, 1 * 224 + 48, s_out, 0); // e1.dst <- user output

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    // Size pins against the C static_asserts.
    #[test]
    fn dpu_struct_sizes() {
        assert_eq!(size_of::<VpuDPUInvariantRegisters>(), 288);
        assert_eq!(size_of::<VpuDPUVariantRegisters>(), 192);
        assert_eq!(size_of::<VpuTaskBarrierDependency>(), 40);
        assert_eq!(size_of::<VpuTaskSchedulingBarrierConfig>(), 8);
        assert_eq!(size_of::<VpuDPUInvariant>(), 352);
        assert_eq!(size_of::<VpuDPUVariant>(), 224);
    }

    // Field-offset sentinels: the relocation/encoding math depends on these.
    #[test]
    fn dpu_struct_field_offsets() {
        let mut v = VpuDPUVariant::default();
        v.invariant_ = 0x4020_6540;
        v.registers.weight_start = 0x1844;
        v.registers.cbarrier_lo = 0x1122_3344_5566_7788;
        let bytes = unsafe { std::slice::from_raw_parts(&v as *const _ as *const u8, 224) };
        let find = |needle: u64| -> usize {
            bytes
                .windows(8)
                .position(|w| w == needle.to_le_bytes())
                .expect("sentinel")
        };
        assert_eq!(find(0x4020_6540), 192); // invariant_
        assert_eq!(find(0x1122_3344_5566_7788), 32); // cbarrier_lo
                                                     // weight_start is a u32 inside the registers at offset 188.
        assert_eq!(
            u32::from_le_bytes(bytes[188..192].try_into().unwrap()),
            0x1844
        );

        let mut i = VpuDPUInvariant::default();
        i.barriers.wait_mask_lo = 0xaaaa_bbbb_cccc_dddd;
        i.registers.odu_ac_base = 0x1814;
        let bytes = unsafe { std::slice::from_raw_parts(&i as *const _ as *const u8, 352) };
        let off = bytes
            .windows(8)
            .position(|w| w == 0xaaaa_bbbb_cccc_ddddu64.to_le_bytes())
            .expect("sentinel");
        assert_eq!(off, 296); // barriers.wait_mask_lo (288 + 8)
        assert_eq!(
            u32::from_le_bytes(bytes[188..192].try_into().unwrap()),
            0x1814
        );
        // variant_count at 344.
        i.variant_count = 0xbeef;
        let bytes = unsafe { std::slice::from_raw_parts(&i as *const _ as *const u8, 352) };
        assert_eq!(
            u16::from_le_bytes(bytes[344..346].try_into().unwrap()),
            0xbeef
        );
    }

    // Byte-exact pin of the DPU task pair against the golden blob's
    // task.dpu.invariant.0.0 / task.dpu.variant.0.0 sections (the golden
    // fixture hex was extracted from
    // npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob).
    #[test]
    fn dpu_task_pair_matches_golden() {
        let invariants = [eltwise_invariant(), conv_invariant()];
        let variants = [eltwise_variant(), conv_variant()];
        let inv = unsafe { std::slice::from_raw_parts(invariants.as_ptr() as *const u8, 704) };
        let var = unsafe { std::slice::from_raw_parts(variants.as_ptr() as *const u8, 448) };
        assert_eq!(inv, golden_fixture::INVARIANT);
        assert_eq!(var, golden_fixture::VARIANT);
    }

    // The constant data must reproduce the golden weight table.
    #[test]
    fn constant_data_weights() {
        let c = build_constant_data();
        // KG[0] descriptor: offset 0x240, sparsity 0x00ffffff, scale 1.0.
        assert_eq!(
            u32::from_le_bytes(c[0x100..0x104].try_into().unwrap()),
            0x240
        );
        assert_eq!(
            u32::from_le_bytes(c[0x104..0x108].try_into().unwrap()),
            0x00ff_ffff
        );
        assert_eq!(f32::from_le_bytes(c[0x108..0x10c].try_into().unwrap()), 1.0);
        // KG[15] at 0x240.
        assert_eq!(
            u32::from_le_bytes(c[0x100 + 15 * 16..0x100 + 15 * 16 + 4].try_into().unwrap()),
            0x420
        );
        // Weight data position 0..16 = [0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15].
        let expect = [0u16, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
        for (p, e) in expect.iter().enumerate() {
            let bits = u16::from_le_bytes(c[0x200 + 2 * p..0x200 + 2 * p + 2].try_into().unwrap());
            assert_eq!(bits, f32_to_f16_bits(*e as f32), "weight at {p}");
        }
        // The zero pad tail.
        assert!(c[0x200 + 128..0x400].iter().all(|&b| b == 0));
        assert!(c[0..0x100].iter().all(|&b| b == 0));
    }

    // The reference conv: input values 1..16 (NCHW) give
    // out[o] = 2176*o + 1360 (exact f16-representable integers).
    #[test]
    fn reference_conv_values() {
        let mut input = [0u16; 16];
        for (k, v) in input.iter_mut().enumerate() {
            *v = f32_to_f16_bits((k + 1) as f32);
        }
        let out = conv_reference(&input);
        let expect = [1360f32, 3536.0, 5712.0, 7888.0];
        for o in 0..4 {
            assert_eq!(f16_bits_to_f32(out[o]), expect[o], "out[{o}]");
        }
    }

    // Structural round-trip of the emitted blob.
    #[test]
    fn dpu_blob_roundtrip() {
        let blob = build_dpu_blob(&DpuConfig {
            input_name: "result.1",
            output_name: "Conv_0",
        });
        let elf = ElfFile::parse(&blob).unwrap();
        assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 704);
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 448);
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 7 * 224);
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 2 * 224);
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            6 * 24
        );
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 3 * 64);
        assert_eq!(elf.find("program.bootstrap").unwrap().data.len(), 24);
        assert_eq!(
            elf.find("buffer.Constant.0.constant").unwrap().data.len(),
            1024
        );
        assert_eq!(
            elf.find("program.mapped_inference").unwrap().data.len(),
            2432
        );

        // Mapped inference counts.
        let mi = elf.find("program.mapped_inference").unwrap();
        let ddr = u64::from_le_bytes(mi.data[88..96].try_into().unwrap());
        let cmx = u64::from_le_bytes(mi.data[328..336].try_into().unwrap());
        let inv = u64::from_le_bytes(mi.data[568..576].try_into().unwrap());
        let var = u64::from_le_bytes(mi.data[808..816].try_into().unwrap());
        let ddr_c = u64::from_le_bytes(mi.data[96..104].try_into().unwrap());
        let cmx_c = u64::from_le_bytes(mi.data[336..344].try_into().unwrap());
        let inv_c = u64::from_le_bytes(mi.data[576..584].try_into().unwrap());
        let var_c = u64::from_le_bytes(mi.data[816..824].try_into().unwrap());
        assert!((ddr == 0) && (cmx == 0) && (inv == 0) && (var == 0)); // patched at load
        assert_eq!((ddr_c, cmx_c, inv_c, var_c), (7, 2, 2, 0));

        // MMI: final barrier 5, bootstrap 2, dpu_used.
        let m = &mi.data[1728..];
        assert_eq!(u32::from_le_bytes(m[4..8].try_into().unwrap()), 5);
        assert_eq!(u32::from_le_bytes(m[696..700].try_into().unwrap()), 2);
        assert_eq!(m[409], 1); // dpu_used

        // Work item 2: the DPU with the CMX variant-list pointer.
        let wi = elf.find("program.workItem").unwrap();
        assert_eq!(
            u64::from_le_bytes(wi.data[128..136].try_into().unwrap()),
            DPU_VARIANT_CMX_ADDR
        );
        assert_eq!(wi.data[136], 0); // type = DPU

        // Relocation offsets in .rlt.mappedInference.
        let rlt = elf.find(".rlt.mappedInference").unwrap();
        let relas = elf.relas(rlt);
        let offs: Vec<u64> = relas.iter().map(|r| r.r_offset).collect();
        assert_eq!(
            offs,
            vec![88, 328, 568, 808, 1568, 1712, 1760, 1800, 2080, 2120]
        );

        // The DMA descriptors: barrier masks and CMX destinations.
        let d00 = elf.find("task.dma.0.0").unwrap();
        let d = |i: usize| &d00.data[i * 224..(i + 1) * 224];
        let cfg = |i: usize| u64::from_le_bytes(d(i)[16..24].try_into().unwrap());
        let dst = |i: usize| u64::from_le_bytes(d(i)[48..56].try_into().unwrap());
        let barr = |i: usize| u64::from_le_bytes(d(i)[64..72].try_into().unwrap());
        let cons = |i: usize| u64::from_le_bytes(d(i)[72..80].try_into().unwrap());
        assert_eq!(cfg(0), DMA_CFG_1D_COPY_GOLDEN);
        assert_eq!(dst(0), DPU_INVARIANT_CMX_ADDR);
        assert_eq!(dst(1), DPU_VARIANT_CMX_ADDR);
        assert_eq!(barr(2), 1); // tick produces b0
        assert_eq!(dst(3), ACT_LINES_CMX_ADDR);
        assert_eq!(cons(3), 1); // input DMA consumes b0
        assert_eq!(barr(4), 2); // pads produce b1
        assert_eq!(dst(5), CONV_WT_DATA_CMX_ADDR);
        assert_eq!(barr(6), 4); // KG table produces b2
        assert_eq!(dst(6), CONV_WT_KGTAB_CMX_ADDR);
        let d01 = elf.find("task.dma.0.1").unwrap();
        assert_eq!(u64::from_le_bytes(d01.data[64..72].try_into().unwrap()), 4); // e0 produces b2
        assert_eq!(u64::from_le_bytes(d01.data[72..80].try_into().unwrap()), 8); // e0 consumes b3
        assert_eq!(
            u64::from_le_bytes(d01.data[224 + 64..224 + 72].try_into().unwrap()),
            0x20
        ); // e1 produces b5 (final)
        assert_eq!(
            u64::from_le_bytes(d01.data[224 + 72..224 + 80].try_into().unwrap()),
            0x10
        ); // e1 consumes b4
        assert_eq!(
            u64::from_le_bytes(d01.data[224 + 40..224 + 48].try_into().unwrap()),
            CONV_OUT_CMX_ADDR
        ); // e1.src = the conv output in CMX; e1.dst is JIT-patched (0 in file)
    }

    /// Golden-blob fixtures (the two DPU task sections, extracted from
    /// npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob).
    mod golden_fixture {
        pub const INVARIANT: &[u8; 704] = include_bytes!("dpu_golden_invariant.bin");
        pub const VARIANT: &[u8; 448] = include_bytes!("dpu_golden_variant.bin");
    }
}
