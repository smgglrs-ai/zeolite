//! Parameterized DPU conv codegen — `DpuConvSpec -> (VpuDPUInvariant,
//! VpuDPUVariant, weight table, CMX plan) -> blob`.
//!
//! This is the codegen half of the ONNX->blob model compiler: where
//! `workload_dpu.rs` re-emits the golden conv network's descriptors with
//! hardcoded field values (the byte-level decode of
//! profiling-40XX-meta2.0.blob), this module derives every invariant /
//! variant field as a FUNCTION of the conv parameters, translating the
//! open-source compiler's own computation chain:
//!
//!   VPU2VPUIP/bufferize_vpu_nce_ops_interface.cpp   (policy: compression,
//!     superdensity, weights-table format)
//!   VPU/utils/workload_split_utils.cpp + VPUIP/interfaces/dpu_tiler.cpp
//!     (workload tiling; CONV forced to CUBOID_16x16)
//!   NPU40XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/*.cpp
//!     (IDU/MPE/PPE/ODU config computation)
//!   NPU40XX/dialect/VPUIPDPU/lower_to_registers.hpp +
//!   conversion/rewriters/VPUIPDPU2NPUReg40XX/dpu_*_rewriter.cpp
//!     (bitfield writes + defaults)
//!   NPU40XX/dialect/NPUReg40XX/ops/dpu.cpp           (relocations)
//!
//! The field-by-field derivation with the source-line citations lives in
//! docs/dpu-field-derivation.md; every rule below carries its citation.
//! The reproduction gate: `gen_conv_*` with the golden conv's parameters
//! must be byte-identical to the golden blob's task.dpu.* sections
//! (pinned by tests against src/dpu_golden_{invariant,variant}.bin).
//!
//! Supported family: f16 CONV, dense weights, no sparsity / SE tables,
//! single cluster, one workload covering the whole output. The input is
//! declared in the conv's native packed-NHWC user layout; the input DMA
//! moves it into the conv's CMX activation format — a plain 1-D copy
//! when cm-compressed (C_in == 4, packed activations) or when C_in is a
//! multiple of 16 (the z-line format IS the packed order), else a 2-D
//! scatter into z-padded 32-B lines (see the derivation doc's "The
//! 4 < C_in < 16 activation format" section); the compiler's
//! NCHW->NHWC eltwise reorder is not generalized (see "What is NOT
//! generalized" in the doc).

#![allow(dead_code)]

use crate::elf::*;
use crate::workload::{
    build_network_metadata, build_platform_info, build_version_note, DmaDescriptor40xx, TensorRef,
    VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap, VpuWorkItem,
    BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{
    VpuDPUInvariant, VpuDPUInvariantRegisters, VpuDPUVariant, VpuDPUVariantRegisters,
    VPU_WORKSPACE_BASE,
};

/// The fused PPE post-op (the npu_compiler's `attributizePostOp` set that
/// the FP_FP f16 pipeline can carry). Relu = PPEMode::LRELU with a zero
/// negative slope — see `gen_conv_invariant`'s PPE block for the register
/// derivation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DpuPostOp {
    #[default]
    None,
    /// `max(0, x)` applied in the f32 PPE pipeline after the bias, before
    /// the f16 output convert.
    Relu,
}

/// The NCE task type of a layer (VPUIP::NCETaskType,
/// VPUIP/attributes.td:62-77: CONV=0, DWCONV=1, MAXPOOL=2, AVEPOOL=3,
/// ELTWISE=4). The generator's family: CONV and MAXPOOL — a MaxPool is
/// a native NCE task, NOT a strided conv (max is not expressible as a
/// convolution sum; docs/real-models.md §5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DpuTaskType {
    #[default]
    Conv,
    /// NCETaskType::MAXPOOL = 2: the IDU workload_operation selects the
    /// MPE max reduction (expand_dpu_config_invariant_idu.cpp:198-201,
    /// lower_to_registers.hpp:366-373); kernel/stride/pad fields carry
    /// the pool window exactly like a conv (NCEMaxPoolOp::isSupported
    /// reuses NCEInvariant::isAttrsSupported, nce_max_pool.cpp:104-108).
    MaxPool,
}

/// The conv specification the generator compiles. All dims are logical
/// (ONNX) dims; strides follow the ONNX convention (pixels). A MaxPool
/// layer reuses the same fields: kernel = the pool window, c_in ==
/// c_out = the channel count (pooling is per-channel), in_h/in_w = the
/// pool input tile.
#[derive(Clone, Copy, Debug)]
pub struct DpuConvSpec {
    pub task: DpuTaskType,
    pub c_in: usize,
    pub c_out: usize,
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride_y: usize,
    pub stride_x: usize,
    pub pad_top: usize,
    pub pad_bottom: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    pub in_h: usize,
    pub in_w: usize,
    /// Fused PPE post-op (Relu). None keeps the byte-exact golden
    /// reproduction (the golden conv is PPE-NOOP).
    pub post_op: DpuPostOp,
}

impl DpuConvSpec {
    /// The golden network's conv: 4->4ch, 2x2, stride 1, no pad, 2x2 input
    /// (resnet-320-pytorch Convolution_6).
    pub fn golden() -> Self {
        DpuConvSpec {
            task: DpuTaskType::Conv,
            c_in: 4,
            c_out: 4,
            kernel_h: 2,
            kernel_w: 2,
            stride_y: 1,
            stride_x: 1,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            in_h: 2,
            in_w: 2,
            post_op: DpuPostOp::None,
        }
    }

    /// The second data point: 16->16ch, 3x3, stride 1, pad 1, 8x8 input ->
    /// 8x8 output (same-conv). Chosen so C_in >= VPU_CHANNEL_ALIGNMENT (no
    /// cm compression — the classic dense 32-B z-line activation format),
    /// C_in*KH*KW (144) != align16(C_in) (16), C_out == 16 and a 3x3
    /// window with padding — every degenerate coincidence of the golden
    /// shape is broken, so a hardware PASS here proves the generalization.
    pub fn second() -> Self {
        DpuConvSpec {
            task: DpuTaskType::Conv,
            c_in: 16,
            c_out: 16,
            kernel_h: 3,
            kernel_w: 3,
            stride_y: 1,
            stride_x: 1,
            pad_top: 1,
            pad_bottom: 1,
            pad_left: 1,
            pad_right: 1,
            in_h: 8,
            in_w: 8,
            post_op: DpuPostOp::None,
        }
    }

    /// The z-group gate shape: 8->16ch (the open 4 < C_in < 16 band), 3x3,
    /// pad 1, 8x8 input. Same geometry as `second()` so the only variable
    /// is the activation/KG format (see `is_cm_compressed`).
    pub fn zgroup() -> Self {
        DpuConvSpec {
            task: DpuTaskType::Conv,
            c_in: 8,
            c_out: 16,
            kernel_h: 3,
            kernel_w: 3,
            stride_y: 1,
            stride_x: 1,
            pad_top: 1,
            pad_bottom: 1,
            pad_left: 1,
            pad_right: 1,
            in_h: 8,
            in_w: 8,
            post_op: Default::default(),
        }
    }

    pub fn out_h(&self) -> usize {
        (self.in_h + self.pad_top + self.pad_bottom - self.kernel_h) / self.stride_y + 1
    }
    pub fn out_w(&self) -> usize {
        (self.in_w + self.pad_left + self.pad_right - self.kernel_w) / self.stride_x + 1
    }
    /// Packed-NHWC activation bytes (cm-compressed channels, C_in real).
    pub fn act_bytes(&self) -> usize {
        self.in_h * self.in_w * self.c_in * 2
    }
    /// Packed-NHWC output bytes (superdense ODU write).
    pub fn out_bytes(&self) -> usize {
        self.out_h() * self.out_w() * self.c_out * 2
    }
    /// The ODU output REGION extent: the ODU writes z-padded
    /// `[H][W][align16(C_out)]` lines (32 B per position minimum), not the
    /// packed bytes — a chained consumer (or the region allocator) must
    /// reserve this extent, or the ODU write would run past the region
    /// into whatever follows (the derivation doc's activation-layout
    /// section: the conv ODU buffer is the z-padded layout).
    pub fn odu_region_bytes(&self) -> usize {
        self.out_h() * self.out_w() * align_up(self.c_out.max(1), 16) * 2
    }
    /// KG data stride in bytes = weightPtrStep = IC*KY*KX*eltSize
    /// (nce_sparsity.cpp:120-140) where IC is the STORED input-channel
    /// count: the real C_in when cm-compressed (golden: 4*2*2*2 = 32 B),
    /// else the channel-EXPANDED align16(C_in) — the ExpandActivationChannels
    /// padding reaches the weights tensor too (the oracle c8 blob's
    /// weight_size = 9*16 and the c16 hardware validation's z-padded
    /// [KY*KW][16 z] KG layout, stride 16*KY*KW*2).
    pub fn kg_stride(&self) -> usize {
        self.kg_ic() * self.kernel_h * self.kernel_w * 2
    }
    /// The stored input-channel count of the KG data (and the z stride of
    /// the activation lines): the real C_in when cm-compressed, else
    /// align16(C_in) (is_cm_compressed documents the rule).
    pub fn kg_ic(&self) -> usize {
        if self.is_cm_compressed() {
            self.c_in
        } else {
            align_up(self.c_in.max(1), 16)
        }
    }
    /// KG table entry count = weight_num = align16(C_out)
    /// (buildIDUWeightSet:40, lower_to_registers.hpp:837-838).
    pub fn kg_count(&self) -> usize {
        align_up(self.c_out.max(1), 16)
    }
    /// tensor_size_z: 16 when cm-compressed (InputLayerCfg forces it,
    /// lower_to_registers.hpp:244), else the real (channel-expanded)
    /// channel count (IDUInActivationsOp, lower_to_registers.hpp:220).
    /// For 4 < C_in < 16 the count is the EXPANDED 16 (the oracle blobs'
    /// tensor_size1 for C_in = 1..15 is 16 — the compiler pads, it does
    /// not compress; see is_cm_compressed).
    pub fn tensor_z(&self) -> u32 {
        if self.c_in < 16 {
            16
        } else {
            self.c_in as u32
        }
    }
    /// cm compression selection — THE Z-GROUP RULE (derived 2026-11-27,
    /// compiler-as-oracle + source). For f16 convs with dense const
    /// weights (this generator's family), the compiler compresses the
    /// input channels ONLY at exactly C_in == VPU_COMPRESSED_INPUT_CHANNEL_NUM
    /// (4): IE::AlignedChannelsOpModel::getInputChannelAlignment
    /// (NPU37XX/dialect/IE/interfaces/aligned_channels_ops.cpp:57-58,
    /// registered for NPU40XX by NPU40XX/interfaces_registry.cpp:38;
    /// nce_invariant.hpp:37 VPU_COMPRESSED_INPUT_CHANNEL_NUM = 4) returns 4
    /// for inputC == 4 with a const filter, which routes the conv through
    /// NCECompressConvolutionOp (packed activation, cm_sp_pattern =
    /// (1<<C_in)-1, layer1 bits). The C_in < 4 arms of the same function
    /// require !isFP16 (or the FP16_COMPRESSED_CONV constraint, default
    /// off) — f16 never takes them. Every OTHER C_in < 16 returns
    /// getAlignment(f16) = 16, so the ExpandActivationChannels pass
    /// (IE/transforms/passes/expand_activation_channels.cpp) pads the
    /// activation to 16 channels and the conv runs the DENSE z-line path.
    ///
    /// Oracle evidence (the real driver compiler, v1.39.1
    /// intel-driver-compiler-npu, compiler id fb82376a2ea = this repo's
    /// npu_compiler checkout, fed 3x3 pad-1 8x8 f16 convs via vcl): the
    /// conv invariant/variant for C_in in {1,2,3,5,6,7,8,9,10,12,15,16}
    /// all carry z_config = 0x80000000 (NO cm pattern), no layer1 bits,
    /// tensor_size_z = 16, workload_size_z = 16, weight_size = KY*KX*16 —
    /// the dense format; only C_in = 4 carries z_config = 0x8001e000
    /// (pattern 0xF) + layer1_wt_sp_ins + layer1_cmp_en.
    ///
    /// This dissolves the old open item ("the cm-compression z-group
    /// interleaving for 4 < C_in < 16"): the current compiler never emits
    /// that format. The z-group stepper association observed in the old
    /// C_in = 8 delta probes was an artifact of the generator FORCING
    /// pattern 0xFF (the pre-2026 reading of bufferize:485-490, which
    /// only fires when the input tensor still has C < 16 at bufferization
    /// — never the case for 4 < C_in < 16 f16).
    pub fn is_cm_compressed(&self) -> bool {
        // A MAXPOOL never runs cm-compressed: its input is a conv's ODU
        // z-line output (or the channel-expanded dense path) — pooling
        // has no weights operand, so the compress-conv selection
        // (which keys on a const filter, aligned_channels_ops.cpp:57-58)
        // cannot fire; the channel alignment for MaxPool is
        // getAlignment(f16) = 16 (aligned_channels_ops.cpp:82, the
        // non-Conv arm).
        self.task == DpuTaskType::Conv && self.c_in == 4
    }
    /// cm_sp_pattern = (1 << C_in) - 1 when compressed
    /// (bufferize_vpu_nce_ops_interface.cpp:485-490 + is_cm_compressed).
    pub fn cm_sp_pattern(&self) -> u32 {
        if self.is_cm_compressed() {
            (1u32 << self.c_in) - 1
        } else {
            0
        }
    }
    /// Superdense ODU mode (isSuperdenseRequired, nce_sparsity.cpp:443-451:
    /// output innermost memory dim not 16-aligned). The CONV's ODU output
    /// buffer is the z-padded [H][W][align16(C_out)] layout whose innermost
    /// dim (C, padded to 16) is always aligned — the golden conv carries
    /// mode=0 (dense); it is the ELTWISE reorder (packed output, inner dim
    /// W) that runs superdense. Kept for the doc/eltwise reproduction.
    pub fn is_superdense(&self) -> bool {
        self.out_w() % 16 != 0
    }
    /// weight_size = KX*KY * IC_stored (buildIDUWeightSet:50-58, CONV case;
    /// IC_stored = the channel-EXPANDED input count — 16 for the compressed
    /// golden's InputLayerCfg view, align16(C_in) on the dense path).
    /// MAXPOOL: weightSize = kernelX*kernelY*inSizeZ where inSizeZ is the
    /// workload's z range (buildIDUWeightSet:60-62) — the dense z-line
    /// count align16(C_in); the value sizes the (disabled) weight read.
    pub fn weight_size(&self) -> u32 {
        let per_kg = if self.is_cm_compressed() {
            16
        } else {
            align_up(self.c_in.max(1), 16)
        };
        (self.kernel_w * self.kernel_h * per_kg) as u32
    }
}

pub fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

/// The CMX memory plan: where the task lists, activation, ODU output and
/// weight table live. Offsets are relative to VPU_WORKSPACE_BASE
/// (0x40200000); the DPU register fields carry the low 21 bits
/// (CMX_BASE_ADDR_MSK, dpu.cpp:55).
pub struct DpuCmxPlan {
    /// DPU invariant list (DMA'd from the DDR section).
    pub invariant_addr: u64,
    pub invariant_count: usize,
    /// DPU variant list (the DPU work item's descriptor pointer).
    pub variant_addr: u64,
    pub variant_count: usize,
    /// Activation base (packed NHWC, cm-compressed).
    pub act_addr: u64,
    /// Activation region extent (real data + zero pad for z overread).
    pub act_region_bytes: usize,
    /// ODU accumulator output base (packed NHWC out).
    pub odu_out_addr: u64,
    /// Weight-table base — KG data offsets in the table are relative to it
    /// (dpu.cpp:114-129 -> wt_offset).
    pub wt_base: u64,
    /// KG data offset, relative to wt_base.
    pub kg_data_off: u32,
    /// KG table (descriptors) CMX address.
    pub kg_table_addr: u64,
}

impl DpuCmxPlan {
    /// The golden blob's exact CMX map (docs/dpu-golden-decode.md) — used
    /// for the byte-exact reproduction gate.
    pub fn golden() -> Self {
        DpuCmxPlan {
            invariant_addr: 0x4020_6540,
            invariant_count: 2,
            variant_addr: 0x4020_ca40,
            variant_count: 2,
            act_addr: crate::workload_dpu::ACT_LINES_CMX_ADDR,
            act_region_bytes: 256,
            odu_out_addr: crate::workload_dpu::CONV_OUT_CMX_ADDR,
            wt_base: crate::workload_dpu::VPU_WORKSPACE_BASE + 0x18000,
            kg_data_off: 0x240,
            kg_table_addr: crate::workload_dpu::CONV_WT_KGTAB_CMX_ADDR,
        }
    }

    /// A fresh plan for a generated conv, laid out after the golden's last
    /// buffer (0x40218540), 64-B aligned, inside the CMX slice.
    pub fn for_spec(spec: &DpuConvSpec, invariant_count: usize, variant_count: usize) -> Self {
        Self::for_spec_kg(
            spec,
            invariant_count,
            variant_count,
            spec.kg_count() * spec.kg_stride(),
        )
    }

    /// Like `for_spec`, but the KG data region is sized by the caller's
    /// per-KG slot (the ONNX weight-table builder aligns each slot to
    /// 32 B — nce_sparsity.hpp:36 ALIGNMENT_REQUIREMENT_IN_ELEMENTS = 16 —
    /// which can exceed the unpadded `kg_stride()` when C_in*KH*KW is
    /// not a multiple of 16 elements).
    pub fn for_spec_kg(
        spec: &DpuConvSpec,
        invariant_count: usize,
        variant_count: usize,
        kg_data_bytes: usize,
    ) -> Self {
        Self::for_chain(&[*spec], &[kg_data_bytes], invariant_count, variant_count)
            .0
            .pop()
            .unwrap()
    }

    /// The CHAIN memory plan for N convs: one `DpuCmxPlan` per conv with
    /// all activation lines, KG tables and ODU outputs at
    /// NON-OVERLAPPING CMX addresses, allocated first-fit (bump) after
    /// the golden map's last buffer — the same layout rules the
    /// single-conv plan uses (64-B alignment, min 64-B regions, KG[0] at
    /// wt_base + 0x240 like the golden). The npu_compiler's own planner
    /// allocates CMX with liveness-based buffer reuse
    /// (VPUIP/allocate_buffers.cpp); this restricted family has no
    /// buffer lifetime overlap worth exploiting (every intermediate is
    /// consumed exactly once, immediately), so a bump allocator over the
    /// golden's rules is used and documented here instead.
    ///
    /// THE CHAINING RULE: conv j>0's activation IS conv (j-1)'s ODU
    /// output region (`act_addr` = the previous `odu_out_addr`) — the
    /// intermediate never leaves CMX. This is valid exactly when the
    /// intermediate's channel count is a multiple of 16: the ODU writes
    /// z-padded `[H][W][align16(C_out)]` lines and the next conv's dense
    /// IDU (C_in a multiple of 16) reads the same z-line layout
    /// (derivation doc, "Hardware-validated activation formats"). The
    /// supported-envelope checker rejects non-multiple-of-16
    /// intermediates before reaching here.
    ///
    /// Returns the per-conv plans and the end offset of the last region
    /// relative to VPU_WORKSPACE_BASE (for the budget check).
    pub fn for_chain(
        specs: &[DpuConvSpec],
        kg_data_bytes: &[usize],
        invariant_count: usize,
        variant_count: usize,
    ) -> (Vec<DpuCmxPlan>, u64) {
        let n = specs.len();
        assert_eq!(n, kg_data_bytes.len(), "one KG size per conv");
        let mut cursor = 0x18600u64; // after the golden map; 64-B aligned
        let mut next = |size: usize| -> u64 {
            let a = VPU_WORKSPACE_BASE + cursor;
            cursor += align_up(size.max(64), 64) as u64;
            a
        };
        let act0_addr = next(specs[0].act_region_bytes());
        let mut plans = Vec::with_capacity(n);
        let mut prev_odu: Option<u64> = None;
        for (j, spec) in specs.iter().enumerate() {
            let (act_addr, act_region_bytes) = if j == 0 {
                (act0_addr, specs[0].act_region_bytes())
            } else {
                // layer j reads layer (j-1)'s ODU output verbatim.
                (prev_odu.unwrap(), specs[j - 1].odu_region_bytes())
            };
            let odu_out_addr = next(spec.odu_region_bytes());
            // A MAXPOOL layer carries no weight table: no KG regions are
            // allocated (kg sizes 0) and wt_base is unused — the
            // invariant's wt_offset points at the activation instead
            // (dpu.cpp:112-115, see gen_conv_invariant).
            let has_kg = kg_data_bytes[j] > 0;
            let kg_table_addr = if has_kg {
                next(spec.kg_count() * 16)
            } else {
                0
            };
            let kg_data_addr = if has_kg { next(kg_data_bytes[j]) } else { 0 };
            let wt_base = if has_kg {
                kg_data_addr - 0x240 // KG[0] at wt_base + 0x240 like the golden
            } else {
                0
            };
            plans.push(DpuCmxPlan {
                invariant_addr: 0x4020_6540,
                invariant_count,
                variant_addr: 0x4020_ca40,
                variant_count,
                act_addr,
                act_region_bytes,
                odu_out_addr,
                wt_base,
                kg_data_off: 0x240,
                kg_table_addr,
            });
            prev_odu = Some(odu_out_addr);
        }
        (plans, cursor)
    }
}

impl DpuConvSpec {
    /// Activation region: real packed data plus zero pad up to the
    /// z-padded line extent (in_h*in_w*align16(C_in)*2 worst case).
    pub fn act_region_bytes(&self) -> usize {
        align_up(
            self.act_bytes()
                .max(self.in_h * self.in_w * self.tensor_z() as usize * 2),
            64,
        )
    }
}

/// Per-task barrier/decoration inputs (our own dataflow; the barrier masks
/// come from the blob's DMA/DPU topology, like the compiler's BarrierCfg).
pub struct DpuTaskCfg {
    /// invariant list index (nvar_tag = idx + 1,
    /// dpu_invariant_rewriter.cpp:55; var_tag = idx + 1,
    /// dpu_variant_rewriter.cpp:35-37).
    pub inv_idx: usize,
    /// Global variant index (profiling workload id,
    /// dpu_variant_rewriter.cpp:129-140).
    pub workload_id: u32,
    /// This variant's CMX slot address (the dpu_cfg own-variant pointer
    /// encoding, dpu.cpp:253-258). The chain emitter uses 64-B-aligned
    /// slots — a DPU work item's descriptor pointer must be 64-B
    /// aligned (the golden's wi[2] is; a 224-B stride lands 32-mod-64
    /// and the firmware ABORTS — hardware-probed 2026-11-28).
    pub own_variant_addr: u64,
    pub wait_mask_lo: u64,
    pub post_mask_lo: u64,
    /// Pinned legacy tail (0x401 for the golden conv; see the derivation
    /// doc's residue table).
    pub deprecated_pad: u64,
    /// Next variant's CMX slot (None = terminate the chain).
    pub next_variant_addr: Option<u64>,
}

/// Generates the CONV invariant from the spec — the translation of the
/// compiler chain cited per field in docs/dpu-field-derivation.md.
pub fn gen_conv_invariant(
    spec: &DpuConvSpec,
    plan: &DpuCmxPlan,
    cfg: &DpuTaskCfg,
) -> VpuDPUInvariant {
    let mut r = VpuDPUInvariantRegisters::default();
    // dpu_invariant_rewriter.cpp:28-32.
    r.cmx_slice0_low_addr = 0x0400_0000;
    r.cmx_slice1_low_addr = 0x0400_0000;
    r.cmx_slice2_low_addr = 0x0400_0000;
    r.cmx_slice3_low_addr = 0x0400_0000;
    r.cmx_slice_size = 0x0001_8000;
    // z_config: addr_format_sel (bit 31, dpu_invariant_rewriter.cpp:182) |
    // cm_sp_pattern << 13 (lower_to_registers.hpp:237; pattern from
    // bufferize_vpu_nce_ops_interface.cpp:488).
    r.z_config = 0x8000_0000 | ((spec.cm_sp_pattern() as u32) << 13);
    // kernel_pad_cfg: kernel_y<<5 | kernel_x<<9 (configureKernel +
    // lower_to_registers.hpp:175-178), pad enables bits 1..4, act_dense
    // bit 15 (lower_to_registers.hpp:222), wt_dense bit 16 (:276),
    // dynamic_bw_en bit 21 (CONV, lower_to_registers.hpp:385),
    // layer1_wt_sp_ins bit 23 + layer1_cmp_en bit 24 when cm-compressed
    // (lower_to_registers.hpp:242-243), rst_ctxt bit 30
    // (dpu_invariant_rewriter.cpp:185).
    let mut kpc: u32 = 0;
    kpc |= (spec.kernel_h as u32) << 5;
    kpc |= (spec.kernel_w as u32) << 9;
    if spec.pad_right > 0 {
        kpc |= 1 << 1;
    }
    if spec.pad_left > 0 {
        kpc |= 1 << 2;
    }
    if spec.pad_bottom > 0 {
        kpc |= 1 << 3;
    }
    if spec.pad_top > 0 {
        kpc |= 1 << 4;
    }
    kpc |= 1 << 15; // act_dense
    kpc |= 1 << 16; // wt_dense
    kpc |= 1 << 21; // dynamic_bw_en (CONV)
    if spec.is_cm_compressed() {
        kpc |= 1 << 23; // layer1_wt_sp_ins (InputLayerCfg present)
        kpc |= 1 << 24; // layer1_cmp_en (inputChannelsCompression)
    }
    kpc |= 1 << 30; // rst_ctxt
                    // MAXPOOL deltas (lowerToRegIDUWorkloadCfgOp MAXPOOL arm,
                    // lower_to_registers.hpp:366-373 + lowerToRegCommonIDUWeightsOp:276
                    // via configureWeights' forced wtSparse,
                    // expand_dpu_config_invariant_idu.cpp:131): wt_dense CLEARED (the
                    // forced wtSparse writes !wtSparse), dw_wt_sp_ins SET.
    if spec.task == DpuTaskType::MaxPool {
        kpc &= !(1 << 16); // wt_dense = 0 (wtSparse forced for MAXPOOL)
        kpc |= 1 << 22; // dw_wt_sp_ins (MAXPOOL arm)
    }
    r.kernel_pad_cfg = kpc;
    // tensor_size: x=W_in, y=H_in (IDUInActivationsOp,
    // lower_to_registers.hpp:218-219); z per DpuConvSpec::tensor_z.
    r.tensor_size0 = (spec.in_w as u32) | ((spec.in_h as u32) << 14);
    r.tensor_size1 = spec.tensor_z();
    r.tensor_start = 0; // CONV: the input reloc targets act_offset[0] (dpu.cpp:56-66)
                        // tensor_mode: wmode=amode=0 (FP16, VpuInputTensorDType::FP16=0),
                        // stride = strideX-1 (lower_to_registers.hpp:189-191), zm_input=1
                        // (z-minor/NHWC activation), pad_value = (invariant addr >> 5) &
                        // 0xFFFF (dpu.cpp:189-194, preemption workaround #E-97614).
    let pad_value = ((plan.invariant_addr + 352 * cfg.inv_idx as u64) >> 5) as u32 & 0xFFFF;
    r.tensor_mode = pad_value << 16 | 1 << 11 | ((spec.stride_x as u32 - 1) & 0x7) << 8;
    // MAXPOOL: workload_operation = 0b10 (tensor_mode bits 14-15,
    // lowerToRegIDUWorkloadCfgOp:366-367) + dw_input = 1 (bit 12, :368)
    // — the MPE reduction becomes max; zm_input/dynamic_bw_en are set
    // for MAXPOOL exactly like CONV (:369, :371).
    if spec.task == DpuTaskType::MaxPool {
        r.tensor_mode |= 0b10 << 14 | 1 << 12;
    }
    // elops_wload stays 0 (CONV; lower_to_registers.hpp:398 ELTWISE-only).
    // MAXPOOL: pool_wt_rd_dis = 1 (bit 26 — the pool reads no weight data,
    // lowerToRegIDUWorkloadCfgOp:369).
    if spec.task == DpuTaskType::MaxPool {
        r.elops_wload = 1 << 26;
    }
    // act_offset[0..3] = activation base (dpu.cpp:57-75, R_VPU_LO_21 x4).
    let act = (plan.act_addr & 0x1F_FFFF) as u32;
    r.act_offset = [act, act, act, act];
    r.base_offset_a = 0x200; // pinned (dpu_invariant_rewriter.cpp:188, TODO E#82814)
                             // wt_offset = weights-table base (dpu.cpp:114-129).
    r.wt_offset = (plan.wt_base & 0x1F_FFFF) as u32;
    // MAXPOOL register deltas:
    if spec.task == DpuTaskType::MaxPool {
        // dw_3x3s1_opt_dis = 1 (base_offset_b bit 25, after base_offset2:9
        // | base_offset3:9 | dw_opt_offset:6 | dw_opt_en:1,
        // vpu_nce_hw_40xx.h:123-132): "Must be set = 1 (true) for MAXPOOL
        // ops" (configureDepthWiseCfg,
        // expand_dpu_config_invariant_idu.cpp:236-240 ->
        // lowerToRegIDUDepthWiseCfgOp:432-434). This disables the
        // depthwise-3x3-stride-1 CONV fast path, NOT 3x3 pool windows —
        // the pool geometry rides the plain kernel_x/kernel_y fields.
        // Bit position cross-checked against the real compiler's MAXPOOL
        // invariant (base_offset_b = 0x02000000, compiler-as-oracle).
        r.base_offset_b = 1 << 25;
        // wt_offset = the pool's INPUT activation address: the register
        // layer emits the wt_offset reloc for MAXPOOL with the input
        // buffer as the source and addend 0 ("wt_offset needs to be set
        // even if there is no weights operand in MAXPOOL", dpu.cpp:
        // 112-115 — "Using input as source just as a placeholder"). The
        // real blob's static field reads 0 only because the value is
        // relocation-patched at load time; the pool still performs a
        // residual weight-pipeline fetch relative to wt_offset, so it
        // must point at valid data (the input) — pointing it at the
        // workspace base reads stale CMX and corrupts the output
        // (hardware-probed 2026-11-28: pool-last passed by luck, the
        // chained pool read garbage).
        r.wt_offset = (plan.act_addr & 0x1F_FFFF) as u32;
    }
    // odu_cfg: dtype=4 (VpuOutputTensorDType::FP16, vpu_nce_hw_40xx.h:594),
    // write_ac bit 17 (lower_to_registers.hpp:690), mode=0 (MODE_DENSE —
    // the conv's ODU output buffer is the z-padded [H][W][16] layout,
    // inner dim aligned, so isSuperdenseRequired is false; golden conv
    // odu_cfg = 0x06020004), nthw=3 (NTHW_16 — CONV workloads forced
    // CUBOID_16x16, workload_split_utils.cpp:164), permutation=0.
    r.odu_cfg = 4 | (1 << 17) | (3 << 25);
    // te_dim = ODU output tensor (X,Y,Z)-1 with Z = align16(C_out)
    // (configureOutTensorSize from the z-padded buffer strides). Register
    // layout: te_dim_y:13 | te_dim_z:13 (vpu_nce_hw_40xx.h:161-168) — the
    // z field sits at bit 13, NOT 14 like tensor_size0's y.
    r.te_dim0 = (spec.out_h() as u32 - 1) | ((align_up(spec.c_out, 16) as u32 - 1) << 13);
    r.te_dim1 = spec.out_w() as u32 - 1;
    // PPE (FP_FP f16->f16, configurePPE:243-258 + configureIntPPE bypass):
    // identity int scale, RNE round, prelu mult 1, clamps, f16 convert+clamp.
    // The FP add/mult pipeline is ACTIVE (PPEBypassMode::OFF,
    // expand_dpu_config_invariant_ppe.cpp:244): the KG weight table's word 2
    // (scale, 1.0) and word 3 (bias) feed it — ppe_fp_scale_override stays 0
    // (the static ppe_fp_scale register is only written for ELTWISE/AVEPOOL
    // task types, configureFpPPE:88-94; for CONV the FP scale is
    // table-driven, which also resolves the golden eltwise's 0x3f00_0000:
    // that value is fpScaleData of the ELTWISE class, never a CONV field).
    r.ppe_scale = 1 << 16; // mult=1, shift=0
    r.ppe_scale_ctrl = 1; // int scale override (static mult)
    r.ppe_prelu = 1 << 16; // prelu mult = 1
    r.ppe_scale_hclamp = 0x7fff_ffff; // dpu_invariant_rewriter.cpp:35
    r.ppe_scale_lclamp = 0x8000_0000; // dpu_invariant_rewriter.cpp:36
    r.ppe_misc = 1 << 7; // ppe_fp16_clamp (FP_FP -> f16 out)
    r.ppe_fp_cfg = 1; // ppe_fp_convert = FP16
                      // MAXPOOL: the PPE is BYPASSED instead (oracle pool
                      // invariant: ppe_fp_cfg = 0x8 = ppe_fp_bypass,
                      // ppe_misc = 0 — no f16 convert, no clamp; the
                      // configureFpPPE MAXPOOL arm (:96-99) never fires
                      // under the bypass). Pooling copies f16 bits; there
                      // is nothing to convert.
    if spec.task == DpuTaskType::MaxPool {
        r.ppe_misc = 0;
        r.ppe_fp_cfg = 1 << 3; // ppe_fp_bypass
        r.ppe_fp_scale = 0;
    }
    // Fused Relu (PPE post-op). The compiler chain:
    // IE::attributizePostOp maps ReLUOp -> ReluAttr
    // (ops_interfaces.cpp:186-194) -> PpeFactory
    // callback<IE::ReluAttr> sets PPEMode::LRELU for
    // non-quantized output (ppe_factory.cpp:199-215) ->
    // evalPPETasks zeroes the FP negative slope:
    // fpPreluAlpha = -0.0f for LRELU/LRELUX
    // (expand_dpu_config_invariant_ppe.cpp:448-452 — the
    // -0.0 makes negative data scale to POSITIVE zero in
    // f32) -> configureFpPPE copies it into
    // scaleMult.preluAlpha (:96-100) -> the register write
    // ppe_fp_prelu_en=1 + ppe_fp_prelu=-0.0f
    // (lower_to_registers.hpp:493-497). The INT-side
    // prelu_mult=0 zeroing (:188-192) sits inside the
    // `else` of the bypassPPEInt check — NOT executed for
    // FP_FP (bypassPPEInt=true, :163-166/:245), so
    // ppe_prelu keeps its mult=1 default. ppe_misc.ppe_mode
    // is a VPU50XX+ register field
    // (vpu_nce_hw_40xx.h:248) — never written on 40XX.
    if spec.post_op == DpuPostOp::Relu {
        r.ppe_fp_cfg |= 1 << 5; // ppe_fp_prelu_en
        r.ppe_fp_prelu = 0x8000_0000; // f32 bits of -0.0
    }
    // odu_ac_base = ODU output base (dpu.cpp:161-166).
    r.odu_ac_base = (plan.odu_out_addr & 0x1F_FFFF) as u32;
    // Profiling (fillProfilingCfg, dpu_invariant_rewriter.cpp:226-233):
    // hwp_en + stat_mode 3; hwp_cmx_mem_addr = the workspace profiling slot
    // (pinned — see the derivation doc's residue table).
    r.hwp_ctrl = 0x7;
    r.hwp_cmx_mem_addr = 0x0200_0c00;
    r.nvar_tag = cfg.inv_idx as u32 + 1; // dpu_invariant_rewriter.cpp:55

    let mut inv = VpuDPUInvariant::default();
    inv.registers = r;
    inv.barriers.wait_mask_lo = cfg.wait_mask_lo;
    inv.barriers.post_mask_lo = cfg.post_mask_lo;
    inv.barriers.deprecated_pad = cfg.deprecated_pad;
    inv.variant_count = 1; // one workload per invariant
    inv
}

/// Generates the CONV variant from the spec.
pub fn gen_conv_variant(spec: &DpuConvSpec, plan: &DpuCmxPlan, cfg: &DpuTaskCfg) -> VpuDPUVariant {
    let inv_addr = plan.invariant_addr + 352 * cfg.inv_idx as u64;
    let own_addr = cfg.own_variant_addr;
    let mut r = VpuDPUVariantRegisters::default();
    // invar_ptr = (inv addr >> 5) | var_tag << 16 (dpu.cpp:245-258).
    r.invar_ptr = (((inv_addr >> 5) as u32) & 0xFFFF) | ((cfg.inv_idx as u32 + 1) << 16);
    // workload_size = the input tile (full input; buildIDUWorkloadSet:16-22
    // -> lower_to_registers.hpp:800-810, z aligned up to 16) plus the IDU
    // edge pad counts (IDUPaddingOp -> lowerToRegIDUPaddingOp:821-826:
    // up/left/down/right in the bits above workload_size_z) — the IDU
    // inserts the zeros itself, so padded window positions never read
    // outside the activation.
    r.workload_size0 = (spec.in_w as u32) | ((spec.in_h as u32) << 14);
    r.workload_size1 = align_up(spec.c_in.max(1), 16) as u32
        | ((spec.pad_top as u32) << 14)
        | ((spec.pad_left as u32) << 17)
        | ((spec.pad_bottom as u32) << 20)
        | ((spec.pad_right as u32) << 23);
    r.workload_start0 = 0;
    r.workload_start1 = 0;
    // offset_addr: nthw_ntk=3 (IDU_NTHW_NTK_16_4 — CUBOID_16x16 forced for
    // CONV, buildIDUNthwNtk:133-135), dense_se bit 4 (buildIDUSEDense),
    // odu/idu_stat_en bits 13,14 (fillProfilingCfg,
    // dpu_variant_rewriter.cpp:129-140), wt_swizzle_sel bit 30
    // (dpu_variant_rewriter.cpp:45-46).
    let mut oa: u32 = 3; // NTHW_NTK_16_4
    oa |= 1 << 4; // dense_se
    oa |= 1 << 13; // odu_stat_en (profiling)
    oa |= 1 << 14; // idu_stat_en (profiling)
    oa |= 1 << 30; // wt_swizzle_sel
    r.offset_addr = oa;
    r.hwp_wload_id = cfg.workload_id;
    // var_cfg: invar_lptr_force bit 14 (first/only variant,
    // dpu_variant_rewriter.cpp:65); next_sram_job_valid bit 15 + the next
    // variant's encoded addr bits 16..31 when chained (dpu.cpp:267-272).
    let mut vc: u32 = 1 << 14;
    if let Some(next) = cfg.next_variant_addr {
        vc |= 1 << 15 | ((((next >> 5) as u32) & 0xFFFF) << 16);
    }
    r.var_cfg = vc;
    r.cbarrier_lo = cfg.wait_mask_lo;
    r.pbarrier_lo = cfg.post_mask_lo;
    // dpu_cfg bits 0..7 = start_odu | start_idu | idu_auto_upd_0<<6
    // (dpu_variant_rewriter.cpp:41-44); bits 17..31 + bit 14 = the own
    // variant pointer under the preemption workaround encoding
    // (#E-97614, relocation_functions.hpp:115-135: v = (addr & 0x1FFFFF)
    // >> 5; (v & ~1) << 16 | (v & 1) << 14).
    let own_v = ((own_addr & 0x1F_FFFF) >> 5) as u32;
    r.dpu_cfg = 0x43 | ((own_v & 0xFFFE) << 16) | ((own_v & 1) << 14);
    // te_beg = 0; te_end = the workload's output tile ends (inclusive):
    // x = out_w-1, y = out_h-1, z = align16(C_out)-1 (te_end_y:13 |
    // te_end_z:13 — bit 13 for z, like te_dim).
    r.te_beg0 = 0;
    r.te_beg1 = 0;
    r.te_end0 = (spec.out_h() as u32 - 1) | ((align_up(spec.c_out, 16) as u32 - 1) << 13);
    r.te_end1 = spec.out_w() as u32 - 1;
    // weight_size / weight_num / weight_start (buildIDUWeightSet:29-72 ->
    // lower_to_registers.hpp:836-844; weight_start = KG table offset,
    // dpu.cpp:228-234).
    r.weight_size = spec.weight_size();
    r.weight_num = spec.kg_count() as u32;
    r.weight_start = (plan.kg_table_addr & 0x1F_FFFF) as u32;
    // MAXPOOL: no weight table — weightStart stays 0 (buildIDUWeightSet
    // only shifts in the table offset when hasWeightTable,
    // expand_dpu_config_variant_idu.cpp:31-40) and weight_size/weight_num
    // carry the pool geometry (KY*KX*inSizeZ / align16(outSizeZ),
    // :60-62, :41). weight_size() already branches on the task.
    if spec.task == DpuTaskType::MaxPool {
        r.weight_start = 0;
    }

    let mut v = VpuDPUVariant::default();
    v.registers = r;
    v.invariant_ = inv_addr; // dpu.cpp:246-252 (tile mask 0, single cluster)
    v.invariant_index = cfg.inv_idx as u32;
    v
}

// --- the weight table + activation pad constant data ----------------------------

/// The conv weights as [o][i][ky][kx] f16 bits (caller-supplied so the
/// exec path can verify against the same values).
pub fn default_weights(spec: &DpuConvSpec, o: usize, i: usize, ky: usize, kx: usize) -> f32 {
    // Pseudorandom integers in [-8, 8]: every product and f32 sum stays
    // exact, so the CPU reference and the NPE agree up to the single
    // PPE f32->f16 conversion (the same argument as the golden's 0..63).
    let mut state = (o as u32).wrapping_mul(0x9E37_79B9)
        ^ (i as u32).wrapping_mul(0x85EB_CA6B)
        ^ ((ky * spec.kernel_w + kx) as u32).wrapping_mul(0xC2B2_AE35);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    ((state >> 8) % 17) as i32 as f32 - 8.0
}

/// Builds the constant section: [activation zero pad | KG data | KG table]
/// (the KG layout rules in the derivation doc's weight-table section).
pub fn build_constant_data_gen(
    spec: &DpuConvSpec,
    plan: &DpuCmxPlan,
    weight: &dyn Fn(usize, usize, usize, usize) -> f32,
) -> (Vec<u8>, usize, usize, usize) {
    let pad_bytes = plan.act_region_bytes - spec.act_bytes();
    let kg_data_off = align_up(pad_bytes, 64);
    let kg_bytes = spec.kg_count() * spec.kg_stride();
    let kg_table_off = align_up(kg_data_off + kg_bytes, 64);
    let total = align_up(kg_table_off + spec.kg_count() * 16, 64);
    let mut c = vec![0u8; total];
    // KG data: KG o at +kg_data_off + kg_stride*o; element
    // p = IC_stored*(ky*KW + kx) + i holds W[o][i][ky][kx] (the NCE
    // [o][YX][I] swizzle; golden p = 16*o + 4*(2y+x) + i). IC_stored is the
    // real C_in when cm-compressed, else align16(C_in) — the dense path's
    // KG data is z-padded per kernel position (validated for C_in = 16;
    // oracle c8 weight_size = 9*16 says the same for C_in = 8).
    let ic_stored = spec.kg_ic();
    for o in 0..spec.c_out {
        for ky in 0..spec.kernel_h {
            for kx in 0..spec.kernel_w {
                for i in 0..spec.c_in {
                    let p = ic_stored * (ky * spec.kernel_w + kx) + i;
                    let off = kg_data_off + spec.kg_stride() * o + 2 * p;
                    let bits =
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(weight(o, i, ky, kx));
                    c[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }
    // KG table: {u32 offset (relative to wt_base); u32 0x00ffffff; f32 1.0;
    // u32 0} — offset = kg_data_off relative to wt_base + kg_stride*k
    // (nce_sparsity.cpp:120-183; entries beyond C_out step into the zero
    // tail, the golden's layout).
    for k in 0..spec.kg_count() {
        let off = kg_table_off + 16 * k;
        let data_off = (plan.kg_data_off as usize) + spec.kg_stride() * k;
        c[off..off + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
        c[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
        c[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
        c[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
    }
    (c, kg_data_off, kg_table_off, pad_bytes)
}

// --- the CPU reference ------------------------------------------------------------

/// CPU reference of the parameterized conv: packed-NHWC f16 input bits
/// (in[h][w][c]), packed-NHWC f16 output bits (out[oh][ow][o]), f32
/// accumulation with a single f32->f16 conversion at the output — the same
/// numerics contract as workload_dpu::conv_reference.
pub fn conv_reference_gen(
    spec: &DpuConvSpec,
    input_f16: &[u16],
    weight: &dyn Fn(usize, usize, usize, usize) -> f32,
) -> Vec<u16> {
    let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
    let mut out = vec![0u16; spec.out_h() * spec.out_w() * spec.c_out];
    for oy in 0..spec.out_h() {
        for ox in 0..spec.out_w() {
            for o in 0..spec.c_out {
                let mut acc = 0.0f32;
                for ky in 0..spec.kernel_h {
                    for kx in 0..spec.kernel_w {
                        let iy = (oy * spec.stride_y + ky) as isize - spec.pad_top as isize;
                        let ix = (ox * spec.stride_x + kx) as isize - spec.pad_left as isize;
                        if iy < 0 || ix < 0 || iy >= spec.in_h as isize || ix >= spec.in_w as isize
                        {
                            continue; // zero pad
                        }
                        for i in 0..spec.c_in {
                            let v = f16(input_f16
                                [((iy as usize) * spec.in_w + ix as usize) * spec.c_in + i]);
                            acc += weight(o, i, ky, kx) * v;
                        }
                    }
                }
                out[(oy * spec.out_w() + ox) * spec.c_out + o] =
                    crate::workload_dpu::f32_to_f16_bits_generic_pub(acc);
            }
        }
    }
    out
}

/// CPU reference of a MaxPool layer: packed-NHWC f16 input bits
/// (in[h][w][c]) -> packed-NHWC f16 output bits. The window max is
/// computed on the f32-widened values and the WINNING input's f16 bits
/// are copied verbatim — pooling does no arithmetic, so there is no
/// rounding anywhere in the layer (the NCE MPE max compares the same
/// f16 values; NCEMaxPoolOp::isSupported pins FLOOR rounding,
/// nce_max_pool.cpp:88-91, which out_h/out_w already implement).
/// Ties keep the first (lowest ky, then kx) element — a bit-identical
/// pick is only observable between equal-comparing values (+-0.0).
///
/// PADDED pools are outside the envelope (enforced at lowering): the
/// IDU inserts ZERO pad data (no pad-value field is written,
/// lowerToRegIDUPaddingOp:821-827 writes only the counts) and a zero
/// would win the max against negative data — the npu_compiler's own
/// workaround is a slice+concat edge replication
/// (handle_large_kernels.cpp:578-611, "to avoid accuracy issue"),
/// not compiled here. With pads == 0 the floor window never leaves
/// the input, so the out-of-bounds guard below is unreachable.
pub fn maxpool_reference_gen(spec: &DpuConvSpec, input_f16: &[u16]) -> Vec<u16> {
    debug_assert_eq!(spec.c_in, spec.c_out, "pooling is per-channel");
    let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
    let mut out = vec![0u16; spec.out_h() * spec.out_w() * spec.c_out];
    for oy in 0..spec.out_h() {
        for ox in 0..spec.out_w() {
            for c in 0..spec.c_out {
                let mut best: Option<(f32, u16)> = None;
                for ky in 0..spec.kernel_h {
                    for kx in 0..spec.kernel_w {
                        let iy = (oy * spec.stride_y + ky) as isize - spec.pad_top as isize;
                        let ix = (ox * spec.stride_x + kx) as isize - spec.pad_left as isize;
                        if iy < 0 || ix < 0 || iy >= spec.in_h as isize || ix >= spec.in_w as isize
                        {
                            continue; // unreachable with pads == 0 (floor window)
                        }
                        let bits =
                            input_f16[((iy as usize) * spec.in_w + ix as usize) * spec.c_in + c];
                        let v = f16(bits);
                        if best.is_none() || v > best.unwrap().0 {
                            best = Some((v, bits));
                        }
                    }
                }
                out[(oy * spec.out_w() + ox) * spec.c_out + c] =
                    best.expect("non-empty pool window").1;
            }
        }
    }
    out
}

// --- the parameterized blob --------------------------------------------------------

pub struct DpuGenConfig<'a> {
    pub input_name: &'a str,
    pub output_name: &'a str,
}

/// Per-conv KG placement within the shared constant section.
#[derive(Clone, Copy, Debug)]
pub struct DpuKgPlacement {
    /// KG data offset within the section.
    pub kg_data_off: usize,
    /// KG table offset within the section.
    pub kg_table_off: usize,
    /// Per-KG data slot size in bytes (KG region = kg_entry_count * this).
    pub kg_slot_bytes: usize,
    /// KG table entry count (the KG data region length follows it).
    pub kg_entry_count: usize,
}

/// Caller-supplied constant-section contents for a generated blob:
/// `[conv0 activation zero pad | conv0 KG data | conv0 KG table | conv1
/// KG data | conv1 KG table | ...]`, e.g. from the ONNX front-end's
/// `build_nce_weight_table` (real model weights + bias per conv) or the
/// generator's own pseudorandom `build_constant_data_gen`.
#[derive(Clone, Debug)]
pub struct DpuChainWeights {
    /// The full constant section.
    pub constant_bytes: Vec<u8>,
    /// Conv0's activation zero-pad bytes (at the section start; the pad
    /// DMA copies them after the user input). Chained convs j>0 need no
    /// pad: their C_in is a multiple of 16, so the activation region is
    /// exactly the previous conv's ODU z-line extent.
    pub pad_bytes: usize,
    /// Per-conv KG placement (one entry per conv).
    pub convs: Vec<DpuKgPlacement>,
}

/// Back-compat single-conv view (the pre-chain API shape).
pub struct DpuBlobWeights {
    /// The full constant section: `[pad | KG data | KG table]`.
    pub constant_bytes: Vec<u8>,
    /// KG data offset within the section.
    pub kg_data_off: usize,
    /// KG table offset within the section.
    pub kg_table_off: usize,
    /// Activation zero-pad bytes at the section start.
    pub pad_bytes: usize,
    /// Per-KG data slot size in bytes (KG region = kg_entry_count * this).
    pub kg_slot_bytes: usize,
    /// KG table entry count (the KG data region length follows it).
    pub kg_entry_count: usize,
}

impl DpuBlobWeights {
    fn into_chain(self) -> DpuChainWeights {
        DpuChainWeights {
            constant_bytes: self.constant_bytes,
            pad_bytes: self.pad_bytes,
            convs: vec![DpuKgPlacement {
                kg_data_off: self.kg_data_off,
                kg_table_off: self.kg_table_off,
                kg_slot_bytes: self.kg_slot_bytes,
                kg_entry_count: self.kg_entry_count,
            }],
        }
    }
}

/// DMA config words (vpu_dma_hw_40xx.h DmaConfigFields bitfields; the
/// golden's task.dma.* values — the generator reuses them verbatim, only
/// the widths/strides/addresses are parameterized).
const DMA_CFG_1D_COPY: u64 = 0x0001_0000_AFFF_F000;
const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
const DMA_CFG_1D_WT: u64 = 0x0007_0000_BFFF_F000;
const DMA_CFG_1D_KGTAB: u64 = 0x000B_0000_BFFF_F000;
const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;
/// 2D output gather (the golden dma0.1[0] reorder word: rwf_en).
const DMA_CFG_2D_GATHER: u64 = 0x0009_0000_BFFF_F001;
/// 2D activation swizzle (the golden dma0.0[7] word: rwf_en — a packed
/// source split into per-position rows at the z-line stride). Used by the
/// dense (channel-expanded) input path.
const DMA_CFG_2D_ACT_SWIZZLE: u64 = 0x0003_0000_BFFF_F001;
/// 2D zero-pad scatter (the golden dma0.0[8] word: rws_en — a flat zero
/// region split into per-line tail rows at the z-line stride).
const DMA_CFG_2D_PAD_SCATTER: u64 = 0x0005_0000_BFFF_F001;

/// Emits a single-DPU-task conv blob for the spec (the N=1 case of the
/// chain emitter below). Pseudorandom weights.
pub fn build_dpu_blob_gen(spec: &DpuConvSpec, cfg: &DpuGenConfig) -> Vec<u8> {
    let (constant_bytes, kg_data_off, kg_table_off, pad_bytes) =
        build_constant_data_gen(spec, &DpuCmxPlan::for_spec(spec, 1, 1), &|o, i, ky, kx| {
            default_weights(spec, o, i, ky, kx)
        });
    build_dpu_blob_gen_data(
        &[*spec],
        cfg,
        &DpuBlobWeights {
            constant_bytes,
            kg_data_off,
            kg_table_off,
            pad_bytes,
            kg_slot_bytes: spec.kg_stride(),
            kg_entry_count: spec.kg_count(),
        }
        .into_chain(),
    )
}

/// The chain emitter: N convs `conv0 -> conv1 -> ... -> conv{N-1}` as N
/// DPU invariant/variant pairs in ONE DPU work item, chained through
/// CMX-resident intermediates. Topology (virtual barrier ids, identity
/// real-id map; the generalization of the golden blob's own multi-task
/// dataflow — docs/dpu-golden-decode.md "Work items and barriers", the
/// only hardware-proven multi-task chaining example):
///
/// ```text
/// list 0.0 (DDR DMA engine, wi[0], 5+2N descriptors):
///   d0: all N invariants -> CMX; d1: all N variants -> CMX
///   d2: zero-width tick, PRODUCES b0 (enqueues the DPU work item wi[2])
///   d3: user input (packed NHWC) -> conv0 act base (CONSUMES b0, PRODUCES b1)
///   d4: conv0 act zero pad -> act base + act_bytes (PRODUCES b1)
///   d(5+2j): conv j KG data -> CMX (PRODUCES b1)
///   d(6+2j): conv j KG table -> CMX (PRODUCES b1)
/// DPU work item wi[2] (ONE work item, the variant list chained via
/// next_sram_job exactly like the golden's eltwise->conv pair):
///   var j: conv j CONSUMES b1 (j=0: all inputs + weights ready) or
///          b(1+j) (conv j-1 done), PRODUCES b(2+j)
/// list 0.1 (CMX DMA engine, wi[1]):
///   e0: last conv output (packed NHWC) -> user output (CONSUMES
///       b(N+1), PRODUCES b(N+2) = final barrier)
/// ```
///
/// Why ONE DPU work item with N chained variants (not N work items):
/// the golden blob's single DPU work item carries a TWO-variant chain
/// (eltwise + conv) linked by `var_cfg.next_sram_job` — the DPU engine
/// fetches the next SRAM job when the current one completes, and each
/// variant's own cbarrier/pbarrier masks are honored per variant (the
/// golden's var1 waits b2, a DMA-produced barrier that only fires after
/// var0 completed). This is the hardware-proven chaining mechanism, so
/// the chain emitter generalizes IT: variants execute in program order
/// (conv j before conv j+1 — no cross-engine deadlock is possible) and
/// each variant's wait mask states its true data dependency. All
/// bootstrap-time DDR DMAs (input, pad, every conv's weights) produce
/// b1; conv 0 is the only consumer (every later conv transitively runs
/// after b1 through the chain). Intermediates never touch DDR: conv
/// j's ODU output region IS conv (j+1)'s activation (DpuCmxPlan::
/// for_chain).
pub fn build_dpu_blob_gen_data(
    specs: &[DpuConvSpec],
    cfg: &DpuGenConfig,
    weights: &DpuChainWeights,
) -> Vec<u8> {
    let n = specs.len();
    assert!(n >= 1, "at least one conv");
    assert_eq!(n, weights.convs.len(), "one KG placement per conv");
    let kg_bytes: Vec<usize> = weights
        .convs
        .iter()
        .map(|p| p.kg_entry_count * p.kg_slot_bytes)
        .collect();
    let kg_tab_bytes: Vec<usize> = weights
        .convs
        .iter()
        .map(|p| p.kg_entry_count * 16)
        .collect();
    let (plans, _plan_end) = DpuCmxPlan::for_chain(specs, &kg_bytes, n, n);

    // Barrier plan (virtual ids): b0 = tick, b1 = inputs + all weights
    // ready, b(2+j) = conv j done, b(N+2) = final (terminal). The
    // managedBarrier VpuTaskBarrierMap entries carry the WI enqueue
    // schedule (vpu_nnrt_wlm.h:353-358): b0's entry enqueues the DPU
    // work item (work_item_idx=2, enqueue_count=1) — the golden's own
    // pattern (its b0 enqueues the DPU + shave work items), generalized
    // to N chained variants inside the one work item.
    let b_inputs = 1u64;
    let b_conv = |j: usize| -> u64 { 2 + j as u64 };
    let b_final = 2 + n as u64;

    // ONE DPU WORK ITEM PER LAYER (not a next_sram_job chain): the
    // real compiler's own multi-work-item pattern (the oracle
    // conv-relu-pool-conv blob runs 4 DPU work items driven by the
    // barrier map's enqueue entries; hardware-probed 2026-11-28: a
    // MAXPOOL variant inside a >=3-variant next_sram_job chain
    // deterministically corrupts its input region — the engine's
    // chained-workload handling of DW-mode tasks is broken on this
    // path, while the same pool as a single-variant work item is
    // bit-exact). Sequencing: the tick (b0) enqueues layer 0's work
    // item (the golden blob's own enqueue pattern); layer 0's variant
    // waits b1 (inputs + weights); layer j's work item is enqueued by
    // mb[b_conv(j-1)] (layer j-1's completion — the enqueue IS the
    // ordering, so layers j>0 carry no wait mask); the last layer's
    // post gates the result DMA.
    // Variant slots: 224-B variants at 64-B-aligned offsets (see
    // DpuTaskCfg::own_variant_addr); slot j sits at align64(224*j).
    let slot_off = |j: usize| -> u64 { align_up(224 * j, 64) as u64 };
    let invariant_bytes: Vec<u8> = (0..n)
        .flat_map(|j| {
            let task = DpuTaskCfg {
                inv_idx: j,
                workload_id: j as u32,
                own_variant_addr: plans[0].variant_addr + slot_off(j),
                wait_mask_lo: if j == 0 {
                    1 << b_inputs
                } else {
                    1 << b_conv(j - 1)
                },
                post_mask_lo: 1 << b_conv(j),
                // The invariant tail's group/mask bytes (the "deprecated_pad"
                // word): the real compiler writes the task's own 8-bit
                // reduced wait mask — group = the 1-based byte index of the
                // lowest nonzero byte of the 64-bit wait mask, mask = that
                // byte (reduceWaitMaskTo8bit, ELF/utils/utils.cpp:188-204,
                // written by lowerToRegBarrierCfgOpWithDPUInvariantParent,
                // lower_to_registers.hpp:751-756). Pinned against the oracle
                // conv-relu-pool-conv blob: eltwise real-wait 7 -> 0x8001,
                // conv0 real-wait 4 -> 0x1001, pool real-wait 3 -> 0x801,
                // conv1 real-wait 2 -> 0x401 — and the golden's own
                // eltwise/conv pair carries 0x201/0x401 for its b1/b2
                // waits, which is why the cloned 0x401 happened to match the
                // golden pair; our single-conv blobs' conv waits b1, so they
                // carry 0x201 under this rule.
                deprecated_pad: {
                    let m = if j == 0 {
                        1u64 << b_inputs
                    } else {
                        1u64 << b_conv(j - 1)
                    };
                    let mut group = 0u64;
                    let mut mask = 0u64;
                    for (g, byte) in m.to_le_bytes().iter().enumerate() {
                        if *byte != 0 {
                            group = (g + 1) as u64;
                            mask = *byte as u64;
                            break;
                        }
                    }
                    (mask << 8) | group
                },
                next_variant_addr: None,
            };
            let inv = gen_conv_invariant(&specs[j], &plans[j], &task);
            let var = gen_conv_variant(&specs[j], &plans[j], &task);
            let ib = unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) };
            let vb = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };
            ib.iter().chain(vb).copied().collect::<Vec<u8>>()
        })
        .collect();
    let (invariant_list_bytes, variant_list_bytes) = (
        (0..n)
            .flat_map(|j| invariant_bytes[576 * j..576 * j + 352].iter().copied())
            .collect::<Vec<u8>>(),
        // Variants at 64-B-aligned slots: variant j occupies
        // [slot_off(j), slot_off(j)+224) with zero padding between.
        {
            let mut v = Vec::with_capacity(slot_off(n - 1) as usize + 224);
            for j in 0..n {
                v.resize(slot_off(j) as usize, 0);
                v.extend_from_slice(&invariant_bytes[576 * j + 352..576 * j + 576]);
            }
            v
        },
    );

    let constant_bytes = &weights.constant_bytes;
    let kg_data_off: Vec<usize> = weights.convs.iter().map(|p| p.kg_data_off).collect();
    let kg_table_off: Vec<usize> = weights.convs.iter().map(|p| p.kg_table_off).collect();
    let pad_bytes = weights.pad_bytes;
    let act_bytes = specs[0].act_bytes();
    let last = &specs[n - 1];
    let out_bytes = last.out_bytes();

    let mk = |cfg_word: u64,
              w_src: u32,
              w_dst: u32,
              src: u64,
              dst: u64,
              prod: u64,
              cons: u64|
     -> DmaDescriptor40xx {
        DmaDescriptor40xx {
            cfg: cfg_word,
            width_src: w_src,
            width_dst: w_dst,
            src_word: src,
            dst_word: dst,
            barrier: [prod, cons, 0, 0],
            ..Default::default()
        }
    };
    // conv0's input DMA form (zgroup resolution): plain 1-D copy when the
    // packed input IS the activation format (C_in == 4 cm-compressed, or a
    // multiple of 16 where z-line == packed), else the 2-D scatter +
    // per-line zero-tail pair (golden dma[7]/[8] forms).
    let line_bytes0 = align_up(specs[0].c_in.max(1), 16) * 2;
    let dense_pad0 = !specs[0].is_cm_compressed() && line_bytes0 > specs[0].c_in * 2;
    let mut dma00 = vec![
        mk(
            DMA_CFG_1D_COPY,
            invariant_list_bytes.len() as u32,
            invariant_list_bytes.len() as u32,
            0,
            plans[0].invariant_addr,
            0,
            0,
        ), // d0
        mk(
            DMA_CFG_1D_COPY,
            variant_list_bytes.len() as u32,
            variant_list_bytes.len() as u32,
            0,
            plans[0].variant_addr,
            0,
            0,
        ), // d1
        mk(DMA_CFG_B0_TICK, 0, 0, 0, 0, 1, 0), // d2 (b0)
        if dense_pad0 {
            let payload = (specs[0].c_in * 2) as u32;
            let rows = (specs[0].in_h * specs[0].in_w) as u32;
            let mut d = mk(
                DMA_CFG_2D_ACT_SWIZZLE,
                act_bytes as u32,
                payload,
                0,
                plans[0].act_addr,
                2,
                1,
            );
            d.dim_size_1_dst = rows - 1;
            d.stride_dst_1 = line_bytes0 as u32;
            d
        } else {
            mk(
                DMA_CFG_1D_COPY,
                act_bytes as u32,
                act_bytes as u32,
                0,
                plans[0].act_addr,
                2,
                1,
            )
        }, // d3 (input; cons b0, prod b1)
        if dense_pad0 {
            let pad_payload = (line_bytes0 - specs[0].c_in * 2) as u32;
            let rows = (specs[0].in_h * specs[0].in_w) as u32;
            let mut d = mk(
                DMA_CFG_2D_PAD_SCATTER,
                pad_bytes as u32,
                pad_payload,
                0,
                plans[0].act_addr + (specs[0].c_in * 2) as u64,
                2,
                0,
            );
            d.dim_size_1_dst = rows - 1;
            d.stride_dst_1 = line_bytes0 as u32;
            d
        } else {
            mk(
                DMA_CFG_1D_COPY,
                pad_bytes as u32,
                pad_bytes as u32,
                0,
                plans[0].act_addr + act_bytes as u64,
                2,
                0,
            )
        }, // d4 (act pad; prod b1)
    ];
    let mut b1_producers = 2u16; // input + pad DMAs (+2 per conv with weights)
                                 // Per-layer KG DMA descriptor ordinals (None for MAXPOOL layers —
                                 // no weights to DMA; the reloc loop must match the descriptors that
                                 // actually exist).
    let mut kg_dma: Vec<Option<(usize, usize)>> = Vec::with_capacity(n);
    for j in 0..n {
        if kg_bytes[j] == 0 && kg_tab_bytes[j] == 0 {
            kg_dma.push(None);
            continue; // MAXPOOL layer: no weights to DMA
        }
        let mut di = usize::MAX;
        let mut ti = usize::MAX;
        if kg_bytes[j] > 0 {
            b1_producers += 1;
            di = dma00.len();
            dma00.push(mk(
                DMA_CFG_1D_WT,
                kg_bytes[j] as u32,
                kg_bytes[j] as u32,
                0,
                plans[j].wt_base + plans[j].kg_data_off as u64,
                2,
                0,
            )); // KG data (prod b1)
        }
        if kg_tab_bytes[j] > 0 {
            b1_producers += 1;
            ti = dma00.len();
            dma00.push(mk(
                DMA_CFG_1D_KGTAB,
                kg_tab_bytes[j] as u32,
                kg_tab_bytes[j] as u32,
                0,
                plans[j].kg_table_addr,
                2,
                0,
            )); // KG table (prod b1)
        }
        kg_dma.push(Some((di, ti)));
    }
    // e0: gather the packed output of the LAST conv from its z-padded ODU
    // lines: per output position, the first C_out*2 bytes of its
    // align16(C_out)*2-B line (the ODU writes [H][W][align16(C_out)] —
    // 32 B for C_out <= 16, the golden's e1 is the rows=1 degenerate
    // case of this 2D form with C_out=4, 1x1 output).
    let e0 = DmaDescriptor40xx {
        cfg: DMA_CFG_2D_GATHER,
        width_src: (last.c_out * 2) as u32,
        width_dst: out_bytes as u32,
        src_word: plans[n - 1].odu_out_addr,
        dst_word: 0,
        barrier: [1 << b_final, 1 << b_conv(n - 1), 0, 0],
        dim_size_1_src: (last.out_h() * last.out_w()) as u32 - 1,
        dim_size_1_dst: 0,
        stride_src_1: (align_up(last.c_out.max(1), 16) * 2) as u32,
        stride_dst_1: 0,
        ..Default::default()
    };
    let dma01 = [e0];
    let mut dma00_bytes = Vec::new();
    for d in &dma00 {
        dma00_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(d as *const _ as *const u8, 192)
        });
        dma00_bytes.extend_from_slice(&[0u8; 32]);
    }
    let mut dma01_bytes = Vec::new();
    for d in &dma01 {
        dma01_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(d as *const _ as *const u8, 192)
        });
        dma01_bytes.extend_from_slice(&[0u8; 32]);
    }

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
    // managedBarrier = task_configs, indexed by virtual barrier id
    // (vpu_nnrt_wlm.h:353-358): [b0 tick | b1 inputs+weights | b(2+j)
    // conv j done ... | b(N+2) terminal].
    let mut managed_barriers = vec![
        // b0: tick -> input DMA; enqueue ALL n DPU work items at once
        // (the golden's own pattern: mb[0] carries work_item_idx = 2,
        // enqueue_count = 2 for its DPU + shave; here count = n). Each
        // layer's variant then waits its own data barrier, so the
        // execution order is barrier-driven.
        bm(1, 1, 0, 2, n as u32),
        bm(b1_producers, 1, 1, 0, 0), // b1: input + pad + per-conv KG pairs -> conv0's variant
    ];
    for j in 0..n {
        // b(2+j): layer j done -> the next layer's variant, the bounce
        // DMA (pool->consumer), or the result DMA for the last layer.
        managed_barriers.push(bm(1, 1, (2 + j) as u8, 0, 0));
    }
    managed_barriers.push(bm(1, 0, b_final as u8, 0, 0)); // terminal
    let mut mb_bytes = Vec::new();
    for b in &managed_barriers {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    let mut work_items = vec![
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
    ];
    for j in 0..n {
        // One DPU work item per layer: the variant list pointer targets
        // this layer's variant slot (each variant terminates — no
        // next_sram_job chain).
        work_items.push(VpuWorkItem {
            wi_desc_ptr: plans[0].variant_addr + slot_off(j),
            type_: 0, // DPU
            unit: 0,
            sub_unit: 0,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        });
    }
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }

    let n_barriers = n + 3;
    let initial_barriers: Vec<u8> = (0..n_barriers as u32)
        .flat_map(|b| b.to_le_bytes())
        .collect();

    let nnrt_config = VpuNNRTConfig::default();
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = b_final as u32;
    mmi.work_items.count = (2 + n) as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = n_barriers as u64;
    mmi.nnrt_config.count = 1;
    mmi.dpu_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0; // LEGACY
    mmi.bootstrap_workitems_count = 2;

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = 1;
    mi.invariants[0].count = n as u64;
    mi.variants[0].count = 0; // found via the work item's CMX pointer (golden quirk)
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // Metadata: input [1,C,H,W] f16 in conv0's native packed-NHWC
    // physical layout (strides describe it), output likewise for the
    // last conv.
    let input = {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [
            1,
            specs[0].c_in as u32,
            specs[0].in_h as u32,
            specs[0].in_w as u32,
            0,
            0,
            0,
            0,
        ];
        t.dimensions_size = 4;
        t.strides = [
            (specs[0].c_in * specs[0].in_h * specs[0].in_w) as u64,
            1,
            (specs[0].in_w * specs[0].c_in) as u64,
            specs[0].c_in as u64,
            0,
            0,
            0,
            0,
            0,
        ];
        t.strides_size = 4;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let nm = cfg.input_name.len().min(255);
        t.name[..nm].copy_from_slice(&cfg.input_name.as_bytes()[..nm]);
        t
    };
    let output = {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [
            1,
            last.c_out as u32,
            last.out_h() as u32,
            last.out_w() as u32,
            0,
            0,
            0,
            0,
        ];
        t.dimensions_size = 4;
        t.strides = [
            (last.c_out * last.out_h() * last.out_w()) as u64,
            1,
            (last.out_w() * last.c_out) as u64,
            last.c_out as u64,
            0,
            0,
            0,
            0,
            0,
        ];
        t.strides_size = 4;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let nm = cfg.output_name.len().min(255);
        t.name[..nm].copy_from_slice(&cfg.output_name.as_bytes()[..nm]);
        t
    };
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-dpu-gen-conv");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer (same shape as
    // workload_dpu's builder) -----------------------------------------------
    let mut writer = Writer::new();
    let mut add_data_section =
        |writer: &mut Writer, name: &str, ty: u32, flags: u64, align: u64, size: u64| -> usize {
            let sec = writer.add_binary_data_section::<u8>(name, ty);
            writer.section_mut(sec).set_flags(flags);
            writer.section_mut(sec).set_addr_align(align);
            writer.section_mut(sec).set_size(size);
            sec
        };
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
        invariant_list_bytes.len() as u64,
    );
    let var_sec = add_data_section(
        &mut writer,
        "task.dpu.variant.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        variant_list_bytes.len() as u64,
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
        act_bytes as u64,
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
        out_bytes as u64,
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

    let rlt_mi = add_rela_section(
        &mut writer,
        ".rlt.mappedInference",
        SHF_INFO_LINK,
        mi_sec,
        symtab,
    );
    for (offset, sym) in [
        (88u64, s_dma00),
        (328, s_dma01),
        (568, s_inv),
        (808, s_var),
        (1568, s_mb),
        (1712, s_mmi),
        (1760, s_wi),
        (1800, s_mb),
        (2080, s_ib),
        (2120, s_nc),
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }
    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0);
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0);

    let rlt_d00 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.0",
        SHF_INFO_LINK,
        dma00_sec,
        symtab,
    );
    for i in 0..(dma00.len() - 1) as u64 {
        add_reloc(&mut writer, rlt_d00, i * 224, s_dma00, (i + 1) * 224);
    }
    // Sources: d0 <- invariants, d1 <- variants, d2 (tick) <- constant
    // scratch tail, d3 <- user input (JIT), d4 <- conv0 pad zeros,
    // d(5+2j) <- conv j KG data, d(6+2j) <- conv j KG table.
    add_reloc(&mut writer, rlt_d00, 0 * 224 + 40, s_inv, 0);
    add_reloc(&mut writer, rlt_d00, 1 * 224 + 40, s_var, 0);
    add_reloc(
        &mut writer,
        rlt_d00,
        2 * 224 + 40,
        s_const,
        constant_bytes.len() as u64 - 64,
    );
    add_reloc(
        &mut writer,
        rlt_d00,
        2 * 224 + 48,
        s_const,
        constant_bytes.len() as u64 - 64,
    );
    add_reloc(&mut writer, rlt_d00, 4 * 224 + 40, s_const, 0);
    for j in 0..n {
        if let Some((di, ti)) = kg_dma[j] {
            if di != usize::MAX {
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    di as u64 * 224 + 40,
                    s_const,
                    kg_data_off[j] as u64,
                );
            }
            if ti != usize::MAX {
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    ti as u64 * 224 + 40,
                    s_const,
                    kg_table_off[j] as u64,
                );
            }
        }
    }

    let rlt_d01 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.1",
        SHF_INFO_LINK,
        dma01_sec,
        symtab,
    );
    // (single descriptor: no link chain)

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
    add_reloc(&mut writer, rlt_out, 0 * 224 + 48, s_out, 0); // e0.dst <- user output
    let _ = rlt_d01;

    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    for (sec, data) in [
        (note_abi_sec, &note_abi[..]),
        (note_mi_sec, &note_mi[..]),
        (netdesc_sec, &netdesc[..]),
        (plat_sec, &platform_info[..]),
        (const_sec, &constant_bytes[..]),
        (inv_sec, &invariant_list_bytes[..]),
        (var_sec, &variant_list_bytes[..]),
        (dma00_sec, &dma00_bytes[..]),
        (dma01_sec, &dma01_bytes[..]),
        (mb_sec, &mb_bytes[..]),
        (wi_sec, &wi_bytes[..]),
        (ib_sec, &initial_barriers[..]),
        (mi_sec, &mi_bytes[..]),
        (nc_sec, &nnrt_config_bytes[..]),
    ] {
        writer.section_mut(sec).append_data_bytes(data).unwrap();
    }
    blob
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The golden blob's DPU task sections (shared with workload_dpu's
    /// fixture test).
    mod golden_fixture {
        pub const INVARIANT: &[u8; 704] = include_bytes!("dpu_golden_invariant.bin");
        pub const VARIANT: &[u8; 448] = include_bytes!("dpu_golden_variant.bin");
    }

    // THE REPRODUCTION GATE: the parameterized generator, fed the golden
    // conv's parameters + the golden CMX plan + the golden dataflow, must
    // reproduce the golden blob's conv invariant/variant BYTE-EXACT.
    #[test]
    fn gen_reproduces_golden_conv_task_pair() {
        let spec = DpuConvSpec::golden();
        let plan = DpuCmxPlan::golden();
        let task = DpuTaskCfg {
            own_variant_addr: plan.variant_addr + 224 * 1 as u64,
            inv_idx: 1, // the conv is invariant[1] (the eltwise is [0])
            workload_id: 1,
            wait_mask_lo: 0x4,  // b2: weights + act ready
            post_mask_lo: 0x10, // b4: conv done
            deprecated_pad: 0x401,
            next_variant_addr: None,
        };
        let inv = gen_conv_invariant(&spec, &plan, &task);
        let var = gen_conv_variant(&spec, &plan, &task);
        let inv_bytes = unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) };
        let var_bytes = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };
        assert_eq!(
            inv_bytes,
            &golden_fixture::INVARIANT[352..704],
            "conv invariant"
        );
        assert_eq!(
            var_bytes,
            &golden_fixture::VARIANT[224..448],
            "conv variant"
        );
    }

    // Cross-check against the hardcoded emitter: the parameterized path
    // and workload_dpu's golden decode must produce identical structs.
    #[test]
    fn gen_matches_hardcoded_conv_emitter() {
        let spec = DpuConvSpec::golden();
        let plan = DpuCmxPlan::golden();
        let task = DpuTaskCfg {
            own_variant_addr: plan.variant_addr + 224 * 1 as u64,
            inv_idx: 1,
            workload_id: 1,
            wait_mask_lo: 0x4,
            post_mask_lo: 0x10,
            deprecated_pad: 0x401,
            next_variant_addr: None,
        };
        let inv = gen_conv_invariant(&spec, &plan, &task);
        let var = gen_conv_variant(&spec, &plan, &task);
        let want_inv = crate::workload_dpu::conv_invariant();
        let want_var = crate::workload_dpu::conv_variant();
        let inv_bytes = unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) };
        let var_bytes = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };
        let want_inv_bytes =
            unsafe { std::slice::from_raw_parts(&want_inv as *const _ as *const u8, 352) };
        let want_var_bytes =
            unsafe { std::slice::from_raw_parts(&want_var as *const _ as *const u8, 224) };
        assert_eq!(inv_bytes, want_inv_bytes);
        assert_eq!(var_bytes, want_var_bytes);
    }

    // The fused-Relu PPE register delta: exactly two words change vs the
    // NOOP invariant of the same spec/plan/task — ppe_fp_cfg gains
    // ppe_fp_prelu_en (bit 5) and ppe_fp_prelu carries f32 -0.0. Everything
    // else (the int-side ppe_prelu mult=1, ppe_fp_scale=0 with the
    // table-driven override, ppe_misc, the variant) is byte-identical —
    // the FP_FP bypass argument of expand_dpu_config_invariant_ppe.cpp.
    #[test]
    fn relu_ppe_register_pins() {
        let mut spec = DpuConvSpec::second();
        let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
        let task = DpuTaskCfg {
            own_variant_addr: plan.variant_addr + 224 * 0 as u64,
            inv_idx: 0,
            workload_id: 0,
            wait_mask_lo: 0x2,
            post_mask_lo: 0x4,
            deprecated_pad: 0x401,
            next_variant_addr: None,
        };
        let noop_inv = gen_conv_invariant(&spec, &plan, &task);
        spec.post_op = DpuPostOp::Relu;
        let relu_inv = gen_conv_invariant(&spec, &plan, &task);
        let rr = relu_inv.registers; // packed struct: copy, never reference
        let (ppe_fp_cfg, ppe_fp_prelu, ppe_prelu, ppe_fp_scale, ppe_scale_ctrl, ppe_misc) = (
            rr.ppe_fp_cfg,
            rr.ppe_fp_prelu,
            rr.ppe_prelu,
            rr.ppe_fp_scale,
            rr.ppe_scale_ctrl,
            rr.ppe_misc,
        );
        assert_eq!(ppe_fp_cfg, 0x1 | (1 << 5));
        assert_eq!(ppe_fp_prelu, 0x8000_0000); // f32 -0.0
                                               // The int-side prelu and the FP scale are untouched (bypassed /
                                               // table-driven for FP_FP CONV).
        assert_eq!(ppe_prelu, 1 << 16);
        assert_eq!(ppe_fp_scale, 0);
        assert_eq!(ppe_scale_ctrl, 1);
        assert_eq!(ppe_misc, 1 << 7);
        // Byte diff: only offsets 176 (ppe_fp_prelu) and 184 (ppe_fp_cfg)
        // differ between the two invariants.
        let noop_b = unsafe { std::slice::from_raw_parts(&noop_inv as *const _ as *const u8, 352) };
        let relu_b = unsafe { std::slice::from_raw_parts(&relu_inv as *const _ as *const u8, 352) };
        let diffs: Vec<usize> = (0..352).filter(|&k| noop_b[k] != relu_b[k]).collect();
        assert_eq!(diffs, vec![183, 184], "unexpected PPE delta: {diffs:?}");
        // The variant is unaffected (the post-op lives on the invariant).
        let v_noop = gen_conv_variant(&DpuConvSpec::second(), &plan, &task);
        let v_relu = gen_conv_variant(&spec, &plan, &task);
        let v_noop_b = unsafe { std::slice::from_raw_parts(&v_noop as *const _ as *const u8, 224) };
        let v_relu_b = unsafe { std::slice::from_raw_parts(&v_relu as *const _ as *const u8, 224) };
        assert_eq!(v_noop_b, v_relu_b);
    }

    // Field-level spot checks of the derivations on the SECOND shape: the
    // values the compiler rules predict for 16->16ch, 3x3, pad 1.
    #[test]
    fn second_shape_derived_fields() {
        let spec = DpuConvSpec::second();
        assert_eq!(spec.out_h(), 8);
        assert_eq!(spec.out_w(), 8);
        assert_eq!(spec.cm_sp_pattern(), 0); // C_in >= 16: no cm compression
        assert_eq!(spec.tensor_z(), 16);
        assert_eq!(spec.kg_stride(), 16 * 9 * 2); // 288 B (z-padded per KG)
        assert_eq!(spec.kg_count(), 16);
        assert_eq!(spec.weight_size(), 9 * 16); // KX*KY*C_in
        assert_eq!(spec.act_bytes(), 8 * 8 * 16 * 2);
        assert_eq!(spec.out_bytes(), 8 * 8 * 16 * 2);

        let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
        let task = DpuTaskCfg {
            own_variant_addr: plan.variant_addr + 224 * 0 as u64,
            inv_idx: 0,
            workload_id: 0,
            wait_mask_lo: 0x2,
            post_mask_lo: 0x4,
            deprecated_pad: 0x401,
            next_variant_addr: None,
        };
        let inv = gen_conv_invariant(&spec, &plan, &task);
        let r = &inv.registers;
        let (z_config, kernel_pad_cfg, tensor_size0, tensor_size1, odu_cfg, te_dim0, te_dim1) = (
            r.z_config,
            r.kernel_pad_cfg,
            r.tensor_size0,
            r.tensor_size1,
            r.odu_cfg,
            r.te_dim0,
            r.te_dim1,
        );
        // z_config: addr_format_sel only (no cm pattern).
        assert_eq!(z_config, 0x8000_0000);
        // kernel_pad_cfg: 3x3 kernel, all four pads enabled, dense,
        // dynamic_bw, no layer1 bits (C_in >= 16), rst_ctxt.
        assert_eq!(
            kernel_pad_cfg,
            (3 << 5) | (3 << 9) | 0x1E | (1 << 15) | (1 << 16) | (1 << 21) | (1 << 30)
        );
        assert_eq!(tensor_size0, 8 | (8 << 14));
        assert_eq!(tensor_size1, 16);
        // odu: FP16 + write_ac + NTHW_16, dense mode.
        assert_eq!(odu_cfg, 4 | (1 << 17) | (3 << 25));
        assert_eq!(te_dim0, 7 | (15 << 13));
        assert_eq!(te_dim1, 7);

        let var = gen_conv_variant(&spec, &plan, &task);
        let vr = &var.registers;
        let (
            workload_size0,
            workload_size1,
            offset_addr,
            weight_size,
            weight_num,
            te_end0,
            te_end1,
            dpu_cfg,
            var_cfg,
        ) = (
            vr.workload_size0,
            vr.workload_size1,
            vr.offset_addr,
            vr.weight_size,
            vr.weight_num,
            vr.te_end0,
            vr.te_end1,
            vr.dpu_cfg,
            vr.var_cfg,
        );
        assert_eq!(workload_size0, 8 | (8 << 14));
        // z=16 + pad counts 1/1/1/1 at bits 14/17/20/23.
        assert_eq!(
            workload_size1,
            16 | (1 << 14) | (1 << 17) | (1 << 20) | (1 << 23)
        );
        assert_eq!(
            offset_addr,
            3 | (1 << 4) | (1 << 13) | (1 << 14) | (1 << 30)
        );
        assert_eq!(weight_size, 144);
        assert_eq!(weight_num, 16);
        assert_eq!(te_end0, 7 | (15 << 13));
        assert_eq!(te_end1, 7);
        assert_eq!(dpu_cfg & 0xFF, 0x43);
        assert_eq!(var_cfg, 1 << 14);
    }

    // The KG table + data layout for the second shape: KG k at
    // kg_data_off + 144*k, entry k = {offset, 0x00ffffff, 1.0, 0}, weight
    // swizzle p = C_in*(ky*KW+kx) + i.
    #[test]
    fn second_shape_constant_data() {
        let spec = DpuConvSpec::second();
        let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
        let (c, kg_data_off, kg_table_off, pad_bytes) =
            build_constant_data_gen(&spec, &plan, &|o, i, ky, kx| {
                default_weights(&spec, o, i, ky, kx)
            });
        assert_eq!(pad_bytes, plan.act_region_bytes - spec.act_bytes());
        // KG table entries.
        for k in 0..16usize {
            let off = kg_table_off + 16 * k;
            assert_eq!(
                u32::from_le_bytes(c[off..off + 4].try_into().unwrap()),
                (0x240 + 288 * k) as u32,
                "KG[{k}] offset"
            );
            assert_eq!(
                u32::from_le_bytes(c[off + 4..off + 8].try_into().unwrap()),
                0x00ff_ffff
            );
            assert_eq!(
                f32::from_le_bytes(c[off + 8..off + 12].try_into().unwrap()),
                1.0
            );
        }
        // All 16 KGs are real (C_out == 16): KG 0 and KG 15 both carry data.
        assert!(c[kg_data_off..kg_data_off + 144].iter().any(|&b| b != 0));
        assert!(c[kg_data_off + 144 * 15..kg_data_off + 144 * 16]
            .iter()
            .any(|&b| b != 0));
        // The golden shape (C_out=4 < 16): KGs 4..15 read the zero tail.
        let gspec = DpuConvSpec::golden();
        let gplan = DpuCmxPlan::for_spec(&gspec, 1, 1);
        let (gc, gkg_data_off, _, _) = build_constant_data_gen(&gspec, &gplan, &|o, i, ky, kx| {
            default_weights(&gspec, o, i, ky, kx)
        });
        let gstride = gspec.kg_stride();
        for k in 4..16usize {
            let off = gkg_data_off + gstride * k;
            assert!(
                gc[off..off + gstride].iter().all(|&b| b == 0),
                "golden KG[{k}]"
            );
        }
        // The swizzle: KG 0 element p = 16*(ky*3+kx) + i holds W[0][i][ky][kx].
        for ky in 0..3usize {
            for kx in 0..3usize {
                for i in 0..16usize {
                    let p = 16 * (ky * 3 + kx) + i;
                    let bits = u16::from_le_bytes(
                        c[kg_data_off + 2 * p..kg_data_off + 2 * p + 2]
                            .try_into()
                            .unwrap(),
                    );
                    let expect = crate::workload_dpu::f32_to_f16_bits_generic_pub(default_weights(
                        &spec, 0, i, ky, kx,
                    ));
                    assert_eq!(bits, expect, "W[0][{i}][{ky}][{kx}]");
                }
            }
        }
    }

    // The CPU reference is self-consistent with the golden reference for
    // the golden shape (packed NHWC == NCHW for 1x1 output... instead:
    // check the reference against a hand-computed value for the second
    // shape with constant weights = 1 and a delta input).
    #[test]
    fn reference_conv_gen_matches_hand_computation() {
        let spec = DpuConvSpec::second();
        // All weights 1, input value = (h*8+w) at every channel: out =
        // sum over the 3x3 window (with zero pad) of the 8 channels.
        let input: Vec<u16> = (0..spec.in_h * spec.in_w)
            .flat_map(|p| {
                let v = (p / spec.in_w * 8 + p % spec.in_w + 1) as f32;
                [v; 16]
            })
            .map(|v| crate::workload_dpu::f32_to_f16_bits_generic_pub(v))
            .collect();
        let out = conv_reference_gen(&spec, &input, &|_, _, _, _| 1.0);
        let f = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        // out(0,0): window (-1..1)^2 -> real (0..1)^2: values 1,2,9,10
        // x 16 channels = 22*16 = 352.
        assert_eq!(f(out[0]), 352.0);
        // out(1,1): full 3x3 window, values (r*8+c+1) for r,c in 0..2:
        // 1,2,3 / 9,10,11 / 17,18,19 = 90; x 16 channels = 1440.
        assert_eq!(f(out[(1 * 8 + 1) * 16]), 1440.0);
    }

    // Structural round-trip of the generated blob (second shape).
    #[test]
    fn gen_blob_roundtrip_second_shape() {
        let spec = DpuConvSpec::second();
        let blob = build_dpu_blob_gen(
            &spec,
            &DpuGenConfig {
                input_name: "input",
                output_name: "output",
            },
        );
        let elf = ElfFile::parse(&blob).unwrap();
        assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 352);
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 224);
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 7 * 224);
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 1 * 224);
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            4 * 24
        );
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 3 * 64);
        // The DPU work item points at the variant list.
        let wi = elf.find("program.workItem").unwrap();
        let ptr = u64::from_le_bytes(wi.data[128..136].try_into().unwrap());
        let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
        assert_eq!(ptr, plan.variant_addr);
        // The variant's weight_start matches the KG table address.
        let var = elf.find("task.dpu.variant.0.0").unwrap();
        assert_eq!(
            u32::from_le_bytes(var.data[188..192].try_into().unwrap()),
            (plan.kg_table_addr & 0x1F_FFFF) as u32
        );
        // d3 destination = the activation base; d4 = the pad tail.
        let d00 = elf.find("task.dma.0.0").unwrap();
        let dst =
            |i: usize| u64::from_le_bytes(d00.data[i * 224 + 48..i * 224 + 56].try_into().unwrap());
        assert_eq!(dst(3), plan.act_addr);
        assert_eq!(dst(4), plan.act_addr + spec.act_bytes() as u64);
        assert_eq!(dst(5), plan.wt_base + plan.kg_data_off as u64);
        assert_eq!(dst(6), plan.kg_table_addr);
    }

    // --- the z-group rule (2026-11-27): format selection + oracle fixtures ---

    /// The format-selection table the real compiler obeys (f16, dense
    /// const weights): cm compression at exactly C_in == 4, the dense
    /// channel-expanded path everywhere else below 16 —
    /// aligned_channels_ops.cpp:57-58 + expand_activation_channels.cpp,
    /// oracle-verified for C_in 1..16 (see is_cm_compressed's doc).
    #[test]
    fn zgroup_format_selection() {
        for c_in in 1..=16usize {
            let spec = DpuConvSpec {
                task: DpuTaskType::Conv,
                c_in,
                ..DpuConvSpec::zgroup()
            };
            let compressed = c_in == 4;
            assert_eq!(spec.is_cm_compressed(), compressed, "C_in={c_in}");
            assert_eq!(
                spec.cm_sp_pattern(),
                if compressed { 0xF } else { 0 },
                "C_in={c_in}"
            );
            assert_eq!(
                spec.kg_ic(),
                if compressed { c_in } else { 16 },
                "C_in={c_in}"
            );
            assert_eq!(
                spec.kg_stride(),
                (if compressed { c_in } else { 16 }) * 9 * 2,
                "C_in={c_in}"
            );
            // tensor_size_z / workload_size_z are the expanded 16 for every
            // C_in < 16 (the oracle blobs' tensor_size1 == 16 throughout).
            assert_eq!(spec.tensor_z(), 16, "C_in={c_in}");
            // weight_size = KY*KX*IC_stored.
            assert_eq!(spec.weight_size(), 9 * if compressed { 16 } else { 16 });
            // The activation region is the z-padded line extent.
            assert_eq!(spec.act_region_bytes(), 8 * 8 * 32);
        }
        // The invariant's layer1 bits (layer1_wt_sp_ins + layer1_cmp_en)
        // are compression-only: the zgroup (C_in=8) invariant must NOT
        // carry them, the golden (C_in=4) must.
        let mk = |c_in: usize| {
            let spec = DpuConvSpec {
                task: DpuTaskType::Conv,
                c_in,
                ..DpuConvSpec::zgroup()
            };
            let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
            let task = DpuTaskCfg {
                own_variant_addr: plan.variant_addr + 224 * 0 as u64,
                inv_idx: 0,
                workload_id: 0,
                wait_mask_lo: 0x2,
                post_mask_lo: 0x4,
                deprecated_pad: 0x401,
                next_variant_addr: None,
            };
            gen_conv_invariant(&spec, &plan, &task).registers
        };
        let z = mk(8);
        let (kpc_z, zcfg_z) = (z.kernel_pad_cfg, z.z_config);
        assert_eq!(kpc_z & ((1 << 23) | (1 << 24)), 0);
        assert_eq!(zcfg_z, 0x8000_0000);
        let g = mk(4);
        let (kpc_g, zcfg_g) = (g.kernel_pad_cfg, g.z_config);
        assert_eq!(kpc_g & ((1 << 23) | (1 << 24)), (1 << 23) | (1 << 24));
        assert_eq!(zcfg_g, 0x8000_0000 | (0xF << 13));
    }

    /// The REAL compiler's own output for the 8->16ch 3x3 pad-1 8x8 conv
    /// (the oracle blob, see is_cm_compressed's doc): the conv
    /// invariant/variant pin the format — no cm pattern, no layer1 bits,
    /// tensor_z 16, weight_size 9*16, KG count 16, workload z 16. The
    /// fixtures are the decoded sections of the compiler-emitted blob
    /// (task.dpu.invariant.0.0[2] / task.dpu.variant.0.0[2]).
    #[test]
    fn zgroup_oracle_c8_fixture() {
        let inv_bytes = include_bytes!("dpu_zgroup_oracle_c8_invariant.bin");
        let var_bytes = include_bytes!("dpu_zgroup_oracle_c8_variant.bin");
        let inv: &VpuDPUInvariant = unsafe { &*(inv_bytes.as_ptr() as *const VpuDPUInvariant) };
        let var: &VpuDPUVariant = unsafe { &*(var_bytes.as_ptr() as *const VpuDPUVariant) };
        let r = inv.registers;
        // 3x3 kernel, dynamic_bw, rst_ctxt — but NO layer1 bits and NO
        // cm pattern: the dense channel-expanded path.
        let (kpc, zcfg, ts1, act0) = (
            r.kernel_pad_cfg,
            r.z_config,
            r.tensor_size1,
            r.act_offset[0],
        );
        assert_eq!((kpc >> 5) & 0xF, 3);
        assert_eq!((kpc >> 9) & 0xF, 3);
        assert_eq!(kpc & ((1 << 23) | (1 << 24)), 0);
        assert_eq!(zcfg, 0x8000_0000);
        // The channel-expanded tensor view: Z = 16 for C_in = 8.
        assert_eq!(ts1, 16);
        assert_eq!(act0, 0x18c00);
        let vr = var.registers;
        // workload z = 16; weight_size = 9*16 (KY*KX*IC_stored);
        // weight_num = align16(C_out) = 16; output tile z = 15.
        let (ws1, wsize, wnum, wstart, te_e0) = (
            vr.workload_size1,
            vr.weight_size,
            vr.weight_num,
            vr.weight_start,
            vr.te_end0,
        );
        assert_eq!(ws1 & 0x3FFF, 16);
        assert_eq!(wsize, 144);
        assert_eq!(wnum, 16);
        assert_eq!(wstart, 0x18000);
        assert_eq!((te_e0 >> 13) & 0x1FFF, 15);
    }

    /// The generated z-group blob: the input DMA pair is the 2-D
    /// scatter + per-line pad scatter (the golden dma[7]/[8] forms), and
    /// the KG data region is z-padded (stride 288 B for 8ch 3x3).
    #[test]
    fn zgroup_blob_scatter_and_roundtrip() {
        let spec = DpuConvSpec::zgroup();
        let blob = build_dpu_blob_gen(
            &spec,
            &DpuGenConfig {
                input_name: "input",
                output_name: "output",
            },
        );
        let elf = ElfFile::parse(&blob).unwrap();
        let d00 = elf.find("task.dma.0.0").unwrap();
        let d = &d00.data;
        let cfg = |i: usize| u64::from_le_bytes(d[i * 224 + 16..i * 224 + 24].try_into().unwrap());
        let w = |i: usize, o: usize| {
            u32::from_le_bytes(d[i * 224 + o..i * 224 + o + 4].try_into().unwrap())
        };
        // d3: 2-D act swizzle — packed 1024 B source, 16-B payload rows at
        // 32-B line stride.
        assert_eq!(cfg(3), 0x0003_0000_BFFF_F001);
        assert_eq!(w(3, 24), 1024); // width_src = H*W*C_in*2
        assert_eq!(w(3, 28), 16); // width_dst = C_in*2
        assert_eq!(w(3, 100), 63); // dim_size_1_dst = H*W-1
        assert_eq!(w(3, 108), 32); // stride_dst_1 = the z-line stride
                                   // d4: 2-D pad scatter — 1024 B of zeros, 16-B tail rows at 32-B
                                   // stride, starting C_in*2 into each line.
        assert_eq!(cfg(4), 0x0005_0000_BFFF_F001);
        assert_eq!(w(4, 24), 1024); // H*W*(16-C_in)*2
        assert_eq!(w(4, 28), 16); // line tail payload
        assert_eq!(w(4, 100), 63);
        assert_eq!(w(4, 108), 32);
        // The KG data region: 16 KGs x 288 B (z-padded per position).
        let plan = DpuCmxPlan::for_spec(&spec, 1, 1);
        assert_eq!(
            plan.kg_data_off as usize + spec.kg_count() * spec.kg_stride(),
            0x240 + 16 * 288
        );
        // The user-facing contract is unchanged: packed-NHWC input/output.
        let mi = elf.find("program.mapped_inference").unwrap();
        assert!(mi.data.len() >= 1728);
    }
}

mod maxpool_tests {
    use super::*;

    /// The MNIST pool geometry as a pool spec: 2x2 s2 on the conv's
    /// 16-channel ODU output.
    fn pool2x2() -> DpuConvSpec {
        DpuConvSpec {
            task: DpuTaskType::MaxPool,
            c_in: 16,
            c_out: 16,
            kernel_h: 2,
            kernel_w: 2,
            stride_y: 2,
            stride_x: 2,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            in_h: 8,
            in_w: 8,
            post_op: DpuPostOp::None,
        }
    }

    /// The MAXPOOL invariant register deltas vs CONV — the field pins.
    /// Every value's derivation: lowerToRegIDUWorkloadCfgOp's MAXPOOL
    /// arm (lower_to_registers.hpp:366-373) + configureWeights' forced
    /// wtSparse (expand_dpu_config_invariant_idu.cpp:118-131) +
    /// configureDepthWiseCfg (:236-240) + the wt_offset input-placeholder
    /// reloc (NPUReg40XX/ops/dpu.cpp:112-115).
    #[test]
    fn maxpool_invariant_field_pins() {
        let conv = DpuConvSpec::second(); // 16ch 3x3 p1 8x8 — same geometry class
        let pool = pool2x2();
        let plan = DpuCmxPlan::for_spec(&pool, 1, 1);
        let mk = |s: &DpuConvSpec| {
            let task = DpuTaskCfg {
                inv_idx: 0,
                workload_id: 0,
                own_variant_addr: plan.variant_addr,
                wait_mask_lo: 1,
                post_mask_lo: 2,
                deprecated_pad: 0x401,
                next_variant_addr: None,
            };
            gen_conv_invariant(s, &plan, &task)
        };
        // (packed-struct fields are read through the serialized bytes)
        let bytes = |s: &DpuConvSpec| {
            let inv = mk(s);
            unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352).to_vec() }
        };
        let w = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let p = bytes(&pool);
        // tensor_mode: workload_operation = 0b10 (bits 14-15) + dw_input
        // (bit 12); zm_input (bit 11) stays.
        let tmode = w(&p, 52);
        assert_eq!((tmode >> 14) & 0x3, 0b10);
        assert_eq!((tmode >> 12) & 1, 1);
        assert_eq!((tmode >> 11) & 1, 1, "zm_input stays set");
        // kernel_pad_cfg: wt_dense CLEARED (forced wtSparse), dw_wt_sp_ins
        // SET; act_dense/dynamic_bw_en/rst_ctxt stay.
        let kpc = w(&p, 36);
        assert_eq!((kpc >> 16) & 1, 0, "wt_dense cleared");
        assert_eq!((kpc >> 22) & 1, 1, "dw_wt_sp_ins");
        assert_eq!((kpc >> 15) & 1, 1, "act_dense stays");
        assert_eq!((kpc >> 21) & 1, 1, "dynamic_bw_en stays");
        // elops_wload: pool_wt_rd_dis (bit 26).
        assert_eq!(w(&p, 64), 1 << 26);
        // base_offset_b: dw_3x3s1_opt_dis (bit 25, after the 9+9+6+1-bit
        // fields before it — vpu_nce_hw_40xx.h:123-132).
        assert_eq!(w(&p, 88), 1 << 25);
        // wt_offset = the INPUT activation base (the placeholder reloc,
        // dpu.cpp:112-115).
        assert_eq!(w(&p, 92), (plan.act_addr & 0x1F_FFFF) as u32);
        // The PPE is bypassed: ppe_fp_bypass (ppe_fp_cfg bit 3), no f16
        // clamp (ppe_misc = 0), no static fp scale.
        assert_eq!(w(&p, 168), 0);
        assert_eq!(w(&p, 184), 1 << 3);
        assert_eq!(w(&p, 176), 0);
        // The z config stays dense (no cm pattern — pooling never
        // compresses; aligned_channels_ops.cpp:82 gives 16 for MaxPool).
        assert_eq!(w(&p, 32), 0x8000_0000);
        assert_eq!(w(&p, 44), 16);
    }

    /// The MAXPOOL variant deltas: weight_size = KY*KX*inSizeZ
    /// (buildIDUWeightSet:60-62), weight_num = align16(outSizeZ),
    /// weight_start = 0 (no weight table).
    #[test]
    fn maxpool_variant_field_pins() {
        let pool = pool2x2();
        let plan = DpuCmxPlan::for_spec(&pool, 1, 1);
        let task = DpuTaskCfg {
            inv_idx: 0,
            workload_id: 0,
            own_variant_addr: plan.variant_addr,
            wait_mask_lo: 1,
            post_mask_lo: 2,
            deprecated_pad: 0x401,
            next_variant_addr: None,
        };
        let var = gen_conv_variant(&pool, &plan, &task);
        let vb = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };
        let w = |off: usize| u32::from_le_bytes(vb[off..off + 4].try_into().unwrap());
        assert_eq!(w(180), (2 * 2 * 16) as u32, "weight_size");
        assert_eq!(w(184), 16, "weight_num");
        assert_eq!(w(188), 0, "weight_start");
        // workload z = 16 (dense z-lines), no pad counts.
        assert_eq!(w(8), 16, "workload_size1");
        // The ODU write pattern is the conv z-line form.
        assert_eq!(w(172), (4 - 1) | ((16 - 1) << 13), "te_end0");
        assert_eq!(w(176), 4 - 1, "te_end1");
    }

    /// The MaxPool envelope helpers: never cm-compressed, per-channel
    /// (c_in == c_out), the same kernel/stride/pad register limits.
    #[test]
    fn maxpool_spec_rules() {
        let pool = pool2x2();
        assert!(!pool.is_cm_compressed());
        assert_eq!(pool.tensor_z(), 16);
        assert_eq!(pool.kg_ic(), 16);
        assert_eq!(pool.kg_count(), 16);
        assert_eq!(pool.weight_size(), (2 * 2 * 16) as u32);
        assert_eq!((pool.out_h(), pool.out_w()), (4, 4));
        assert_eq!(pool.odu_region_bytes(), 4 * 4 * 16 * 2);
    }

    /// The CPU reference: window max over f16 bits, no rounding, ties
    /// keep the first window element.
    #[test]
    fn maxpool_reference_window_max() {
        let pool = pool2x2();
        let f16 = |v: f32| crate::workload_dpu::f32_to_f16_bits_generic_pub(v);
        // in[oh][ow][c] built so each 2x2 window's max is known.
        let mut input = vec![0u16; 8 * 8 * 16];
        for h in 0..8 {
            for w in 0..8 {
                for c in 0..16 {
                    input[(h * 8 + w) * 16 + c] = f16(((h * 8 + w * 3 + c) % 17) as f32 - 8.0);
                }
            }
        }
        let out = maxpool_reference_gen(&pool, &input);
        assert_eq!(out.len(), 4 * 4 * 16);
        let to_f32 = crate::workload_dpu::f16_bits_to_f32_pub;
        for oy in 0..4 {
            for ox in 0..4 {
                for c in 0..16 {
                    let mut best = f32::MIN;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let v = to_f32(input[((2 * oy + dy) * 8 + (2 * ox + dx)) * 16 + c]);
                            best = best.max(v);
                        }
                    }
                    assert_eq!(to_f32(out[(oy * 4 + ox) * 16 + c]), best);
                }
            }
        }
    }

    /// Pool-after-pool chains plan cleanly (no KG regions for pools).
    #[test]
    fn maxpool_chain_plan() {
        let specs = vec![DpuConvSpec::second(), pool2x2(), {
            let mut p = pool2x2();
            p.in_h = 4;
            p.in_w = 4;
            p.kernel_h = 1;
            p.kernel_w = 1;
            p.stride_y = 1;
            p.stride_x = 1;
            p
        }];
        let kg = vec![specs[0].kg_count() * specs[0].kg_stride(), 0, 0];
        let (plans, end) = DpuCmxPlan::for_chain(&specs, &kg, 3, 3);
        assert_eq!(plans.len(), 3);
        // The pool's ODU region IS the second pool's activation.
        assert_eq!(plans[1].odu_out_addr, plans[2].act_addr);
        // No KG regions on the pools.
        assert_eq!(plans[1].kg_table_addr, 0);
        assert_eq!(plans[1].wt_base, 0);
        assert!(end > 0);
    }
}
