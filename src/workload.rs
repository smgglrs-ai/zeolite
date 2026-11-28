//! NPU 40xx workload structures and the one-DMA blob builder.
//!
//! Struct layouts from the DRIVER's vendored firmware headers (authoritative
//! for the firmware this driver ships):
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_api_40xx.h   (VpuMappedInference …)
//!   linux-npu-driver/firmware/include/api/vpu_dma_hw_40xx.h     (DmaDescriptor)
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_api.h        (VpuHostParsedInference)
//!   linux-npu-driver/firmware/include/api/vpu_nnrt_api_ver.h    (MI 11.15.2)
//! and the metadata serialization from
//!   npu_compiler_elf/loader/include/vpux_headers/{metadata,metadata_primitives,
//!   serial_metadata,serial_struct_base}.hpp
//! Section/relocation layout modeled on
//!   npu_compiler/tests/lit/NPU/conversion/passes/VPUASM2NPUReg40XX/one-dma_40XX.mlir.

#![allow(dead_code)]

use crate::elf::*;

// --- platform resources (NPU4000 / Lunar Lake) ---------------------------------

/// CMX_NN bytes per tile for NPU4000 (one-dma fixture config.Resources:
/// 1,473,536 B; platform_resources.hpp CMX sizes).
pub const NPU4000_CMX_PER_TILE: u32 = 1_473_536;
/// Reserved CMX per tile (VPUASM/utils.cpp setResourceRequirement: 2 x
/// CMX_SHAVE_STACK_SIZE (7K) + HW_RESERVED_CMX (1K) + CMX_METADATA_SIZE (81K)).
pub const NPU4000_RESERVED_CMX: u32 = 2 * 7 * 1024 + 1 * 1024 + 81 * 1024;
/// nn_slice_length = available CMX - reserved (utils.cpp:134-146).
pub const NPU4000_NN_SLICE_LENGTH: u32 = NPU4000_CMX_PER_TILE - NPU4000_RESERVED_CMX;
/// nn_slice_count = the tile-executor count (VPUIP::getNumTilesUsed —
/// utils.cpp:92-97 returns the full NCE tile count, 6 on NPU4000).
pub const NPU4000_NN_SLICE_COUNT: u8 = 6;

// --- versions -----------------------------------------------------------------

/// Driver firmware/include/api/vpu_nnrt_api_ver.h:117-120 (struct era of the
/// vendored 40xx headers; the driver's MI-note check accepts blob minor <= this).
pub const NNRT_40XX_API_VER_MAJOR: u32 = 11;
pub const NNRT_40XX_API_VER_MINOR: u32 = 15;
/// The blob's mapped-inference compatibility declaration — the current
/// compiler's default for 40xx (npu_40xx_nnrt.hpp: NNRT_API_UD2024_44 = 11.4.10,
/// pipelines.cpp:56). The driver accepts major-equal, minor <= firmware minor.
pub const BLOB_MI_VERSION: (u32, u32, u32) = (11, 4, 10);
/// libnpu_elf NPU40XX ABI version (hpi_4000.cpp:44-46). The driver's loader
/// requires: major equal, blob minor <= lib minor.
pub const ELF_LIB_ABI_VERSION: (u32, u32, u32) = (1, 4, 0);

/// Canonical DmaConfigFields for a 1D copy (dma_composer.cpp:236-242):
/// num_dim=0, barrier_en=1, atp_en=1, src/dst_burst_length=15, arb_qos=255,
/// ord=1, hwp_id_en=1.
pub const DMA_CFG_1D_COPY: u64 = (0xFu64 << 12)
    | (0xFu64 << 16)
    | (0xFFu64 << 20)
    | (1u64 << 28) // ord
    | (1u64 << 29) // barrier_en
    | (1u64 << 31) // atp_en
    | (1u64 << 48); // hwp_id_en

// --- VPU ELF address slots (offsets inside the 40xx structs) -------------------

/// offsetof(VpuMappedInference, dma_tasks_ddr_[0].address) = 64 + 24.
pub const OFF_MI_DMA_TASKS_DDR0_ADDR: u64 = 88;
/// offsetof(VpuMappedInference, barrier_configs.address) = 1544 + 24.
pub const OFF_MI_BARRIER_CONFIGS_ADDR: u64 = 1568;
/// offsetof(VpuMappedInference, managed_inference.address) = 1688 + 24.
pub const OFF_MI_MANAGED_INFERENCE_ADDR: u64 = 1712;
// MMI TaskReference.address offsets (MMI at section offset 1728):
/// work_items.address = 1728 + 8 + 24.
pub const OFF_MMI_WORK_ITEMS_ADDR: u64 = 1760;
/// task_configs.address = 1728 + 48 + 24.
pub const OFF_MMI_TASK_CONFIGS_ADDR: u64 = 1800;
/// initial_barriers.address = 1728 + 328 + 24.
pub const OFF_MMI_INITIAL_BARRIERS_ADDR: u64 = 2080;
/// nnrt_config.address = 1728 + 368 + 24.
pub const OFF_MMI_NNRT_CONFIG_ADDR: u64 = 2120;
/// offsetof(DmaDescriptor, src) inside .text.dmaTasks.
pub const OFF_DMA_SRC: u64 = 40;
/// offsetof(DmaDescriptor, dst).
pub const OFF_DMA_DST: u64 = 48;

// --- firmware structs ----------------------------------------------------------

/// vpu_nnrt_common.h:56-87 — 40 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskReference {
    pub reserved1: u64,
    pub reserved2: u64,
    pub reserved3: u64,
    pub address: u64,
    pub count: u64,
}

/// vpu_nnrt_api_40xx.h:119-131 — 36 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskCounts {
    pub reserved1: u32,
    pub reserved2: u32,
    pub dma_ddr_count: u32,
    pub dma_cmx_count: u32,
    pub dpu_invariant_count: u32,
    pub dpu_variant_count: u32,
    pub act_range_count: u32,
    pub act_invo_count: u32,
    pub media_count: u32,
}

/// vpu_dma_hw_40xx.h:307-415 — 192 bytes. Modeled with raw words where the C
/// uses bitfields; only the address bits (0..48) and 1D-copy fields matter
/// for our blobs.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DmaDescriptor40xx {
    /// bits 0-47: link_address (next descriptor; 0 terminates); bit 63: lra.
    pub link_word: u64,
    pub lba_addr: u32,
    pub src_aub: u8,
    pub rsvd2: u8,
    pub dst_aub: u8,
    pub rsvd3: u8,
    /// DmaConfigFields bitfield; num_dim (bits 0-2) = 0 for 1D.
    pub cfg: u64,
    pub width_src: u32,
    pub width_dst: u32,
    pub acc_info: u64,
    /// bits 0-47: source address (JIT-relocated at execute time).
    pub src_word: u64,
    /// bits 0-47: destination address (JIT-relocated).
    pub dst_word: u64,
    pub sba_addr: u32,
    pub dba_addr: u32,
    /// prod/cons masks lower/upper.
    pub barrier: [u64; 4],
    pub dim_size_1_src: u32,
    pub dim_size_1_dst: u32,
    pub stride_src_1: u32,
    pub stride_dst_1: u32,
    pub dim_size_2_src: u32,
    pub dim_size_2_dst: u32,
    pub stride_src_2: u32,
    pub stride_dst_2: u32,
    pub dims_3_5: [u8; 16],
    pub strides_3_5: [u32; 6],
    pub task_dyn_id: u16,
    pub rsvd8: u16,
    pub task_dyn_addr: u32,
    pub ptr_wr_addr: u32,
    pub rsvd9: u32,
    pub pad: u64,
}

impl Default for DmaDescriptor40xx {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_api_40xx.h:51-59 — 12 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuBarrierCountConfig {
    pub next_same_id: u32,
    pub producer_count: u16,
    pub consumer_count: u16,
    pub real_id: u8,
    pub pad: [u8; 3],
}

/// vpu_nnrt_wlm.h:45-116 — 64 bytes. type: DPU=0, DMA=1, SHV=2.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuWorkItem {
    /// Task descriptor pointer: DDR address for DMA lists, CMX (lower 32b)
    /// for DPU/SHAVE work items.
    pub wi_desc_ptr: u64,
    pub type_: u8,
    pub unit: u8,
    pub sub_unit: u8,
    pub pad0: u8,
    pub next_workitem_idx: u32,
    pub pad1: [u8; 48],
}

impl Default for VpuWorkItem {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_wlm.h:121-174 — 24 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskBarrierMap {
    pub next_same_id: u32,
    pub producer_count: u16,
    pub consumer_count: u16,
    pub real_id: u8,
    pub pad0: [u8; 3],
    pub work_item_idx: u32,
    pub enqueue_count: u32,
    pub reserved: u32,
}

/// vpu_nnrt_wlm.h:180-199 — 112 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuNNRTConfig {
    /// VpuNNShaveRuntimeConfigs (96 B) — zero for DMA-only inferences.
    pub shv_rt_configs: [u8; 96],
    pub logaddr_dma_hwp: u64,
    pub hwp_workpoint_cfg_addr: u64,
}

impl Default for VpuNNRTConfig {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_wlm.h:333-522 — 704 bytes, appended contiguous to the
/// VpuMappedInference in the same section (golden blob layout:
/// program.mapped_inference = 1728 + 704).
#[repr(C, packed)]
pub struct VpuManagedMappedInference {
    pub vpu_nnrt_api_ver: u32, // 0
    /// Virtual barrier id whose producer count reaching zero completes the
    /// inference (golden: 8 = the cons=0 terminal barrier).
    pub final_barrier: u32, // 4
    pub work_items: VpuTaskReference, // 8
    pub task_configs: VpuTaskReference, // 48
    pub reserved0: [VpuTaskReference; 2], // 88
    pub control_flow_ops: VpuTaskReference, // 168
    pub dpu_pvp: VpuTaskReference, // 208
    pub barriers_configuration: VpuTaskReference, // 248
    pub num_of_barrier_reprogrammings: VpuTaskReference, // 288
    pub initial_barriers: VpuTaskReference, // 328
    pub nnrt_config: VpuTaskReference, // 368
    pub actshv_used: u8,       // 408
    pub dpu_used: u8,          // 409
    pub media_used: u8,        // 410
    pub dma_from_ddr_used: u8, // 411
    pub dma_from_cmx_used: u8, // 412
    pub dma_from_shave_used: u8, // 413
    pub pad0: u8,              // 414
    /// LEGACY = 0: runtime programs barriers from task_configs.
    pub barrier_programming_mode: u8, // 415
    pub deprecated: [u8; 40],  // 416
    pub barrier_configuration_stride: u32, // 456
    pub inference_feature_cfg: u8, // 460
    pub pad1: [u8; 3],         // 461
    pub model_identifier: u32, // 464
    pub pad2: [u8; 228],       // 468
    pub bootstrap_workitems_count: u32, // 696
    pub pad3: [u8; 4],         // 700
}

impl Default for VpuManagedMappedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_nnrt_api_40xx.h:89-96 — 224 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuDmaTask {
    pub transaction: DmaDescriptor40xx,
    /// {start_after, clean_after} (vpu_nnrt_common.h:145-150).
    pub barrier_start_after: u32,
    pub barrier_clean_after: u32,
    pub pad: [u8; 24],
}

/// vpu_nnrt_api_40xx.h:133-166 — 1728 bytes, layout identical between the
/// driver's and compiler's vendored headers (verified by diff).
#[repr(C, packed)]
pub struct VpuMappedInference {
    pub vpu_nnrt_api_ver: u32,
    pub pad0: [u8; 4],
    pub reserved0: u64,
    pub logaddr_dma_hwp: u64,
    pub task_storage_counts: VpuTaskCounts,
    pub task_storage_size: u32,
    pub dma_tasks_ddr: [VpuTaskReference; 6],
    pub dma_tasks_cmx: [VpuTaskReference; 6],
    pub invariants: [VpuTaskReference; 6],
    pub variants: [VpuTaskReference; 6],
    pub act_kernel_ranges: [VpuTaskReference; 6],
    pub act_kernel_invocations: [VpuTaskReference; 6],
    pub media_tasks: VpuTaskReference,
    pub barrier_configs: VpuTaskReference,
    pub shv_rt_configs: [u8; 96],
    pub hwp_workpoint_cfg_addr: u64,
    pub managed_inference: VpuTaskReference,
}

impl Default for VpuMappedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

// --- Host Parsed Inference (vpu_nnrt_api.h:46-72) — 384 bytes -------------------

/// vpu_pwrmgr_api.h:32-46 — 320 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuPerformanceMetrics {
    pub freq_base: u32,
    pub freq_step: u32,
    pub bw_base: u32,
    pub bw_step: u32,
    pub ticks: [[u64; 5]; 5],
    pub scalability: [[f32; 5]; 5],
    pub activity_factor: f32,
}

impl Default for VpuPerformanceMetrics {
    fn default() -> Self {
        // setDefaultPerformanceMetrics (hpi_4000.cpp:64-77).
        let mut m: VpuPerformanceMetrics = unsafe { std::mem::zeroed() };
        m.freq_base = 700;
        m.freq_step = 100;
        m.bw_base = 2000;
        m.bw_step = 100;
        for i in 0..5 {
            for j in 0..5 {
                m.ticks[i][j] = [10, 12, 14, 16, 18][j];
                m.scalability[i][j] = [0.0, 0.2, 0.4, 0.6, 0.8][j];
            }
        }
        m
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuResourceRequirements {
    pub nn_slice_length: u32,
    pub deprecated: [u8; 6],
    pub nn_slice_count: u8,
    pub nn_barriers: u8,
}

#[repr(C, packed)]
pub struct VpuHostParsedInference {
    pub reserved: u64,
    pub resource_requirements: VpuResourceRequirements,
    pub mmi_access: u8,
    pub pad: [u8; 3],
    pub performance_metrics: VpuPerformanceMetrics,
    pub mapped: VpuTaskReference,
}

impl Default for VpuHostParsedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

// --- NetworkMetadata serialization (vpux_headers) ------------------------------

/// serial_metadata.hpp — 32 bytes, chain element.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct SerialDescriptor {
    pub data_offset: u64,
    pub next_desc_offset: u64,
    pub element_count: u64,
    pub element_size: u64,
}

/// metadata_primitives.hpp:123 — 512 bytes.
pub const IDENTIFICATION_SIZE: usize = 512;
/// metadata_primitives.hpp:218 — 12 bytes.
pub const RESOURCE_REQUIREMENTS_SIZE: usize = 12;
/// metadata_primitives.hpp:147-168 — 384 bytes.
pub const TENSOR_REF_SIZE: usize = 384;

/// DType enum (metadata_primitives.hpp:46-73).
pub const DTYPE_U8: u32 = 8;
pub const DTYPE_FP16: u32 = 3;
pub const DTYPE_FP32: u32 = 2;

/// metadata_primitives.hpp:147-168.
#[repr(C, packed)]
pub struct TensorRef {
    pub strides: [u64; 9],
    pub dimensions: [u32; 8],
    pub name: [u8; 256],
    pub order: u64,
    pub data_type: u32,
    pub dimensions_size: u32,
    pub strides_size: u32,
    pub flags: u8,
    pub pad1: [u8; 3],
}

impl TensorRef {
    pub fn new_1d(name: &str, byte_len: u32, dtype: u32) -> TensorRef {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions[0] = byte_len;
        t.dimensions_size = 1;
        t.strides[0] = byte_len as u64;
        t.strides_size = 1;
        t.order = 0;
        t.data_type = dtype;
        let n = name.len().min(255);
        t.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        t
    }
}

/// Serializes one SerialStructBase element: 32-byte descriptor + data,
/// chunk aligned to 8 (serial_struct_base.hpp:181-339).
fn serial_element(out: &mut Vec<u8>, element_count: u64, element_size: u64, data: &[u8]) {
    let desc_off = out.len() as u64;
    let data_off = desc_off + 32;
    let desc = SerialDescriptor {
        data_offset: data_off,
        next_desc_offset: 0, // patched by the caller chain
        element_count,
        element_size,
    };
    let desc_bytes = unsafe { std::slice::from_raw_parts(&desc as *const _ as *const u8, 32) };
    out.extend_from_slice(desc_bytes);
    out.extend_from_slice(data);
    while out.len() % 8 != 0 {
        out.push(0);
    }
    let _ = desc_off;
}

fn patch_next(out: &mut [u8], desc_off: usize, next: u64) {
    out[desc_off + 8..desc_off + 16].copy_from_slice(&next.to_le_bytes());
}

/// Builds the VPU_SHT_NETDESC payload for a one-input/one-output network.
pub fn build_network_metadata(
    input: &TensorRef,
    output: &TensorRef,
    arch_name: &str,
    blob_name: &str,
) -> Vec<u8> {
    build_network_metadata_multi(
        std::slice::from_ref(input),
        std::slice::from_ref(output),
        arch_name,
        blob_name,
    )
}

/// The multi-IO generalization: N network inputs / M outputs. The
/// SerialMetadata tensor groups (serial_metadata.hpp:15-25) are
/// variable-length vectors — slot 2/4 carry the inputs, 3/5 the outputs —
/// so a blob may declare any number of each (the KV-window decode blob
/// carries 2 inputs / 2 outputs: the token + the KV history in, the new
/// KV pair + the RMSNorm'd hidden state out). The single-IO builder above
/// is this function at N=M=1.
pub fn build_network_metadata_multi(
    inputs: &[TensorRef],
    outputs: &[TensorRef],
    arch_name: &str,
    blob_name: &str,
) -> Vec<u8> {
    assert!(!inputs.is_empty() && !outputs.is_empty(), "empty IO");
    let mut out: Vec<u8> = Vec::new();
    let mut desc_offsets = Vec::new();

    let push =
        |out: &mut Vec<u8>, desc_offsets: &mut Vec<usize>, count: u64, esize: u64, data: &[u8]| {
            desc_offsets.push(out.len());
            serial_element(out, count, esize, data);
        };

    // Fixed element order (SerialMetadata, serial_metadata.hpp:13-27).
    let mut ident = vec![0u8; IDENTIFICATION_SIZE];
    ident[..arch_name.len()].copy_from_slice(arch_name.as_bytes());
    let half = IDENTIFICATION_SIZE / 2;
    ident[half..half + blob_name.len()].copy_from_slice(blob_name.as_bytes());
    push(
        &mut out,
        &mut desc_offsets,
        1,
        IDENTIFICATION_SIZE as u64,
        &ident,
    );

    let rr = VpuResourceRequirements {
        nn_slice_length: NPU4000_NN_SLICE_LENGTH,
        deprecated: [0; 6],
        nn_slice_count: NPU4000_NN_SLICE_COUNT,
        nn_barriers: 0, // unused by the runtime (add_host_parsed_inference.cpp:72)
    };
    let rr_bytes = unsafe {
        std::slice::from_raw_parts(&rr as *const _ as *const u8, RESOURCE_REQUIREMENTS_SIZE)
    };
    push(&mut out, &mut desc_offsets, 1, 12, rr_bytes);

    // Slots 2..5: net inputs, net outputs, in tensor descriptors, out
    // tensor descriptors (SerialMetadata fixed order, serial_metadata.hpp:
    // 15-25 — the same TensorRef appears in its net AND device group).
    // Each GROUP is ONE SerialElementVector: element_count = the group's
    // tensor count, the TensorRefs concatenated as the data (the C++
    // serializes a std::vector per group — at N=M=1 one descriptor per
    // tensor happened to equal one per group, which is why the original
    // emitted one element per push).
    for group in [inputs, outputs, inputs, outputs] {
        let mut data = Vec::with_capacity(group.len() * TENSOR_REF_SIZE);
        for t in group {
            data.extend_from_slice(unsafe {
                std::slice::from_raw_parts(t as *const _ as *const u8, TENSOR_REF_SIZE)
            });
        }
        push(
            &mut out,
            &mut desc_offsets,
            group.len() as u64,
            TENSOR_REF_SIZE as u64,
            &data,
        );
    }
    // mProfilingOutputs, mPreprocessingInfo, mOVParameters, mOVResults: empty.
    for _ in 0..4 {
        push(&mut out, &mut desc_offsets, 0, 0, &[]);
    }

    // Link the descriptor chain.
    for i in 0..desc_offsets.len() - 1 {
        let next = desc_offsets[i + 1] as u64;
        patch_next(&mut out, desc_offsets[i], next);
    }
    out
}

/// VPU_SHT_PLATFORM_INFO payload: descriptor(count=1, elemSize=8) + u64 4
/// (ArchKind::NPU4000, platform.hpp:34-47).
pub fn build_platform_info() -> Vec<u8> {
    let mut out = Vec::new();
    serial_element(&mut out, 1, 8, &4u64.to_le_bytes());
    out
}

/// 32-byte version note (section_header.hpp:93-99).
pub fn build_version_note(name: &[u8; 4], note_type: u32, version: (u32, u32, u32)) -> Vec<u8> {
    let mut n = Vec::with_capacity(32);
    n.extend_from_slice(&4u32.to_le_bytes()); // n_namesz
    n.extend_from_slice(&16u32.to_le_bytes()); // n_descsz
    n.extend_from_slice(&note_type.to_le_bytes());
    n.extend_from_slice(name);
    n.extend_from_slice(&0u32.to_le_bytes()); // mi_format
    n.extend_from_slice(&version.0.to_le_bytes());
    n.extend_from_slice(&version.1.to_le_bytes());
    n.extend_from_slice(&version.2.to_le_bytes());
    n
}

// --- the one-DMA blob -----------------------------------------------------------

pub struct OneDmaConfig {
    pub byte_len: u32,
    pub dtype: u32,
    pub input_name: &'static str,
    pub output_name: &'static str,
}

/// Emits the minimal one-DMA-copy workload blob (section table per the
/// exploration report §7; DMA field values mirrored from one-dma_40XX.mlir:
/// num_dim=0, width=dim_size_1=stride_1=len, dim_size_2={len,0},
/// start_after=1, clean_after=2).
pub fn build_one_dma_blob(cfg: &OneDmaConfig) -> Vec<u8> {
    let n = cfg.byte_len;

    // .text.dmaTasks: one VpuDmaTask. For 1D (num_dim=0) the transfer length
    // lives in width ONLY — the dim_size_1 slot aliases list_size, so a
    // nonzero value there makes the engine treat it as a gather list
    // (dma_composer.cpp: width <- DimSizes[0], dim_size_N <- DimSizes[N]).
    let dma = VpuDmaTask {
        transaction: DmaDescriptor40xx {
            cfg: DMA_CFG_1D_COPY,
            width_src: n,
            width_dst: n,
            // Produces barrier 0 (dma_composer.cpp: prod mask from update barriers).
            barrier: [1, 0, 0, 0],
            ..Default::default()
        },
        ..Default::default()
    };
    let dma_bytes =
        unsafe { std::slice::from_raw_parts(&dma as *const _ as *const u8, 224) }.to_vec();

    // .text.mappedInference: VpuMappedInference (1728) + VpuManagedMappedInference
    // (704) contiguous — the WLM layout the modern firmware expects (golden
    // blob: program.mapped_inference = 2432 B). task_storage_counts are
    // STORAGE CLASSES, not actual list counts (mapped_inference_rewriter.cpp
    // :115-121): compute_dma_split picks (64,16) when ddr > 2*cmx
    // (VPUMI40XX/utils.hpp:74), and the DPU/act counts are the fixed
    // METADATA_MAX_* constraints (golden blob: 64/128/64/64, media 4).
    let task_configs = [VpuTaskBarrierMap {
        next_same_id: u32::MAX,
        producer_count: 1,
        consumer_count: 0, // terminal barrier: golden tbm[8] has cons=0
        real_id: 0,
        pad0: [0; 3],
        work_item_idx: 0,
        enqueue_count: 0,
        reserved: 0,
    }];
    let task_config_bytes =
        unsafe { std::slice::from_raw_parts(task_configs.as_ptr() as *const u8, 24).to_vec() };

    let work_items = [VpuWorkItem {
        wi_desc_ptr: 0, // patched by R_VPU_64 -> the DMA task
        type_: 1,       // DMA
        unit: 0,        // engine/CTRG 0
        sub_unit: 0,    // FROM_DDR
        pad0: 0,
        next_workitem_idx: 0,
        pad1: [0; 48],
    }];
    let work_item_bytes =
        unsafe { std::slice::from_raw_parts(work_items.as_ptr() as *const u8, 64).to_vec() };

    let initial_barriers = [0u32; 1];
    let nnrt_config = VpuNNRTConfig::default();
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112).to_vec() };

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = 0;
    mmi.work_items.count = 1;
    mmi.task_configs.count = 1;
    mmi.initial_barriers.count = 1;
    mmi.nnrt_config.count = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.barrier_programming_mode = 0; // LEGACY
    mmi.bootstrap_workitems_count = 1;

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = 1; // address patched by R_VPU_64 at load time
    mi.barrier_configs.count = 1; // -> task_configs array (golden: same array)
    mi.managed_inference.count = 1; // -> the MMI at section offset 1728
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // metadata
    let input = TensorRef::new_1d(cfg.input_name, n, cfg.dtype);
    let output = TensorRef::new_1d(cfg.output_name, n, cfg.dtype);
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-one-dma");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer (Stage 5) -------------
    //
    // The npu_compiler VPUASM serialization path (ELF/IR/export.cpp:32-127):
    //   1. preserialize the metadata + data sections (register, set flags /
    //      alignment / size — the payload is written later, write-through)
    //      (create_metadata_section.cpp:36-58, create_data_section.cpp:65-85)
    //   2. serialize the symbol tables (create_symbol_table_section.cpp:11-36)
    //   3. serialize the relocation sections (create_relocation_section.cpp:15-59)
    //   4. prepareWriter -> allocate -> generateELF -> setSectionsStartAddr
    //   5. appendData the binary payloads (serializeTo, export.cpp:89-126)
    //
    // Section registration order and all section attributes are the ones the
    // previous hand-rolled emitter used (hardware-validated); only the
    // emission substrate changed.
    let mut writer = Writer::new();

    let mut add_data_section =
        |writer: &mut Writer, name: &str, ty: u32, flags: u64, align: u64, size: u64| -> usize {
            let sec = writer.add_binary_data_section::<u8>(name, ty);
            writer.section_mut(sec).set_flags(flags);
            writer.section_mut(sec).set_addr_align(align);
            writer.section_mut(sec).set_size(size);
            sec
        };

    // Metadata sections (export.cpp:36-48).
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

    // Data sections (export.cpp:50-58).
    let dma_sec = add_data_section(
        &mut writer,
        ".text.dmaTasks",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        dma_bytes.len() as u64,
    );
    let mi_sec = add_data_section(
        &mut writer,
        ".text.mappedInference",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mi_bytes.len() as u64,
    );
    let tc_sec = add_data_section(
        &mut writer,
        ".text.taskConfigs",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        task_config_bytes.len() as u64,
    );
    let wi_sec = add_data_section(
        &mut writer,
        ".text.workItems",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        work_item_bytes.len() as u64,
    );
    let ib_sec = add_data_section(
        &mut writer,
        ".text.initialBarriers",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        initial_barriers.len() as u64 * 4,
    );
    let nc_sec = add_data_section(
        &mut writer,
        ".text.nnrtConfig",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        nnrt_config_bytes.len() as u64,
    );

    // Symbol tables (export.cpp:67-74). Symbol indices are the relocation
    // targets (add order; the null symbol is index 0):
    //   1 dma section, 2 entry (VPU_STT_ENTRY), 3 managed inference (@1728 in
    //   the mapped-inference section), 4 taskConfigs, 5 workItems,
    //   6 initialBarriers, 7 nnrtConfig.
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

    let s_dma = add_sym(
        &mut writer,
        symtab,
        "symDmaSection",
        STT_OBJECT,
        Some(dma_sec),
        0,
        0,
    );
    // the entry symbol: found by the loader via VPU_STT_ENTRY, not referenced by any reloc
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
    let s_tc = add_sym(
        &mut writer,
        symtab,
        "symTaskConfigs",
        STT_OBJECT,
        Some(tc_sec),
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
        "symInitialBarriers",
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
    // sh_info = number of symbol ops + 1 (create_symbol_table_section.cpp:30-33)
    writer.symbol_section_set_info(symtab, 8);

    // .symtab.inputs / .symtab.outputs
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
        n as u64,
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
        n as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

    // Relocation sections (export.cpp:76-79).
    let mut add_rela_section =
        |writer: &mut Writer, name: &str, flags: u64, patch: usize, symtab: usize| -> usize {
            let r = writer.add_relocation_section(name);
            writer.section_mut(r).set_flags(flags);
            writer.section_mut(r).set_addr_align(8);
            writer.relocation_set_section_to_patch(r, patch);
            // create_relocation_section.cpp:43: setSpecialSymbolTable(symTab index)
            writer.relocation_set_special_symbol_table(r, symtab as u32);
            r
        };

    // .rlt.mappedInference — every TaskReference.address in the
    // VpuMappedInference + the MMI (which lives in the same section at
    // offset 1728): dma list, barrier configs, managed inference, work
    // items, task configs, initial barriers, nnrt config.
    let rlt_mi = add_rela_section(
        &mut writer,
        ".rlt.mappedInference",
        SHF_INFO_LINK,
        mi_sec,
        symtab,
    );
    for (offset, sym) in [
        (OFF_MI_DMA_TASKS_DDR0_ADDR, s_dma),    // 88
        (OFF_MI_BARRIER_CONFIGS_ADDR, s_tc),    // 1568
        (OFF_MI_MANAGED_INFERENCE_ADDR, s_mmi), // 1712
        (OFF_MMI_WORK_ITEMS_ADDR, s_wi),        // 1760
        (OFF_MMI_TASK_CONFIGS_ADDR, s_tc),      // 1800
        (OFF_MMI_INITIAL_BARRIERS_ADDR, s_ib),  // 2080
        (OFF_MMI_NNRT_CONFIG_ADDR, s_nc),       // 2120
    ] {
        let e = writer.add_relocation_entry(rlt_mi);
        writer.relocation_mut(rlt_mi, e).set_offset(offset);
        writer.relocation_mut(rlt_mi, e).set_type(R_VPU_64);
        writer.relocation_mut(rlt_mi, e).set_addend(0);
        writer.relocation_mut(rlt_mi, e).set_symbol(sym);
    }

    // .rlt.workItems: work_items[0].wi_desc_ptr -> the DMA task.
    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    let e = writer.add_relocation_entry(rlt_wi);
    writer.relocation_mut(rlt_wi, e).set_offset(0);
    writer.relocation_mut(rlt_wi, e).set_type(R_VPU_64);
    writer.relocation_mut(rlt_wi, e).set_addend(0);
    writer.relocation_mut(rlt_wi, e).set_symbol(s_dma);

    // .rlt.inputs / .rlt.outputs: DmaDescriptor.src/dst <- user buffers (JIT)
    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma_sec,
        inputs_symtab,
    );
    let e = writer.add_relocation_entry(rlt_in);
    writer.relocation_mut(rlt_in, e).set_offset(OFF_DMA_SRC);
    writer.relocation_mut(rlt_in, e).set_type(R_VPU_64);
    writer.relocation_mut(rlt_in, e).set_addend(0);
    writer.relocation_mut(rlt_in, e).set_symbol(s_in);

    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma_sec,
        outputs_symtab,
    );
    let e = writer.add_relocation_entry(rlt_out);
    writer.relocation_mut(rlt_out, e).set_offset(OFF_DMA_DST);
    writer.relocation_mut(rlt_out, e).set_type(R_VPU_64);
    writer.relocation_mut(rlt_out, e).set_addend(0);
    writer.relocation_mut(rlt_out, e).set_symbol(s_out);

    // Backend flow (backend::exportToELFCommon): size, allocate, emit.
    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    // serializeTo: write the binary payloads through the section start
    // addresses (export.cpp:89-126 + BinaryDataSection::appendData).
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
        .section_mut(dma_sec)
        .append_data_bytes(&dma_bytes)
        .unwrap();
    writer
        .section_mut(mi_sec)
        .append_data_bytes(&mi_bytes)
        .unwrap();
    writer
        .section_mut(tc_sec)
        .append_data_bytes(&task_config_bytes)
        .unwrap();
    writer
        .section_mut(wi_sec)
        .append_data_bytes(&work_item_bytes)
        .unwrap();
    let ib_bytes: Vec<u8> = initial_barriers
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    writer
        .section_mut(ib_sec)
        .append_data_bytes(&ib_bytes)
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

    // Sizes pinned against the C static_asserts in the vendored headers.
    #[test]
    fn workload_struct_sizes() {
        assert_eq!(size_of::<VpuTaskReference>(), 40);
        assert_eq!(size_of::<VpuTaskCounts>(), 36);
        assert_eq!(size_of::<DmaDescriptor40xx>(), 192);
        assert_eq!(size_of::<VpuDmaTask>(), 224);
        assert_eq!(size_of::<VpuMappedInference>(), 1728);
        assert_eq!(size_of::<VpuPerformanceMetrics>(), 320);
        assert_eq!(size_of::<VpuResourceRequirements>(), 12);
        assert_eq!(size_of::<VpuHostParsedInference>(), 384);
        assert_eq!(size_of::<TensorRef>(), 384);
        assert_eq!(size_of::<SerialDescriptor>(), 32);
    }

    #[test]
    fn struct_field_offsets() {
        // The relocation targets depend on these offsets; verify them by
        // serializing a sentinel and locating it in the byte image.
        let mut mi = VpuMappedInference::default();
        mi.dma_tasks_ddr[0].address = 0xdead_beef_cafe_babe;
        let bytes = unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) };
        let needle = 0xdead_beef_cafe_babeu64.to_le_bytes();
        let off = bytes
            .windows(8)
            .position(|w| w == needle)
            .expect("sentinel not found");
        assert_eq!(off as u64, OFF_MI_DMA_TASKS_DDR0_ADDR);

        let mut d = DmaDescriptor40xx::default();
        d.src_word = 0x1111_2222_3333_4444;
        d.dst_word = 0x5555_6666_7777_8888;
        let bytes = unsafe { std::slice::from_raw_parts(&d as *const _ as *const u8, 192) };
        let find = |needle: u64| -> usize {
            bytes
                .windows(8)
                .position(|w| w == needle.to_le_bytes())
                .expect("sentinel not found")
        };
        assert_eq!(find(0x1111_2222_3333_4444) as u64, OFF_DMA_SRC);
        assert_eq!(find(0x5555_6666_7777_8888) as u64, OFF_DMA_DST);
    }

    #[test]
    fn blob_roundtrip() {
        let blob = build_one_dma_blob(&OneDmaConfig {
            byte_len: 1024,
            dtype: DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let elf = ElfFile::parse(&blob).unwrap();
        // Notes.
        assert_eq!(elf.find("note.LoaderABIVersion").unwrap().data.len(), 32);
        assert_eq!(elf.find("note.MIVersion").unwrap().data.len(), 32);
        // Platform info: descriptor + u64.
        assert_eq!(elf.find("meta.PlatformInfo").unwrap().data.len(), 40);
        assert_eq!(
            elf.find("meta.PlatformInfo").unwrap().data[32..40],
            4u64.to_le_bytes()
        );
        // Section sizes.
        assert_eq!(elf.find(".text.dmaTasks").unwrap().data.len(), 224);
        assert_eq!(elf.find(".text.mappedInference").unwrap().data.len(), 2432);
        assert_eq!(elf.find(".text.taskConfigs").unwrap().data.len(), 24);
        assert_eq!(elf.find(".text.workItems").unwrap().data.len(), 64);
        assert_eq!(elf.find(".text.initialBarriers").unwrap().data.len(), 4);
        assert_eq!(elf.find(".text.nnrtConfig").unwrap().data.len(), 112);
        // Mapped inference contents.
        let mi = elf.find(".text.mappedInference").unwrap();
        let ver = u32::from_le_bytes(mi.data[0..4].try_into().unwrap());
        assert_eq!(ver, (11 << 16) | 4);
        let count = u64::from_le_bytes(mi.data[96..104].try_into().unwrap()); // dma_tasks_ddr[0].count @ 64+32
        assert_eq!(count, 1);
        // Relocation offsets.
        let rlt = elf.find(".rlt.mappedInference").unwrap();
        let relas = elf.relas(rlt);
        assert_eq!(relas.len(), 7);
        assert_eq!(relas[0].r_offset, 88);
        assert_eq!(relas[1].r_offset, 1568);
        assert_eq!(relas[2].r_offset, 1712);
        assert_eq!(relas[3].r_offset, 1760);
        assert_eq!(relas[4].r_offset, 1800);
        assert_eq!(relas[5].r_offset, 2080);
        assert_eq!(relas[6].r_offset, 2120);
        // The MMI: bootstrap count 1, final barrier 0, DMA-from-DDR used.
        let mi = elf.find(".text.mappedInference").unwrap();
        let bootstrap = u32::from_le_bytes(mi.data[1728 + 696..1728 + 700].try_into().unwrap());
        assert_eq!(bootstrap, 1);
        let final_barrier = u32::from_le_bytes(mi.data[1728 + 4..1728 + 8].try_into().unwrap());
        assert_eq!(final_barrier, 0);
        assert_eq!(mi.data[1728 + 411], 1); // dma_from_ddr_used
                                            // Work item desc reloc.
        let rwi = elf.find(".rlt.workItems").unwrap();
        let wrelas = elf.relas(rwi);
        assert_eq!(wrelas.len(), 1);
        assert_eq!(wrelas[0].r_offset, 0);
        // DMA task contents: canonical 1D copy — length in width, dim_size_1 = 0.
        let dma = elf.find(".text.dmaTasks").unwrap();
        let cfg = u64::from_le_bytes(dma.data[16..24].try_into().unwrap());
        assert_eq!(cfg, DMA_CFG_1D_COPY);
        assert_eq!(cfg & 0x7, 0); // num_dim = 0
        let width = u32::from_le_bytes(dma.data[24..28].try_into().unwrap());
        assert_eq!(width, 1024);
        let dim1 = u32::from_le_bytes(dma.data[96..100].try_into().unwrap());
        assert_eq!(dim1, 0); // aliases list_size — must stay 0 for 1D
    }
}

// --- Kani harnesses (verification pass; translation frozen) ------------------------
//
// The SerialDescriptor chain arithmetic the deserializer's validation
// preconditions are built on (serial_struct_base.hpp:181-339).

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// serial_element for ANY element count/size: the emitted chunk is
    /// 8-byte aligned, the descriptor bytes carry count/esize unchanged
    /// (little-endian layout pinned by re-reading), and data_offset is the
    /// ABSOLUTE offset of the payload (= 32 here: the single element is
    /// pushed at buffer offset 0; serial_struct_base.hpp:277).
    /// (data_len is CONCRETE -- a symbolic-length Vec collect blew the
    /// 10-min cap; the payload-length dependence is covered by the
    /// concrete unaligned/aligned lengths below.)
    #[kani::proof]
    #[kani::unwind(48)]
    fn serial_element_layout_invariants() {
        let element_count: u64 = kani::any();
        let element_size: u64 = kani::any();
        kani::assume(element_count <= 8);
        kani::assume(element_size <= 64);

        // 9 = unaligned (exercises the 7-byte pad), 16 = aligned
        for data_len in [9usize, 16usize] {
            let data: Vec<u8> = vec![0xA5u8; data_len];

            let mut out: Vec<u8> = Vec::new();
            serial_element(&mut out, element_count, element_size, &data);

            // 32-byte descriptor + data + padding to 8
            assert!(out.len() >= 32);
            assert!(out.len() % 8 == 0);
            assert!(out.len() >= 32 + data_len);
            assert!(out.len() - 32 - data_len < 8);

            // descriptor fields (SerialDescriptor is packed, LE)
            let data_offset = u64::from_le_bytes(out[0..8].try_into().unwrap());
            let next_desc = u64::from_le_bytes(out[8..16].try_into().unwrap());
            let count = u64::from_le_bytes(out[16..24].try_into().unwrap());
            let esize = u64::from_le_bytes(out[24..32].try_into().unwrap());
            assert_eq!(data_offset, 32); // absolute: pushed at offset 0
            assert_eq!(next_desc, 0); // patched later by the chain
            assert_eq!(count, element_count);
            assert_eq!(esize, element_size);
            // the data payload survives verbatim
            assert_eq!(&out[32..32 + data_len], &data[..]);
        }
    }

    /// patch_next writes the chain link into exactly the next_desc_offset
    /// slot (bytes [8,16) of the descriptor) for every descriptor position
    /// and target -- the deserializer walks this field.
    #[kani::proof]
    #[kani::unwind(128)]
    fn patch_next_targets_next_desc_field() {
        let desc_off: usize = kani::any();
        let next: u64 = kani::any();
        let base_len: usize = kani::any();
        kani::assume(desc_off <= 64);
        kani::assume(base_len <= 8);

        let mut out = vec![0xAAu8; desc_off + 32 + base_len];
        patch_next(&mut out, desc_off, next);

        let field = u64::from_le_bytes(out[desc_off + 8..desc_off + 16].try_into().unwrap());
        assert_eq!(field, next);
        // everything outside [desc_off+8, desc_off+16) untouched
        for (i, &b) in out.iter().enumerate() {
            if i < desc_off + 8 || i >= desc_off + 16 {
                assert_eq!(b, 0xAA);
            }
        }
    }

    /// A chain of three serial_elements linked by patch_next: every
    /// descriptor's data_offset is the ABSOLUTE buffer offset of the
    /// payload (serial_struct_base.hpp:277, mDataOffset = dataBufferDesc
    /// .mOffset -- NOT descriptor-relative), so data lies strictly after
    /// its own descriptor; links land on 8-aligned descriptor boundaries;
    /// following the chain from the first descriptor visits all three.
    #[kani::proof]
    #[kani::unwind(64)]
    fn serial_chain_links_land_on_descriptors() {
        let mut out: Vec<u8> = Vec::new();
        let mut offs: Vec<usize> = Vec::new();
        for k in 0..3 {
            let element_size = [IDENTIFICATION_SIZE as u64, 12u64, 8u64][k];
            let data = vec![k as u8; element_size as usize];
            offs.push(out.len());
            serial_element(&mut out, 1, element_size, &data);
        }
        for i in 0..2 {
            patch_next(&mut out, offs[i], offs[i + 1] as u64);
        }

        // walk the chain
        let mut cur = offs[0];
        let mut visited = 0;
        loop {
            assert!(cur + 32 <= out.len());
            let next = u64::from_le_bytes(out[cur + 8..cur + 16].try_into().unwrap());
            let data_offset = u64::from_le_bytes(out[cur..cur + 8].try_into().unwrap());
            // data_offset is absolute and points past this descriptor
            // (the payload follows the 32-byte descriptor head)
            assert_eq!(data_offset, (cur + 32) as u64);
            assert!(data_offset as usize <= out.len());
            visited += 1;
            if next == 0 {
                break;
            }
            cur = next as usize;
        }
        assert_eq!(visited, 3);
        // all descriptor starts are 8-aligned (chain invariant the runtime
        // assumes when reinterpreting SerialDescriptor out of the section)
        for &o in &offs {
            assert!(o % 8 == 0);
        }
    }

    /// build_network_metadata over fixed tensor names: the produced chain
    /// satisfies the same link/boundary invariants and the total length
    /// is a multiple of 8 (the section is 8-aligned).
    ///
    /// TOO BIG for Kani 0.67 / CBMC on a 30 GB host (recorded 2026-11-26):
    /// the harness input is fully concrete, but the Vec/String substrate
    /// of build_network_metadata (512-byte ident buffer, str copies,
    /// Vec extends) yields a 224,981-step program expression and OOMs in
    /// propositional reduction under the 8 GB cap -- at ANY unwind bound
    /// (512 and 48 produce byte-identical step counts; the cost is the
    /// heap modeling, not loop unrolling). This is execution, not
    /// bounded verification -- Kani is the wrong tool for it. Coverage
    /// instead: (a) serial_chain_links_land_on_descriptors proves the
    /// same chain-walk invariants bit-exactly on the serial_element /
    /// patch_next path, (b) the byte-exact cargo test pins
    /// build_network_metadata's output, (c) the Verus serial_chain module
    /// proves chain termination/alignment for ALL chains.
    /// The #[kani::proof] attribute is therefore REMOVED (Kani 0.67 has
    /// no disabled-marker); the body is kept for reference under cfg(kani).
    #[allow(dead_code)]
    fn network_metadata_chain_invariants() {
        let input = TensorRef::new_1d("in", 16, DTYPE_U8);
        let output = TensorRef::new_1d("out", 16, DTYPE_U8);
        let out = build_network_metadata(&input, &output, "NPU4000", "zeolite-one-dma");

        assert!(!out.is_empty());
        assert!(out.len() % 8 == 0);
        // first descriptor at 0, data at +32
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 32);
        // walk the whole chain; every link lands inside the buffer at an
        // 8-aligned offset with 32 bytes of descriptor headroom
        let mut cur = 0usize;
        let mut hops = 0;
        loop {
            assert!(cur + 32 <= out.len());
            let next = u64::from_le_bytes(out[cur + 8..cur + 16].try_into().unwrap());
            hops += 1;
            if next == 0 {
                break;
            }
            assert!(next as usize + 32 <= out.len());
            assert!(next % 8 == 0);
            cur = next as usize;
            assert!(hops < 32); // no cycles (bounded chain)
        }
        // SerialMetadata fixed order: ident, resource requirements, 4 tensor
        // refs, 4 empty = 10 descriptors
        assert_eq!(hops, 10);
    }
}
