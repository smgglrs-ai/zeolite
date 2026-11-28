//! THE ROPE BLOB — LLM ladder rung 4 (docs/llm-npu-gap.md §3.2): the
//! prebuilt `rope_ilv` SHAVE kernel (the interleaved rotary embedding)
//! invoked inside a zeolite blob, standalone — the attention chain's
//! position-rotation primitive.
//!
//! THE ABI (derived from the vcl oracle blob /tmp/opencode/zattn_rope.blob —
//! the real v1.39.1 compiler compiling an IE::RoPEOp, INTERLEAVED, on one
//! row of 256 with a 128-wide cos/sin pair; every field decoded and
//! reproduced by `workload_shave_act::build_act_params_io`):
//!
//! ```text
//! memrefs (40 B each, raw CMX dataAddr, NN_FP16, dimsOrder 0x4321,
//!          NN_CMX, isStatic 1, numDims 4):
//!   [0] input  [n,1,1,1]     dims [n,1,1,1]    strides-in-bits [16, 16n x3]
//!   [1] cos    [n/2,1,1,1]   dims [n/2,1,1,1]  strides [16, 8n x3]
//!   [2] sin    [n/2,1,1,1]   dims [n/2,1,1,1]  strides [16, 8n x3]
//!   [3] output [n,1,1,1]     dims [n,1,1,1]    strides [16, 16n x3]
//! attrs: ONE i64 = IE::RoPEMode INTERLEAVED (1)   (sw_kernel.cpp:3285-3292)
//! kernel: rope_ilv.4000xx.elf .text 4400 B, byte-identical to the
//!         oracle's shave.text (code_size 0x1130, window offset 0,
//!         kernel_entry 0x1d000000)
//! ```
//!
//! Topology (virtual barrier ids, identity real-id map):
//!
//! ```text
//! list 0.0 (DDR DMA):
//!   d0: range -> CMX; d1: invocation -> CMX; d2: tick -> b0 (enqueues
//!   the SHV work item); d3/d4/d5: user input/cos/sin -> the CMX
//!   regions (cons b0, prod b1)
//! SHV work item (enqueued at b0):
//!   rope invocation: waits b1, posts b_out
//! list 0.1 (CMX DMA):
//!   e0: output -> user output (cons b_out, prod b_final)
//! ```

use crate::workload::{
    build_network_metadata_multi, build_platform_info, build_version_note, DmaDescriptor40xx,
    TensorRef, VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap,
    VpuWorkItem, BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{
    VpuTaskBarrierDependency, VpuTaskSchedulingBarrierConfig, VPU_WORKSPACE_BASE,
};
use crate::workload_shave::{
    golden_runtime, golden_shv_rt_configs, VpuActKernelInvocation, SHAVE_KERNEL_ENTRY,
    SHAVE_PERF_PACKET_CMX_ADDR, SHAVE_PROFILING_BYTES,
};
use crate::workload_shave_act::{assemble_params_section, build_act_params, ShaveActSpec};

pub const ROPE_INPUT: &str = "input";
pub const ROPE_COS: &str = "cos";
pub const ROPE_SIN: &str = "sin";
pub const ROPE_OUTPUT: &str = "output";

/// The blob spec: one row of `n` elements rotated by a cos/sin row of
/// n/2 (the decode-window shape: head_dim 128 rows, or the full 2-head
/// 256 row of the oracle probe).
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec {
    pub n: usize,
}

pub fn rope_elems(spec: &RopeSpec) -> usize {
    spec.n
}
pub fn rope_half_elems(spec: &RopeSpec) -> usize {
    spec.n / 2
}

/// Builds the standalone rope_ilv blob.
pub fn build_rope_blob(spec: &RopeSpec) -> Vec<u8> {
    assert!(spec.n % 2 == 0, "rope row width must be even");
    assert!(
        spec.n % 4 == 0,
        "cos/sin width must be even (the [n/2] memrefs)"
    );
    let n = spec.n;

    // --- the CMX plan (bump after the golden map, 64-B aligned) -----------------------
    let mut cursor = 0x18600u64;
    let mut next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor;
        cursor += align_up(size.max(64), 64) as u64;
        a
    };
    let in_region = next(n * 2);
    // cos/sin rows are n wide (per-output-element, pre-interleaved)
    let cos_region = next(n * 2);
    let sin_region = next(n * 2);
    let out_region = next(n * 2);
    let range_cmx = next(40);
    let invo_cmx = next(96);
    assert!(
        cursor <= 0x168000 - 64,
        "CMX budget exceeded: the rope blob needs {cursor:#x} bytes"
    );

    // --- barriers ----------------------------------------------------------------------
    const B_TICK: u64 = 0;
    const B_IN: u64 = 1;
    const B_OUT: u64 = 2;
    const B_FINAL: u64 = 3;
    let n_barriers = (B_FINAL + 1) as usize;

    // --- the SHAVE task -----------------------------------------------------------------
    let act_spec = ShaveActSpec::rope_ilv(n, in_region, out_region, cos_region, sin_region);
    let mut range_bytes = Vec::with_capacity(40);
    let mut r = [0u8; 40];
    r[0] = 0; // WL_KERNEL
    r[8..16].copy_from_slice(&SHAVE_KERNEL_ENTRY.to_le_bytes());
    r[24..28].copy_from_slice(&act_spec.kernel.code_size().to_le_bytes());
    range_bytes.extend_from_slice(&r);
    let invo = VpuActKernelInvocation {
        range: range_cmx,
        kernel_args: 0,      // relocated to shave.params
        data_window_base: 0, // relocated to shave.data
        perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
        barriers: VpuTaskBarrierDependency {
            wait_mask_hi: 0,
            wait_mask_lo: 1u64 << B_IN,
            post_mask_hi: 0,
            post_mask_lo: 1u64 << B_OUT,
            deprecated_pad: 0x2001, // golden verbatim
        },
        barriers_sched: VpuTaskSchedulingBarrierConfig {
            start_after: 0,
            clean_after: 0,
        },
        invo_index: 0,
        invo_tile: 0,
        kernel_range_index: 0,
        next_aki_wl_addr: 0, // the only invocation — the list terminates
    };
    let invocation_bytes =
        unsafe { std::slice::from_raw_parts(&invo as *const _ as *const u8, 96) }.to_vec();
    let (chunk, chunk_relocs) = build_act_params(&act_spec);
    let (params_bytes, params_relocs) = assemble_params_section(&[chunk], &[chunk_relocs]);
    let mut shave_text = Vec::new();
    shave_text.extend_from_slice(act_spec.kernel.text());
    shave_text.resize(shave_text.len() + 128, 0);
    let shave_data: Vec<u8> = vec![0u8; 128];
    let shave_runtime: Vec<u8> = golden_runtime().to_vec();

    // --- the DMA lists -------------------------------------------------------------------
    let mk =
        |cfg_word: u64, w: u32, src: u64, dst: u64, prod: u64, cons: u64| -> DmaDescriptor40xx {
            DmaDescriptor40xx {
                cfg: cfg_word,
                width_src: w,
                width_dst: w,
                src_word: src,
                dst_word: dst,
                barrier: [prod, cons, 0, 0],
                ..Default::default()
            }
        };
    const DMA_CFG_1D_COPY: u64 = 0x0001_0000_AFFF_F000;
    const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
    const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;

    let in_bytes = n * 2;
    let half_bytes = n * 2; // the cos/sin rows are n wide
    let mut dma00: Vec<DmaDescriptor40xx> = Vec::new();
    let d_range = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        range_bytes.len() as u32,
        0,
        range_cmx,
        0,
        0,
    ));
    let d_invo = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        invocation_bytes.len() as u32,
        0,
        invo_cmx,
        0,
        0,
    ));
    let d_tick = dma00.len();
    dma00.push(mk(DMA_CFG_B0_TICK, 0, 0, 0, 1 << B_TICK, 0));
    let d_in = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        in_bytes as u32,
        0,
        in_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_cos = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        half_bytes as u32,
        0,
        cos_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_sin = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        half_bytes as u32,
        0,
        sin_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let e0 = mk(
        DMA_CFG_1D_RESULT,
        in_bytes as u32,
        out_region,
        0,
        1 << B_FINAL,
        1 << B_OUT,
    );
    let dma01 = [e0];
    let pack = |ds: &[DmaDescriptor40xx]| -> Vec<u8> {
        let mut b = Vec::new();
        for d in ds {
            b.extend_from_slice(unsafe {
                std::slice::from_raw_parts(d as *const _ as *const u8, 192)
            });
            b.extend_from_slice(&[0u8; 32]);
        }
        b
    };
    let dma00_bytes = pack(&dma00);
    let dma01_bytes = pack(&dma01);

    // --- managed barriers ------------------------------------------------------------------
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
    let managed = vec![
        bm(1, 3, 0, 2, 1), // b0: the tick enqueues the SHV work item; the 3 input DMAs wait it
        bm(3, 1, 1, 0, 0), // b1: input + cos + sin producers; the rope invocation consumer
        bm(1, 1, 2, 0, 0), // b_out: the invocation posts; the output DMA consumes
        bm(1, 0, 3, 0, 0), // b_final: terminal
    ];
    debug_assert_eq!(managed.len(), n_barriers);
    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // --- work items --------------------------------------------------------------------------
    let work_items = vec![
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 0,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 1,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: invo_cmx,
            type_: 2, // SHV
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
    let initial_barriers: Vec<u8> = (0..n_barriers as u32)
        .flat_map(|b| b.to_le_bytes())
        .collect();

    // --- NNRT config + MI ----------------------------------------------------------------------
    let mut nnrt_config = VpuNNRTConfig::default();
    nnrt_config.shv_rt_configs = golden_shv_rt_configs();
    nnrt_config.logaddr_dma_hwp = 0x4037_fa00;
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();
    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = B_FINAL as u32;
    mmi.work_items.count = work_items.len() as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = n_barriers as u64;
    mmi.nnrt_config.count = 1;
    mmi.actshv_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0;
    mmi.bootstrap_workitems_count = 2;
    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.logaddr_dma_hwp = 0x4037_fa00;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = 1;
    mi.invariants[0].count = 0;
    mi.variants[0].count = 0;
    mi.act_kernel_ranges[0].count = 1;
    mi.act_kernel_invocations[0].count = 1;
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // --- metadata: 3 inputs / 1 output -----------------------------------------------------------
    let mk_tensor_2d = |name: &str, len: usize| -> TensorRef {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [1, len as u32, 0, 0, 0, 0, 0, 0];
        t.dimensions_size = 2;
        t.strides = [len as u64, 1, 0, 0, 0, 0, 0, 0, 0];
        t.strides_size = 2;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let nm = name.len().min(255);
        t.name[..nm].copy_from_slice(&name.as_bytes()[..nm]);
        t
    };
    let in_ref = mk_tensor_2d(ROPE_INPUT, n);
    let cos_ref = mk_tensor_2d(ROPE_COS, n);
    let sin_ref = mk_tensor_2d(ROPE_SIN, n);
    let out_ref = mk_tensor_2d(ROPE_OUTPUT, n);
    let netdesc = build_network_metadata_multi(
        &[in_ref, cos_ref, sin_ref],
        &[out_ref],
        "NPU4000",
        "zeolite-rope",
    );
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer -----------------------------------------
    use crate::elf::*;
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
        params_bytes.len() as u64,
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
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        range_bytes.len() as u64,
    );
    let invo_sec = add_data_section(
        &mut writer,
        "task.shave.invocation.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        invocation_bytes.len() as u64,
    );
    let mb_sec = add_data_section(
        &mut writer,
        "program.managedBarrier",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mb_bytes.len() as u64,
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
    let s_range = add_sym(
        &mut writer,
        symtab,
        "symActKernelRangeSection",
        STT_OBJECT,
        Some(range_sec),
        0,
        0,
    );
    let s_invo = add_sym(
        &mut writer,
        symtab,
        "symActKernelInvocationSection",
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
    writer.symbol_section_set_info(symtab, 13);

    // THE IO: three input symbols, one output symbol — the order IS the
    // argument order (input, cos, sin).
    let inputs_symtab = writer.add_symbol_section(".symtab.inputs");
    writer
        .section_mut(inputs_symtab)
        .set_flags(VPU_SHF_USERINPUT);
    writer.section_mut(inputs_symtab).set_addr_align(8);
    let s_in = add_sym(
        &mut writer,
        inputs_symtab,
        ROPE_INPUT,
        STT_OBJECT,
        None,
        0,
        in_bytes as u64,
    );
    let s_cos = add_sym(
        &mut writer,
        inputs_symtab,
        ROPE_COS,
        STT_OBJECT,
        None,
        0,
        half_bytes as u64,
    );
    let s_sin = add_sym(
        &mut writer,
        inputs_symtab,
        ROPE_SIN,
        STT_OBJECT,
        None,
        0,
        half_bytes as u64,
    );
    writer.symbol_section_set_info(inputs_symtab, 3);
    let outputs_symtab = writer.add_symbol_section(".symtab.outputs");
    writer
        .section_mut(outputs_symtab)
        .set_flags(VPU_SHF_USEROUTPUT);
    writer.section_mut(outputs_symtab).set_addr_align(8);
    let s_out = add_sym(
        &mut writer,
        outputs_symtab,
        ROPE_OUTPUT,
        STT_OBJECT,
        None,
        0,
        in_bytes as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

    // The profiling output (the LNL act-shave path requirement).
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
        (1048, s_range),
        (1288, s_invo),
        (1568, s_mb),
        (1600, s_rt),
        (1712, s_mmi),
        (1760, s_wi),
        (1800, s_mb),
        (2080, s_ib),
        (2120, s_nc),
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }
    let rlt_mip = add_rela_section(
        &mut writer,
        ".rlt.mappedInference.profiling",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_PROFOUTPUT,
        mi_sec,
        prof_symtab,
    );
    add_reloc(&mut writer, rlt_mip, 0x690, s_prof, 280);

    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0);
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0);

    let rlt_range = add_rela_section(
        &mut writer,
        ".rlt.task.shave.range.0.0",
        SHF_INFO_LINK,
        range_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_range, 0x10, s_text, 0); // text_window_base

    let rlt_invo = add_rela_section(
        &mut writer,
        ".rlt.task.shave.invocation.0.0",
        SHF_INFO_LINK,
        invo_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_invo, 0x8, s_params, 0); // kernel_args
    add_reloc(&mut writer, rlt_invo, 0x10, s_sdata, 0); // data_window_base

    let rlt_params = add_rela_section(
        &mut writer,
        ".rlt.shave.params",
        SHF_INFO_LINK,
        params_sec,
        symtab,
    );
    for (off, addend) in &params_relocs {
        add_reloc32(&mut writer, rlt_params, *off, s_params, *addend);
    }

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
    for i in 0..(dma00.len() - 1) as u64 {
        add_reloc(&mut writer, rlt_d00, i * 224, s_dma00, (i + 1) * 224);
    }
    add_reloc(&mut writer, rlt_d00, d_range as u64 * 224 + 40, s_range, 0);
    add_reloc(&mut writer, rlt_d00, d_invo as u64 * 224 + 40, s_invo, 0);

    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(&mut writer, rlt_in, d_in as u64 * 224 + 40, s_in, 0);
    add_reloc(&mut writer, rlt_in, d_cos as u64 * 224 + 40, s_cos, 0);
    add_reloc(&mut writer, rlt_in, d_sin as u64 * 224 + 40, s_sin, 0);

    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    add_reloc(&mut writer, rlt_out, 0 * 224 + 48, s_out, 0);

    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    for (sec, data) in [
        (note_abi_sec, &note_abi[..]),
        (note_mi_sec, &note_mi[..]),
        (netdesc_sec, &netdesc[..]),
        (plat_sec, &platform_info[..]),
        (text_sec, &shave_text[..]),
        (sdata_sec, &shave_data[..]),
        (params_sec, &params_bytes[..]),
        (rt_sec, &shave_runtime[..]),
        (range_sec, &range_bytes[..]),
        (invo_sec, &invocation_bytes[..]),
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

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle blob's params section (zattn_rope.blob,
    /// /tmp/opencode/zattn_rope.blob — the real compiler's rope_ilv
    /// invocation on a 256-row with 128-wide cos/sin). Pinned by the
    /// predecessor's vcl oracle run; the source of every ABI field
    /// above.
    const ORACLE_PARAMS: &[u8; 488] = include_bytes!("rope_oracle_params.bin");

    /// Our emitter reproduces the oracle's params chunk byte-exactly
    /// (memref fields, the i64 INTERLEAVED attr, the per-memref dims /
    /// strides arrays at the oracle's offsets).
    #[test]
    fn rope_params_match_oracle() {
        let spec = RopeSpec { n: 256 };
        let _ = spec;
        // The ORACLE's chunk: cos/sin memrefs declared [128,1,1,1] (the
        // OV frontend's own feeding convention — our blobs use the
        // probed per-element n-wide rows instead, so this pin calls the
        // general builder with the oracle's exact (addr, count) list).
        let (chunk, relocs) = crate::workload_shave_act::build_act_params_io(
            crate::workload_shave_act::ActKernel::RopeIlv.dims_order(),
            1,
            &[(0x4021_8000, 256), (0x4021_8400, 128), (0x4021_8500, 128)],
            &[(0x4021_8200, 256)],
            &1i64.to_le_bytes(),
        );
        // the oracle chunk: 4 memrefs + 8-B attr + arrays = 360 B
        assert_eq!(chunk.len(), 360);
        // the oracle's raw chunk is ORACLE_PARAMS[0..360]
        assert_eq!(&chunk[..], &ORACLE_PARAMS[..360]);
        // the oracle relocs (offset, addend): in dims/strides x3, out
        // dims/strides — exactly our computed set.
        let expect = [
            (0x10u64, 0xa8u64),
            (0x38, 0xb8),
            (0x60, 0xc8),
            (0x14, 0xd8),
            (0x3c, 0xf8),
            (0x64, 0x118),
            (0x88, 0x138),
            (0x8c, 0x148),
        ];
        assert_eq!(relocs.len(), expect.len());
        for e in expect {
            assert!(
                relocs.contains(&(e.0, e.1)),
                "missing reloc {e:?} in {relocs:?}"
            );
        }
        // the assembled section: chunk + 128-B zero tail = 488 B
        let (section, _) = assemble_params_section(&[chunk], &[relocs]);
        assert_eq!(section.len(), 488);
        assert_eq!(&section[..], &ORACLE_PARAMS[..]);
    }

    #[test]
    fn rope_blob_metadata_multi_io() {
        let blob = build_rope_blob(&RopeSpec { n: 128 });
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        // the rope kernel: 4400 code + 128 tail; one range, one invocation
        assert_eq!(elf.find("shave.text").unwrap().data.len(), 4400 + 128);
        assert_eq!(elf.find("task.shave.range.0.0").unwrap().data.len(), 40);
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            96
        );
        // the range's code_size = 0x1130 (4400), kernel_entry 0x1d000000
        let range = &elf.find("task.shave.range.0.0").unwrap().data;
        assert_eq!(range[24..28], 0x1130u32.to_le_bytes());
        assert_eq!(range[8..16], 0x1d00_0000u64.to_le_bytes());
    }
}
