//! THE FULL-BLOB EMITTER — backend/exportToELFCommon (ELF/IR/export.cpp
//! :32-190): the NPU blob ELF assembled from the chain's section
//! emitters through the 1:1 vpux_elf Writer (the roundtrip-proven
//! substrate, elf_out/mod.rs).
//!
//! THE SECTION INVENTORY (the golden rope's own order — the reference's
//! AddNetworkMetadata + the VPUASM lowering's creation order):
//! MetadataSection, shave.text/.data/.params, program.managedBarrier,
//! task.shave.range/invocation, task.dma.0.0/.0.1, meta.PlatformInfo,
//! shave.runtime, program.workItem, program.bootstrap,
//! note.MappedInferenceVersion, program.mapped_inference,
//! program.nnrt_config, perf.metrics, note.LoaderABIVersion,
//! info.compiler.hash, compatibility_string, the io NOBITS sections,
//! program.metadata.cmx / buffer.DDR.0 / buffer.CMX_NN.0 (logical),
//! then the symbol tables (io + main) and the relocation sections.
//!
//! THE SYMBOL MODEL (AddELFSymbolTable + SetCMXSymbolValue,
//! set_cmx_symbol_value.cpp:49-89): the main symtab carries one
//! `elfsym.<section>` per referenced section + the CMX symbols with
//! their FIXED values — program.metadata.cmx = 0x40203C00 with size
//! CMX_METADATA_SIZE (0x14400, the 81-KB reserve — NOT the section's
//! content size), buffer.CMX_NN.0 = 0x40200000 with size 0x17FC00 (the
//! available CMX), buffer.DDR.0 = 0/0 — plus the `entry` symbol
//! (SetEntryPoint: STT OS-specific 10, related to
//! program.mapped_inference). The io sections get their OWN symtabs
//! (symtab.io.NetworkInput/Output) whose elfsym entries carry the
//! buffer byte sizes.
//!
//! HONEST BOUNDARIES (named at the gate): perf.metrics' ticks +
//! activity_factor are the LayerCostModel/VPUNN outputs — passed as
//! pinned per-entry inputs; info.compiler.hash's 40-char sha is the
//! reference build's own identity — pinned content.

use crate::elf::types::*;
use crate::elf::writer::{SymbolRef, Writer};
use crate::vpux::elf_out::content_sections as content;
use crate::vpux::elf_out::metadata_section::{emit_network_metadata, NetworkMetadataInput};
use crate::vpux::elf_out::task_sections::{emit_task_sections, SectionRela};
use crate::vpux::frontend::ir_ext::IeModule;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::shave_codegen::shave_params::emit_shave_params;

/// The perf-metrics inputs (the VPUNN honest boundary — pinned per
/// entry; the cost-model derivation is the performance session's).
pub struct PerfInput {
    /// VpuPerformanceMetrics::ticks[5][5] — row-major, the per-network
    /// values (rope: the [175,143,121,105,92] rows).
    pub ticks: [[u64; 5]; 5],
    pub activity_factor: f32,
}

/// The CMX symbol values (SetCMXSymbolValue, set_cmx_symbol_value.cpp).
const CMX_METADATA_SYMBOL_ADDR: u64 = 0x4020_3C00;
/// CMX_METADATA_SIZE (platform_resources.hpp:22) — the symbol's size.
const CMX_METADATA_RESERVE: u64 = 81 * 1024;
/// getAvailableMemory: CMX_SIZE_1_5MB - HW_RESERVED_CMX.
const CMX_AVAILABLE_SIZE: u64 = 0x17FC00;
/// The buffer.CMX_NN.0 SECTION size (the golden's fixed 0x17fa40 — the
/// logical section's own extent, identical on every corpus golden).
const CMX_WORKSPACE_SECTION_SIZE: u64 = 0x17FA40;

/// The SW.Kernel task of the chain (the corpus SHV compute op).
fn shv_task(ctx: &IrContext) -> Option<OpId> {
    ctx.walk_block(ctx.module_block()).into_iter().find(|&o| {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            return inner.dialect == "VPUIP" && inner.op == "SW.Kernel";
        }
        false
    })
}

/// The NCEClusterTask task of the chain (the DPU-form compute op — the
/// m4-DPU session's form: the golden m4 blob carries task.dpu.* and NO
/// shave sections).
fn nce_task(ctx: &IrContext) -> Option<OpId> {
    ctx.walk_block(ctx.module_block()).into_iter().find(|&o| {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            return inner.dialect == "VPUIP" && inner.op == "NCEClusterTask";
        }
        false
    })
}

/// The byte size of one DataInfo's user type.
fn io_byte_size(info: &crate::vpux::frontend::ir_ext::DataInfo) -> u64 {
    let elems: u64 = info
        .user_type
        .shape
        .iter()
        .map(|&d| d.max(0) as u64)
        .product();
    elems * ((info.user_type.elem.bit_width() as u64 + 7) / 8)
}

/// Assemble the full NPU blob ELF for a chain + its imported module.
pub fn emit_blob(ctx: &IrContext, module: &IeModule, perf: &PerfInput) -> Result<Vec<u8>, String> {
    emit_blob_inner(ctx, module, perf, None).map(|b| b.expect("the in-memory render"))
}

/// MILE-46 (memory): the streaming emission — the same section graph,
/// rendered directly to `path` (the payloads freed as they are written,
/// no whole-blob Vec). Byte-identical to `emit_blob` (the render paths
/// share the writer layout; the streaming-vs-Vec identity is pinned by
/// test).
pub fn emit_blob_to_file(
    ctx: &IrContext,
    module: &IeModule,
    perf: &PerfInput,
    path: &std::path::Path,
) -> Result<(), String> {
    emit_blob_inner(ctx, module, perf, Some(path)).map(|_| ())
}

fn emit_blob_inner(
    ctx: &IrContext,
    module: &IeModule,
    perf: &PerfInput,
    to_file: Option<&std::path::Path>,
) -> Result<Option<Vec<u8>>, String> {
    // ---- the chain's section content --------------------------------
    // THE FORM: SHV (the SW.Kernel compute — rope), DPU (the
    // NCEClusterTask compute — m4), or the MIXED form (mnist: the 5
    // NCEClusterTasks AND the sink builtin_Convert SW.Kernel — the
    // golden mnist blob carries BOTH section sets: buffer.Constant +
    // shave.text/data/params + task.shave.range/invocation +
    // task.dpu.invariant/variant; MNIST2 RECONCILE the union replaces
    // the old binary XOR)
    let dpu_form = nce_task(ctx).is_some();
    let shv_form = shv_task(ctx).is_some();
    let sections = emit_task_sections(ctx)?;
    // GQA5 RECONCILE: the multi-kernel shave delivery — shave.text/
    // .data/.params now come from emit_task_sections (the DISTINCT
    // kernels' merged windows + the per-task params chunks); the old
    // first-task single-kernel form is the one-task special case
    let (params, entry, shave_text, shave_data, shave_runtime) = if shv_form {
        let task = shv_task(ctx).ok_or("no SW.Kernel task (the SHV-form chain)")?;
        let entry = crate::vpux::shave_codegen::shave_resources::kernel_entry_of_task(ctx, task)
            .ok_or("the kernel entry of the SW.Kernel task does not resolve")?;
        let shave_runtime = crate::vpux::shave_codegen::shave_resources::runtime_text("4000xx")
            .ok_or("the shave.runtime resource")?;
        (
            Some(sections.shave_params.clone()),
            Some(entry),
            Some(sections.shave_text.clone()),
            Some(sections.shave_data.clone()),
            Some(shave_runtime),
        )
    } else {
        (None, None, None, None, None)
    };
    let metadata = emit_network_metadata(&NetworkMetadataInput {
        arch_name: "NPU4000",
        blob_name: &module.net_name,
        inputs: &module.input_infos,
        outputs: &module.output_infos,
        nn_barriers: 0,
        nn_slice_count: 1,
        nn_slice_length: (CMX_AVAILABLE_SIZE
            - crate::vpux::backend::vpux_ip::feasible_allocation::CMX_RESERVED_HEAD)
            as u32,
    });

    // ---- the writer --------------------------------------------------
    let mut writer = Writer::new();
    let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut sym_indices: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new(); // "elfsym.<name>" -> (symtab sec, symbol idx)

    // one PROGBITS binary section
    fn bin(
        w: &mut Writer,
        payloads: &mut Vec<(usize, Vec<u8>)>,
        name: &str,
        flags: u64,
        align: u64,
        data: Vec<u8>,
    ) -> usize {
        let s = w.add_binary_data_section::<u8>(name, SHT_PROGBITS);
        w.section_mut(s).set_flags(flags);
        w.section_mut(s).set_addr_align(align);
        w.section_mut(s).set_size(data.len() as u64);
        payloads.push((s, data));
        s
    }

    // 3: MetadataSection (LOUSER+0xaaaaaaa, align 8)
    {
        let s = writer.add_binary_data_section::<u8>("MetadataSection", 0x8AAAAAAA);
        writer.section_mut(s).set_addr_align(8);
        writer.section_mut(s).set_size(metadata.len() as u64);
        payloads.push((s, metadata));
    }
    // 4-6: shave.text/.data/.params (VPU_SHF_PROC_SHAVE = 0x40000000) —
    // the SHV form only; the DPU form emits buffer.Constant.0.constant
    // + task.dpu.invariant/variant instead (the golden m4's own
    // section set)
    if dpu_form {
        // buffer.Constant.0.constant (flags 0x20000002 — the golden
        // m4's [4]; the weight-path constant data)
        bin(
            &mut writer,
            &mut payloads,
            "buffer.Constant.0.constant",
            0x20000002,
            64,
            sections.constant_data.clone(),
        );
    }
    if shv_form {
        bin(
            &mut writer,
            &mut payloads,
            "shave.text",
            0x40000002,
            1024,
            shave_text.clone().unwrap(),
        );
        bin(
            &mut writer,
            &mut payloads,
            "shave.data",
            0x40000003,
            1024,
            shave_data.clone().unwrap(),
        );
        bin(
            &mut writer,
            &mut payloads,
            "shave.params",
            0x40000002,
            64,
            params.clone().unwrap(),
        );
    }
    // 7: program.managedBarrier (flags 6 = W|A? the golden's 0x6)
    bin(
        &mut writer,
        &mut payloads,
        "program.managedBarrier",
        0x6,
        64,
        crate::vpux::elf_out::wlm_sections::emit_managed_barrier_section(ctx),
    );
    // 8-9: the SHV form's task.shave.range / invocation (flags
    // 0x20000006); the DPU form's task.dpu.invariant / variant (flags
    // 0x20000002 — the golden m4's [6]/[7]); the MIXED form carries
    // BOTH (the golden mnist's [9]/[10] then [11]/[12])
    if shv_form {
        bin(
            &mut writer,
            &mut payloads,
            "task.shave.range.0.0",
            0x20000006,
            64,
            sections.act_kernel_ranges.clone(),
        );
        bin(
            &mut writer,
            &mut payloads,
            "task.shave.invocation.0.0",
            0x20000006,
            64,
            sections.act_kernel_invocations.clone(),
        );
    }
    if dpu_form {
        bin(
            &mut writer,
            &mut payloads,
            "task.dpu.invariant.0.0",
            0x20000002,
            64,
            sections.dpu_invariants.clone(),
        );
        bin(
            &mut writer,
            &mut payloads,
            "task.dpu.variant.0.0",
            0x20000002,
            64,
            sections.dpu_variants.clone(),
        );
    }
    // 10-11: task.dma.{tile}.{list}
    for l in &sections.dma_lists {
        bin(
            &mut writer,
            &mut payloads,
            &format!("task.dma.{}.{}", l.tile, l.list),
            0x20000006,
            64,
            l.data.clone(),
        );
    }
    // 12: meta.PlatformInfo (LOUSER+0xaaaaaaf, align 8)
    {
        let s = writer.add_binary_data_section::<u8>("meta.PlatformInfo", 0x8AAAAAAF);
        writer.section_mut(s).set_addr_align(8);
        let d = content::emit_platform_info();
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 13: shave.runtime — the SHV form only
    if shv_form {
        bin(
            &mut writer,
            &mut payloads,
            "shave.runtime",
            0x40000002,
            1024,
            shave_runtime.clone().unwrap(),
        );
    }
    // 14-15: program.workItem / bootstrap
    bin(
        &mut writer,
        &mut payloads,
        "program.workItem",
        0x6,
        64,
        sections.work_items.clone(),
    );
    bin(
        &mut writer,
        &mut payloads,
        "program.bootstrap",
        0x6,
        64,
        crate::vpux::elf_out::wlm_sections::emit_bootstrap_section(ctx),
    );
    // 16: note.MappedInferenceVersion (NOTE, align 4)
    {
        let s = writer.add_binary_data_section::<u8>("note.MappedInferenceVersion", SHT_NOTE);
        writer.section_mut(s).set_addr_align(4);
        let d = content::emit_note_mi_version();
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 17-18: program.mapped_inference / nnrt_config
    bin(
        &mut writer,
        &mut payloads,
        "program.mapped_inference",
        0x6,
        64,
        sections.mapped_inference.clone(),
    );
    bin(
        &mut writer,
        &mut payloads,
        "program.nnrt_config",
        0x6,
        64,
        sections.nnrt_config.clone(),
    );
    // 19: perf.metrics (LOUSER+0xaaaaaae, align 8)
    {
        let s = writer.add_binary_data_section::<u8>("perf.metrics", 0x8AAAAAAE);
        writer.section_mut(s).set_addr_align(8);
        let d = content::emit_performance_metrics(&perf.ticks, perf.activity_factor);
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 20: note.LoaderABIVersion
    {
        let s = writer.add_binary_data_section::<u8>("note.LoaderABIVersion", SHT_NOTE);
        writer.section_mut(s).set_addr_align(4);
        let d = content::emit_note_abi_version();
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 21: info.compiler.hash (LOUSER+0xaaaaab0, align 8)
    {
        let s = writer.add_binary_data_section::<u8>("info.compiler.hash", 0x8AAAAAB0);
        writer.section_mut(s).set_addr_align(8);
        let d = content::emit_compiler_hash();
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 22: compatibility_string (LOUSER+0xaaaaab2, align 1)
    {
        let s = writer.add_binary_data_section::<u8>("compatibility_string", 0x8AAAAAB2);
        writer.section_mut(s).set_addr_align(1);
        let d = content::emit_compatibility_string();
        writer.section_mut(s).set_size(d.len() as u64);
        payloads.push((s, d));
    }
    // 23-26: the io NOBITS sections (W|A + USERINPUT/USEROUTPUT)
    // UpdateELFSectionFlags (update_elf_section_flags.cpp:53-90): the
    // io sections carry VPU_SHF_PROC_DMA (0x20000000) IFF a DMA op
    // accesses them (the DDRMemoryAccessingOp loop ORs the accessor
    // flag into every accessed ALLOC section) — the golden's
    // io.NetworkInput.6 (the 4-B input no DMA reads) stays
    // 0x200003 while every DMA-fetched input carries 0x20200003.
    // GQA7 RECONCILE: additive — the flag set computed from the final
    // graph's DMA accessor set (the old form hardcoded 0x20200003 for
    // every input, which coincidentally matched every DMA-read input).
    let dma_accessed_inputs: std::collections::HashSet<usize> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&t| {
            let d = ctx.op(t).name.clone();
            d.dialect == "VPURT" && d.op == "Task" && {
                let b = ctx.exec_body_block(t);
                let inner = ctx.op(ctx.block(b).ops[0]).name.clone();
                inner.dialect == "VPUIP" && inner.op.ends_with("DMA")
            }
        })
        .filter_map(|t| {
            let b = ctx.exec_body_block(t);
            let inner = ctx.block(b).ops[0];
            let src = *ctx.op(inner).operands.first()?;
            match crate::vpux::elf_out::task_sections::resolve_addr(ctx, src) {
                crate::vpux::elf_out::task_sections::AddrSymbol::Reloc { symbol, .. } => {
                    symbol.strip_prefix("io.NetworkInput.")?.parse().ok()
                }
                _ => None,
            }
        })
        .collect();
    let mut io_sections: Vec<(String, usize, u64)> = Vec::new(); // name, sec idx, size
    for (i, info) in module.input_infos.iter().enumerate() {
        let s = writer.add_empty_section(&format!("io.NetworkInput.{i}"));
        writer.section_mut(s).set_type(SHT_NOBITS);
        let flags = if dma_accessed_inputs.contains(&i) {
            0x2020_0003
        } else {
            0x0020_0003
        };
        writer.section_mut(s).set_flags(flags);
        writer.section_mut(s).set_addr_align(64);
        let size = io_byte_size(info);
        writer.section_mut(s).set_size(size);
        io_sections.push((format!("io.NetworkInput.{i}"), s, size));
    }
    for (i, info) in module.output_infos.iter().enumerate() {
        let s = writer.add_empty_section(&format!("io.NetworkOutput.{i}"));
        writer.section_mut(s).set_type(SHT_NOBITS);
        writer.section_mut(s).set_flags(0x20400003);
        writer.section_mut(s).set_addr_align(64);
        let size = io_byte_size(info);
        writer.section_mut(s).set_size(size);
        io_sections.push((format!("io.NetworkOutput.{i}"), s, size));
    }
    // 27-29: the logical sections (no file space)
    let cmx_meta_sec = {
        let s = writer.add_empty_section("program.metadata.cmx");
        writer.section_mut(s).set_type(0x8AAAAAAC);
        writer.section_mut(s).set_addr_align(1);
        // the metadata CONTENT size: the task-location region — the
        // golden's 0x2200 (the reserve is 0x14400; the section carries
        // the content extent)
        let size = crate::vpux::elf_out::task_locations::TaskLocations::resolve(ctx)
            .metadata_content_size();
        writer.section_mut(s).set_size(size);
        s
    };
    let ddr_sec = {
        let s = writer.add_empty_section("buffer.DDR.0");
        writer.section_mut(s).set_type(SHT_NOBITS);
        writer.section_mut(s).set_flags(0x20000003);
        writer.section_mut(s).set_addr_align(64);
        // the DDR allocation extent — the largest (offset + size) over
        // the chain's DDR buffers (the StaticAlloc staging windows and
        // the DDR DeclareBuffers). Byte-proven across the corpus:
        // zdec2 10240 (the [8192,10240) staging window), gqa 8320,
        // rope/m4/mnist 0 (their staging rides CMX/constants — no DDR
        // allocations). The former unconditioned 0 only matched the
        // size-0 corpora (the zdec18 last byte: the file's single
        // remaining diff).
        let mut extent: u64 = 0;
        for &o in ctx.walk_block(ctx.module_block()).iter() {
            let op = ctx.op(o);
            let is_static = op.name.dialect == "VPUIP" && op.name.op == "StaticAlloc";
            let is_decl = op.name.dialect == "VPURT" && op.name.op == "DeclareBuffer";
            if !is_static && !is_decl {
                continue;
            }
            if !op.results.is_empty()
                && ctx.value(op.results[0]).ty.mem_kind != crate::vpux::ir::types::MemoryKind::DDR
            {
                continue;
            }
            // MILE-43: the NetworkInput/NetworkOutput declarations
            // (ConvertFuncArgsToDeclarations' products) carry the io
            // args' DDR TYPES but live in their own buffer sections —
            // the reference's DDR extent covers only the DDR-section
            // allocations (the golden m4/mnist: buffer.DDR.0 size 0
            // with the io windows riding io.NetworkInput/Output)
            if let Some(section) = op.attrs.get("section").and_then(|a| a.as_str()) {
                if section == "NetworkInput" || section == "NetworkOutput" {
                    continue;
                }
            }
            let off = op
                .attrs
                .get("offset")
                .or_else(|| op.attrs.get("byte_offset"))
                .and_then(|a| a.as_int())
                .unwrap_or(0) as u64;
            let size = ctx.value(op.results[0]).ty.total_alloc_size() as u64;
            extent = extent.max(off + size);
        }
        writer.section_mut(s).set_size(extent);
        s
    };
    let cmx_ws_sec = {
        let s = writer.add_empty_section("buffer.CMX_NN.0");
        writer.section_mut(s).set_type(0x8AAAAAAD);
        writer.section_mut(s).set_addr_align(1);
        writer.section_mut(s).set_size(CMX_WORKSPACE_SECTION_SIZE);
        s
    };

    // ---- the symbol tables -------------------------------------------
    // 30-31: symtab.io.NetworkInput / Output (flags 0x300000,
    // sh_info = count+1; the elfsym entries carry the section sizes)
    let mut io_symtabs: Vec<(String, usize)> = Vec::new(); // io-prefix -> symtab idx
    for (group, prefix, flag) in [
        ("io.NetworkInput", "io.NetworkInput.", 0x300000u64),
        ("io.NetworkOutput", "io.NetworkOutput.", 0x500000u64),
    ] {
        let _ = flag;
        let entries: Vec<&(String, usize, u64)> = io_sections
            .iter()
            .filter(|(n, _, _)| n.starts_with(prefix))
            .collect();
        if entries.is_empty() {
            continue;
        }
        let st = writer.add_symbol_section(&format!("symtab.{group}"));
        writer.section_mut(st).set_flags(flag);
        writer.section_mut(st).set_addr_align(4);
        writer.symbol_section_set_info(st, (entries.len() + 1) as u32);
        for (i, (name, sec, size)) in entries.iter().enumerate() {
            let r = writer.add_symbol_entry(st, &format!("elfsym.{name}"));
            let s = writer.symbol_mut(r);
            s.set_value(0);
            s.set_size(*size as usize);
            s.set_type(STT_SECTION as u32);
            s.set_binding(STB_LOCAL as u32);
            writer.symbol_set_related_section(r, *sec);
            sym_indices.insert(format!("elfsym.{name}"), (st, i + 1));
        }
        let _ = flag;
        io_symtabs.push((prefix.to_string(), st));
    }
    // 32: the main symtab — the elfsym entries for the referenced
    // sections (in section order), the CMX symbols with their fixed
    // values, and the entry symbol
    let st = writer.add_symbol_section("symtab");
    writer.section_mut(st).set_addr_align(4);
    let mut main_syms: Vec<(String, Option<usize>, u64, u64, u32)> = Vec::new();
    // (name, related section, value, size, type) — the CMX symbols
    // FIRST (the golden's symtab order: metadata.cmx, buffer.DDR.0,
    // buffer.CMX_NN.0, the section elfsyms in section order, entry)
    main_syms.push((
        "elfsym.program.metadata.cmx".to_string(),
        Some(cmx_meta_sec),
        CMX_METADATA_SYMBOL_ADDR,
        CMX_METADATA_RESERVE,
        STT_SECTION as u32,
    ));
    // the golden m4's DPU-form symtab carries buffer.Constant.0.constant
    // INSIDE the CMX symbol group (metadata.cmx, Constant, DDR, CMX_NN)
    let mut constant_sym: Option<(String, Option<usize>, u64, u64, u32)> = None;
    if dpu_form {
        constant_sym = Some((
            "elfsym.buffer.Constant.0.constant".to_string(),
            None,
            0,
            0,
            STT_SECTION as u32,
        ));
    }
    main_syms.push((
        "elfsym.buffer.DDR.0".to_string(),
        Some(ddr_sec),
        0,
        0,
        STT_SECTION as u32,
    ));
    main_syms.push((
        "elfsym.buffer.CMX_NN.0".to_string(),
        Some(cmx_ws_sec),
        0x40200000,
        CMX_AVAILABLE_SIZE,
        STT_SECTION as u32,
    ));
    // the golden m4's DPU-form symtab carries buffer.Constant.0.constant
    // INSIDE the CMX symbol group (metadata.cmx, Constant, DDR, CMX_NN)
    if let Some(cs) = constant_sym.take() {
        main_syms.insert(1, cs);
    }
    // the section elfsym entries: the form's own section set, in
    // section order (the golden m4's symtab: metadata.cmx,
    // buffer.Constant.0.constant, buffer.DDR.0, buffer.CMX_NN.0,
    // managedBarrier, task.dpu.*, task.dma.*, PlatformInfo, workItem,
    // bootstrap, the notes, mapped_inference, nnrt_config, perf, ...)
    // the union in SECTION order (the golden mnist's symtab: ...
    // Constant, shave.text/data/params, managedBarrier,
    // shave.range/invocation, dpu.invariant/variant, dma...)
    let mut form_sections: Vec<&str> = Vec::new();
    if shv_form {
        form_sections.extend(["shave.text", "shave.data", "shave.params"]);
    }
    form_sections.push("program.managedBarrier");
    if shv_form {
        form_sections.extend(["task.shave.range.0.0", "task.shave.invocation.0.0"]);
    }
    if dpu_form {
        form_sections.extend(["task.dpu.invariant.0.0", "task.dpu.variant.0.0"]);
    }
    for name in &form_sections {
        main_syms.push((format!("elfsym.{name}"), None, 0, 0, STT_SECTION as u32));
    }
    main_syms.push((
        "elfsym.task.dma.0.0".to_string(),
        None,
        0,
        0,
        STT_SECTION as u32,
    ));
    // the dma lists the chain actually built (rope: 0.0 + 0.1)
    for l in &sections.dma_lists {
        let name = format!("task.dma.{}.{}", l.tile, l.list);
        if name != "task.dma.0.0" {
            main_syms.push((format!("elfsym.{name}"), None, 0, 0, STT_SECTION as u32));
        }
    }
    {
        let mut tail: Vec<&str> = vec![
            "meta.PlatformInfo",
            "program.workItem",
            "program.bootstrap",
            "note.MappedInferenceVersion",
            "program.mapped_inference",
            "program.nnrt_config",
            "perf.metrics",
            "note.LoaderABIVersion",
        ];
        if shv_form {
            tail.insert(1, "shave.runtime");
        }
        for name in tail {
            main_syms.push((format!("elfsym.{name}"), None, 0, 0, STT_SECTION as u32));
        }
    }
    // the entry symbol (SetEntryPoint): STT OS-specific 10, related to
    // program.mapped_inference
    let mapped_inf_sec = main_syms
        .iter()
        .position(|(n, ..)| n == "elfsym.program.mapped_inference")
        .unwrap();
    let _ = mapped_inf_sec;
    main_syms.push(("entry".to_string(), None, 0, 0, 10));
    writer.symbol_section_set_info(st, (main_syms.len() + 1) as u32);
    // The index map: replay the full registration sequence (the
    // writer assigns sequential indexes from 3 after its own
    // SHT_NULL/.strtab/.symstrtab prefix).
    let mut sec_index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    {
        // replay: every section added above, in call order
        let mut replay: Vec<&str> = Vec::new();
        replay.push("MetadataSection");
        if dpu_form {
            replay.push("buffer.Constant.0.constant");
        }
        if shv_form {
            replay.extend(["shave.text", "shave.data", "shave.params"]);
        }
        replay.push("program.managedBarrier");
        if shv_form {
            replay.extend(["task.shave.range.0.0", "task.shave.invocation.0.0"]);
        }
        if dpu_form {
            replay.extend(["task.dpu.invariant.0.0", "task.dpu.variant.0.0"]);
        }
        let mut dma_names: Vec<String> = Vec::new();
        for l in &sections.dma_lists {
            dma_names.push(format!("task.dma.{}.{}", l.tile, l.list));
        }
        for n in &dma_names {
            replay.push(n);
        }
        replay.push("meta.PlatformInfo");
        // the SHV-form gate (the mixed form registers shave.runtime —
        // the old XOR gate skipped it and shifted every later index)
        if shv_form {
            replay.push("shave.runtime");
        }
        replay.extend(["program.workItem", "program.bootstrap"]);
        replay.push("note.MappedInferenceVersion");
        replay.extend(["program.mapped_inference", "program.nnrt_config"]);
        replay.push("perf.metrics");
        replay.push("note.LoaderABIVersion");
        replay.push("info.compiler.hash");
        replay.push("compatibility_string");
        for (n, _, _) in &io_sections {
            replay.push(n);
        }
        replay.push("program.metadata.cmx");
        replay.push("buffer.DDR.0");
        replay.push("buffer.CMX_NN.0");
        for (i, n) in replay.iter().enumerate() {
            sec_index.insert(n.to_string(), 3 + i);
        }
    }
    for (i, (name, related, value, size, ty)) in main_syms.iter().enumerate() {
        let r = writer.add_symbol_entry(st, name);
        let s = writer.symbol_mut(r);
        s.set_value(*value);
        s.set_size(*size as usize);
        s.set_type(*ty as u32);
        s.set_binding(STB_LOCAL as u32);
        let rel = related.or_else(|| {
            sec_index
                .get(name.strip_prefix("elfsym.").unwrap_or(name))
                .copied()
        });
        if let Some(rel) = rel {
            writer.symbol_set_related_section(r, rel);
        }
        if name == "entry" {
            if let Some(rel) = sec_index.get("program.mapped_inference") {
                writer.symbol_set_related_section(r, *rel);
            }
        }
        sym_indices.insert(name.clone(), (st, i + 1));
    }

    // ---- the relocation sections --------------------------------------
    // one rela section per patched section, sh_link = its symtab,
    // sh_info = the patched section, flags 0x40 (+0x300000 for io)
    let mut add_relas = |w: &mut Writer,
                         name: &str,
                         patched_sec: usize,
                         symtab_sec: usize,
                         io_flags: u64,
                         relas: &[SectionRela]|
     -> Result<(), String> {
        let rlt = w.add_relocation_section(name);
        w.section_mut(rlt).set_flags(io_flags);
        w.section_mut(rlt).set_addr_align(4);
        w.relocation_set_section_to_patch(rlt, patched_sec);
        w.relocation_set_symbol_table(rlt, symtab_sec);
        for r in relas {
            let e = w.add_relocation_entry(rlt);
            w.relocation_mut(rlt, e).set_offset(r.offset);
            w.relocation_mut(rlt, e).set_type(0); // R_VPU_64
            w.relocation_mut(rlt, e).set_addend(r.addend);
            let key = format!("elfsym.{}", r.symbol);
            let (sec, sym) = *sym_indices.get(&key).ok_or_else(|| {
                format!("relocation symbol {key} not in any symtab (rela {name})")
            })?;
            w.relocation_mut(rlt, e).set_symbol(SymbolRef {
                section: sec,
                symbol: sym,
            });
        }
        Ok(())
    };

    // shave.params: R_VPU_32 (type 4), self-relative, symtab = main —
    // the SHV form only
    if shv_form {
        let rlt = writer.add_relocation_section("rela.shave.params.symtab");
        writer.section_mut(rlt).set_flags(0x40);
        writer.section_mut(rlt).set_addr_align(4);
        let patched = *sec_index.get("shave.params").unwrap();
        writer.relocation_set_section_to_patch(rlt, patched);
        writer.relocation_set_symbol_table(rlt, st);
        for r in &sections.shave_params_relas {
            let e = writer.add_relocation_entry(rlt);
            writer.relocation_mut(rlt, e).set_offset(r.offset);
            writer.relocation_mut(rlt, e).set_type(4); // R_VPU_32
            writer.relocation_mut(rlt, e).set_addend(r.addend);
            let (sec, sym) = sym_indices
                .get("elfsym.shave.params")
                .copied()
                .ok_or("elfsym.shave.params")?;
            writer.relocation_mut(rlt, e).set_symbol(SymbolRef {
                section: sec,
                symbol: sym,
            });
        }
    }
    // the task sections' relas — THE GOLDEN'S REGISTRATION ORDER:
    // range, invocation, the DMA lists (plain + io), workItem,
    // mapped_inference, then nnrt_config
    if shv_form {
        let groups: [(&str, &str, &Vec<SectionRela>); 2] = [
            (
                "rela.task.shave.range.0.0.symtab",
                "task.shave.range.0.0",
                &sections.act_kernel_range_relas,
            ),
            (
                "rela.task.shave.invocation.0.0.symtab",
                "task.shave.invocation.0.0",
                &sections.act_kernel_invocation_relas,
            ),
        ];
        for (name, patched, relas) in groups {
            let patched = *sec_index.get(patched).unwrap();
            add_relas(&mut writer, name, patched, st, 0x40, relas)?;
        }
    }
    // the dma lists: the non-io relas -> symtab; the io relas -> the
    // matching io symtab (the golden's split: rela.task.dma.X.Y.symtab
    // + rela.task.dma.X.Y.symtab.io.NetworkInput/Output)
    for l in &sections.dma_lists {
        let dma_name = format!("task.dma.{}.{}", l.tile, l.list);
        let patched = *sec_index.get(&dma_name).unwrap();
        let mut plain_v = Vec::new();
        let mut io_in_v = Vec::new();
        let mut io_out_v = Vec::new();
        for r in l.relas.clone() {
            if r.symbol.starts_with("io.NetworkInput.") {
                io_in_v.push(r);
            } else if r.symbol.starts_with("io.NetworkOutput.") {
                io_out_v.push(r);
            } else {
                plain_v.push(r);
            }
        }
        if !plain_v.is_empty() {
            add_relas(
                &mut writer,
                &format!("rela.{dma_name}.symtab"),
                patched,
                st,
                0x40,
                &plain_v,
            )?;
        }
        if !io_in_v.is_empty() {
            let io_st = *io_symtabs
                .iter()
                .find(|(p, _)| p == "io.NetworkInput.")
                .map(|(_, s)| s)
                .ok_or("symtab.io.NetworkInput")?;
            add_relas(
                &mut writer,
                &format!("rela.{dma_name}.symtab.io.NetworkInput"),
                patched,
                io_st,
                0x300040,
                &io_in_v,
            )?;
        }
        if !io_out_v.is_empty() {
            let io_st = *io_symtabs
                .iter()
                .find(|(p, _)| p == "io.NetworkOutput.")
                .map(|(_, s)| s)
                .ok_or("symtab.io.NetworkOutput")?;
            add_relas(
                &mut writer,
                &format!("rela.{dma_name}.symtab.io.NetworkOutput"),
                patched,
                io_st,
                0x500040,
                &io_out_v,
            )?;
        }
    }
    {
        let groups: [(&str, &str, &Vec<SectionRela>); 2] = [
            (
                "rela.program.workItem.symtab",
                "program.workItem",
                &sections.work_item_relas,
            ),
            (
                "rela.program.mapped_inference.symtab",
                "program.mapped_inference",
                &sections.mapped_inference_relas,
            ),
        ];
        for (name, patched, relas) in groups {
            let patched = *sec_index.get(patched).unwrap();
            add_relas(&mut writer, name, patched, st, 0x40, relas)?;
        }
    }
    // program.nnrt_config: the runtime rela (the golden's single entry
    // — actShaveRt, R_VPU_64 at shv_rt_configs.act_rt_window_base,
    // nnrt_config.cpp:97-101) — the SHV-form gate (the golden m4's
    // pure-DPU blob carries NO rela.program.nnrt_config.symtab; the
    // golden mnist's MIXED form carries it — the stage28-mnist2 XOR
    // gate dropped it on the mixed form)
    if shv_form {
        let nnrt_relas = vec![SectionRela {
            offset: 0x10,
            symbol: "shave.runtime".into(),
            addend: 0,
        }];
        let patched = *sec_index.get("program.nnrt_config").unwrap();
        add_relas(
            &mut writer,
            "rela.program.nnrt_config.symtab",
            patched,
            st,
            0x40,
            &nnrt_relas,
        )?;
    }

    // ---- generate ------------------------------------------------------
    writer
        .prepare_writer()
        .map_err(|e| format!("prepareWriter: {e}"))?;
    if let Some(path) = to_file {
        let file = std::fs::File::create(path).map_err(|e| format!("create {path:?}: {e}"))?;
        let mut bw = std::io::BufWriter::with_capacity(1 << 20, file);
        writer
            .generate_elf_streaming(payloads, &mut bw)
            .map_err(|e| format!("generateELF(streaming): {e}"))?;
        use std::io::Write as _;
        bw.flush().map_err(|e| format!("flush {path:?}: {e}"))?;
        return Ok(None);
    }
    let mut out = vec![0u8; writer.get_total_size()];
    writer
        .generate_elf(&mut out)
        .map_err(|e| format!("generateELF: {e}"))?;
    writer.set_sections_start_addr(out.as_mut_ptr());
    for (index, data) in payloads {
        writer
            .section_mut(index)
            .append_data_bytes(&data)
            .map_err(|e| format!("appendData[{index}]: {e}"))?;
    }
    Ok(Some(out))
}
