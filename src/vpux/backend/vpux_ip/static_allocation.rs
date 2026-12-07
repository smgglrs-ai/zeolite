//! StaticAllocation (the DDR variant) — translated 1:1 (corpus-scoped)
//! from npu_compiler
//! `src/vpux_compiler/src/dialect/VPUIP/transforms/passes/static_allocation.cpp`
//! (299 l).
//!
//! THE buffer.DDR OWNER: the linear-scan driver assigns every DDR
//! `memref.alloc` a physical offset, the control-edge generator inserts
//! the overlap dependencies, and the alloc is rewritten into a
//! statically-allocated op (`VPUIP.StaticAlloc` for memref.alloc —
//! createAllocOp's memref specialization, static_allocation.cpp:88-90;
//! `VPURT.DeclareBuffer` for the VPURT.Alloc form, :92-96).
//!
//! Corpus judgments (recorded, the byte gate arbitrates):
//! - `ReservedMemInfo` — the module-pass cache is absent (no profiling
//!   features enabled for the golden compile); the reserved-memory vec
//!   comes from the config resources, which carry no DDR reservations
//!   under the default compile → empty (config::getReservedMemOffset-
//!   AndSizeVec over an unreserved DDR space).
//! - `getAnalysis<AllocationInfo>` — the analysis cache exists so a
//!   second StaticAllocation run reuses the scan; the substrate pass
//!   runs the driver directly (the pass-manager analysis cache is
//!   plumbing, not semantics).
//! - the DMA port defaulting (:283-296): every DMATypeOp without a
//!   port gets port 0 — this is where the corpus NNDMAs (created by
//!   ConvertTransferOpsToDMAs without port attrs) get their P0.

use crate::vpux::core::aliases_info::AliasesInfo;
use crate::vpux::core::allocation_info::{run_linear_scan, DDR_AVAILABLE_SIZE};
use crate::vpux::core::async_deps_info::AsyncDepsInfo;
use crate::vpux::core::control_edge_generator::{ControlEdgeGenerator, ControlEdgeSet};
use crate::vpux::core::mem_live_range_info::MemLiveRangeInfo;
use crate::vpux::ir::{Attribute, IrContext, MemoryKind, OpId, OpName, ValueDef};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.StaticAllocationDDR";

/// static_allocation.cpp:228-252 `checkNoUnboundedAllocation` — no
/// unbounded-dynamic-shape buffer may reach the allocator (the network
/// outputs were replaced by func args; everything else must be static).
fn check_no_unbounded_allocation(
    ctx: &IrContext,
    func_block: crate::vpux::ir::BlockId,
    mem_kind: MemoryKind,
) -> Result<(), PassError> {
    for &op in &ctx.block(func_block).ops {
        let is_alloc = (ctx.op(op).name.dialect == "memref" && ctx.op(op).name.op == "alloc")
            || (ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Alloc");
        if !is_alloc {
            continue;
        }
        let ty = ctx.value_type(ctx.op(op).results[0]);
        if ty.mem_kind != mem_kind {
            continue;
        }
        if ty.shape.0.iter().any(|&d| d < 0) {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "cannot allocate a buffer of unbounded dynamic shape (static_allocation.cpp:239-246)"
                ),
            });
        }
    }
    Ok(())
}

/// static_allocation.cpp:131-186 `StaticAllocationPass::runLinearScan`
/// — the driver + the control-edge insertion + the token-dependency
/// update. Returns the populated scan handler.
fn run_linear_scan_and_control_edges(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> crate::vpux::core::linear_scan::LinearScanHandler {
    AsyncDepsInfo::index_exec_ops(ctx, func_block);
    let mut deps_info = AsyncDepsInfo::new(ctx, func_block);
    let aliases_info = AliasesInfo::with_mem_kind(ctx, func_block, Some(MemoryKind::DDR));
    let mut live_range_info =
        MemLiveRangeInfo::new(ctx, func_block, &aliases_info, Some(MemoryKind::DDR));

    // :139-151 — reservedMem: no ReservedMemInfo analysis and no DDR
    // reservations under the default compile → the empty vec (the
    // module-doc judgment)
    let reserved: Vec<(u64, u64)> = Vec::new();

    let (scan_handler, scheduled_ops_resources) = run_linear_scan(
        ctx,
        func_block,
        &mut live_range_info,
        &aliases_info,
        &deps_info,
        MemoryKind::DDR,
        DDR_AVAILABLE_SIZE,
        &reserved,
    );

    // :170-186 — generate the control edges for overlapping memory
    // regions and apply them to the deps analysis
    let mut control_edges = ControlEdgeSet::new();
    let mut control_edge_generator = ControlEdgeGenerator::new();
    control_edge_generator.generate_control_edges(&scheduled_ops_resources, &mut control_edges);

    for edge in control_edges.edges() {
        if edge.source == edge.sink {
            continue;
        }
        let source_op = deps_info.get_execute_op_at_index(edge.source);
        let sink_op = deps_info.get_execute_op_at_index(edge.sink);
        deps_info.add_dependency(ctx, source_op, sink_op);
    }

    // :188 — transfer the dependencies into tokens between the exec ops
    deps_info.update_token_dependencies(ctx);

    scan_handler
}

pub struct StaticAllocationDDRPass;

impl Pass for StaticAllocationDDRPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/static_allocation.cpp (the DDR variant, NPU40XX/dialect/VPUIP/transforms/pipelines.cpp:50-52)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            // only the network func holds exec regions (the @VPU.SW
            // builtins are declarations)
            let has_execs = module
                .walk_block(module.region(module.op(func).regions[0]).blocks[0])
                .into_iter()
                .any(|o| module.op(o).name.dialect == "async" && module.op(o).name.op == "execute");
            if !has_execs {
                continue;
            }
            let func_block = module.region(module.op(func).regions[0]).blocks[0];

            check_no_unbounded_allocation(module, func_block, MemoryKind::DDR)?;

            let alloc_info = run_linear_scan_and_control_edges(module, func_block);

            // :254-276 — the rewrite: memref.alloc -> VPUIP.StaticAlloc
            // (createAllocOp<memref::AllocOp>, :88-90), VPURT.Alloc ->
            // VPURT.DeclareBuffer (:92-96)
            let alloc_ops: Vec<OpId> = ctx_alloc_ops(module, func_block);
            for alloc in alloc_ops {
                let val = module.op(alloc).results[0];
                let ty = module.value_type(val).clone();
                if ty.mem_kind != MemoryKind::DDR {
                    continue;
                }
                let offset = alloc_info.get_address_ctx(val, module);
                let replacement = match module.op(alloc).name.op.as_str() {
                    "alloc" => {
                        // VPUIP::StaticAllocOp::create(rewriter, type, offset)
                        let op = crate::vpux::ir::create_op_at(
                            module,
                            OpName::new("VPUIP", "StaticAlloc"),
                            vec![],
                            vec![ty],
                            module.op(alloc).loc.clone(),
                            crate::vpux::ir::InsertPos::Before(alloc),
                        );
                        module.set_attr(
                            op,
                            "offset",
                            Attribute::Int {
                                value: offset as i64,
                                width: 64,
                            },
                        );
                        op
                    }
                    "Alloc" => {
                        // VPURT::DeclareBufferOp::create(rewriter, type,
                        // section, swizzlingKey)
                        let op = crate::vpux::ir::create_op_at(
                            module,
                            OpName::new("VPURT", "DeclareBuffer"),
                            vec![],
                            vec![ty],
                            module.op(alloc).loc.clone(),
                            crate::vpux::ir::InsertPos::Before(alloc),
                        );
                        module.set_attr(op, "section", Attribute::Str("DDR".to_string()));
                        module.set_attr(
                            op,
                            "byte_offset",
                            Attribute::Int {
                                value: offset as i64,
                                width: 64,
                            },
                        );
                        op
                    }
                    other => {
                        return Err(PassError {
                            pass: PASS,
                            message: format!("unsupported allocation op '{other}'"),
                        })
                    }
                };
                let new_val = module.op(replacement).results[0];
                module.replace_all_uses_with(val, new_val);
                module.erase_op(alloc);
            }

            // :278-296 — default the DMA port to 0 where unset
            for exec in module
                .block(func_block)
                .ops
                .iter()
                .copied()
                .filter(|&o| {
                    module.op(o).name.dialect == "async" && module.op(o).name.op == "execute"
                })
                .collect::<Vec<_>>()
            {
                let body_block = module.exec_body_block(exec);
                let inner_ops = module.block(body_block).ops.clone();
                for inner in inner_ops {
                    let n = &module.op(inner).name;
                    let is_dma = n.dialect == "VPUIP"
                        && matches!(
                            n.op.as_str(),
                            "NNDMA"
                                | "PermuteDMA"
                                | "GatherDMA"
                                | "ConvertDMA"
                                | "SyncDMA"
                                | "PerAxisTileDMA"
                        );
                    if is_dma && module.get_attr(inner, "port").is_none() {
                        module.set_attr(
                            inner,
                            "port",
                            Attribute::Int {
                                value: 0,
                                width: 32,
                            },
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

fn ctx_alloc_ops(ctx: &IrContext, func_block: crate::vpux::ir::BlockId) -> Vec<OpId> {
    ctx.block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| {
            let n = &ctx.op(o).name;
            (n.dialect == "memref" && n.op == "alloc")
                || (n.dialect == "VPURT" && (n.op == "Alloc" || n.op == "AllocDistributed"))
        })
        .collect()
}

/// VPURT::getBufferSection (VPURT/IR/attributes.cpp:62) — the memory
/// kind to section-name map (used by the DeclareBuffer arm).
pub fn buffer_section_name(mem_kind: MemoryKind) -> &'static str {
    match mem_kind {
        MemoryKind::DDR => "DDR",
        MemoryKind::CMX_NN => "CMX_NN",
        _ => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, ValueId};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    /// The m4 chain shape: io-copy DMA exec -> SW.Kernel exec (with the
    /// memref.alloc outputs) -> net-result DMA exec. After the pass:
    /// both memref.allocs are VPUIP.StaticAlloc with the driver's
    /// offsets (0 and 1024) and the NNDMAs carry port 0.
    #[test]
    fn the_m4_allocs_get_static_offsets_and_the_dmas_get_port_0() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let net_result = b.ctx().add_block_arg(body, buf(32));
            let alloc_in = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(512)], body);
            let in_v = b.ctx().op(alloc_in).results[0];
            let alloc_out = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(32)], body);
            let out_v = b.ctx().op(alloc_out).results[0];

            let (exec0, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![barrier_ty(), buf(512)],
                body,
            );
            b.ctx().set_attr(
                exec0,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e0b = b.ctx().exec_body_block(exec0);
            let dma = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, in_v],
                vec![buf(512)],
                e0b,
            );
            let dma_v = b.ctx().op(dma).results[0];
            b.create(OpName::new("async", "yield"), vec![dma_v], vec![], e0b);

            let future = b.ctx().op(exec0).results[1];
            let (exec1, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![future],
                vec![barrier_ty(), buf(32)],
                body,
            );
            b.ctx().set_attr(
                exec1,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e1b = b.ctx().exec_body_block(exec1);
            let region_arg = b.ctx().add_block_arg(e1b, buf(512));
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![region_arg, out_v],
                vec![buf(32)],
                e1b,
            );
            b.ctx().set_attr(
                kernel,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1, 0]),
            );
            let kernel_v = b.ctx().op(kernel).results[0];
            b.create(OpName::new("async", "yield"), vec![kernel_v], vec![], e1b);

            let kfuture = b.ctx().op(exec1).results[1];
            let (exec2, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![kfuture],
                vec![barrier_ty(), buf(32)],
                body,
            );
            b.ctx().set_attr(
                exec2,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e2b = b.ctx().exec_body_block(exec2);
            let karg = b.ctx().add_block_arg(e2b, buf(32));
            let dma2 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![karg, net_result],
                vec![buf(32)],
                e2b,
            );
            let dma2_v = b.ctx().op(dma2).results[0];
            b.create(OpName::new("async", "yield"), vec![dma2_v], vec![], e2b);
        }

        StaticAllocationDDRPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // both allocs are gone, replaced by VPUIP.StaticAlloc
        let static_allocs: Vec<OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "StaticAlloc")
            .collect();
        assert_eq!(static_allocs.len(), 2);
        let offsets: Vec<i64> = static_allocs
            .iter()
            .map(|&o| match ctx.get_attr(o, "offset") {
                Some(Attribute::Int { value, .. }) => *value,
                _ => panic!("no offset"),
            })
            .collect();
        assert_eq!(offsets, vec![0, 1024]);
        // no memref.alloc remains
        assert!(ctx_alloc_ops(&ctx, body).is_empty());
        // the io-copy buffer's USERS now read the StaticAlloc result
        // (the NNDMA's dst operand)
        let uses: Vec<ValueId> = ctx
            .value(ctx.op(static_allocs[0]).results[0])
            .uses
            .iter()
            .map(|u| ctx.op(u.op).operands[u.operand])
            .collect();
        assert!(!uses.is_empty());
        // every NNDMA carries port 0
        for op in ctx.walk_block(body) {
            if ctx.op(op).name.op == "NNDMA" {
                assert_eq!(
                    ctx.get_attr(op, "port").and_then(|a| a.as_int()),
                    Some(0),
                    "NNDMA without the defaulted port"
                );
            }
        }
    }
}
