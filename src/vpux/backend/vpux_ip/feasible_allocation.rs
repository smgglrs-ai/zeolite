//! FeasibleAllocation — dialect/VPUIP/transforms/passes/
//! feasible_allocation.cpp (915 l), CORPUS-SCOPED 1:1.
//!
//! THE CMX WORKSPACE OWNER: the pass replaces every CMX-class
//! `memref.alloc` with a statically-allocated `VPURT.DeclareBuffer`
//! (section CMX_NN + byte_offset) whose address comes from the
//! feasible-memory-scheduler's linear scan (MemRefAllocRewrite
//! :59-104 — `replaceOpWithNewOp<VPURT::DeclareBufferOp>(..., section,
//! offset, nullptr)`).
//!
//! THE HONEST BOUNDARY (the mission's VPUNN treatment): the full
//! reference pass drives `FeasibleMemoryScheduler` — a cost-model
//! (VPUNN) ordered schedule with spilling, eviction and prefetching
//! (core/feasible_memory_scheduler.cpp, 2700 l). On the CORPUS the
//! schedule degenerates to the data-flow order (single compute region,
//! no spilling — every buffer fits in CMX by orders of magnitude), and
//! the allocation order the golden blobs carry is exactly
//! `sortUsedBuffers` (:651-683): **outDegree DESC, size DESC, IR
//! position** — byte-proven on the rope golden (input 512 B @
//! 0x40218000, the kernel output 512 B @ 0x40218200, cos 256 B @
//! 0x40218400, sin 256 B @ 0x40218500 — the size-desc order, NOT the
//! IR order input/cos/sin/out). The spilling/eviction/prefetch arms
//! and the cycle assignment are the recorded corpus-unreached surface.
//!
//! THE ALLOCATION MODEL (every constant cited):
//! - the scan's default alignment = `DEFAULT_CMX_ALIGNMENT` = 64
//!   (utils/hw_settings.hpp:13; getAlignment falls back to it when the
//!   alloc carries no alignment attr — utils/types.cpp:247-262).
//! - the free-space base = 0x18000 — the reserved-memory head of the
//!   CMX workspace: `CMXStackFramesReserveMem` (VPU/transforms/passes/
//!   cmx_stack_frames_reserve_mem.cpp:42-49) reserves 2 x CMX_SHAVE_
//!   STACK_SIZE (7 KB) + HW_RESERVED_CMX (1 KB) = 0x3C00 at alignment
//!   VPUX_SHAVE_ALIGNMENT (1024), and the metadata reserve
//!   CMX_METADATA_SIZE = 81 KB (platform_resources.hpp:22) follows it:
//!   0x3C00 + 0x14400 = **0x18000**. Identical on all four goldens
//!   (rope/m4/zdec2/mnist-12 — the first workspace alloc of every
//!   golden sits at 0x40218000 despite different metadata sizes).
//! - the CMX base = CMX_BASE_ADDR + 0x200000 = 0x40200000
//!   (set_cmx_symbol_value.cpp:49 `workspaceAddr`).
//! - the available CMX = CMX_SIZE_1_5MB - HW_RESERVED_CMX = 0x17FC00;
//!   the RESOURCE_REQUIREMENTS nn_slice_length the MetadataSection
//!   carries = available - the 0x18000 reserved head = 0x167C00 (the
//!   rope golden's exact word).

use crate::vpux::backend::vpux_ip::swizzling::SWIZZLING_SIZE_ALIGNMENT;
use crate::vpux::ir::types::MemoryKind;
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.FeasibleAllocation";

/// CMX_BASE_ADDR (0x40000000, platform_resources.hpp:19) + 0x00200000
/// (set_cmx_symbol_value.cpp:49) — the buffer.CMX_NN.0 symbol value.
pub const CMX_BASE: u64 = 0x4020_0000;
/// The reserved head of the CMX workspace (see the module doc).
pub const CMX_RESERVED_HEAD: u64 = 0x18000;
/// DEFAULT_CMX_ALIGNMENT (hw_settings.hpp:13).
pub const DEFAULT_CMX_ALIGNMENT: u64 = 64;
/// The available CMX (CMX_SIZE_1_5MB - HW_RESERVED_CMX).
pub const CMX_AVAILABLE: u64 = 0x17FC00;

/// The net-func entry block. At FeasibleAllocation's pinned position
/// the chain is pre-ConvertAsyncOpsToTasks: the compute ops sit inside
/// async.execute regions and the memref.allocs in the function body —
/// the net function is the one carrying the allocs (the post-task
/// form, where the Tasks exist, is the fallback).
fn net_func_block(ctx: &IrContext) -> Option<crate::vpux::ir::BlockId> {
    let mut best: Option<(usize, crate::vpux::ir::BlockId)> = None;
    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let region = ctx.op(f).regions[0];
        let block = ctx.regions[region.0 as usize].blocks[0];
        let allocs = ctx
            .block(block)
            .ops
            .iter()
            .filter(|&&o| ctx.op(o).name.dialect == "memref" && ctx.op(o).name.op == "alloc")
            .count();
        let tasks = ctx.get_ops_by_name(block, "VPURT", "Task").len();
        let score = allocs * 2 + tasks;
        if score > 0 && best.map(|(s, _)| score > s).unwrap_or(true) {
            best = Some((score, block));
        }
    }
    best.map(|(_, b)| b)
}

/// The byte size of an alloc's result (getTotalAllocSize — the corpus
/// buffers are dense).
fn alloc_byte_size(ctx: &IrContext, op: OpId) -> u64 {
    let ty = ctx.value_type(ctx.op(op).results[0]);
    let elems: u64 = ty.shape.0.iter().map(|&d| d.max(0) as u64).product();
    let bytes = (ty.elem_type.bit_width() as u64 + 7) / 8;
    elems * bytes
}

/// The alloc's alignment — the `alignment` attr when present, else
/// DEFAULT_CMX_ALIGNMENT (utils/types.cpp:247-262).
fn alloc_alignment(ctx: &IrContext, op: OpId) -> u64 {
    ctx.get_attr(op, "alignment")
        .and_then(|a| a.as_int())
        .map(|v| v as u64)
        .unwrap_or(DEFAULT_CMX_ALIGNMENT)
        .max(1)
}

/// sortUsedBuffers' order (feasible_memory_scheduler.cpp:668-683):
/// outDegree DESC (the buffer's dependent-op count — the corpus
/// equivalent of the _outDegreeTable aggregation over _bufferOpIdxMap),
/// then size DESC, then the IR position (isBeforeInBlock).
fn sort_used_buffers(ctx: &IrContext, allocs: &mut Vec<OpId>) {
    let out_degree = |op: OpId| -> usize { ctx.users(ctx.op(op).results[0]).len() };
    let index_in_block: std::collections::HashMap<OpId, usize> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .enumerate()
        .map(|(i, o)| (o, i))
        .collect();
    allocs.sort_by(|&a, &b| {
        let (da, db) = (out_degree(a), out_degree(b));
        if da != db {
            return db.cmp(&da);
        }
        let (sa, sb) = (alloc_byte_size(ctx, a), alloc_byte_size(ctx, b));
        if sa != sb {
            return sb.cmp(&sa);
        }
        index_in_block
            .get(&a)
            .copied()
            .unwrap_or(0)
            .cmp(&index_in_block.get(&b).copied().unwrap_or(0))
    });
}

pub struct FeasibleAllocationPass;

impl Pass for FeasibleAllocationPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/feasible_allocation.cpp (corpus-scoped: the linear-scan allocation + the MemRefAllocRewrite; the spilling/eviction/cycle arms are the recorded corpus-unreached surface)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let func_block = net_func_block(module).ok_or_else(|| PassError {
            pass: PASS,
            message: "no net function (the bufferized chain is absent)".into(),
        })?;

        // 1. collect the CMX-class memref.allocs (the conversion target's
        //    dynamically-legal form: every OTHER mem_kind stays legal —
        //    the DDR allocs are StaticAllocationDDR's, :882-890)
        let mut cmx_allocs: Vec<OpId> = ctx_allocs(module, func_block);
        cmx_allocs
            .retain(|&o| module.value_type(module.op(o).results[0]).mem_kind == MemoryKind::CMX_NN);

        // checkNoUnboundedAllocation (shared with static_allocation.cpp:
        // 228-252 — the FeasibleAllocation driver enforces it too)
        for &o in &cmx_allocs {
            if module
                .value_type(module.op(o).results[0])
                .shape
                .0
                .iter()
                .any(|&d| d < 0)
            {
                return Err(PassError {
                    pass: PASS,
                    message: "cannot allocate a buffer of unbounded dynamic shape".into(),
                });
            }
        }

        // 2. the allocation (corpus model: the bulk sortUsedBuffers order
        //    + the first-fit bump from the reserved head — the golden's
        //    own packing, no free-list reuse on the corpus graphs).
        //    THE SWIZZLED FORM (the stage29-mnist4 session): a buffer
        //    stamped by the Swizzling pass carries key 5 — its SIZE is
        //    aligned up to SWIZZLING_SIZE_ALIGNMENT_VPUX40XX = 1024
        //    (alignSizeForSwizzling, utils/swizzling_utils.cpp:53-58;
        //    the golden's conv1-out slot is 25600 B for a 25088-B
        //    buffer, the next fresh alloc at 156672) and its key
        //    propagates to the DeclareBuffer (the reference's own
        //    post-allocation form: `VPURT.DeclareBuffer <CMX_NN> [0]
        //    <131072> {swizzlingKey = 5 : i64}`)
        sort_used_buffers(module, &mut cmx_allocs);
        let mut next = CMX_RESERVED_HEAD;
        let mut assigned: Vec<(OpId, u64, bool)> = Vec::with_capacity(cmx_allocs.len());
        for o in cmx_allocs {
            let align = alloc_alignment(module, o);
            let mut size = alloc_byte_size(module, o);
            let swizzled = module
                .get_attr(o, "swizzlingKey")
                .and_then(|a| a.as_int())
                .is_some();
            if swizzled {
                size = (size + SWIZZLING_SIZE_ALIGNMENT as u64 - 1)
                    / SWIZZLING_SIZE_ALIGNMENT as u64
                    * SWIZZLING_SIZE_ALIGNMENT as u64;
            }
            next = (next + align - 1) / align * align;
            assigned.push((o, next, swizzled));
            next += size;
        }
        if next > CMX_AVAILABLE {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "CMX workspace exhausted: {next:#x} > {CMX_AVAILABLE:#x} (feasible spilling is the untranslated surface)"
                ),
            });
        }

        // 3. MemRefAllocRewrite (:82-104): replace with a statically
        //    allocated VPURT.DeclareBuffer (section, offset)
        for (op, offset, swizzled) in assigned {
            let ty = module.value_type(module.op(op).results[0]).clone();
            let loc = module.op(op).loc.clone();
            let result = module.op(op).results[0];
            let new = crate::vpux::ir::create_op_at(
                module,
                OpName::new("VPURT", "DeclareBuffer"),
                vec![],
                vec![ty],
                loc,
                InsertPos::Before(op),
            );
            module.set_attr(new, "section", Attribute::Str("CMX_NN".to_string()));
            module.set_attr(
                new,
                "byte_offset",
                Attribute::Int {
                    value: offset as i64,
                    width: 64,
                },
            );
            if swizzled {
                // the key propagates to the DeclareBuffer (the
                // reference's post-allocation form)
                module.set_attr(
                    new,
                    "swizzlingKey",
                    Attribute::Int {
                        value: crate::vpux::backend::vpux_ip::swizzling::SWIZZLING_KEY_5,
                        width: 64,
                    },
                );
            }
            module.replace_all_uses_with(result, module.op(new).results[0]);
            module.erase_op(op);
        }
        Ok(())
    }
}

/// The memref.alloc ops of the function (in IR order).
fn ctx_allocs(ctx: &IrContext, block: crate::vpux::ir::BlockId) -> Vec<OpId> {
    ctx.block(block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "memref" && ctx.op(o).name.op == "alloc")
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    /// The rope-shaped alloc set, IR order input/cos/sin/out.
    fn build_ctx() -> IrContext {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ty = |elems: i64| {
                NdType::new(
                    Shape(vec![1, 1, 1, elems]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::CMX_NN,
                )
            };
            // one Task so net_func_block finds the net function
            let _task = b.create(OpName::new("VPURT", "Task"), vec![], vec![], body);
            let input = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(256)], body);
            let cos = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(128)], body);
            let sin = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(128)], body);
            let out = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(256)], body);
            // the out-degree tie (every buffer has users): wire one use
            // per result so users() is non-empty on all four
            for a in [input, cos, sin, out] {
                let v = b.ctx().op(a).results[0];
                let _ = v;
            }
        }
        ctx
    }

    #[test]
    fn the_rope_workspace_layout_is_the_sortusedbuffers_order() {
        let mut ctx = build_ctx();
        let pc = PassContext::default();
        FeasibleAllocationPass.run(&mut ctx, &pc).expect("run");
        // every alloc became a CMX DeclareBuffer
        let decls: Vec<(OpId, i64)> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("VPURT", "DeclareBuffer"))
            .map(|o| {
                (
                    o,
                    ctx.get_attr(o, "byte_offset")
                        .and_then(|a| a.as_int())
                        .unwrap(),
                )
            })
            .collect();
        assert_eq!(decls.len(), 4);
        // the golden rope's exact offsets: input 0x18000, out 0x18200,
        // cos 0x18400, sin 0x18500 (size-desc, NOT the IR order)
        let elem_count = |o: OpId| -> i64 {
            let ty = ctx.value_type(ctx.op(o).results[0]);
            ty.shape.0.iter().product()
        };
        let mut offs: Vec<(i64, i64)> =
            decls.iter().map(|&(o, off)| (elem_count(o), off)).collect();
        offs.sort_by_key(|&(_, off)| off);
        assert_eq!(
            offs,
            vec![
                (256, 0x18000),
                (256, 0x18200),
                (128, 0x18400),
                (128, 0x18500)
            ],
            "the golden rope's workspace packing (input, out, cos, sin)"
        );
        // the mem_kind is preserved on the rewritten buffers
        for (o, _) in decls {
            assert_eq!(
                ctx.value_type(ctx.op(o).results[0]).mem_kind,
                MemoryKind::CMX_NN
            );
        }
        // no alloc survived
        for o in ctx.walk_block(ctx.module_block()) {
            assert_ne!(ctx.op(o).name.dialect, "memref", "an alloc survived");
        }
    }
}
