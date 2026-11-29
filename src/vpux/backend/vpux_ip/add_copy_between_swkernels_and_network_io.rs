//! AddCopyBetweenSWKernelsAndNetworkIO — translated 1:1 (corpus-scoped)
//! (dialect/VPUIP/transforms/passes/
//! add_copy_between_swkernels_and_network_io.cpp).
//!
//! THE INPUT-SIDE IO-DMA INSERTION: a SW kernel may not read a network
//! input (func block arg) directly — the data must move through a DDR
//! buffer the DMA engine owns. For every SwKernel operand whose alias
//! root is a main-func block argument, the pass allocates a fresh
//! buffer at the function top and inserts `VPUIP.Copy(rootArg,
//! newBuffer)` before the kernel (`ddr_copy`,
//! processSwKernelWithInputBlockArg :174-214); the kernel reads the
//! copy's result. Output block args get the mirrored treatment
//! (:216-308). ConvertTransferOpsToDMAs later turns every such copy
//! into the NNDMA the golden blob carries as a task.dma section.
//!
//! Corpus scope (loud on anything else):
//! - the func-call machinery (:368-522) — no func.call ops exist on
//!   the corpus networks; a call op is a loud error.
//! - the tile pattern (:87-113) — requires ALL inputs and outputs to
//!   be SubViews of block args with Concat users (post-tiling shape);
//!   the corpus kernels read block args directly or through reshapes,
//!   so isTilePattern is false; the true branch is a loud error.
//! - `isIoDmaSwKernel` (sw_utils.cpp:519-531) — the io-DMA kernels
//!   (SW_KERNELS_IO_DMA, sw_utils.hpp:296-298) move their own IO, so
//!   their inputs are NOT copied (only dynamicOutputShapeBuffs would
//!   be — none exist on the corpus).
//!
//! MODELING JUDGMENTS (the byte gate arbitrates):
//! 1. The reference early-returns when the module has no
//!    `net.NetworkInfoOp` (:545-547). This substrate does not materialize
//!    the net op (the IO descriptors live in the importer's model —
//!    frontend/ir_ext.rs), so the pass treats every module as having
//!    one. Recorded: a substrate net.NetworkInfo op will make this
//!    literal.
//! 2. `swKernelOps` is a DenseMap keyed on the op — the reference
//!    iterates it in hash order. With one kernel per entry (m4, rope)
//!    order is immaterial; on multi-kernel entries (gqa: 6) we walk in
//!    program order. The allocations all land at the function TOP
//!    (setInsertionPointToStart), so only their relative order there is
//!    observable — flagged for the gqa byte gate.

use crate::vpux::backend::vpux_ip::ops::PURE_VIEW_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueDef, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.AddCopyBetweenSWKernelsAndNetworkIO";

/// sw_utils.hpp:296-298 `SW_KERNELS_IO_DMA` — the kernels that move
/// their own IO (sw_utils.cpp:519-531 isIoDmaSwKernel).
const SW_KERNELS_IO_DMA: &[&str] = &[
    "activation_atan_dma",
    "interpolate_dma",
    "scatter_update_dma",
    "topk_dma",
    "attention_dma",
    "pad_dma",
    "reduce_mean_dma",
];

pub struct AddCopyBetweenSWKernelsAndNetworkIOPass;

impl Pass for AddCopyBetweenSWKernelsAndNetworkIOPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/add_copy_between_swkernels_and_network_io.cpp:528-602"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :551-558 — the func.call collection (FunctionCalls). No call
        // ops exist on the corpus; loud otherwise.
        for o in ctx.walk_block(ctx.module_block()) {
            let n = &ctx.op(o).name;
            if (n.dialect == "func" && n.op == "call")
                || (n.dialect == "Core" && n.op == "NestedCall")
            {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "call op '{n}' found — addCopyForCallOpWithBlockArgIO \
                         (add_copy_between_swkernels_and_network_io.cpp:484-522) is not translated"
                    ),
                });
            }
        }

        // :549 — net::getMainFunc: the single network func directly in
        // the root module (the @VPU.SW builtins are a nested module,
        // and their funcs are external declarations)
        let mb = ctx.module_block();
        let main_funcs: Vec<OpId> = ctx
            .block(mb)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func")
            .collect();
        if main_funcs.len() != 1 {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "expected exactly one main func at module top, found {}",
                    main_funcs.len()
                ),
            });
        }
        let main_func = main_funcs[0];
        let body = {
            let region = ctx.op(main_func).regions[0];
            ctx.region(region).blocks[0]
        };

        add_copy_sw_kernel_with_block_arg_io_in_main_func_op(ctx, main_func, body)?;
        Ok(())
    }
}

/// add_copy_between_swkernels_and_network_io.cpp:41-48
/// `getRootBlockArgument` — the alias root through pure view ops. The
/// substrate mirror of AliasesInfo::getRoots for the view chains the
/// bufferized corpus forms (the Copy/Concat aliases the full
/// AliasesInfo tracks do not appear between a block arg and a SwKernel
/// operand on the corpus; a non-view producer means the root is not a
/// block arg).
fn get_root_block_argument(ctx: &IrContext, val: ValueId) -> Option<(BlockIdAlias, usize)> {
    let mut cur = val;
    loop {
        match ctx.value(cur).def {
            ValueDef::BlockArg { block, index } => return Some((block, index)),
            ValueDef::OpResult { op, .. } => {
                let n = &ctx.op(op).name;
                if n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str()) {
                    cur = ctx.op(op).operands[0];
                } else {
                    return None;
                }
            }
        }
    }
}
type BlockIdAlias = crate::vpux::ir::BlockId;

/// The SwKernel operand segments on this substrate: inputs ++
/// dynamicInputShapes ++ output_buffs ++ dynamicOutputShapes, with
/// `operand_segment_sizes` [in, dynIn, out, dynOut] (ops.td:1135,
/// AttrSizedOperandSegments — set by bufferize_sw_ops_interface's
/// initSwKernel construction).
fn sw_kernel_segments(
    ctx: &IrContext,
    op: OpId,
) -> (Vec<ValueId>, Vec<ValueId>, Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(op, "operand_segment_sizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| {
            // the fixture form: no attr = [all inputs, 0, all outputs, 0]
            let n = ctx.op(op).operands.len();
            vec![n as i64, 0, 0, 0]
        });
    let ops_all = ctx.op(op).operands.clone();
    let mut rest = ops_all.as_slice();
    let take = |rest: &mut &[ValueId], n: usize| -> Vec<ValueId> {
        let (head, tail) = rest.split_at(n.min(rest.len()));
        *rest = tail;
        head.to_vec()
    };
    let inputs = take(&mut rest, seg[0] as usize);
    let dyn_in = take(&mut rest, seg[1] as usize);
    let outputs = take(&mut rest, seg[2] as usize);
    let dyn_out = take(&mut rest, seg[3] as usize);
    (inputs, dyn_in, outputs, dyn_out)
}

/// sw_utils.cpp:519-531 `isIoDmaSwKernel` — the uses_dma attr or the
/// SW_KERNELS_IO_DMA entry-name membership. The entry name comes from
/// the builtin func's `VPU.kernel_entry` attr (createBuiltInFunction,
/// sw_utils.cpp:66-175 — already carried by this substrate's
/// @VPU.SW table).
fn is_io_dma_sw_kernel(ctx: &IrContext, sw_kernel: OpId) -> Result<bool, PassError> {
    if ctx.get_attr(sw_kernel, "uses_dma").is_some() {
        return Ok(true);
    }
    let sym = ctx
        .get_attr(sw_kernel, "kernel_function")
        .and_then(|a| a.as_str())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: "SwKernel without kernel_function — getSwKernelEntryNameOpt \
                      (sw_utils.cpp:503-516) found no entry"
                .into(),
        })?;
    // "@VPU.SW::@builtin_MatMul" -> the builtin func -> its kernel_entry
    let func_name = sym.rsplit("::@").next().unwrap_or("");
    let mb = ctx.module_block();
    for &o in &ctx.block(mb).ops {
        if ctx.op(o).name.dialect == "builtin" && ctx.op(o).name.op == "module" {
            let region = ctx.op(o).regions[0];
            let block = ctx.region(region).blocks[0];
            for &f in &ctx.block(block).ops {
                if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                    if let Some(entry) =
                        ctx.get_attr(f, "VPU.kernel_entry").and_then(|a| a.as_str())
                    {
                        return Ok(SW_KERNELS_IO_DMA.contains(&entry));
                    }
                }
            }
        }
    }
    Err(PassError {
        pass: PASS,
        message: format!("builtin func '{func_name}' not found in @VPU.SW"),
    })
}

/// :87-113 `isSwKernelWithTilePatternBlockArgument` — all inputs AND
/// output buffs are SubViews of block args with the same total size,
/// and all users are ConcatView. On the corpus this is structurally
/// false (inputs are direct block args or GenericReshape views).
fn is_sw_kernel_with_tile_pattern_block_argument(
    ctx: &IrContext,
    sw_kernel: OpId,
) -> Result<bool, PassError> {
    let (inputs, _, outputs, _) = sw_kernel_segments(ctx, sw_kernel);
    let check = |vals: &[ValueId]| -> Result<bool, PassError> {
        for &v in vals {
            let Some((_blk, _idx)) = get_root_block_argument(ctx, v) else {
                return Ok(false);
            };
            // :77-85 — the operand must be defined by a SubView whose
            // source total size equals the block arg's
            if let ValueDef::OpResult { op, .. } = ctx.value(v).def {
                if ctx.op(op).name.op != "SubView" {
                    return Ok(false);
                }
            } else {
                return Ok(false);
            }
        }
        Ok(true)
    };
    if !check(&inputs)? || !check(&outputs)? {
        return Ok(false);
    }
    // users are all ConcatView
    for &r in &ctx.op(sw_kernel).results {
        for u in ctx.users(r) {
            if ctx.op(u).name.op != "ConcatView" {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// :174-214 `processSwKernelWithInputBlockArg` (the non-tile arm).
fn process_sw_kernel_with_input_block_arg(
    ctx: &mut IrContext,
    _main_func: OpId,
    body: crate::vpux::ir::BlockId,
    sw_kernel: OpId,
    input_operand_idx: usize,
) -> Result<(), PassError> {
    let input = ctx.op(sw_kernel).operands[input_operand_idx];
    // :201-203 — alloc at the function body start, same type as the input
    let ty = ctx.value(input).ty.clone();
    let ty2 = ty.clone();
    let loc = if let ValueDef::OpResult { op, .. } = ctx.value(input).def {
        ctx.op(op).loc.clone()
    } else {
        ctx.op(sw_kernel).loc.clone()
    };
    let new_buffer = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![ty],
        loc.clone(),
        crate::vpux::ir::InsertPos::BlockStart(body),
    );
    let new_buffer_result = ctx.op(new_buffer).results[0];

    // :206-208 — Copy(input, newBuffer) BEFORE the kernel, loc
    // "ddr_copy" (:192 appendLoc)
    let copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![input, new_buffer_result],
        vec![ty2],
        Some(format!("{}ddr_copy", loc.as_deref().unwrap_or(""))),
        crate::vpux::ir::InsertPos::Before(sw_kernel),
    );
    let copy_out = ctx.op(copy).results[0];

    // :211-213 — replaceUsesWithIf(owner == swKernelOp): only THIS
    // kernel's use of the input switches to the copy result
    replace_operand_use(ctx, sw_kernel, input, copy_out);
    Ok(())
}

/// :216-308 `processSwKernelWithOutputBlockArg` (the non-tile arm).
fn process_sw_kernel_with_output_block_arg(
    ctx: &mut IrContext,
    _main_func: OpId,
    body: crate::vpux::ir::BlockId,
    sw_kernel: OpId,
    output_buf_operand_idx: usize,
) -> Result<(), PassError> {
    // operand index -> the SwKernel result index (:222-250):
    // outIndex = operandIdx - inputs - dynamicInputShapes
    let (inputs, dyn_in, _, _) = sw_kernel_segments(ctx, sw_kernel);
    let out_index = output_buf_operand_idx - inputs.len() - dyn_in.len();
    let output_buf = ctx.op(sw_kernel).operands[output_buf_operand_idx];
    let sw_kernel_output = ctx.op(sw_kernel).results[out_index];
    let output_type = ctx.value(output_buf).ty.clone();

    // :291-293 — alloc at the function body start; the kernel writes
    // the NEW buffer
    let loc = ctx.op(sw_kernel).loc.clone();
    let new_buffer = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![output_type.clone()],
        loc.clone(),
        crate::vpux::ir::InsertPos::BlockStart(body),
    );
    let new_buffer_result = ctx.op(new_buffer).results[0];
    // :294 — setOperand: swap the kernel's output buff for the new
    // buffer (use lists maintained)
    replace_operand_use(ctx, sw_kernel, output_buf, new_buffer_result);

    // :297-299 — Copy(swKernelOutput, outputBuf) AFTER the kernel
    let copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![sw_kernel_output, output_buf],
        vec![output_type],
        Some(format!("{}ddr_copy", loc.as_deref().unwrap_or(""))),
        crate::vpux::ir::InsertPos::After(sw_kernel),
    );
    let copy_out = ctx.op(copy).results[0];

    // :302-307 — every use of the kernel output becomes the copy
    ctx.replace_all_uses_with(sw_kernel_output, copy_out);
    Ok(())
}

/// updateUseWithIf(owner == swKernelOp) — swap one op's operand use,
/// maintaining the use lists (the substrate's replaceAllUses works off
/// the use lists; mutating operands directly would desync them).
fn replace_operand_use(ctx: &mut IrContext, op: OpId, from: ValueId, to: ValueId) {
    let operands = ctx.op(op).operands.clone();
    for (i, &v) in operands.iter().enumerate() {
        if v == from {
            ctx.op_mut(op).operands[i] = to;
            // drop the old use, link the new one at the FRONT (mlir
            // IR/Operation.cpp: OpOperand links itself as the list head)
            ctx.values[from.0 as usize]
                .uses
                .retain(|u| !(u.op == op && u.operand == i));
            ctx.values[to.0 as usize]
                .uses
                .insert(0, crate::vpux::ir::Use { op, operand: i });
        }
    }
}

/// :310-366 `addCopySwKernelWithBlockArgIOInMainFuncOp`.
fn add_copy_sw_kernel_with_block_arg_io_in_main_func_op(
    ctx: &mut IrContext,
    main_func: OpId,
    body: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // :315-349 — the walk collecting (kernel -> input idx set, output
    // idx set, isTilePattern)
    let sw_kernels: Vec<OpId> = ctx
        .block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel")
        .collect();
    let mut fired: Vec<(OpId, Vec<usize>, Vec<usize>)> = Vec::new();
    for sw_kernel in sw_kernels {
        let is_dma_kernel = is_io_dma_sw_kernel(ctx, sw_kernel)?;
        let (inputs, dyn_in, outputs, dyn_out) = sw_kernel_segments(ctx, sw_kernel);

        let mut input_idx: Vec<usize> = Vec::new();
        // :329-331 — inputs (skipped for io-DMA kernels)
        if !is_dma_kernel {
            for (i, &v) in inputs.iter().enumerate() {
                if get_root_block_argument(ctx, v).is_some() {
                    input_idx.push(i);
                }
            }
        }
        // :333-336 — dynamicInputShapes always checked (none on corpus)
        for (i, &v) in dyn_in.iter().enumerate() {
            if get_root_block_argument(ctx, v).is_some() {
                input_idx.push(inputs.len() + i);
            }
        }
        let mut output_idx: Vec<usize> = Vec::new();
        if !is_dma_kernel {
            for (i, &v) in outputs.iter().enumerate() {
                if get_root_block_argument(ctx, v).is_some() {
                    output_idx.push(inputs.len() + dyn_in.len() + i);
                }
            }
        } else {
            for (i, &v) in dyn_out.iter().enumerate() {
                if get_root_block_argument(ctx, v).is_some() {
                    output_idx.push(inputs.len() + dyn_in.len() + outputs.len() + i);
                }
            }
        }
        if !input_idx.is_empty() || !output_idx.is_empty() {
            // :345 — rejectUnboundedCopy (:52-57): static corpus shapes
            if is_sw_kernel_with_tile_pattern_block_argument(ctx, sw_kernel)? {
                return Err(PassError {
                    pass: PASS,
                    message: "tile-pattern block-arg SwKernel — the isTilePattern arm \
                              (:178-198) is not translated (corpus-unreachable)"
                        .into(),
                });
            }
            fired.push((sw_kernel, input_idx, output_idx));
        }
    }

    // :351-365 — the rewrite. Program-order walk (see the module doc's
    // modeling judgment 2)
    for (sw_kernel, input_idx, output_idx) in fired {
        for idx in input_idx {
            process_sw_kernel_with_input_block_arg(ctx, main_func, body, sw_kernel, idx)?;
        }
        for idx in output_idx {
            process_sw_kernel_with_output_block_arg(ctx, main_func, body, sw_kernel, idx)?;
        }
    }

    // :596-601 — remove unused allocs (an alloc whose result has no
    // users is dead)
    let allocs: Vec<OpId> = ctx
        .block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "memref" && ctx.op(o).name.op == "alloc")
        .collect();
    for alloc in allocs {
        let result = ctx.op(alloc).results[0];
        if ctx.users(result).is_empty() {
            ctx.erase_op(alloc);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, BlockId, OpBuilder};

    fn buf(shape: &[i64]) -> NdType {
        NdType::new(
            Shape(shape.to_vec()),
            DimsOrder::from_num_dims(shape.len()),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// A main func with a block arg feeding a SW.Kernel input directly:
    /// the pass must insert alloc + Copy(arg -> buffer) before the
    /// kernel and switch the kernel operand.
    #[test]
    fn input_block_arg_gets_a_ddr_copy() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let arg = ctx.add_block_arg(body, buf(&[4, 128]));
        let (kernel, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let out_alloc = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![buf(&[4, 8])],
                body,
            );
            let out = b.ctx().op(out_alloc).results[0];
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![arg, out],
                vec![buf(&[4, 8])],
                body,
            );
            let kres = b.ctx().op(kernel).results[0];
            let ret = b.create(OpName::new("func", "return"), vec![kres], vec![], body);
            (kernel, ret)
        };
        ctx.set_attr(
            kernel,
            "operand_segment_sizes",
            Attribute::IntArray(vec![1, 0, 1, 0]),
        );
        ctx.set_attr(
            kernel,
            "kernel_function",
            Attribute::Str("@VPU.SW::@builtin_MatMul".to_string()),
        );
        // the @VPU.SW table with a non-io-dma entry (MatMul)
        build_sw_table(&mut ctx, "builtin_MatMul", "matmul");

        AddCopyBetweenSWKernelsAndNetworkIOPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        // alloc(copy buffer) lands at block START, the Copy immediately
        // BEFORE the kernel (setInsertionPoint(swKernelOp), :207)
        assert_eq!(
            names,
            vec![
                "memref.alloc",
                "memref.alloc",
                "VPUIP.Copy",
                "VPUIP.SW.Kernel",
                "func.return"
            ]
        );
        let copy = ctx.block(body).ops[2];
        // the copy: input = the block arg, output = the new buffer
        assert_eq!(ctx.op(copy).operands[0], arg);
        let new_buf = ctx.op(copy).operands[1];
        assert_eq!(ctx.value(new_buf).ty.shape.raw(), &[4, 128]);
        // the kernel now reads the COPY's result, not the block arg
        assert_eq!(ctx.op(kernel).operands[0], ctx.op(copy).results[0]);
        let _ = ret;
    }

    /// An io-DMA kernel (attention_dma entry) does NOT get input copies
    /// (:327-331).
    #[test]
    fn io_dma_kernel_inputs_are_not_copied() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let arg = ctx.add_block_arg(body, buf(&[4, 128]));
        let kernel = {
            let mut b = OpBuilder::new(&mut ctx);
            let out_alloc = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![buf(&[4, 8])],
                body,
            );
            let out = b.ctx().op(out_alloc).results[0];
            b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![arg, out],
                vec![buf(&[4, 8])],
                body,
            )
        };
        ctx.set_attr(
            kernel,
            "operand_segment_sizes",
            Attribute::IntArray(vec![1, 0, 1, 0]),
        );
        ctx.set_attr(
            kernel,
            "kernel_function",
            Attribute::Str("@VPU.SW::@builtin_AttentionDMA".to_string()),
        );
        build_sw_table(&mut ctx, "builtin_AttentionDMA", "attention_dma");

        AddCopyBetweenSWKernelsAndNetworkIOPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // no copy inserted
        assert_eq!(ctx.op(kernel).operands[0], arg);
        let copies = ctx
            .block(body)
            .ops
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "Copy")
            .count();
        assert_eq!(copies, 0);
    }

    fn build_sw_table(ctx: &mut IrContext, func_name: &str, entry: &str) {
        let mb = ctx.module_block();
        let (_module, block) = {
            let mut b = OpBuilder::new(&mut *ctx);
            b.create_with_body(OpName::new("builtin", "module"), vec![], vec![], mb)
        };
        let f = {
            let mut b = OpBuilder::new(&mut *ctx);
            b.create(OpName::new("func", "func"), vec![], vec![], block)
        };
        ctx.set_attr(f, "sym_name", Attribute::Str(func_name.to_string()));
        ctx.set_attr(f, "VPU.kernel_entry", Attribute::Str(entry.to_string()));
    }
}
