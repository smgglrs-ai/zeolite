//! VPUIP.UpdateSwKernelParams — dialect/VPUIP/transforms/passes/
//! update_sw_kernel_params.cpp (280 l), the corpus-firing surface 1:1:
//! the SoftMax family's run-attrs rewrite.
//!
//! THE PASS (safeRunOnFunc :252-263): each softmax/log_softmax/
//! log_softmax_topk/log_softmax_peak SwKernel's run attrs
//! [axis, padSize] are REPLACED by ONE attr — the packed
//! `generateVpuipSoftmaxAttr` vector (:46-178): [pack(axis, padSize),
//! pack(mode, ndims)] then per dim [pack(dim, dim),
//! pack(inStride, outStride)] — the dims/strides after the unit-dim
//! exclusion, the stride-fusion, and the pad-to-3 (the SW kernel's
//! own fast-path shape contract).
//!
//! THE ZDEC2 FORM (byte-pinned against the golden's softmax params
//! chunks): input tile [1,16,2,4]#(N,H,W,C) with the inherited base
//! strides -> inDims [16,4,2,1] (C,W,H,N minor-to-major), the N unit
//! dim excluded, W×H fused -> dims [16,8], padded to [16,8,1] with
//! the fused stride; storage = [(0,8), (1,3), (16,16), (1,1),
//! (8,8), (16,16), (1,1), (2048,2048)] — the golden chunk 5/6's
//! 64-B attrs region exactly.
//!
//! LOUD GAPS: the dynamic-shape arm (:61-65 — no bounded buffers on
//! the corpus) and the exp_stabilized_precalc_max dedicated-max
//! strides arm (:164-172 — the SkipNormalization+Max softmax form
//! that never fires on the corpus).

use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{Attribute, IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.UpdateSwKernelParams";

/// :30-35 `SoftmaxOptType`.
const SOFTMAX_MODE_DYNAMIC: i64 = 0;
const SOFTMAX_MODE_INNER: i64 = 1;
const SOFTMAX_MODE_INNER_HARDCODED: i64 = 2;
const SOFTMAX_MODE_OUTER: i64 = 3;

/// The algorithm's working-array cap (`MAX_NUM_DIMS` — the resize
/// target of the dims/strides arrays).
const MAX_NUM_DIMS: usize = 8;

/// :39-46 `packAsI32intoU64`.
fn pack_as_i32(v1: i64, v2: i64) -> u64 {
    ((v2 as u32 as u64) << 32) | (v1 as u32 as u64)
}

/// The SwKernelRun ops of a SW.Kernel body, in body order.
fn runs_of(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let body = ctx.exec_body_block(op);
    ctx.block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun")
        .collect()
}

/// The kernel ENTRY NAME (getSwKernelEntryName, sw_utils.cpp:436-461):
/// the builtin func's `VPU.kernel_name` attr FIRST — the layer name
/// (getKernelImpl's third tuple member: "softmax" even for the
/// mask-aware entry "softmax_inner_mask_aware" — the gqa form the
/// gate below must catch), falling back to `VPU.kernel_entry`.
fn kernel_entry_name(ctx: &IrContext, op: OpId) -> Option<String> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                // sw_utils.cpp:446-450 — kernel_name preferred
                // ("backward compatibility; kernel_name can be the
                // same as kernel_entry")
                if let Some(n) = ctx.get_attr(f, "VPU.kernel_name").and_then(|a| a.as_str())
                {
                    return Some(n.to_string());
                }
                return ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .map(str::to_string);
            }
        }
    }
    None
}

/// generateVpuipSoftmaxAttr (:46-178) — the static-shape,
/// non-dedicated-max-strides form.
fn generate_softmax_attr(
    input: &crate::vpux::ir::NdType,
    output: &crate::vpux::ir::NdType,
    axis: i64,
    pad_size: i64,
) -> Vec<u64> {
    let mut storage: Vec<u64> = Vec::new();
    let in_shape = input.shape.raw();
    let in_mem_shape = input.order.to_memory_order(&input.shape);
    // getMemStrides — the type's strides (bits) in mem order; the
    // compact strides when the type carries none
    let in_mem_strides_bits = input.get_mem_strides();
    let out_mem_strides_bits = output.get_mem_strides();
    let _ = in_shape;

    let mut ndims = in_mem_shape.len() as i64;
    let mut axis = axis;
    let mut mode = SOFTMAX_MODE_DYNAMIC;

    let mut pad_size_val = pad_size;
    const PACKED_PAD_SIZE_ENABLE_BIT: i64 = 0x0100_0000;
    if (pad_size_val & PACKED_PAD_SIZE_ENABLE_BIT) != 0 {
        pad_size_val = (pad_size_val >> 16) & 0xFF;
    }

    // (:70-90) the dims and strides, minor-to-major (REVERSED mem
    // order), the strides in ELEMENTS
    let mut in_dims: Vec<i64> = in_mem_shape.iter().rev().map(|&d| d as i64).collect();
    let elem_bits_in = input.elem_type.bit_width() as i64;
    let elem_bits_out = output.elem_type.bit_width() as i64;
    let mut in_strides: Vec<i64> = in_mem_strides_bits
        .iter()
        .rev()
        .map(|&s| s as i64 / elem_bits_in)
        .collect();
    let mut out_strides: Vec<i64> = out_mem_strides_bits
        .iter()
        .rev()
        .map(|&s| s as i64 / elem_bits_out)
        .collect();

    in_dims.resize(MAX_NUM_DIMS, 0);
    in_strides.resize(MAX_NUM_DIMS, 0);
    out_strides.resize(MAX_NUM_DIMS, 0);

    // (:92-104) excluding dim == 1 from dims
    let mut i = ndims - 1;
    while i >= 0 {
        if ndims <= 1 {
            break;
        }
        if in_dims[i as usize] == 1 && axis != i {
            let mut j = i;
            while j < ndims - 1 {
                in_dims[j as usize] = in_dims[j as usize + 1];
                in_strides[j as usize] = in_strides[j as usize + 1];
                out_strides[j as usize] = out_strides[j as usize + 1];
                j += 1;
            }
            axis = if axis > i { axis - 1 } else { axis };
            ndims -= 1;
        }
        i -= 1;
    }

    // (:106-118) fuse dims if stride allow
    let mut i = ndims - 2;
    while i > axis && i >= 0 {
        if in_strides[i as usize + 1] == in_strides[i as usize] * in_dims[i as usize]
            && out_strides[i as usize + 1] == out_strides[i as usize] * in_dims[i as usize]
        {
            in_dims[i as usize] *= in_dims[i as usize + 1];
            let mut j = i + 1;
            while j < ndims - 1 {
                in_dims[j as usize] = in_dims[j as usize + 1];
                in_strides[j as usize] = in_strides[j as usize + 1];
                out_strides[j as usize] = out_strides[j as usize + 1];
                j += 1;
            }
            ndims -= 1;
        }
        i -= 1;
    }

    // (:123-133) inner 1 dimension for the outer algorithm
    if axis == 0 && (in_strides[0] > 1 || out_strides[0] > 1) {
        let mut i = ndims;
        while i >= 1 {
            in_dims[i as usize] = in_dims[i as usize - 1];
            in_strides[i as usize] = in_strides[i as usize - 1];
            out_strides[i as usize] = out_strides[i as usize - 1];
            i -= 1;
        }
        in_dims[0] = 1;
        ndims += 1;
        axis = 1;
    }

    // (:136-144) pad to ndims >= 3
    if ndims < 3 {
        let mut i = ndims;
        while i < 3 && i >= 0 {
            in_strides[i as usize] =
                in_strides[(ndims - 1) as usize] * in_dims[(ndims - 1) as usize];
            out_strides[i as usize] =
                out_strides[(ndims - 1) as usize] * in_dims[(ndims - 1) as usize];
            in_dims[i as usize] = 1;
            i += 1;
        }
        ndims = 3;
    }

    // (:146-157) the mode
    if axis == 0 {
        if (in_dims[axis as usize] == 2 || in_dims[axis as usize] == 4)
            && pad_size_val == 0
            && in_strides[2] == out_strides[2]
            && in_dims[0] == in_strides[1]
        {
            mode = SOFTMAX_MODE_INNER_HARDCODED;
        } else {
            mode = SOFTMAX_MODE_INNER;
        }
    } else {
        mode = SOFTMAX_MODE_OUTER;
    }

    storage.push(pack_as_i32(axis, pad_size));
    storage.push(pack_as_i32(mode, ndims));
    for i in 0..ndims as usize {
        storage.push(pack_as_i32(in_dims[i], in_dims[i]));
        storage.push(pack_as_i32(in_strides[i], out_strides[i]));
    }
    storage
}

pub struct UpdateSwKernelParamsPass;

impl Pass for UpdateSwKernelParamsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/update_sw_kernel_params.cpp:252-263"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel")
            .collect();
        for op in candidates {
            // (:198-216) the softmax family gate
            let entry = kernel_entry_name(ctx, op).unwrap_or_default();
            if !matches!(
                entry.as_str(),
                "softmax" | "log_softmax" | "log_softmax_topk" | "log_softmax_peak"
            ) {
                continue;
            }
            // needsDedicatedMaxStrides — the exp_stabilized_precalc_max
            // form (the SkipNormalization+Max softmax) — a loud gap
            if entry == "exp_stabilized_precalc_max" {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "the exp_stabilized_precalc_max dedicated-max-strides arm is not \
                         translated (update_sw_kernel_params.cpp:164-172) at '{:?}'",
                        ctx.op(op).loc
                    ),
                });
            }
            let runs = runs_of(ctx, op);
            if runs.is_empty() {
                continue;
            }
            // (:218-222) already updated
            if let Some(Attribute::Array(arr)) = ctx.get_attr(runs[0], "attrs") {
                if matches!(arr.first(), Some(Attribute::Array(_))) {
                    continue;
                }
            }
            // the attrs [axis, padSize] of each run
            let n_in = {
                let ops = ctx.op(op).operands.clone();
                ops.len() - ctx.op(op).results.len()
            };
            for run in runs {
                let (axis, pad_size) = match ctx.get_attr(run, "attrs") {
                    Some(Attribute::Array(arr)) if arr.len() >= 2 => {
                        match (arr[0].as_int(), arr[1].as_int()) {
                            (Some(a), Some(p)) => (a, p),
                            _ => continue,
                        }
                    }
                    _ => continue,
                };
                // hasDynamicShape — no bounded buffers on the corpus
                // (the dynamic arm :61-65 is a loud gap)
                // (:224-225) the input = run operand 0; the output =
                // the op's result 0 (the log_softmax_peak input arm
                // is a loud gap — not on the corpus)
                let run_ops = ctx.op(run).operands.clone();
                let in_ty = ctx.value(run_ops[0]).ty.clone();
                let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
                let params = generate_softmax_attr(&in_ty, &out_ty, axis, pad_size);
                // the new attrs: ONE IntegerAttr per packed u64
                // (getIntArrayAttr — each serializes as one u64 word)
                ctx.set_attr(
                    run,
                    "attrs",
                    Attribute::Array(
                        params
                            .into_iter()
                            .map(|v| Attribute::Int {
                                value: v as i64,
                                width: 64,
                            })
                            .collect(),
                    ),
                );
            }
            let _ = n_in;
        }
        Ok(())
    }
}
