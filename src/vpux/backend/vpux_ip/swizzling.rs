//! Swizzling — dialect/VPUIP/transforms/passes/swizzling.cpp (942 l),
//! CORPUS-SCOPED 1:1 (stage29-mnist4 — the named owner of
//! the swizzled DPU addresses).
//!
//! THE CONFIG CORRECTION (the wave-6 resolution was wrong):
//! `enableActivationSwizzling` DEFAULTS TO TRUE (NPU40XX
//! dialect/VPUIP/transforms/passes.hpp:47-48, `cl::init(true)`) — the
//! golden mnist-12's DeclareBuffers empirically carry
//! `{swizzlingKey = 5}` (docs/data/mnist-12-convert-async-ops-to-tasks-
//! before.ir:10-12). Weights swizzling declines on the corpus anyway:
//! every conv is `constantsFused` and `_enableSwizzlingOfFusedConsts`
//! is false (swizzling.cpp:290-296, E#73720), the pools carry no
//! weights (canSwizzleWeights' null check :279-283).
//!
//! THE ACTIVATION ARM (canSwizzleActivation :593-652 +
//! activationBufferSwizzling :668-745, corpus-scoped):
//! - a task's output buffer is swizzlable iff EVERY user of the task's
//!   result is an NCEClusterTask (:609-622 — a view/DMA consumer
//!   declines), the user carries no inputStorageElementTable
//!   (:623-626 — the E#99232 SEP decline, THE LFM round-34 root: the
//!   SDPA qk_matmul users carry the [4,1152,1,1,4]si32 SETs, so the
//!   reference declines the scale_multiply outputs ours swizzled),
//!   the output buffer is an allocation (:637-645), the output
//!   rank < 5 (:586-590), the OWN checkCMXUsage passes (:644-647)
//!   and EVERY user task's checkCMXUsage passes (:648-660 — the
//!   check counts the operand ALIAS ROOTS at their aligned sizes
//!   over every permutation against the effective CMX; the corpus
//!   never comes close, but the LFM SDPA band does);
//! - the swizzle key is ALWAYS SWIZZLING_KEY_5 (utils/swizzling_
//!   utils.hpp:27), the ADDRESS alignment =
//!   getAddressAlignmentForSwizzling(5, NPU40XX) = 16384 * 2 = 32768
//!   (utils/swizzling_utils.cpp:35-51), the SIZE alignment =
//!   SWIZZLING_SIZE_ALIGNMENT_VPUX40XX = 1024 (:18-21);
//! - the swizzled buffer's allocation carries the scheme (the
//!   reference replaces the memref.alloc with a VPURT.Alloc carrying
//!   addressAlignmentAttr + swizzlingKey, :726-733 — the substrate
//!   stamps the attrs on the memref.alloc; FeasibleAllocation reads
//!   the alignment attr, applies the size alignment, and propagates
//!   the key to the DeclareBuffer — the reference's own
//!   post-allocation form: `VPURT.DeclareBuffer <CMX_NN> [0] <131072>
//!   {swizzlingKey = 5 : i64}`).
//!
//! THE FIVE-PHASE STRUCTURE (safeRunOnFunc :806-918 — the LFM
//! round-34 correction, the recorded activation-first order was
//! WRONG): the WEIGHTS flags collect first (:809-815), the ACTIVATION
//! flags second (:817-822 — canSwizzleActivation reads the weights
//! flags through getSwizzledOperandsFromFlagsMap inside checkCMXUsage,
//! and marks the users' activationInput flags :664-667), the
//! multi-user weights consistency loop third (:826-848), the ELTWISE
//! matching loop fourth (:851-897 — until no change), the STAMPS last
//! (:902-918 — per task, the weights consts then the activation
//! alloc).
//!
//! THE MNIST FORM: conv1/pool1/conv2 outputs swizzle (their only
//! consumers are the next NCE tasks — the parent_input/output operand
//! pairs); pool2's output feeds the PermuteCast view chain (a non-NCE
//! user declines it) and the fc's output feeds the slice-out DMA —
//! both stay unswizzled, exactly the golden's DeclareBuffer set.
//!
//! THE ELTWISE MATCHING LOOP (:842-891) and the weights arm are the
//! recorded corpus-unreached surface (no ELTWISE tasks, fused consts).
//! The pass runs at member 447 — the NCEClusterTasks are BARE
//! (pre-WrapIntoAsyncRegions), so the task walk reads the ops
//! directly.

use crate::vpux::ir::{Attribute, IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.Swizzling";

/// SWIZZLING_KEY_5 (utils/swizzling_utils.hpp:27).
pub const SWIZZLING_KEY_5: i64 = 5;
/// getAddressAlignmentForSwizzling(5, NPU40XX) = 16384 * archMultiplier(2)
/// (utils/swizzling_utils.cpp:35-51).
pub const SWIZZLING_ADDRESS_ALIGNMENT: i64 = 32768;
/// SWIZZLING_SIZE_ALIGNMENT_VPUX40XX (swizzling_utils.hpp:32).
pub const SWIZZLING_SIZE_ALIGNMENT: i64 = 1024;

/// swizzling.cpp:67-70 OpSwizzlingFlags.
#[derive(Clone, Copy, Default, Debug)]
struct OpSwizzlingFlags {
    activation_input: bool,
    activation_output: bool,
    weight_input: bool,
}

/// ZEOLITE_SWZ_PROBE=<path> (LFM r34): the activation gate's decline
/// reasons — one line per declined swizzle, so a moved frozen-campaign
/// blob names the gate (the E#99232 SET decline vs the checkCMXUsage
/// calls vs the phase order).
fn swz_probe(msg: &str) {
    use std::io::Write as _;
    use std::sync::{Mutex, OnceLock};
    if std::env::var("ZEOLITE_SWZ_PROBE").is_ok() {
        eprintln!("swz-probe: {msg}");
    }
    static FILE: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();
    let cell = FILE.get_or_init(|| Mutex::new(None));
    let mut g = cell.lock().unwrap();
    if g.is_none() {
        // the lazy re-check: the parallel lib suite's other swizzling
        // tests trip the guard before the smoke test sets the env var
        // (the OnceLock-None caching made the write unreachable then);
        // in the WALK the env var is set from process start, so the
        // first call opens and the behavior is unchanged
        if let Ok(path) = std::env::var("ZEOLITE_SWZ_PROBE") {
            if let Ok(f) = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(path)
            {
                *g = Some(f);
            }
        }
    }
    if let Some(m) = g.as_mut() {
        let _ = writeln!(m, "{msg}");
    }
}

/// OpsInfo::opsSwizzlingFlagsMap — keyed by the task OpId (the C++
/// keys by the op pointer; the IR order approximates the arena order).
type FlagsMap = std::collections::HashMap<OpId, OpSwizzlingFlags>;

/// getSwizzledOperandsFromFlagsMap (:543-577) — the task's operand
/// set the flags map already registers as swizzled (the activation
/// INPUT/OUTPUT and the weights-reader trio).
fn swizzled_operands_from_flags(ctx: &IrContext, task: OpId, flags: &FlagsMap) -> Vec<ValueId> {
    let Some(f) = flags.get(&task) else {
        return vec![];
    };
    let mut out = vec![];
    if f.activation_input {
        out.extend(seg_slot(ctx, task, 0)); // input
        out.extend(seg_slot(ctx, task, 1)); // input_sparsity_map
    }
    if f.weight_input {
        out.extend(seg_slot(ctx, task, 3)); // weights
        out.extend(seg_slot(ctx, task, 5)); // weight_table
        out.extend(seg_slot(ctx, task, 4)); // weights_sparsity_map
    }
    if f.activation_output {
        out.extend(seg_slot(ctx, task, 20)); // output_buff
        out.extend(seg_slot(ctx, task, 21)); // output_sparsity_map_buff
    }
    out
}

/// The AliasesInfo::getRoots(operand).begin() surrogate — the operand's
/// buffer ROOT: the view-like defining-op chain's base value (a
/// non-view operand — an alloc, a block arg — is its own root; the r15
/// shared view-source dispatch).
fn alias_root(ctx: &IrContext, v: ValueId) -> ValueId {
    let mut cur = v;
    loop {
        let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(cur).def else {
            return cur;
        };
        match crate::vpux::backend::vpux_ip::ops::view_like_view_source(ctx, op) {
            Some(src) if src != cur => cur = src,
            _ => return cur,
        }
    }
}

/// canSwizzleActivation (:585-671) — the FULL gate chain.
fn can_swizzle_activation(ctx: &IrContext, task: OpId, flags: &mut FlagsMap) -> bool {
    let result = ctx.op(task).results[0];
    let ty = ctx.value(result).ty.clone();
    // :587-594 — the 5-d activation decline
    if ty.shape.rank() >= 5 {
        return false;
    }
    // :596-602 — nceResults/outputBuffs (the sparsity-map arms are the
    // no-SM form on this graph)
    let mut nce_results = vec![result];
    let mut output_buffs = vec![];
    output_buffs.extend(seg_slot(ctx, task, 20)); // output_buff
    if output_buffs.is_empty() {
        return false; // no output buffer — nothing to swizzle
    }
    if let Some(&sm) = ctx.op(task).results.get(1) {
        nce_results.push(sm);
        output_buffs.extend(seg_slot(ctx, task, 21)); // output_sparsity_map_buff
    }
    // :604-630 — every user must be an NCE task, sparsity-consistent,
    // and carry NO inputStorageElementTable (E#99232)
    let mut user_tasks: Vec<OpId> = vec![];
    for &u in ctx.users(result).iter() {
        let n = ctx.op(u).name.clone();
        if !(n.dialect == "VPUIP" && n.op == "NCEClusterTask") {
            return false;
        }
        if ctx.op(task).results.len() > 1 {
            if seg_slot(ctx, u, 1) != Some(nce_results[1]) {
                return false;
            }
        }
        if seg_slot(ctx, u, 2).is_some() {
            // E#99232: the user reads a storage-element table — the
            // swizzled-input support is not implemented
            swz_probe(&format!(
                "decline-set {:?} user={:?}",
                ctx.op(task).loc,
                ctx.op(u).loc
            ));
            return false;
        }
        user_tasks.push(u);
    }
    // :632-642 — every output buff must be an allocation
    for buff in &output_buffs {
        let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(*buff).def else {
            return false;
        };
        let n = ctx.op(op).name.clone();
        if !(n.dialect == "memref" && n.op == "alloc")
            && !(n.dialect == "VPURT" && n.op == "AllocDistributed")
        {
            return false;
        }
    }
    // :644-647 — the task's own demand with the NEW swizzle set
    if !check_cmx_usage(ctx, task, &output_buffs, flags) {
        swz_probe(&format!("decline-cmx-own {:?}", ctx.op(task).loc));
        return false;
    }
    // :648-660 — every user task's demand with the op's results as the
    // new swizzle set
    for &u in &user_tasks {
        if !check_cmx_usage(ctx, u, &nce_results, flags) {
            swz_probe(&format!(
                "decline-cmx-user {:?} user={:?}",
                ctx.op(task).loc,
                ctx.op(u).loc
            ));
            return false;
        }
    }
    // :664-667 — mark the users' activationInput (the later tasks'
    // checkCMXUsage reads it through swizzled_operands_from_flags)
    for &u in &user_tasks {
        if let Some(f) = flags.get_mut(&u) {
            f.activation_input = true;
        }
    }
    true
}

/// The task's output-buffer operand (operandSegmentSizes slot 20 —
/// createNCEClusterTask's parent groups put the output buff there).
pub fn output_buff_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == 20 {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

/// The task's input operand (operandSegmentSizes slot 0).
pub fn input_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == 0 {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

pub struct SwizzlingPass;

impl Pass for SwizzlingPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/swizzling.cpp (the activation arm + the MILE-35 weights arm :264-416/:808-840 — canSwizzleWeights' non-fused Copy-from-const path, the multi-user consistency loop, constantBufferSwizzling's stamps; the eltwise matching loop stays the corpus-unreached surface)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let tasks: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&t| {
                let n = &module.op(t).name;
                n.dialect == "VPUIP" && n.op == "NCEClusterTask"
            })
            .collect();
        // PHASE 1 (:809-815) — the weights flags FIRST (the C++'s
        // iteration order; the activation arm reads them through
        // checkCMXUsage)
        let mut flags: FlagsMap = tasks
            .iter()
            .copied()
            .map(|t| (t, OpSwizzlingFlags::default()))
            .collect();
        for &t in tasks.iter() {
            if can_swizzle_weights(module, t, &flags) {
                flags.get_mut(&t).unwrap().weight_input = true;
            }
        }
        // PHASE 2 (:817-822) — the activation flags (the IR order, so
        // the user-marking :664-667 propagates along the reference's
        // own walk)
        for &t in tasks.iter() {
            if can_swizzle_activation(module, t, &mut flags) {
                flags.get_mut(&t).unwrap().activation_output = true;
            }
        }
        // PHASE 3 (:826-848) — the multi-user weights consistency: a
        // weights value shared with an unflagged NCE user disables the
        // swizzle (the weights/table must swizzle together)
        for &t in tasks.iter() {
            if !flags.get(&t).copied().unwrap_or_default().weight_input {
                continue;
            }
            let Some(w) = weights_slot_of(module, t) else {
                continue;
            };
            for u in module.users(w) {
                if module.op(u).name.dialect == "VPUIP" && module.op(u).name.op == "NCEClusterTask"
                {
                    if !flags.get(&u).copied().unwrap_or_default().weight_input {
                        flags.get_mut(&t).unwrap().weight_input = false;
                    }
                }
            }
        }
        // PHASE 4 (:851-897) — the eltwise matching loop (until no
        // change): mismatched input swizzling disables the odd one out
        loop {
            let mut any_updated = false;
            for &t in tasks.iter() {
                let task_type = module
                    .get_attr(t, "nce_task_type")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0);
                if task_type != 4 {
                    continue; // ELTWISE
                }
                let input1 = seg_slot(module, t, 0);
                let input2 = seg_slot(module, t, 3);
                let input1_task = input1.and_then(|v| match module.value(v).def {
                    crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                        let n = &module.op(op).name;
                        if n.dialect == "VPUIP" && n.op == "NCEClusterTask" {
                            Some(op)
                        } else {
                            None
                        }
                    }
                    _ => None,
                });
                let input2_task = input2.and_then(|v| match module.value(v).def {
                    crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                        let n = &module.op(op).name;
                        if n.dialect == "VPUIP" && n.op == "NCEClusterTask" {
                            Some(op)
                        } else {
                            None
                        }
                    }
                    _ => None,
                });
                let flag_of = |op: Option<OpId>| -> bool {
                    op.and_then(|o| flags.get(&o).copied())
                        .map(|f| f.activation_output)
                        .unwrap_or(false)
                };
                let f1 = flag_of(input1_task);
                let f2 = flag_of(input2_task);
                let inplace = matches!(
                    module.get_attr(t, "is_inplace"),
                    Some(Attribute::Bool(true))
                );
                let fout = if inplace {
                    flags.get(&t).copied().unwrap_or_default().activation_output
                } else {
                    false
                };
                if f1 != f2 || (inplace && (f1 != fout || f2 != fout)) {
                    // the disable priority: input1's producer, then
                    // input2's, then the inplace output
                    swz_probe(&format!(
                        "eltwise-disable {:?} f1={f1} f2={f2} fout={fout}",
                        module.op(t).loc
                    ));
                    if f1 {
                        if let Some(op) = input1_task {
                            if let Some(f) = flags.get_mut(&op) {
                                f.activation_output = false;
                            }
                        }
                        any_updated = true;
                    } else if f2 {
                        if let Some(op) = input2_task {
                            if let Some(f) = flags.get_mut(&op) {
                                f.activation_output = false;
                            }
                        }
                        any_updated = true;
                    } else if inplace && fout {
                        if let Some(f) = flags.get_mut(&t) {
                            f.activation_output = false;
                        }
                        any_updated = true;
                    }
                }
            }
            if !any_updated {
                break;
            }
        }
        // PHASE 5 (:902-918) — the stamps, per task (the weights
        // consts then the activation alloc, the reference's per-op
        // interleaving)
        for &t in tasks.iter() {
            let f = flags.get(&t).copied().unwrap_or_default();
            if f.weight_input {
                for v in [
                    weights_slot_of(module, t),
                    weights_sparsity_map_slot_of(module, t),
                    weight_table_slot_of(module, t),
                ]
                .into_iter()
                .flatten()
                {
                    constant_buffer_swizzle(module, v);
                }
            }
            if f.activation_output {
                let Some(buff) = output_buff_of(module, t) else {
                    continue;
                };
                let crate::vpux::ir::ValueDef::OpResult { op: alloc, .. } = module.value(buff).def
                else {
                    continue;
                };
                // activationBufferSwizzling's allocation replacement
                // (:726-733): the swizzle key + the address alignment
                // ride the allocation; FeasibleAllocation consumes them
                stamp_alloc_swizzle(module, alloc);
            }
        }
        Ok(())
    }
}

/// The allocation's swizzle stamps (addSwizzlingAttributesToBuffer
/// :415-436 — the key + the address alignment ride the alloc;
/// FeasibleAllocation applies the size alignment and propagates the
/// key to the DeclareBuffer).
fn stamp_alloc_swizzle(module: &mut IrContext, alloc: OpId) {
    module.set_attr(
        alloc,
        "swizzlingKey",
        Attribute::Int {
            value: SWIZZLING_KEY_5,
            width: 64,
        },
    );
    module.set_attr(
        alloc,
        "alignment",
        Attribute::Int {
            value: SWIZZLING_ADDRESS_ALIGNMENT,
            width: 64,
        },
    );
}

/// The task's weights operand (operandSegmentSizes slot 3).
fn weights_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 3)
}

/// The task's weight_table operand (operandSegmentSizes slot 5).
fn weight_table_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 5)
}

/// The task's weights_sparsity_map operand (operandSegmentSizes slot 4).
fn weights_sparsity_map_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 4)
}

fn seg_slot(ctx: &IrContext, task: OpId, slot: usize) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut idx = 0usize;
    for (i, &s) in seg.iter().enumerate() {
        if i == slot {
            return if s == 1 {
                operands.get(idx).copied()
            } else {
                None
            };
        }
        idx += s as usize;
    }
    None
}

/// `canSwizzleWeights` (:264-416) — the NON-FUSED, NON-TILED arm (the
/// LLM's form; the fused arm declines on
/// `_enableSwizzlingOfFusedConsts` = false :299-309, the tiled arm is
/// the no-distributed-types unreachable on this substrate, and
/// `_checkConstantSizeAlignment` is false :58 so the size-alignment
/// sub-checks never fire):
/// - ELTWISE is handled with activation swizzling (:277-280)
/// - a ShapeCast weights producer = compressed conv, declines (:282-285)
/// - rank >= 5 declines (:287-297)
/// - the weights AND weightTable (AND the sparsity map when present)
///   must be Copy-of-const (:376-399, checkCopyOfContentForSwizzling)
/// - checkCMXUsage (:194-258): every permutation of the task's
///   operand buffers at their alignments must fit the CMX
fn can_swizzle_weights(ctx: &IrContext, task: OpId, flags: &FlagsMap) -> bool {
    let Some(weights) = weights_slot_of(ctx, task) else {
        return false;
    };
    let Some(weight_table) = weight_table_slot_of(ctx, task) else {
        return false;
    };
    let task_type = ctx
        .get_attr(task, "nce_task_type")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if task_type == 4 {
        return false; // ELTWISE
    }
    // the compressed-conv decline (a ShapeCast weights producer)
    if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(weights).def {
        if ctx.op(op).name.dialect == "VPUIP" && ctx.op(op).name.op == "ShapeCast" {
            return false;
        }
    }
    if ctx.value(weights).ty.shape.rank() >= 5 {
        return false;
    }
    // the fused decline (E#73720)
    if ctx.get_attr(task, "constantsFused").is_some() {
        return false;
    }
    // checkCopyOfContentForSwizzling (:376-384)
    fn copy_of_const(ctx: &IrContext, v: ValueId) -> bool {
        if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(v).def {
            let n = &ctx.op(op).name;
            if n.dialect == "VPUIP" && n.op == "Copy" {
                if let Some(src) = ctx.op(op).operands.first() {
                    if let Some(c) = ctx.defining_op(*src) {
                        return ctx.op(c).name.dialect == "const" && ctx.op(c).name.op == "Declare";
                    }
                }
            }
        }
        false
    }
    if !copy_of_const(ctx, weights) || !copy_of_const(ctx, weight_table) {
        return false;
    }
    if let Some(sm) = weights_sparsity_map_slot_of(ctx, task) {
        if !copy_of_const(ctx, sm) {
            return false;
        }
    }
    // the new-swizzle set = the weights-reader trio (:404-409)
    let new_bufs: Vec<ValueId> = [
        weights_slot_of(ctx, task),
        weight_table_slot_of(ctx, task),
        weights_sparsity_map_slot_of(ctx, task),
    ]
    .into_iter()
    .flatten()
    .collect();
    let ok = check_cmx_usage(ctx, task, &new_bufs, flags);
    if !ok {
        swz_probe(&format!("decline-weights-cmx {:?}", ctx.op(task).loc));
    }
    ok
}

/// `checkCMXUsage` (:194-258): the task's operand buffers, dedup by
/// ALIAS ROOT (:217-221 — the fused weights/table/sparsity trio shares
/// one root; a view chain's root is its base buffer), the swizzled
/// ones (the NEW set ∪ the flags-map-registered set :207-213) at their
/// 1024-aligned sizes + the 32768-B address alignment and the rest at
/// their raw sizes + DEFAULT_CMX_ALIGNMENT (:226-232), must fit the
/// CMX workspace in EVERY permutation (the allocation order is
/// unknown at this stage; :235-255). The budget: start at
/// deviceInfo.reservedCMXSize = cmxSize − getTotalCMXSize (:777-778 —
/// the available-memory pin 0x17FC00 minus the trace-pinned effective
/// CMX 1,471,472 = 100,368), limit cmxSize = 0x17FC00.
fn check_cmx_usage(ctx: &IrContext, task: OpId, new_bufs: &[ValueId], flags: &FlagsMap) -> bool {
    const CMX_SIZE: i64 = crate::vpux::backend::vpux_ip::feasible_allocation::CMX_AVAILABLE as i64;
    const TOTAL_CMX_SIZE: i64 = 1_471_472;
    const RESERVED_CMX: i64 = CMX_SIZE - TOTAL_CMX_SIZE;
    let registered = swizzled_operands_from_flags(ctx, task, flags);
    let mut bufs: Vec<(i64, i64)> = Vec::new();
    let mut roots: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    for v in ctx.op(task).operands.iter().copied() {
        let buffer_swizzled = new_bufs.contains(&v) || registered.contains(&v);
        let root = alias_root(ctx, v);
        // :217-221 — dedup by the ROOT (the trio's fused root counts
        // once)
        if !roots.insert(root) {
            continue;
        }
        // :223-224 — the ROOT's getTotalAllocSize (the span form —
        // r15's total_alloc_size_span)
        let raw = ctx.value(root).ty.total_alloc_size_span() as i64;
        if buffer_swizzled {
            bufs.push((
                (raw + SWIZZLING_SIZE_ALIGNMENT - 1) / SWIZZLING_SIZE_ALIGNMENT
                    * SWIZZLING_SIZE_ALIGNMENT,
                SWIZZLING_ADDRESS_ALIGNMENT,
            ));
        } else {
            bufs.push((
                raw,
                crate::vpux::backend::vpux_ip::feasible_allocation::DEFAULT_CMX_ALIGNMENT as i64,
            ));
        }
    }
    bufs.sort();
    // every permutation must fit (std::next_permutation over the sorted
    // list covers all orderings)
    let mut perm = bufs.clone();
    loop {
        let mut free = RESERVED_CMX;
        for &(size, align) in &perm {
            let mut start = free;
            if start % align != 0 {
                start += align - start % align;
            }
            free = start + size;
        }
        if free > CMX_SIZE {
            return false;
        }
        if !next_permutation(&mut perm) {
            return true;
        }
    }
}

/// std::next_permutation over (size, align) pairs.
fn next_permutation(v: &mut [(i64, i64)]) -> bool {
    let n = v.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && v[i - 1] >= v[i] {
        i -= 1;
    }
    if i == 0 {
        v.reverse();
        return false;
    }
    let mut j = n - 1;
    while v[j] <= v[i - 1] {
        j -= 1;
    }
    v.swap(i - 1, j);
    v[i..].reverse();
    true
}

/// `constantBufferSwizzling`'s non-tiled arm (:505-540): the const's
/// type gains the scheme (updateConstantTypeForSwizzling :448-468 — on
/// this substrate the `swizzlingKey` attr on the const op, the
/// Const.ApplySwizzling materialization key) and the Copy's output
/// allocation is replaced with the swizzled form.
fn constant_buffer_swizzle(module: &mut IrContext, v: ValueId) {
    let crate::vpux::ir::ValueDef::OpResult { op: copy, .. } = module.value(v).def else {
        return;
    };
    if !(module.op(copy).name.dialect == "VPUIP" && module.op(copy).name.op == "Copy") {
        return;
    }
    // isTypeSwizzled (:494-497): the shared const may already carry it
    let Some(src) = module.op(copy).operands.first().copied() else {
        return;
    };
    let Some(cst) = module.defining_op(src) else {
        return;
    };
    if module.op(cst).name.dialect != "const" || module.op(cst).name.op != "Declare" {
        return;
    }
    if module.get_attr(cst, "swizzlingKey").is_none() {
        module.set_attr(
            cst,
            "swizzlingKey",
            Attribute::Int {
                value: SWIZZLING_KEY_5,
                width: 64,
            },
        );
    }
    // the Copy's output allocation (memref.alloc) gets the swizzle
    // stamps (addSwizzlingAttributesToBuffer :529-540)
    let out = *module.op(copy).operands.last().expect("the output operand");
    if let crate::vpux::ir::ValueDef::OpResult { op: alloc, .. } = module.value(out).def {
        if module.op(alloc).name.dialect == "memref" && module.op(alloc).name.op == "alloc" {
            stamp_alloc_swizzle(module, alloc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn ty(elems: i64) -> NdType {
        NdType::new(
            Shape(vec![1, 16, 4, elems]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::CMX_NN,
        )
    }

    /// The mnist dataflow shape: task A's result feeds only task B
    /// (NCE) — A swizzles; task C's result feeds a PermuteCast — C
    /// declines.
    #[test]
    fn the_mnist_swizzle_eligibility() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (task_a, task_b, task_c, alloc_a, alloc_c) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc_a = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let av = b.ctx().op(alloc_a).results[0];
            let task_a = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![av, av],
                vec![ty(4)],
                body,
            );
            let ra = b.ctx().op(task_a).results[0];
            let alloc_b = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let bv = b.ctx().op(alloc_b).results[0];
            let task_b = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![ra, bv],
                vec![ty(4)],
                body,
            );
            let rb = b.ctx().op(task_b).results[0];
            let alloc_c = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let cv = b.ctx().op(alloc_c).results[0];
            let task_c = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![rb, cv],
                vec![ty(4)],
                body,
            );
            let rc = b.ctx().op(task_c).results[0];
            let _pc = b.create(
                OpName::new("VPUIP", "PermuteCast"),
                vec![rc],
                vec![ty(4)],
                body,
            );
            (task_a, task_b, task_c, alloc_a, alloc_c)
        };
        let seg = vec![
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        ];
        for t in [task_a, task_b, task_c] {
            ctx.set_attr(t, "operandSegmentSizes", Attribute::IntArray(seg.clone()));
        }
        let pc = PassContext::default();
        SwizzlingPass.run(&mut ctx, &pc).expect("run");
        // A's output buffer swizzles (its only consumer is task B, an
        // NCE task); C's declines (the PermuteCast user)
        assert_eq!(
            ctx.get_attr(alloc_a, "swizzlingKey")
                .and_then(|a| a.as_int()),
            Some(SWIZZLING_KEY_5),
            "the NCE-consumed output swizzles with key 5"
        );
        assert_eq!(
            ctx.get_attr(alloc_a, "alignment").and_then(|a| a.as_int()),
            Some(SWIZZLING_ADDRESS_ALIGNMENT),
            "the swizzled buffer's address alignment is 32768"
        );
        assert!(
            ctx.get_attr(alloc_c, "swizzlingKey").is_none(),
            "the PermuteCast-consumed output declines"
        );
        let _ = (task_b, task_c);
    }

    /// The probe plumbing smoke test — the LFM r34 debugging aid.
    #[test]
    fn swz_probe_writes_the_file() {
        // std::env::temp_dir(): the FIRST CI run (52541065167, the
        // ci.yml master->main fix) failed this test DETERMINISTICALLY —
        // the path was a hardcoded /tmp/opencode/... (a session
        // environment convention leaked into repo code) and
        // OpenOptions::create does not create parent dirs, so on any
        // host without that directory the probe write silently no-ops
        // and the assert fails. temp_dir() exists everywhere.
        let probe_path = std::env::temp_dir().join("zeolite-probe-smoke.txt");
        let probe_path = probe_path.to_str().expect("utf-8 temp dir");
        std::env::set_var("ZEOLITE_SWZ_PROBE", probe_path);
        let _ = std::fs::remove_file(probe_path);
        swz_probe("hello-probe");
        assert!(
            std::path::Path::new(probe_path).exists(),
            "the probe file must exist after the first call"
        );
    }

    /// The LFM round-34 root, form 1: a task whose user reads a
    /// storage-element table (E#99232 — the SDPA qk_matmul users'
    /// [4,1152,1,1,4]si32 SET) DECLINES the activation swizzle — the
    /// scale_multiply outputs stay unswizzled exactly like the
    /// reference's (the +0x5C00 CMX rotation's root).
    #[test]
    fn the_set_user_declines_activation_swizzle() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (task_a, alloc_a, task_b) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc_in = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let iv = b.ctx().op(alloc_in).results[0];
            let alloc_a = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let av = b.ctx().op(alloc_a).results[0];
            let task_a = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![iv, av],
                vec![ty(4)],
                body,
            );
            let ra = b.ctx().op(task_a).results[0];
            let set_alloc = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let setv = b.ctx().op(set_alloc).results[0];
            let alloc_b = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let bv = b.ctx().op(alloc_b).results[0];
            // the qk_matmul user: input=ra, input_storage_element_table=setv
            // (slot 2), output_buff=bv (slot 20)
            let task_b = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![ra, setv, bv],
                vec![ty(4)],
                body,
            );
            (task_a, alloc_a, task_b)
        };
        let seg_a = vec![
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        ];
        let seg_b = vec![
            1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        ];
        ctx.set_attr(task_a, "operandSegmentSizes", Attribute::IntArray(seg_a));
        ctx.set_attr(task_b, "operandSegmentSizes", Attribute::IntArray(seg_b));
        let pc = PassContext::default();
        SwizzlingPass.run(&mut ctx, &pc).expect("run");
        assert!(
            ctx.get_attr(alloc_a, "swizzlingKey").is_none(),
            "the SET-reading user declines the producer's activation swizzle (E#99232)"
        );
    }

    /// The LFM round-34 root, form 2: checkCMXUsage — a task whose own
    /// operand-root demand (with the swizzle's 1024-B size alignment
    /// and the 32768-B address alignment) exceeds the effective CMX
    /// (1,471,472 B from the 100,368-B reserved base) in SOME
    /// permutation declines the activation swizzle.
    #[test]
    fn the_cmx_usage_check_declines_oversized_demand() {
        let big = |n: i64| {
            NdType::new(
                Shape(vec![1, 16, 4, n]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::CMX_NN,
            )
        };
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (task_a, alloc_a) = {
            let mut b = OpBuilder::new(&mut ctx);
            // 1x16x4x14000 f16 = 1,792,000 B — two roots exceed the CMX
            let alloc_in = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![big(14000)],
                body,
            );
            let iv = b.ctx().op(alloc_in).results[0];
            let alloc_a = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![big(14000)],
                body,
            );
            let av = b.ctx().op(alloc_a).results[0];
            let task_a = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![iv, av],
                vec![big(4)],
                body,
            );
            let ra = b.ctx().op(task_a).results[0];
            // the NCE user (no SET) so only the CMX check can decline
            let alloc_b = b.create(OpName::new("memref", "alloc"), vec![], vec![big(4)], body);
            let bv = b.ctx().op(alloc_b).results[0];
            let _task_b = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![ra, bv],
                vec![big(4)],
                body,
            );
            (task_a, alloc_a)
        };
        let seg = vec![
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        ];
        ctx.set_attr(
            task_a,
            "operandSegmentSizes",
            Attribute::IntArray(seg.clone()),
        );
        let pc = PassContext::default();
        SwizzlingPass.run(&mut ctx, &pc).expect("run");
        assert!(
            ctx.get_attr(alloc_a, "swizzlingKey").is_none(),
            "the 1.79 MB two-root demand exceeds the 1,471,472-B effective CMX — declines"
        );
    }
}
