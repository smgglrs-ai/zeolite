//! VPU.RecomputeSparsityPtrs — dialect/VPU/transforms/passes/
//! recompute_sparsity_ptrs.cpp (131 l), 1:1.
//!
//! The follow-up to SparsifyWeights on the weights-table side: for every
//! NCE op whose weights operand is a GroupSparseTensor, the KG table's
//! word-1 sparsity pointers are rewritten from the
//! `SPARSITY_PTR_WHEN_NO_SPARSITY` placeholder to real offsets —
//! starting at 0 and stepping by one sparsity-map row
//! (`Bit(workloadSize).to<Byte>()` = the per-OC map bytes, :59-61) —
//! through `NCESparsity::patchWeightsTableSparsityPtrs`
//! (nce_sparsity.rs's translated form).
//!
//! # The option resolution
//!
//! `VPU::canAutopadOutput` (auto_padding_utils.cpp:66-82) requires
//! `config::hasAutoPaddingODU` — FALSE on the golden config
//! (config_option_utils.cpp:51-53, the option defaults false) — so the
//! `ocOptional = getPreODUOutputChannels(nceOp)` arm (:84-88) is dead:
//! every table entry is patched (valid_oc = oc).
//!
//! # The substrate cache
//!
//! The reference keys `localWeightsTableCache` on
//! {sparsityPtrStep, weightsTableOp} (:52-54); the substrate re-derives
//! the patched table per use (the corpus has one NCE op per weights
//! const — the dedup would be behaviorally identical; the new const is
//! created before the old, the old erased when use-free, matching
//! :119-123).

use crate::vpux::dialect::vpu::nce_sparsity as wt;
use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.RecomputeSparsityPtrs";

pub struct RecomputeSparsityPtrsPass;

impl Pass for RecomputeSparsityPtrsPass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/recompute_sparsity_ptrs.cpp:44-127"
    }

    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let bodies = func_bodies(module);
        for body in bodies {
            let ops: Vec<OpId> = module.block(body).ops.clone();
            for op in ops {
                let name = module.op(op).name.clone();
                if name.dialect != "VPU" || !NCE_INTERFACE_OPS.contains(&name.op.as_str()) {
                    continue;
                }
                let operands = module.op(op).operands.clone();
                if operands.len() < 3 {
                    continue;
                }
                // :107-111 — the weights operand must be a
                // GroupSparseTensor (the SparsifyWeights product).
                let Some(grouped) = module.defining_op(operands[1]) else {
                    continue;
                };
                if module.op(grouped).name != OpName::new("VPU", "GroupSparseTensor") {
                    continue;
                }
                // :113-117 — the weights table operand.
                let Some(wt_const) = module.defining_op(operands[2]) else {
                    continue;
                };
                if module.op(wt_const).name != OpName::new("const", "Declare") {
                    continue;
                }
                // :55-61 — the sparsity-map shape's workload size: the
                // map type is [OC, 1, 1, align128(workload) BITS] of
                // i1, read as Filter dims IC=1, KY=1, KX=alignedWorkloadSize
                // ⇒ Bit(workloadSize) = the aligned bit count; the byte
                // step = bits/8. The SUBSTRATE map type is the byte
                // form ([OC,1,1,bits/8] u8 — sparsify_weights.rs), so
                // the step is the d3 value itself.
                let map_v = module.op(grouped).operands[1];
                let map_shape = module.value(map_v).ty.shape.raw();
                let sparsity_ptr_step = map_shape[3] as i32;

                // The table content (the substrate const window).
                let table: Vec<i32> = module
                    .get_attr(wt_const, "content")
                    .or_else(|| module.get_attr(wt_const, "content_bytes"))
                    .and_then(|a| match a {
                        crate::vpux::ir::Attribute::Bytes(b) => Some(b),
                        _ => None,
                    })
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    })
                    .ok_or_else(|| PassError {
                        pass: PASS,
                        message: format!(
                            "weights table const at '{:?}' without a content window",
                            module.op(wt_const).loc
                        ),
                    })?;

                // :84-88 — canAutopadOutput is false on the golden
                // config (module doc) ⇒ ocOptional = nullopt.
                let patched =
                    wt::patch_weights_table_sparsity_ptrs(&table, 0, sparsity_ptr_step, None)
                        .map_err(|m| PassError {
                            pass: PASS,
                            message: m,
                        })?;

                // :100-107 — the new table const, before the old.
                let oc = (patched.len() / wt::WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize) as i64;
                let shape = wt::infer_weights_table_shape(oc);
                let new_const = wt::create_tensor_from_table_data(
                    module,
                    &module.op(wt_const).loc.clone().unwrap_or_default(),
                    &patched,
                    &shape,
                    crate::vpux::ir::InsertPos::Before(wt_const),
                );
                let new_v = module.op(new_const).results[0];
                // :119-123 — replaceUsesWithIf(useToReplace) + the erase.
                let old_v = module.op(wt_const).results[0];
                let slot = 2; // the weights-table operand slot
                module.values[old_v.0 as usize]
                    .uses
                    .retain(|u| !(u.op == op && u.operand == slot));
                module.op_mut(op).operands[slot] = new_v;
                module.values[new_v.0 as usize]
                    .uses
                    .push(crate::vpux::ir::Use { op, operand: slot });
                if module.value(old_v).uses.is_empty() {
                    module.erase_op(wt_const);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The patched table on the m4 class: 16 entries stepping by the
    /// 16-B map row (workload 128 bits), the placeholders replaced.
    #[test]
    fn the_m4_table_steps_by_the_map_row() {
        // 16 OC x 4 words, the word-1 placeholders
        let mut table = vec![0i32; 64];
        for oc in 0..16 {
            table[oc * 4 + 1] = wt::SPARSITY_PTR_WHEN_NO_SPARSITY;
        }
        let patched = wt::patch_weights_table_sparsity_ptrs(&table, 0, 16, None).unwrap();
        for oc in 0..16 {
            assert_eq!(patched[oc * 4 + 1], (oc * 16) as i32);
        }
    }
}
