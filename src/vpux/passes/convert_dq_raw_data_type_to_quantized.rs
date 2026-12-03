//! ConvertDQRawDataTypeToQuantized — 1:1 from
//! `dialect/IE/transforms/passes/
//! convert_dynamic_dequantize_raw_data_type_to_quantized.cpp`
//! (IE pipeline member 65, buildLowPrecisionPipeline
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:46 — right after the
//! canonicalizer that folds constants, before
//! convert-constant-dynamic-dequantize-to-dequantize).
//!
//! For each IE.DynamicDequantize whose input carries a raw
//! (non-quantized) element type (si4, ui4, the quantile LUT types,
//! low-fp), inserts an IE.QuantizeCast that attaches an identity
//! quant.uniform type (scale=1.0, zp=0) to the input tensor — the
//! bridge that lets the downstream LowPrecision members uniformly
//! expect quantized types with embedded parameters.
//!
//! THE SUBSTRATE (mile-7): the quantized element type lives on
//! NdType.quant (src/vpux/ir/types.rs — the recorded substrate
//! decision); "input is quantized" is `ty.quant.is_some()`.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, QuantStorage, QuantizedType, QUANT_FLAG_SIGNED};
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");

/// utils/quantization.cpp:986-1027 `getStorageParams(mlir::Type)` —
/// the (min, max, storageType) triple of a raw element type. The
/// reference's three arms: the quantile LUT types, the
/// signed/unsigned integers (signless DECLINES), and the low-fp types
/// (all signed). This substrate's ElemType carries the integer classes
/// (iN = signed, uN = unsigned — never signless) and the quantile
/// decoration; the low-fp spellings (f8E4M3FN/f8E5M2/f4E2M1FN) have no
/// ElemType form yet and decline loudly (no corpus DynDeq input is
/// low-fp — the int4-gq weights are i4).
fn get_storage_params(ty: &crate::vpux::ir::types::NdType) -> Result<(f64, f64), String> {
    match &ty.quant {
        // a quantized input never reaches here (the isa<QuantizedType>
        // check in the pattern declines first) — but the QUANTILE
        // storage class is itself reachable as ty.quant's storage; the
        // raw quantile-typed input (isa<QuantileType>) is the
        // !quant.quantile element type, which on this substrate is the
        // quant decoration's storage side.
        _ => {}
    }
    let elem = ty.elem_type;
    if !elem.is_integer() {
        return Err(format!(
            "unsupported raw element type {} (low-fp/quantile raw spellings are future surface)",
            elem.name()
        ));
    }
    // getStorageRange(intType, isSigned) — the width-keyed table
    let (mn, mx) = elem.int_storage_range()?;
    Ok((mn as f64, mx as f64))
}

/// The pattern (:38-83 `ConvertDQRawDataTypeToQuantized`).
struct ConvertDQRawDataTypeToQuantized;

impl RewritePattern for ConvertDQRawDataTypeToQuantized {
    fn name(&self) -> &'static str {
        "convert-dq-raw-data-type-to-quantized"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_dynamic_dequantize_raw_data_type_to_quantized.cpp:38-83"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DYNAMIC_DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DYNAMIC_DEQUANTIZE() {
            return Ok(false);
        }
        let input_val = rw.ctx.op(op).operands[0];
        let input_ty = rw.ctx.value(input_val).ty.clone();

        // :48-50 — already quantized: decline
        if input_ty.is_quantized() {
            return Ok(false);
        }

        // :54-57 — getStorageParams; unsupported raw element types
        // match-fail (matchFailed logs and declines, never throws)
        let Ok((storage_min, storage_max)) = get_storage_params(&input_ty) else {
            return Ok(false);
        };

        // :60-68 — the Signed flag from the storage class: the integer
        // arm reads IntegerType::isSigned, the quantile arm
        // shouldDefaultToSigned, low-fp is always signed. On this
        // substrate the raw input's element class carries it.
        let q_flags = if input_ty.elem_type.is_signed_int() {
            QUANT_FLAG_SIGNED
        } else {
            0
        };

        // :70-72 — the identity quant.uniform: scale 1.0, zp 0, the
        // DynDeq's own dstElemType as the expressed type
        let dst_elem = rw
            .ctx
            .get_attr(op, "dst_elem_type")
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .ok_or_else(|| "DynamicDequantize without dst_elem_type".to_string())?;
        let expressed = ElemType::from_name(&dst_elem)
            .ok_or_else(|| format!("DynamicDequantize dst_elem_type {dst_elem}"))?;
        let quant = QuantizedType::Uniform {
            flags: q_flags,
            storage: QuantStorage::Elem(input_ty.elem_type),
            expressed,
            scale: 1.0,
            zero_point: 0,
            storage_min: storage_min as i64,
            storage_max: storage_max as i64,
        };
        quant.verify()?;

        // :74-77 — IE.QuantizeCastOp::create(input, quantType) before
        // the DynDeq, then re-point the DynDeq's input at it. The
        // result type is the input's type re-typed at the quant type
        // (QuantizedType::castFromStorageType).
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let cast_ty = input_ty.with_quant(std::rc::Rc::new(quant.clone()));
        let cast = rw.create_before(op, QUANTIZE_CAST(), vec![input_val], vec![cast_ty]);
        rw.ctx.op_mut(cast).loc = Some(format!("{loc}.quantcast"));
        rw.ctx.set_attr(
            cast,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(quant.to_mlir_string()),
        );
        let cast_out = rw.ctx.op(cast).results[0];
        // mlir OpOperand::set — assign WITH the use-list update
        // (MILE-11: the preceding direct `operands[0] =` write was the
        // +3110 dead-const row's root cause — it swapped the operand
        // BEFORE set_operand could unregister the DynDeq's use of the
        // original weight const, so the const kept a stale use entry
        // forever, blocked the trivially-dead erasure, and the walk
        // carried 3082 arena-shell DynDeq uses into the band; found by
        // the ZEOLITE_DSIE_USE_CHECK use-list audit)
        rw.ctx.set_operand(op, 0, cast_out);
        Ok(true)
    }
}

pub struct ConvertDQRawDataTypeToQuantizedPass;

impl Pass for ConvertDQRawDataTypeToQuantizedPass {
    fn name(&self) -> &'static str {
        "IE.convert-dq-raw-data-type-to-quantized"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_dynamic_dequantize_raw_data_type_to_quantized.cpp:100-108"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // :100-108 safeRunOnFunc — collectOpsAndApplyPatterns
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertDQRawDataTypeToQuantized));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};

    fn ddq(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        input: crate::vpux::ir::ValueId,
    ) -> OpId {
        let out_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let op = crate::vpux::ir::create_op_at(
            ctx,
            DYNAMIC_DEQUANTIZE(),
            vec![input, input, input],
            vec![out_ty],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(block),
        );

        ctx.set_attr(
            op,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str("f16".into()),
        );
        op
    }

    #[test]
    fn inserts_identity_quantize_cast_on_raw_input() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // raw i4 input value (a block arg)
        let arg_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty.clone());
        let ddq_op = ddq(&mut ctx, blk, arg);
        let mut set = PatternSet::new();
        set.add(Box::new(ConvertDQRawDataTypeToQuantized));
        let mut rw = PatternRewriter::new(&mut ctx);
        let changed = ConvertDQRawDataTypeToQuantized
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap();
        assert!(changed);
        // the DynDeq input is now the QuantizeCast's result
        let new_input = ctx.op(ddq_op).operands[0];
        let def = ctx.value(new_input).def;
        let crate::vpux::ir::ValueDef::OpResult { op: cast, index } = def else {
            panic!("not an op result");
        };
        assert_eq!(index, 0);
        assert_eq!(ctx.op(cast).name, QUANTIZE_CAST());
        // identity quant: scale 1.0, zp 0, signed i4 storage [-8, 7]
        let cast_ty = ctx.value(new_input).ty.clone();
        assert!(cast_ty.is_quantized());
        assert_eq!(cast_ty.elem_type, ElemType::I4);
        match cast_ty.quant.as_deref().unwrap() {
            QuantizedType::Uniform {
                flags,
                scale,
                zero_point,
                storage_min,
                storage_max,
                expressed,
                ..
            } => {
                assert_eq!(*flags, QUANT_FLAG_SIGNED);
                assert_eq!(*scale, 1.0);
                assert_eq!(*zero_point, 0);
                assert_eq!(*storage_min, -8);
                assert_eq!(*storage_max, 7);
                assert_eq!(*expressed, ElemType::F16);
            }
            _ => panic!("wrong form"),
        }
        // a second application declines (the input is quantized now)
        let mut rw2 = PatternRewriter::new(&mut ctx);
        assert!(!ConvertDQRawDataTypeToQuantized
            .match_and_rewrite(ddq_op, &mut rw2)
            .unwrap());
    }

    #[test]
    fn declines_non_integer_raw_input() {
        // an f16 input (not a storage class): matchFailed — no rewrite
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let arg_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty);
        let ddq_op = ddq(&mut ctx, blk, arg);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!ConvertDQRawDataTypeToQuantized
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
    }
}
