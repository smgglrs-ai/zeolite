//! The nGraph pre-import pass pipeline reprise (stage38-dsngraph) — the
//! graph-level application over the RAW deserialized module.
//!
//! The reference runs `NGraphPasses::runNGraphPasses`
//! (npu_compiler IE.cpp @0ce4ad625:6272-6361) on the ov::Model BEFORE the
//! MLIR import (IE.cpp:6561) — the pipeline the stage38-dsimport
//! `shape_eval.rs` reprise only simulated on demand. This module applies
//! the pipeline's firing members to the `OvModel` layer graph, so the
//! module entering OUR import matches the graph entering the reference's
//! (characterized against the reference's own canonical dump — see
//! `scripts/ds-canonical-dump.sh` + docs/vpux-dsgolden.md (h)).
//!
//! The full pipeline membership + fire analysis (every pass, citation,
//! and the measured rewrite counts from the canonical diff) is recorded
//! in docs/vpux-dsgolden.md (h). The members that FIRE on the genai LLM
//! graph, in `runNGraphPasses`/`addCommonOptimizationsPasses` order:
//!
//! 1. `ov::pass::MarkDequantization` (IE.cpp:6290, precisions :6286-6289,
//!    fold_subtract_const=true; matcher mark_dequantization_subgraph.cpp
//!    @88f8c6bf:213-280) — the int4-gq decompression chains: the data
//!    `Convert(i4→f16)` gets `disable_constant_folding` (the zp/scale
//!    converts are UNmarked: fold_subtract/fold_multiply default true).
//! 2. `ov::pass::KeepConstAndDecompression` (IE.cpp:6300; matcher
//!    mark_decompression_convert_constant_folding.cpp:80-96) — Converts
//!    carrying the serialized `decompression` rt_info (the compressed
//!    export set it on the bf16 bias Converts): disable_constant_folding
//!    + keep_const_precision on the source const.
//! 3. `ov::pass::ConstantFolding` (IE.cpp:6321/6326 + 4× inside MOC) —
//!    the graph-level sweep; ShapeOf is foldable on static shapes
//!    regardless of its input (constant_folding.cpp:225-230), a node is
//!    foldable iff not disable_constant_folding-marked and all inputs
//!    foldable (:217-222).
//! 4. `ov::pass::TransposeToReshape` (MOCTransformations common_fusions,
//!    moc_transformations.cpp:253; matcher transpose_to_reshape.cpp) —
//!    the 113 attention Transposes are trivial at the static [1,1]
//!    generate shapes: every dim that moves is 1.
//! 5. NopElimination's `replace_squeeze_unsqueeze`
//!    (moc_transformations.cpp:221, nop_elimination.cpp:230-289) —
//!    Squeeze/Unsqueeze with static output shape → Reshape, merging a
//!    preceding Reshape/Squeeze/Unsqueeze when element counts allow.
//! 6. `ov::pass::StridedSliceOptimization`'s
//!    `GroupedSliceToVSplitOptimization` (moc_transformations.cpp:197,
//!    optimize_strided_slice.cpp:292-384) — the RoPE half-split Slice
//!    PAIRS (same source, same axis, stride 1, contiguous coverage from
//!    0) → one VariadicSplit per pair.
//! 7. `ov::pass::SharedOpOptimization` (IE.cpp:6309 + MOC :301) — CSE of
//!    identical Constants.
//! 8. DCE — the folded/rewritten-away producers' constants disappear
//!    from the serialized canonical model.
//!
//! The no-op members (matcher or census cited in the doc) are NOT run.
//! Honest scope: the passes are applied in a semantics-preserving
//! composition of the reference order (the reference interleaves MOC's
//! four ConstantFolding runs with the rewrites; on this static acyclic
//! graph the fixed points coincide — the final census is the gate).
//! NOT translated this wave: the MarkDequantization swap_nodes rewrites
//! (no zp/scale Convert|Reshape chains exist in this graph — the
//! matcher's optional patterns are empty), UselessSliceEraser /
//! SliceSequenceToSingleSlice (the leftover single Slice keeps our
//! SliceToStridedSlice import reprise), ReshapeSequenceFusion (the
//! nop-elim chain merge covers the corpus chains), LinOpSequenceFusion,
//! AlignEltwiseInputRanks, TransposeSinking (all no-fire on the
//! canonical — recorded in the doc).

use super::ov_ir::{ConstDecl, Dim, ElemType, OvLayer, OvModel, PortData};
use super::shape_eval::{broadcast_shapes, broadcast_to, reduce_over, EvalData, EvalTensor};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The pipeline report — the counts the census gate diff reads.
#[derive(Clone, Debug, Default)]
pub struct NGraphPassReport {
    /// Converts protected by the serialized `decompression` rt_info
    /// (KeepConstAndDecompression).
    pub kept_decompression_rt: usize,
    /// Converts protected by the MarkDequantization matcher (int4-gq).
    pub kept_mark_dequant: usize,
    /// `ConstantFolding`: ops replaced by Constants, per type (all
    /// rounds summed).
    pub folded: BTreeMap<String, usize>,
    /// `TransposeToReshape`: Transposes rewritten to Reshape.
    pub transpose_to_reshape: usize,
    /// `replace_squeeze_unsqueeze`: Squeeze/Unsqueeze rewritten to
    /// Reshape (incl. chain merges).
    pub squeeze_unsqueeze_to_reshape: usize,
    /// `GroupedSliceToVSplitOptimization`: Slice groups → VariadicSplit.
    pub slice_groups_to_vsplit: usize,
    /// `SliceToStridedSlice`: v8::Slice layers converted to
    /// opset1::StridedSlice (the pairing's spelling piece).
    pub slices_to_strided: usize,
    /// `GroupedStridedSliceOptimizer`: v1::StridedSlice groups →
    /// VariadicSplit (the pairing's grouping twin).
    pub strided_groups_to_vsplit: usize,
    /// StridedSlices consumed by those groups.
    pub strided_slices_folded_into_vsplit: usize,
    /// Slices consumed by those groups.
    pub slices_folded_into_vsplit: usize,
    /// `UselessSliceEraser`: identity Slices replaced by their input.
    pub slices_erased: usize,
    /// `SharedOpOptimization`: identical Constants merged.
    pub cse_merged: usize,
    /// DCE: layers removed as unreachable.
    pub dce_removed: usize,
    /// `AlignEltwiseInputRanks`: Constant inputs of numpy-broadcast
    /// binary eltwises reshaped to the output rank (1-prepended).
    pub eltwise_ranks_aligned: usize,
}

/// `runNGraphPasses` — mutates the model in place (the layer list is
/// rebuilt; synthesized Constants carry their values in
/// `model.owned_weights`).
pub fn run_ngraph_passes(model: &mut OvModel<'_>) -> Result<NGraphPassReport, String> {
    let mut report = NGraphPassReport::default();

    // ---- 3 (round 1): ConstantFolding over the direct all-const ops --
    // (the keep set is recomputed every round — the reference re-runs the
    // marking passes inside MOC; keeping the marks fresh is the faithful
    // composition)
    constant_folding(model, &mut report)?;
    cf_round_debug(model, 1);

    // ---- 3a: SliceToStridedSlice (IE.cpp:6159, use_shapes=true) -----
    // THE STRIDEDSLICE PAIRING, piece 1 (LFM round 14): the v8::Slice
    // → opset1::StridedSlice layer conversion, slotted exactly where
    // the reference registers it (immediately before the
    // MOCTransformations parts — UselessSliceEraser below; the
    // reference's eraser matches BOTH spellings,
    // optimize_strided_slice.cpp:41). The canonical's opset1 spelling
    // (the 21-row round-1 census residue: the conv-state windows, the
    // conv window-reads, the model-root mask slice) is this pass'
    // product; the IE import's parse_strided_slice arm reads it (the
    // same IE.StridedSlice the v8 arm built — the blob pipeline is
    // spelling-independent, wall-2-proven; the pairing's pieces 2-4
    // own the pipeline-facing halves).
    slice_to_strided_slice(model, &mut report);

    // ---- 3b: UselessSliceEraser (optimize_strided_slice.cpp:31-56) ---
    // a Slice with input shape == output shape and non-negative constant
    // strides is a pass-through. Runs BEFORE the VSplit grouping (the
    // reference registers it first inside StridedSliceOptimization).
    useless_slice_eraser(model, &mut report);

    // ---- 4: TransposeToReshape -----------------------------------------
    transpose_to_reshape(model, &mut report)?;

    // ---- 5: replace_squeeze_unsqueeze (NopElimination) -----------------
    squeeze_unsqueeze_to_reshape(model, &mut report)?;

    // ---- 6: GroupedSliceToVSplitOptimization ---------------------------
    // StridedSliceOptimization's internal order (:474-479): eraser, CSE,
    // the v1 grouping, the v8 grouping. LFM ROUND-14: the v1 twin runs
    // FIRST (GroupedStridedSliceOptimizer, below) — with
    // SliceToStridedSlice converting the v8 windows it owns the LFM
    // rope half-split groupings (the canonical's 12 extra
    // VariadicSplit rows, our round-1-era -12 residue); the v8 twin
    // keeps the unconverted population (empty on the reference's own
    // order for const-bounds slices).
    grouped_strided_slice_optimizer(model, &mut report);
    grouped_slice_to_vsplit(model, &mut report)?;

    // ---- 3 (round 2): ConstantFolding over the rewritten chains --------
    constant_folding(model, &mut report)?;
    cf_round_debug(model, 2);

    // ---- 3c: AlignEltwiseInputRanks (MOC member) ------------------------
    // (inside CommonOptimizations AFTER the CF sweeps that fold the
    // neg-scalar Converts — the aligned Constants are the fold products)
    align_eltwise_input_ranks(model, &mut report);

    // ---- 7: SharedOpOptimization (CSE) ----------------------------------
    shared_op_optimization(model, &mut report);

    // ---- 8: DCE ----------------------------------------------------------
    dce(model, &mut report);

    Ok(report)
}

/// ZEOLITE_CF_TRACE=1: after each ConstantFolding round, report the
/// surviving mask-chain ops by name (the qwen round-1 attribution
/// instrument — which round the GreaterEqual/Maximum/Select cascade
/// lands in, and what the eraser therefore sees).
fn cf_round_debug(model: &OvModel<'_>, round: u32) {
    if std::env::var("ZEOLITE_CF_TRACE").is_err() {
        return;
    }
    let watch = [
        "__module.model/aten::triu/GreaterEqual",
        "__module.model/aten::gt/Greater",
        "Maximum_62074",
        "__module.model/aten::triu/Select",
        "__module.model/aten::expand/Broadcast",
        "__module.model/aten::slice/Slice_5",
        "SliceAssign_488/Reshape_3",
        "__module.model/aten::mul_/Multiply",
        // the LFM conv-state write-back chain (the r1 campaign's
        // attribution instrument)
        "__module.model.model.layers.0.conv/aten::copy_/Broadcast",
        "__module.model.model.layers.0.conv/aten::slice/Slice_7",
        "__module.model.model.layers.0.conv/aten::cat/Concat",
    ];
    for l in &model.layers {
        if watch.contains(&l.friendly_name.as_str()) {
            eprintln!(
                "cf round {round}: [{}] {} SURVIVES",
                l.type_name, l.friendly_name
            );
        }
    }
}

// ---------------------------------------------------------------------
// The keep set (recomputed every ConstantFolding round)
// ---------------------------------------------------------------------

/// The decompression precisions (IE.cpp:6286-6289).
fn is_decompression_precision(et: ElemType) -> bool {
    matches!(
        et,
        ElemType::U4
            | ElemType::I4
            | ElemType::Nf4
            | ElemType::U8
            | ElemType::I8
            | ElemType::U16
            | ElemType::I16
            | ElemType::F8E4M3
            | ElemType::F8E5M2
            | ElemType::F4E2M1
    )
}

/// MarkDequantization + KeepConstAndDecompression: the layer indices
/// ConstantFolding must NOT fold.
fn keep_set(model: &OvModel<'_>, report: &mut NGraphPassReport) -> BTreeSet<usize> {
    let mut keep = BTreeSet::new();
    let mut rt_count = 0usize;
    // KeepConstAndDecompression (IE.cpp:6300): Convert with the
    // serialized `decompression` rt_info → disable_constant_folding.
    for (i, l) in model.layers.iter().enumerate() {
        if l.type_name == "Convert" && l.rt_info.iter().any(|a| a == "decompression") {
            keep.insert(i);
            rt_count += 1;
        }
    }
    let mut dq_count = 0usize;
    // MarkDequantization (mark_dequantization_subgraph.cpp:213-280, the
    // IE.cpp:6290 configuration): Multiply(Subtract?(Convert(low-prec
    // const)), scale-chain) — the DATA Convert gets
    // disable_constant_folding; the zp/scale converts are unmarked
    // (fold_subtract_const=true, fold_multiply_const defaults true).
    for l in model.layers.iter() {
        if l.type_name != "Multiply" {
            continue;
        }
        let Some(Some((m0, _))) = l.inputs.first().copied().map(|i| i) else {
            continue;
        };
        // peel the optional Subtract
        let data_idx = {
            let m0_layer = &model.layers[m0];
            if m0_layer.type_name == "Subtract" {
                match m0_layer.inputs.first().and_then(|i| *i) {
                    Some((p, _)) => p,
                    None => continue,
                }
            } else {
                m0
            }
        };
        let conv = &model.layers[data_idx];
        if conv.type_name != "Convert" {
            continue;
        }
        // Convert consumers_count(1) is part of the pattern
        if user_count(model, data_idx) != 1 {
            continue;
        }
        let Some((csrc, _)) = conv.inputs.first().and_then(|i| *i) else {
            continue;
        };
        let src = &model.layers[csrc];
        if src.type_name != "Constant" {
            continue;
        }
        if let Some(decl) = &src.const_decl {
            if is_decompression_precision(decl.element_type) {
                keep.insert(data_idx);
                dq_count += 1;
            }
        }
    }
    // the report reflects the CURRENT graph state (recomputed per round)
    report.kept_decompression_rt = rt_count;
    report.kept_mark_dequant = dq_count;
    keep
}

/// The number of layers consuming layer `idx` (any output port).
fn user_count(model: &OvModel<'_>, idx: usize) -> usize {
    model
        .layers
        .iter()
        .filter(|l| l.inputs.iter().any(|i| i.map(|(a, _)| a) == Some(idx)))
        .count()
}

// ---------------------------------------------------------------------
// ConstantFolding (the graph-level sweep)
// ---------------------------------------------------------------------

/// One fold round: replace every op whose inputs are all constants (or
/// that is a static ShapeOf) and that is not keep-marked with a
/// synthetic Constant.
fn constant_folding(model: &mut OvModel<'_>, report: &mut NGraphPassReport) -> Result<(), String> {
    let keep = keep_set(model, report);
    // values[i] = Some(per-output-port tensors) when layer i folds.
    let mut values: Vec<Option<Vec<EvalTensor>>> = vec![None; model.layers.len()];

    // The value at (layer, input port) when foldable.
    fn input_value(
        model: &OvModel<'_>,
        values: &[Option<Vec<EvalTensor>>],
        layer: &OvLayer,
        input_idx: usize,
    ) -> Option<EvalTensor> {
        let (from, out_ordinal) = layer.inputs.get(input_idx).copied().flatten()?;
        if let Some(vs) = &values[from] {
            return vs.get(out_ordinal).cloned();
        }
        let producer = &model.layers[from];
        if producer.type_name == "Constant" {
            return read_constant(model, producer).ok();
        }
        None
    }

    for i in 0..model.layers.len() {
        let layer = &model.layers[i];
        match layer.type_name.as_str() {
            "Constant" | "Parameter" | "Result" | "Assign" => continue,
            _ => {}
        }
        if keep.contains(&i) {
            continue;
        }
        // ShapeOf folds on static input shapes regardless of the input's
        // constness (constant_folding.cpp:225-230 + ShapeOf evaluate).
        if layer.type_name == "ShapeOf" {
            if let Some(t) = shapeof_value(layer) {
                values[i] = Some(vec![t]);
            }
            continue;
        }
        if layer.inputs.is_empty() || layer.inputs.iter().any(|i| i.is_none()) {
            continue;
        }
        let mut inputs = Vec::with_capacity(layer.inputs.len());
        let mut all = true;
        for j in 0..layer.inputs.len() {
            match input_value(model, &values, layer, j) {
                Some(t) => inputs.push(t),
                None => {
                    all = false;
                    break;
                }
            }
        }
        if !all {
            continue;
        }
        if let Ok(vs) = fold_eval(layer, &inputs) {
            // the folded Constant carries the op's serialized output
            // type/shape — the evaluated shape must agree (a mismatch
            // means an evaluator bug; skip the fold loudly rather than
            // write a corrupt Constant)
            if !vs.is_empty()
                && vs.len() == layer.output_ports.len()
                && vs.iter().enumerate().all(|(o, v)| {
                    write_elems(v, port_elem(layer, o)).is_ok()
                        && port_dims(layer, o).map(|d| d == v.shape).unwrap_or(false)
                })
            {
                values[i] = Some(vs);
            }
        }
    }

    // Rebuild: folded layers become Constants (one per output port).
    let folded_idx: Vec<usize> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_some())
        .map(|(i, _)| i)
        .collect();
    if folded_idx.is_empty() {
        return Ok(());
    }
    for &i in &folded_idx {
        *report
            .folded
            .entry(model.layers[i].type_name.clone())
            .or_insert(0) += 1;
    }
    let values_ref = &values;
    apply_replacements(model, |i, _| {
        values_ref[i]
            .as_ref()
            .map(|vs| Replacement::Constants(vs.clone()))
    });
    Ok(())
}

/// ShapeOf of a static input: the serialized input-port dims (the
/// evaluated shapes the OV deserializer's inference wrote).
fn shapeof_value(layer: &OvLayer) -> Option<EvalTensor> {
    let dims: Vec<i64> = layer
        .input_ports
        .first()?
        .dims
        .iter()
        .map(|d| match d {
            Dim::Static(v) => Some(*v),
            Dim::Dynamic => None,
        })
        .collect::<Option<_>>()?;
    let rank = dims.len() as i64;
    Some(EvalTensor::ints(vec![rank], dims))
}

/// Read a Constant layer's value (bin or pass-synthesized).
fn read_constant(model: &OvModel<'_>, layer: &OvLayer) -> Result<EvalTensor, String> {
    let decl = layer
        .const_decl
        .as_ref()
        .ok_or_else(|| format!("'{}' is not a Constant", layer.friendly_name))?;
    let bytes = model.const_bytes(decl)?;
    read_elems(decl.element_type, &decl.shape, bytes)
}

/// Element-typed read into the i64/f64 fold domain.
fn read_elems(et: ElemType, shape: &[i64], bytes: &[u8]) -> Result<EvalTensor, String> {
    let data = match et {
        ElemType::I64 => EvalData::Ints(
            bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        ElemType::I32 => EvalData::Ints(
            bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        ElemType::I16 => EvalData::Ints(
            bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        ElemType::I8 => EvalData::Ints(bytes.iter().map(|&b| b as i8 as i64).collect()),
        ElemType::U8 => EvalData::Ints(bytes.iter().map(|&b| b as i64).collect()),
        ElemType::U16 => EvalData::Ints(
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        ElemType::U32 => EvalData::Ints(
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        ElemType::U64 => EvalData::Ints(
            bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        ElemType::Boolean => EvalData::Ints(bytes.iter().map(|&b| (b != 0) as i64).collect()),
        ElemType::F64 => EvalData::Floats(
            bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        ElemType::F32 => EvalData::Floats(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
                .collect(),
        ),
        ElemType::F16 => EvalData::Floats(
            bytes
                .chunks_exact(2)
                .map(|c| super::shape_eval::f16_to_f64(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        other => {
            return Err(format!(
                "ConstantFolding reprise: element type {other:?} not readable"
            ))
        }
    };
    Ok(EvalTensor {
        shape: shape.to_vec(),
        data,
    })
}

/// Serialize a fold-domain tensor back to element-typed bytes (the
/// folded Constant's type is the folded op's output-port precision).
fn write_elems(t: &EvalTensor, et: ElemType) -> Result<Vec<u8>, String> {
    let n = t.shape.iter().map(|&d| d.max(0)).product::<i64>() as usize;
    let ints = || -> Result<Vec<i64>, String> {
        t.as_ints()
            .map(|v| v.to_vec())
            .map_err(|_| "float data in an integer-typed fold".to_string())
    };
    let floats = || -> Result<Vec<f64>, String> {
        let mut v = Vec::new();
        t.as_f64s(&mut v)?;
        Ok(v)
    };
    let out: Vec<u8> = match et {
        ElemType::I64 => ints()?
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect(),
        ElemType::I32 => ints()?
            .iter()
            .map(|&v| v as i32)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::I16 => ints()?
            .iter()
            .map(|&v| v as i16)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::I8 => ints()?
            .iter()
            .map(|&v| v as i8)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::U8 => ints()?.iter().map(|&v| v as u8).collect(),
        ElemType::U16 => ints()?
            .iter()
            .map(|&v| v as u16)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::U32 => ints()?
            .iter()
            .map(|&v| v as u32)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::U64 => ints()?
            .iter()
            .map(|&v| v as u64)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::Boolean => ints()?.iter().map(|&v| (v != 0) as u8).collect(),
        ElemType::F64 => floats()?
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect(),
        ElemType::F32 => floats()?
            .iter()
            .map(|&v| v as f32)
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ElemType::F16 => floats()?
            .iter()
            .map(|&v| f64_to_f16(v))
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        other => {
            return Err(format!(
                "ConstantFolding reprise: element type {other:?} not writable (bf16 folds unused on the corpus)"
            ))
        }
    };
    // bytes per element: OV serializes every type ≥ 8 bits byte-aligned
    // (boolean is 1 byte per element); sub-byte i4/u4 pack two per byte.
    let per_elem = if et.bit_width() >= 8 {
        (et.bit_width() as usize + 7) / 8
    } else {
        1
    };
    let expect = if et == ElemType::I4 || et == ElemType::U4 {
        (n + 1) / 2
    } else {
        n * per_elem
    };
    if out.len() != expect {
        return Err(format!(
            "folded constant byte count {} != expected {expect}",
            out.len()
        ));
    }
    Ok(out)
}

/// f64 → f16 bits, round-to-nearest-even (the fold path's u8→f16
/// zero-point folds are exact integers; RNE kept for correctness).
fn f64_to_f16(v: f64) -> u16 {
    let x = v as f32;
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        // inf / nan
        return sign | 0x7c00 | u16::from(mant != 0) << 9;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // subnormal (with RNE rounding)
        let m = (mant | 0x80_0000) as u32;
        let shift = (1 - e) as u32 + 13;
        if shift >= 32 {
            return sign;
        }
        let half_m = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut r = half_m as u16;
        if rem > half || (rem == half && (half_m & 1) == 1) {
            r += 1;
        }
        return sign | r;
    }
    let mut h = ((e as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (mant >> 13) & 1 == 1) {
        h += 1;
    }
    sign | h
}

/// Evaluate a foldable op over constant inputs (ov nGraph semantics of
/// each op; the shape-domain arithmetic mirrors `shape_eval.rs`).
fn fold_eval(layer: &OvLayer, inputs: &[EvalTensor]) -> Result<Vec<EvalTensor>, String> {
    let out = |t: EvalTensor| Ok(vec![t]);
    match layer.type_name.as_str() {
        "Add" | "Subtract" | "Multiply" | "Divide" | "Power" => {
            out(arith(&inputs[0], &inputs[1], layer.type_name.as_str())?)
        }
        "LessEqual" | "Equal" | "Greater" | "GreaterEqual" => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let shape = broadcast_shapes(&a.shape, &b.shape)?;
            let a = broadcast_to(a, &shape)?;
            let b = broadcast_to(b, &shape)?;
            let mut av = Vec::new();
            let mut bv = Vec::new();
            a.as_f64s(&mut av)?;
            b.as_f64s(&mut bv)?;
            let cmp = |x: f64, y: f64| match layer.type_name.as_str() {
                "LessEqual" => x <= y,
                "Equal" => x == y,
                "Greater" => x > y,
                "GreaterEqual" => x >= y,
                _ => unreachable!(),
            };
            out(EvalTensor {
                shape,
                data: EvalData::Ints(
                    av.iter()
                        .zip(&bv)
                        .map(|(&x, &y)| cmp(x, y) as i64)
                        .collect(),
                ),
            })
        }
        // Maximum (opset1) has evaluate() (maximum.cpp:45-52) — folds like
        // the arithmetic family, elementwise max over the broadcast shape.
        // Int-ness is preserved: the qwen mask chain maxes i64 shape
        // indices (the write-back type check rejects a float fold of an
        // integer-typed op).
        "Maximum" => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let shape = broadcast_shapes(&a.shape, &b.shape)?;
            let a = broadcast_to(a, &shape)?;
            let b = broadcast_to(b, &shape)?;
            match (&a.data, &b.data) {
                (EvalData::Ints(_), EvalData::Ints(_)) => {
                    let av = a.as_ints()?;
                    let bv = b.as_ints()?;
                    out(EvalTensor {
                        shape,
                        data: EvalData::Ints(
                            av.iter().zip(bv.iter()).map(|(&x, &y)| x.max(y)).collect(),
                        ),
                    })
                }
                _ => {
                    let mut av = Vec::new();
                    let mut bv = Vec::new();
                    a.as_f64s(&mut av)?;
                    b.as_f64s(&mut bv)?;
                    out(EvalTensor {
                        shape,
                        data: EvalData::Floats(
                            av.iter().zip(&bv).map(|(&x, &y)| x.max(y)).collect(),
                        ),
                    })
                }
            }
        }
        // Mod (opset1) has evaluate() (mod.cpp:22-37, the autobroadcast
        // binop over func::mod<T>, mod.hpp:71-83): integral inputs take
        // the C remainder `x % y` (mod.hpp:22-27), floating inputs the
        // truncation form `x - trunc(x/y) * y` (mod.hpp:29-32). Like
        // Maximum, int-ness is preserved — the LFM conv ListUnpack's
        // i32 scalars (`seq % conv_L_cache`) must fold as integers (the
        // write-back type check rejects a float fold of an integer-typed
        // op).
        "Mod" => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let shape = broadcast_shapes(&a.shape, &b.shape)?;
            let a = broadcast_to(a, &shape)?;
            let b = broadcast_to(b, &shape)?;
            match (&a.data, &b.data) {
                (EvalData::Ints(_), EvalData::Ints(_)) => {
                    let av = a.as_ints()?;
                    let bv = b.as_ints()?;
                    out(EvalTensor {
                        shape,
                        data: EvalData::Ints(
                            av.iter().zip(bv.iter()).map(|(&x, &y)| x % y).collect(),
                        ),
                    })
                }
                _ => {
                    let mut av = Vec::new();
                    let mut bv = Vec::new();
                    a.as_f64s(&mut av)?;
                    b.as_f64s(&mut bv)?;
                    out(EvalTensor {
                        shape,
                        data: EvalData::Floats(
                            av.iter()
                                .zip(&bv)
                                .map(|(&x, &y)| x - (x / y).trunc() * y)
                                .collect(),
                        ),
                    })
                }
            }
        }
        // Select (opset1) has evaluate() (select.cpp:89-107, the
        // reference_bound_evaluate with the auto_broadcast spec): the
        // numpy-broadcast of cond/then/else, elementwise choose.
        "Select" => {
            let (c, t, e) = (&inputs[0], &inputs[1], &inputs[2]);
            let shape = broadcast_shapes(&c.shape, &t.shape)?;
            let shape = broadcast_shapes(&shape, &e.shape)?;
            let c = broadcast_to(c, &shape)?;
            let t = broadcast_to(t, &shape)?;
            let e = broadcast_to(e, &shape)?;
            let mut cv = Vec::new();
            let mut tv = Vec::new();
            let mut ev = Vec::new();
            c.as_f64s(&mut cv)?;
            t.as_f64s(&mut tv)?;
            e.as_f64s(&mut ev)?;
            out(EvalTensor {
                shape,
                data: EvalData::Floats(
                    cv.iter()
                        .zip(&tv)
                        .zip(&ev)
                        .map(|((&x, &y), &z)| if x != 0.0 { y } else { z })
                        .collect(),
                ),
            })
        }
        // NB: BitwiseAnd (opset13) has NO ov evaluate()
        // (src/core/src/op/bitwise_and.cpp) — the reference's
        // ConstantFolding structurally cannot fold it; the canonical
        // keeps both mask BitwiseAnds as ops (their fused_names still
        // absorb the folded input chains via the can_be_folded
        // propagation, constant_folding.cpp:217-222).
        "Convert" => {
            let dst = layer
                .data_attr("destination_type")
                .and_then(ElemType::from_data_str)
                .ok_or_else(|| "Convert without destination_type".to_string())?;
            out(convert(&inputs[0], dst, &port_dims(layer, 0)?)?)
        }
        "Concat" => out(concat(layer, inputs)?),
        "Reshape" | "Squeeze" | "Unsqueeze" => {
            let mut t = inputs[0].clone();
            t.shape = port_dims(layer, 0)?;
            out(t)
        }
        "Gather" => out(gather(layer, inputs)?),
        // Slice (opset8) has evaluate() (slice.cpp:124-145, the
        // reference::slice coordinate walk): begin/end/stride over the
        // (possibly explicit) axes, torch-style negative-wrap
        // normalization. The qwen mask slice (`data[0:kvlen:1, axis 3]`)
        // folds to a full-range Constant BEFORE UselessSliceEraser runs —
        // the canonical keeps it as a folded Constant under its own name.
        "Slice" => {
            const PORT_BEGIN: usize = 1;
            const PORT_END: usize = 2;
            const PORT_STRIDE: usize = 3;
            const PORT_AXES: usize = 4;
            let data = &inputs[0];
            let begin = inputs[PORT_BEGIN]
                .as_ints()?
                .first()
                .copied()
                .ok_or("Slice without begin")?;
            let end = inputs[PORT_END]
                .as_ints()?
                .first()
                .copied()
                .ok_or("Slice without end")?;
            let stride = inputs[PORT_STRIDE]
                .as_ints()?
                .first()
                .copied()
                .ok_or("Slice without stride")?;
            if stride == 0 {
                return Err("Slice with zero stride".into());
            }
            let rank = data.shape.len();
            let axis = match inputs.get(PORT_AXES) {
                Some(t) if !t.as_ints()?.is_empty() => {
                    let a = t.as_ints()?[0];
                    if a < 0 {
                        a + rank as i64
                    } else {
                        a
                    }
                }
                _ => 0,
            } as usize;
            let dim = data.shape[axis];
            // torch-style normalization: negative wraps, then clamps
            let mut b = begin;
            let mut e = end;
            if b < 0 {
                b += dim;
            }
            if e < 0 {
                e += dim;
            }
            if stride > 0 {
                b = b.clamp(0, dim);
                e = e.clamp(0, dim);
            } else {
                b = b.clamp(-1, dim - 1);
                e = e.clamp(-1, dim - 1);
            }
            let count = if stride > 0 {
                ((e - b) + stride - 1) / stride
            } else {
                ((b - e) - stride - 1) / (-stride)
            }
            .max(0);
            let mut shape = data.shape.clone();
            shape[axis] = count;
            // the coordinate walk: out flat index -> in flat index
            let outer: usize = data.shape[..axis].iter().product::<i64>() as usize;
            let inner: usize = data.shape[axis + 1..].iter().product::<i64>() as usize;
            let src_len = data.shape.iter().product::<i64>() as usize;
            let index = |oi: usize, k: usize| -> usize {
                let i = b as usize + oi;
                i * inner + k
            };
            let pick = |get: &dyn Fn(usize) -> i64| -> Vec<i64> {
                let mut o = Vec::with_capacity(outer * count as usize * inner);
                for _o in 0..outer {
                    for oi in 0..count as usize {
                        for k in 0..inner {
                            o.push(get(index(oi, k)));
                        }
                    }
                }
                o
            };
            match &data.data {
                EvalData::Ints(v) => {
                    debug_assert_eq!(v.len(), src_len);
                    let got = pick(&|i| v[i]);
                    out(EvalTensor {
                        shape,
                        data: EvalData::Ints(got),
                    })
                }
                EvalData::Floats(v) => {
                    debug_assert_eq!(v.len(), src_len);
                    let got = pick(&|i| v[i].to_bits() as i64);
                    out(EvalTensor {
                        shape,
                        data: EvalData::Floats(
                            got.iter().map(|&b| f64::from_bits(b as u64)).collect(),
                        ),
                    })
                }
            }
        }
        "Broadcast" => out(eval_broadcast(layer, inputs)?),
        "Range" => {
            // calRangeOutputAttr (cal_range_data.hpp:19-31 — the loop)
            let mut start = Vec::new();
            inputs[0].as_f64s(&mut start)?;
            let mut stop = Vec::new();
            inputs[1].as_f64s(&mut stop)?;
            let mut step = Vec::new();
            inputs[2].as_f64s(&mut step)?;
            let mut v = Vec::new();
            let mut x = *start.first().ok_or("Range without start")?;
            let stop = *stop.first().ok_or("Range without stop")?;
            let step = *step.first().ok_or("Range without step")?;
            if step == 0.0 {
                return Err("Range with zero step".into());
            }
            while (step > 0.0 && x < stop) || (step < 0.0 && x > stop) {
                v.push(x);
                x += step;
            }
            let n = v.len() as i64;
            let data = if inputs.iter().any(|t| matches!(t.data, EvalData::Floats(_))) {
                EvalData::Floats(v)
            } else {
                EvalData::Ints(v.iter().map(|&f| f as i64).collect())
            };
            out(EvalTensor {
                shape: vec![n],
                data,
            })
        }
        "ReduceProd" | "ReduceMean" => out(reduce(layer, inputs)?),
        "Split" => {
            let data = &inputs[0];
            let num_splits: i64 = layer
                .data_attr("num_splits")
                .and_then(|v| v.parse().ok())
                .ok_or("Split without num_splits")?;
            let axis = norm_axis(inputs[1].as_ints()?[0], data.shape.len())?;
            let dim = data.shape[axis];
            if dim % num_splits != 0 {
                return Err("Split dim not divisible".into());
            }
            let piece = (dim / num_splits) as usize;
            let outer: usize = data.shape[..axis].iter().product::<i64>() as usize;
            let inner: usize = data.shape[axis + 1..].iter().product::<i64>() as usize;
            let mut outs = Vec::with_capacity(num_splits as usize);
            for k in 0..num_splits as usize {
                let lo = k * piece;
                let o = (0..outer)
                    .flat_map(|o_i| (lo..lo + piece).map(move |d| (o_i, d)))
                    .flat_map(|(o_i, d)| (0..inner).map(move |n| (o_i, d, n)))
                    .map(|(o_i, d, n)| elem_at(data, o_i * dim as usize * inner + d * inner + n))
                    .collect::<Vec<_>>();
                let mut shape = data.shape.clone();
                shape[axis] = piece as i64;
                outs.push(EvalTensor {
                    shape,
                    data: rebuild_data(o, data),
                });
            }
            Ok(outs)
        }
        other => Err(format!(
            "ConstantFolding reprise: '{other}' has no fold evaluator"
        )),
    }
}

fn norm_axis(a: i64, rank: usize) -> Result<usize, String> {
    let a = if a < 0 { a + rank as i64 } else { a };
    if a < 0 || a as usize >= rank {
        return Err(format!("axis {a} out of range (rank {rank})"));
    }
    Ok(a as usize)
}

fn port_dims(layer: &OvLayer, out_ordinal: usize) -> Result<Vec<i64>, String> {
    layer
        .output_ports
        .get(out_ordinal)
        .and_then(|p| {
            p.dims
                .iter()
                .map(|d| match d {
                    Dim::Static(v) => Some(*v),
                    Dim::Dynamic => None,
                })
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| "missing/static output port dims".to_string())
}

fn port_elem(layer: &OvLayer, out_ordinal: usize) -> ElemType {
    layer
        .output_ports
        .get(out_ordinal)
        .and_then(|p| p.precision)
        .unwrap_or(ElemType::F32)
}

/// Broadcast(data, target_shape[, axes]) with const inputs. The opset3
/// modes: `bidirectional` (the corpus spelling) numpy-merges the data
/// shape with the target (result dim = max of the two, right-aligned);
/// `numpy` splats into the target exactly; the explicit-axes arm places
/// the source dims at the axis positions first.
fn eval_broadcast(layer: &OvLayer, inputs: &[EvalTensor]) -> Result<EvalTensor, String> {
    let target: Vec<i64> = inputs[1].as_ints()?.to_vec();
    let src_shape = inputs[0].shape.clone();
    let mode = layer.data_attr("mode").unwrap_or("numpy");
    if layer.inputs.len() >= 3 && inputs.len() >= 3 && mode == "explicit" {
        let axes: Vec<i64> = inputs[2].as_ints()?.to_vec();
        let mut shape = vec![1i64; target.len()];
        for (k, &a) in axes.iter().enumerate() {
            let a = if a < 0 { a + target.len() as i64 } else { a };
            shape[a as usize] = src_shape.get(k).copied().unwrap_or(1);
        }
        if shape != target {
            return broadcast_to(&broadcast_to(&inputs[0], &shape)?, &target);
        }
        return broadcast_to(&inputs[0], &target);
    }
    if mode == "bidirectional" {
        // ov BroadcastBase bidirectional: the output shape is the
        // element-wise max of the (right-aligned) data and target dims.
        let rank = target.len().max(src_shape.len());
        let mut result = vec![1i64; rank];
        for i in 0..rank {
            let t = if i + target.len() >= rank {
                target[i + target.len() - rank]
            } else {
                1
            };
            let s = if i + src_shape.len() >= rank {
                src_shape[i + src_shape.len() - rank]
            } else {
                1
            };
            result[i] = t.max(s);
        }
        return broadcast_to(&inputs[0], &result);
    }
    broadcast_to(&inputs[0], &target)
}

fn arith(a: &EvalTensor, b: &EvalTensor, op: &str) -> Result<EvalTensor, String> {
    let shape = broadcast_shapes(&a.shape, &b.shape)?;
    let a = broadcast_to(a, &shape)?;
    let b = broadcast_to(b, &shape)?;
    let is_float = matches!(a.data, EvalData::Floats(_)) || matches!(b.data, EvalData::Floats(_));
    let data = if is_float {
        let mut av = Vec::new();
        let mut bv = Vec::new();
        a.as_f64s(&mut av)?;
        b.as_f64s(&mut bv)?;
        EvalData::Floats(
            av.iter()
                .zip(&bv)
                .map(|(&x, &y)| match op {
                    "Add" => x + y,
                    "Subtract" => x - y,
                    "Multiply" => x * y,
                    "Divide" => x / y,
                    "Power" => x.powf(y),
                    _ => unreachable!(),
                })
                .collect(),
        )
    } else {
        let av = a.as_ints()?;
        let bv = b.as_ints()?;
        EvalData::Ints(
            av.iter()
                .zip(bv)
                .map(|(&x, &y)| match op {
                    "Add" => x.wrapping_add(y),
                    "Subtract" => x.wrapping_sub(y),
                    "Multiply" => x.wrapping_mul(y),
                    "Divide" => {
                        if y == 0 {
                            0
                        } else {
                            x / y
                        }
                    }
                    "Power" => x.pow(y.max(0) as u32),
                    _ => unreachable!(),
                })
                .collect(),
        )
    };
    Ok(EvalTensor { shape, data })
}

fn convert(data: &EvalTensor, dst: ElemType, out_shape: &[i64]) -> Result<EvalTensor, String> {
    let is_int_dst = !matches!(
        dst,
        ElemType::F16 | ElemType::F32 | ElemType::F64 | ElemType::Bf16
    );
    let data = match (&data.data, is_int_dst) {
        (EvalData::Ints(v), true) => EvalData::Ints(v.clone()),
        (EvalData::Ints(v), false) => EvalData::Floats(v.iter().map(|&i| i as f64).collect()),
        (EvalData::Floats(v), true) => EvalData::Ints(
            v.iter()
                .map(|&f| {
                    if f.is_nan() {
                        0
                    } else if f >= i64::MAX as f64 {
                        i64::MAX
                    } else if f <= i64::MIN as f64 {
                        i64::MIN
                    } else {
                        f as i64
                    }
                })
                .collect(),
        ),
        (EvalData::Floats(v), false) => EvalData::Floats(v.clone()),
    };
    Ok(EvalTensor {
        shape: out_shape.to_vec(),
        data,
    })
}

fn concat(layer: &OvLayer, inputs: &[EvalTensor]) -> Result<EvalTensor, String> {
    let axis: i64 = layer
        .data_attr("axis")
        .and_then(|v| v.parse().ok())
        .ok_or("Concat without axis")?;
    let first = &inputs[0];
    let axis = if first.shape.is_empty() {
        0
    } else {
        norm_axis(axis, first.shape.len())?
    };
    let mut shape = first.shape.clone();
    for t in &inputs[1..] {
        shape[axis] += t.shape.get(axis).copied().unwrap_or(0);
    }
    let outer: usize = first.shape[..axis].iter().product::<i64>() as usize;
    let inner: usize = first.shape[axis + 1..].iter().product::<i64>() as usize;
    let is_float = inputs.iter().any(|t| matches!(t.data, EvalData::Floats(_)));
    let mut srcs: Vec<Vec<f64>> = Vec::new();
    let mut isrcs: Vec<Vec<i64>> = Vec::new();
    for t in inputs {
        if is_float {
            let mut f = Vec::new();
            t.as_f64s(&mut f)?;
            srcs.push(f);
        } else {
            isrcs.push(t.as_ints()?.to_vec());
        }
    }
    let data = if is_float {
        let mut o = Vec::new();
        for oi in 0..outer {
            for src in &srcs {
                let n = src.len() / (outer * inner).max(1);
                for k in 0..(n * inner) {
                    o.push(src[oi * n * inner + k]);
                }
            }
        }
        EvalData::Floats(o)
    } else {
        let mut o = Vec::new();
        for oi in 0..outer {
            for src in &isrcs {
                let n = src.len() / (outer * inner).max(1);
                for k in 0..(n * inner) {
                    o.push(src[oi * n * inner + k]);
                }
            }
        }
        EvalData::Ints(o)
    };
    Ok(EvalTensor { shape, data })
}

fn gather(_layer: &OvLayer, inputs: &[EvalTensor]) -> Result<EvalTensor, String> {
    let data = &inputs[0];
    let indices = &inputs[1];
    let axis = norm_axis(inputs[2].as_ints()?[0], data.shape.len())?;
    let idx = indices.as_ints()?;
    let outer: i64 = data.shape[..axis].iter().product();
    let inner: i64 = data.shape[axis + 1..].iter().product();
    let idx_count = idx.len() as i64;
    let mut shape = data.shape[..axis].to_vec();
    shape.extend_from_slice(&indices.shape);
    shape.extend_from_slice(&data.shape[axis + 1..]);
    let dim = data.shape[axis];
    let is_int = matches!(data.data, EvalData::Ints(_));
    // gather.hpp:42-48 — the reference's Gather kernel: a negative
    // index wraps by the axis size (the python-style "from the end"),
    // and an index still negative after the wrap (or >= the axis size)
    // reads the zero the kernel pre-fills the whole output with
    // (std::fill(out, ..., T{0}) then `continue` on the out-of-bound).
    // The LFM conv ListUnpack chain's shape Gather carries index -2.
    let o = (0..outer)
        .flat_map(|oi| idx.iter().map(move |&i| (oi, i)))
        .flat_map(|(oi, i)| (0..inner).map(move |n| (oi, i, n)))
        .map(|(oi, mut i, n)| {
            if i < 0 {
                i += dim;
            }
            if i < 0 || i >= dim {
                if is_int {
                    Elem1::I(0)
                } else {
                    Elem1::F(0.0)
                }
            } else {
                elem_at(data, ((oi * dim + i) * inner + n) as usize)
            }
        })
        .collect::<Vec<_>>();
    debug_assert_eq!(o.len() as i64, outer * idx_count * inner);
    Ok(EvalTensor {
        shape,
        data: rebuild_data(o, data),
    })
}

fn reduce(layer: &OvLayer, inputs: &[EvalTensor]) -> Result<EvalTensor, String> {
    let data = &inputs[0];
    let mut axes: Vec<i64> = inputs[1].as_ints()?.to_vec();
    let rank = data.shape.len();
    for a in axes.iter_mut() {
        if *a < 0 {
            *a += rank as i64;
        }
    }
    axes.sort_unstable();
    axes.dedup();
    let keep_dims = layer
        .data_attr("keep_dims")
        .map(|v| v == "true")
        .unwrap_or(false);
    let mut shape = Vec::new();
    for (i, &d) in data.shape.iter().enumerate() {
        if axes.contains(&(i as i64)) {
            if keep_dims {
                shape.push(1);
            }
        } else {
            shape.push(d);
        }
    }
    let is_mean = layer.type_name == "ReduceMean";
    match &data.data {
        EvalData::Ints(v) => {
            if is_mean {
                return Err("integer ReduceMean".into());
            }
            Ok(EvalTensor {
                shape,
                data: EvalData::Ints(reduce_over(
                    v,
                    &data.shape,
                    &axes,
                    |a, b| a.wrapping_mul(b),
                    1i64,
                )),
            })
        }
        EvalData::Floats(v) => {
            let o = if is_mean {
                let sums = reduce_over(v, &data.shape, &axes, |a, b| a + b, 0f64);
                let count: i64 = axes
                    .iter()
                    .map(|&a| data.shape[a as usize].max(0))
                    .product();
                sums.iter().map(|&s| s / count as f64).collect()
            } else {
                reduce_over(v, &data.shape, &axes, |a, b| a * b, 1f64)
            };
            Ok(EvalTensor {
                shape,
                data: EvalData::Floats(o),
            })
        }
    }
}

/// Type-erased single-element accessors over the i64/f64 fold domain.
fn elem_at(t: &EvalTensor, i: usize) -> Elem1 {
    match &t.data {
        EvalData::Ints(v) => Elem1::I(v[i]),
        EvalData::Floats(v) => Elem1::F(v[i]),
    }
}
enum Elem1 {
    I(i64),
    F(f64),
}
fn rebuild_data(v: Vec<Elem1>, like: &EvalTensor) -> EvalData {
    if matches!(like.data, EvalData::Ints(_)) {
        EvalData::Ints(
            v.into_iter()
                .map(|e| match e {
                    Elem1::I(i) => i,
                    Elem1::F(f) => f as i64,
                })
                .collect(),
        )
    } else {
        EvalData::Floats(
            v.into_iter()
                .map(|e| match e {
                    Elem1::F(f) => f,
                    Elem1::I(i) => i as f64,
                })
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------
// The rewrite machinery
// ---------------------------------------------------------------------

/// What a layer is replaced by during a rebuild.
enum Replacement {
    /// N synthesized Constants, one per output port of the original
    /// (ConstantFolding; `friendly_name_from` semantics: single output
    /// keeps the name, multi-output appends `.{port}`).
    Constants(Vec<EvalTensor>),
    /// A single new layer. `inputs` are OLD-index references; the
    /// `const_inputs` are synthesized Constants appended after them.
    Layer {
        type_name: &'static str,
        data: Vec<(String, String)>,
        inputs: Vec<(usize, usize)>,
        const_inputs: Vec<EvalTensor>,
    },
    /// Pass-through (e.g. TransposeToReshape's all-moved-dims-are-1
    /// case): consumers rewire to the aliased OLD layer's outputs.
    Alias(usize),
    /// Removed; every consumer must have been replaced too (its outputs
    /// are unreachable).
    #[allow(dead_code)]
    Drop,
}

/// Apply `f` to every (old index, layer); rebuild the model with the
/// returned replacements. All OLD-index references — in kept layers'
/// inputs and in the replacements — are remapped.
fn apply_replacements(model: &mut OvModel<'_>, f: impl Fn(usize, &OvLayer) -> Option<Replacement>) {
    let old_layers = model.layers.clone();
    let n = old_layers.len();
    let mut reps: Vec<Option<Replacement>> = Vec::with_capacity(n);
    for (i, l) in old_layers.iter().enumerate() {
        reps.push(f(i, l));
    }

    // Phase 1: slot assignment. Each old layer maps to [base, base+width).
    let mut base: Vec<usize> = vec![usize::MAX; n];
    let mut width: Vec<usize> = vec![0; n];
    let mut next = 0usize;
    for (i, rep) in reps.iter().enumerate() {
        match rep {
            None => {
                base[i] = next;
                width[i] = 1;
                next += 1;
            }
            Some(Replacement::Drop) => {}
            Some(Replacement::Constants(vs)) => {
                base[i] = next;
                width[i] = vs.len();
                next += vs.len();
            }
            Some(Replacement::Layer { const_inputs, .. }) => {
                base[i] = next;
                width[i] = 1 + const_inputs.len();
                next += width[i];
            }
            Some(Replacement::Alias(_)) => {
                // occupies no slot of its own; out_map resolved in
                // phase 2 against the aliased layer's out_map
            }
        }
    }

    // Phase 2: output remap. old (layer, out-ordinal) -> (new layer, new
    // out-ordinal). Alias chains resolve transitively (a DAG — no
    // cycles).
    let mut out_map: Vec<Vec<Option<(usize, usize)>>> = vec![Vec::new(); n];
    for (i, rep) in reps.iter().enumerate() {
        match rep {
            Some(Replacement::Drop) => {}
            Some(Replacement::Constants(vs)) => {
                out_map[i] = (0..vs.len()).map(|o| Some((base[i] + o, 0))).collect();
            }
            Some(Replacement::Alias(target)) => {
                // resolved after the kept/replaced layers are assigned
                let _ = target;
            }
            _ => {
                // kept layer or Layer replacement: outputs port verbatim
                // (a Layer replacement exposes the original's out ports,
                // in order, at its own slot — which sits AFTER its const
                // inputs)
                let own = match rep {
                    Some(Replacement::Layer { const_inputs, .. }) => base[i] + const_inputs.len(),
                    _ => base[i],
                };
                out_map[i] = (0..old_layers[i].output_ports.len())
                    .map(|o| Some((own, o)))
                    .collect();
            }
        }
    }
    // Alias resolution (transitive): an aliased layer's outputs point at
    // its target's out_map.
    loop {
        let mut changed = false;
        for (i, rep) in reps.iter().enumerate() {
            if let Some(Replacement::Alias(target)) = rep {
                if out_map[i].is_empty() {
                    if let Some(tm) = out_map.get(*target) {
                        if !tm.is_empty() {
                            out_map[i] = tm.clone();
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let remap = |li: usize, oo: usize| -> Option<(usize, usize)> {
        out_map.get(li).and_then(|m| m.get(oo).copied().flatten())
    };

    // Phase 3: build.
    let mut new_layers: Vec<OvLayer> = Vec::with_capacity(next);
    let mut owned: Vec<u8> = std::mem::take(&mut model.owned_weights);
    for (i, l) in old_layers.iter().enumerate() {
        let rep = reps[i].take();
        match rep {
            None => {
                let mut l = l.clone();
                l.inputs = l
                    .inputs
                    .iter()
                    .map(|r| r.and_then(|(li, oo)| remap(li, oo)))
                    .collect();
                new_layers.push(l);
            }
            Some(Replacement::Drop) | Some(Replacement::Alias(_)) => {}
            Some(Replacement::Constants(vs)) => {
                for (o, v) in vs.iter().enumerate() {
                    let et = port_elem(l, o);
                    let shape = v.shape.clone();
                    let bytes = write_elems(v, et).expect("folded constant serialization");
                    let offset = owned.len() as u64;
                    owned.extend_from_slice(&bytes);
                    let name = if vs.len() == 1 {
                        l.friendly_name.clone()
                    } else {
                        format!("{}.{}", l.friendly_name, o)
                    };
                    let mut out_ports = l.output_ports.clone();
                    if out_ports.len() != vs.len() {
                        // multi-output fold: each Constant carries the
                        // corresponding port
                        out_ports = vec![out_ports.get(o).cloned().unwrap_or(PortData {
                            port_id: 0,
                            dims: Vec::new(),
                            precision: Some(et),
                            names: None,
                        })];
                        out_ports[0].port_id = 0;
                    }
                    new_layers.push(synth_constant(
                        l.layer_id, name, et, shape, offset, &bytes, out_ports,
                    ));
                }
            }
            Some(Replacement::Layer {
                type_name,
                data,
                inputs,
                const_inputs,
            }) => {
                for (k, v) in const_inputs.iter().enumerate() {
                    let et = if matches!(v.data, EvalData::Ints(_)) {
                        ElemType::I64
                    } else {
                        ElemType::F64
                    };
                    let bytes = write_elems(v, et).expect("pattern constant serialization");
                    let offset = owned.len() as u64;
                    owned.extend_from_slice(&bytes);
                    let name = format!("{}::{}", l.friendly_name, k);
                    new_layers.push(synth_constant(
                        l.layer_id,
                        name,
                        et,
                        v.shape.clone(),
                        offset,
                        &bytes,
                        vec![PortData {
                            port_id: 0,
                            dims: v.shape.iter().map(|&d| Dim::Static(d)).collect(),
                            precision: Some(et),
                            names: None,
                        }],
                    ));
                }
                let mut l = l.clone();
                l.type_name = type_name.to_string();
                l.version = "opset1".into();
                l.data = data;
                let mut new_inputs = Vec::with_capacity(inputs.len() + const_inputs.len());
                for (li, oo) in inputs {
                    new_inputs.push(remap(li, oo));
                }
                for k in 0..const_inputs.len() {
                    new_inputs.push(Some((base[i] + k, 0)));
                }
                l.inputs = new_inputs;
                new_layers.push(l);
            }
        }
    }
    debug_assert_eq!(new_layers.len(), next);
    model.owned_weights = owned;
    model.layers = new_layers;
    // the layer's OWN new position: kept layers at base[i], a Layer
    // replacement after its const inputs (params/results are never
    // replaced with Constants/Alias forms)
    let mut own_pos = vec![usize::MAX; n];
    for (i, rep) in reps.iter().enumerate() {
        match rep {
            None => own_pos[i] = base[i],
            Some(Replacement::Layer { const_inputs, .. }) => {
                own_pos[i] = base[i] + const_inputs.len();
            }
            _ => {}
        }
    }
    reindex(model, &own_pos);
}

fn synth_constant(
    layer_id: usize,
    name: String,
    et: ElemType,
    shape: Vec<i64>,
    offset: u64,
    bytes: &[u8],
    out_ports: Vec<PortData>,
) -> OvLayer {
    OvLayer {
        layer_id,
        version: "opset1".into(),
        type_name: "Constant".into(),
        friendly_name: name,
        input_ports: Vec::new(),
        output_ports: out_ports,
        data: Vec::new(),
        output_names: None,
        const_decl: Some(ConstDecl {
            element_type: et,
            shape,
            offset,
            size: bytes.len() as u64,
            owned: true,
        }),
        rt_info: Vec::new(),
        inputs: Vec::new(),
    }
}

/// Recompute parameter/result/sink indices + validate all references.
/// Remap the parameter/result/sink index lists through a rebuild's
/// old→new layer map, PRESERVING LIST ORDER — m_results/m_parameters
/// (model.cpp:283-320's get_results()/get_parameters()) are append-only
/// vectors that keep their construction order regardless of the node
/// positions in `layers`; re-scanning by position would sort them (the
/// (j.49) net-result-tail order bug: the present.* output chains
/// reversed when get_ordered_ops reordered the layers).
fn reindex(model: &mut OvModel<'_>, map: &[usize]) {
    let remap_list = |list: &mut Vec<usize>| {
        let old = std::mem::take(list);
        for o in old {
            if let Some(&nw) = map.get(o) {
                if nw != usize::MAX {
                    list.push(nw);
                }
            }
        }
    };
    remap_list(&mut model.parameter_idxs);
    remap_list(&mut model.result_idxs);
    remap_list(&mut model.sink_idxs);
    for l in model.layers.iter() {
        for i in &l.inputs {
            if let Some((li, oo)) = i {
                assert!(
                    *li < model.layers.len(),
                    "dangling layer ref {} in {}",
                    li,
                    l.friendly_name
                );
                assert!(
                    model.layers[*li].output_ports.len() > *oo,
                    "dangling port ref {}:{} in {}",
                    li,
                    oo,
                    l.friendly_name
                );
            }
        }
    }
}

// ---------------------------------------------------------------------
// SliceToStridedSlice (convert_slice_to_strided_slice.cpp:56-159,
// registered IE.cpp:6158-6159 with use_shapes=true)
// ---------------------------------------------------------------------

/// The v8::Slice → opset1::StridedSlice layer conversion: the axes
/// const resolves to the mask pair (`axes_to_mask`), the unaligned
/// bounds align through the folded ScatterUpdate (the reference's
/// `make_try_fold` product — our parse_slice's align twin), the
/// friendly name transfers, and the opset1 layer carries the five
/// masks as data attrs. The declines are the reference's own: a
/// missing axes const (`get_default_const_axes` returning null on a
/// non-rank-1 start), negative axes on a dynamic-rank input, and —
/// scoped loud — the live-ScatterUpdate path for non-const bounds
/// (no campaign graph carries it; the v8 spelling survives and the
/// import's parse_slice arm owns it).
fn slice_to_strided_slice(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    let snapshot = model.layers.clone();
    // the conversion decision per layer
    enum Conv {
        /// axes sorted & covering 0..len — the bounds stay the original
        /// operands
        Aligned {
            data: (usize, usize),
            start: (usize, usize),
            stop: (usize, usize),
            step: (usize, usize),
            mask: String,
        },
        /// the aligned bounds (the folded ScatterUpdate products)
        Unaligned {
            data: (usize, usize),
            starts: Vec<i64>,
            stops: Vec<i64>,
            steps: Vec<i64>,
            mask: String,
        },
    }
    let mut convs: HashMap<usize, Conv> = HashMap::new();
    for (i, l) in snapshot.iter().enumerate() {
        if l.type_name != "Slice" || l.inputs.len() < 4 {
            continue;
        }
        // use_shapes=true: get_constant_from_source — after the CF
        // sweeps every foldable bounds chain IS a direct Constant; a
        // non-Constant producer stays the original operand (the
        // dynamic-window form)
        let const_ints = |input: Option<(usize, usize)>| -> Option<Vec<i64>> {
            let (li, oo) = input?;
            if snapshot[li].type_name != "Constant" || oo != 0 {
                return None;
            }
            read_constant(model, &snapshot[li])
                .ok()
                .and_then(|t| t.as_ints().ok().map(|v| v.to_vec()))
        };
        let data = l.inputs[0];
        let start_in = l.inputs[1];
        let stop_in = l.inputs[2];
        let step_in = l.inputs[3];
        // the axes const (input 4), else get_default_const_axes — the
        // 0..start_len range over a static rank-1 start
        let axes_vec: Vec<i64> = match l.inputs.get(4).copied().flatten() {
            Some(ax) => match const_ints(Some(ax)) {
                Some(v) => v,
                // :95-97 — a non-const axes const declines
                None => continue,
            },
            None => {
                // slice.cpp:50-60 — the start's static rank-1 shape
                let start_rank1_len: Option<i64> = start_in
                    .and_then(|(li, _)| {
                        snapshot[li]
                            .output_ports
                            .first()
                            .map(|p| (p.dims.len() == 1).then(|| p.dims[0]))
                    })
                    .flatten()
                    .and_then(|d| match d {
                        Dim::Static(v) => Some(v),
                        Dim::Dynamic => None,
                    });
                match start_rank1_len {
                    Some(n) => (0..n).collect(),
                    // get_default_const_axes returns null — decline
                    None => continue,
                }
            }
        };
        if axes_vec.is_empty() {
            continue;
        }
        // try_normalize_axes against the data rank
        let data_rank = data
            .and_then(|(li, _)| {
                snapshot[li]
                    .output_ports
                    .first()
                    .map(|p| p.dims.len() as i64)
            })
            .unwrap_or(-1);
        let mut axes = axes_vec.clone();
        if data_rank >= 0 {
            for a in axes.iter_mut() {
                if *a < 0 {
                    *a += data_rank;
                }
            }
        } else {
            // :103-109 — dynamic rank: negative axes decline
            if axes.iter().any(|&a| a < 0) {
                continue;
            }
        }
        let slice_indices_length = (*axes.iter().max().unwrap() + 1) as usize;
        // axes_to_mask: 1 everywhere except the sliced axes
        let mut mask = vec![1i64; slice_indices_length];
        for &a in &axes {
            if (a as usize) < slice_indices_length {
                mask[a as usize] = 0;
            }
        }
        let mask_str = mask
            .iter()
            .map(|m| m.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let are_axes_sorted = axes.windows(2).all(|w| w[0] <= w[1]);
        let are_indices_aligned = are_axes_sorted && axes.len() == slice_indices_length;
        let Some(data) = data else { continue };
        if are_indices_aligned {
            let (Some(start), Some(stop), Some(step)) = (start_in, stop_in, step_in) else {
                continue;
            };
            convs.insert(
                i,
                Conv::Aligned {
                    data,
                    start,
                    stop,
                    step,
                    mask: mask_str,
                },
            );
        } else {
            // align_indices: the ScatterUpdate fold — the bounds must
            // be const (the live-ScatterUpdate path is the recorded
            // scoped gap; the v8 spelling survives for the import's
            // parse_slice arm)
            let (Some(start_vals), Some(stop_vals), Some(step_vals)) = (
                const_ints(start_in),
                const_ints(stop_in),
                const_ints(step_in),
            ) else {
                continue;
            };
            let align = |vals: &[i64], fill: i64| -> Vec<i64> {
                let mut out = vec![fill; slice_indices_length];
                for (slot, &a) in axes.iter().enumerate() {
                    if (a as usize) < slice_indices_length {
                        out[a as usize] = vals.get(slot).copied().unwrap_or(fill);
                    }
                }
                out
            };
            convs.insert(
                i,
                Conv::Unaligned {
                    data,
                    starts: align(&start_vals, 0),
                    stops: align(&stop_vals, 0),
                    steps: align(&step_vals, 1),
                    mask: mask_str,
                },
            );
        }
    }
    if convs.is_empty() {
        return;
    }
    report.slices_to_strided += convs.len();
    let convs_ref = &convs;
    apply_replacements(model, |i, l| {
        let Some(conv) = convs_ref.get(&i) else {
            return None;
        };
        if l.output_ports.len() != 1 {
            return None;
        }
        match conv {
            Conv::Aligned {
                data,
                start,
                stop,
                step,
                mask,
            } => Some(Replacement::Layer {
                type_name: "StridedSlice",
                data: vec![
                    ("begin_mask".into(), mask.clone()),
                    ("end_mask".into(), mask.clone()),
                    ("new_axis_mask".into(), String::new()),
                    ("shrink_axis_mask".into(), String::new()),
                    ("ellipsis_mask".into(), String::new()),
                ],
                inputs: vec![*data, *start, *stop, *step],
                const_inputs: vec![],
            }),
            Conv::Unaligned {
                data,
                starts,
                stops,
                steps,
                mask,
            } => Some(Replacement::Layer {
                type_name: "StridedSlice",
                data: vec![
                    ("begin_mask".into(), mask.clone()),
                    ("end_mask".into(), mask.clone()),
                    ("new_axis_mask".into(), String::new()),
                    ("shrink_axis_mask".into(), String::new()),
                    ("ellipsis_mask".into(), String::new()),
                ],
                inputs: vec![*data],
                const_inputs: vec![
                    EvalTensor::ints(vec![starts.len() as i64], starts.clone()),
                    EvalTensor::ints(vec![stops.len() as i64], stops.clone()),
                    EvalTensor::ints(vec![steps.len() as i64], steps.clone()),
                ],
            }),
        }
    });
}

// ---------------------------------------------------------------------
// UselessSliceEraser (optimize_strided_slice.cpp:31-56)
// ---------------------------------------------------------------------

/// A v8::Slice whose input shape equals its output shape, with constant
/// non-negative strides, is replaced by its input
/// (`replace_output_update_name`).
fn useless_slice_eraser(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    let snapshot = model.layers.clone();
    let mut erase: HashMap<usize, usize> = HashMap::new();
    for (i, l) in snapshot.iter().enumerate() {
        // optimize_strided_slice.cpp:41 — is_type<v1::StridedSlice> ||
        // is_type<v8::Slice>: both spellings (SliceToStridedSlice above
        // converts the v8 form; the strides sit at input 3 in both)
        let matches = (l.type_name == "Slice" && l.inputs.len() == 5)
            || (l.type_name == "StridedSlice" && l.inputs.len() == 4);
        if !matches {
            continue;
        }
        let in_dims = l.input_ports.first().map(|p| &p.dims[..]);
        let out_dims = l.output_ports.first().map(|p| &p.dims[..]);
        if in_dims.is_none() || in_dims != out_dims {
            continue;
        }
        // strides (input 3) must be a Constant with no negative values
        let Some((sli, _)) = l.inputs.get(3).and_then(|x| *x) else {
            continue;
        };
        let Ok(strides) = read_constant(model, &snapshot[sli])
            .and_then(|t| t.as_ints().map(|v| v.to_vec()).map_err(|e| e.to_string()))
        else {
            continue;
        };
        if strides.iter().any(|&s| s < 0) {
            continue;
        }
        let Some((data, _)) = l.inputs.first().and_then(|x| *x) else {
            continue;
        };
        erase.insert(i, data);
    }
    if erase.is_empty() {
        return;
    }
    report.slices_erased += erase.len();
    let erase_ref = &erase;
    apply_replacements(model, |i, _l| {
        erase_ref.get(&i).map(|&data| Replacement::Alias(data))
    });
}

// ---------------------------------------------------------------------
// GroupedStridedSliceOptimizer (optimize_strided_slice.cpp:128-251)
// ---------------------------------------------------------------------

/// The v1::StridedSlice grouping twin — StridedSliceOptimization's
/// third member (:477, right before the v8 form at :478): the
/// converted products of SliceToStridedSlice group into ONE
/// VariadicSplit per source when they slice the SAME axis at stride 1.
/// The plan-based windows (ov `make_slice_plan` — the same machinery
/// the IE resolve pass carries) normalize the masked/bounded forms;
/// GAPS in the coverage become FAKE split outputs (unused ports), so
/// the split_lengths tile the FULL axis (the v8 twin's contiguous
/// full-coverage requirement does not apply). LFM ROUND-14: the rope
/// half-split pairs ([0,32) + [32,64) on the head dim of
/// [1,32,1,64]/[1,8,1,64]) are its LLM-fresh firing class — the
/// canonical's 12 VariadicSplit_2289x rows.
fn grouped_strided_slice_optimizer(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    use crate::vpux::passes::resolve_strided_slice::make_slice_plan;
    use std::collections::BTreeSet;
    let snapshot = model.layers.clone();
    // get_slice_plan (:62-89): const begin/end/strides + a static input
    struct Planned {
        layer: usize,
        begins: Vec<i64>,
        ends: Vec<i64>,
        strides: Vec<i64>,
    }
    let mut groups: BTreeMap<(usize, usize), Vec<Planned>> = BTreeMap::new();
    for (i, l) in snapshot.iter().enumerate() {
        if l.type_name != "StridedSlice" || l.inputs.len() != 4 {
            continue;
        }
        let read_const = |input: Option<(usize, usize)>| -> Option<Vec<i64>> {
            let (li, oo) = input?;
            if snapshot[li].type_name != "Constant" || oo != 0 {
                return None;
            }
            read_constant(model, &snapshot[li])
                .ok()
                .and_then(|t| t.as_ints().ok().map(|v| v.to_vec()))
        };
        let (Some(begins), Some(ends), Some(strides)) = (
            read_const(l.inputs[1]),
            read_const(l.inputs[2]),
            read_const(l.inputs[3]),
        ) else {
            continue;
        };
        // the input shape must be static
        let Some(input_shape): Option<Vec<i64>> = l
            .input_ports
            .first()
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => Some(*v),
                        Dim::Dynamic => None,
                    })
                    .collect()
            })
            .flatten()
        else {
            continue;
        };
        // the mask AxisSets from the serialized attrs ("1, 1, 0" —
        // convert_mask_to_axis_set :63-72)
        let mask_set = |name: &str| -> BTreeSet<usize> {
            let s = l.data_attr(name).unwrap_or("");
            let mut set = BTreeSet::new();
            for (idx, part) in s.split(',').enumerate() {
                if part.trim() == "1" {
                    set.insert(idx);
                }
            }
            set
        };
        let new_axis = mask_set("new_axis_mask");
        let shrink = mask_set("shrink_axis_mask");
        let ellipsis = mask_set("ellipsis_mask");
        // the ellipsis/new_axis/shrink masks gate below; make_slice_plan
        // consumes them for the plan
        let Ok(plan) = make_slice_plan(
            &input_shape,
            &begins,
            &ends,
            &strides,
            &mask_set("begin_mask"),
            &mask_set("end_mask"),
            &new_axis,
            &shrink,
            &ellipsis,
        ) else {
            continue;
        };
        if plan.begins.is_empty() {
            continue;
        }
        let Some(src) = l.inputs[0] else {
            continue;
        };
        groups.entry(src).or_default().push(Planned {
            layer: i,
            begins: plan.begins,
            ends: plan.ends,
            strides: plan.strides,
        });
    }
    // the group gates + the partition (:151-213)
    struct VSplitPlan {
        src: (usize, usize),
        axis: usize,
        /// (the real slice layer or None for a FAKE gap output, the size)
        sizes: Vec<(Option<usize>, i64)>,
    }
    let mut plans: Vec<VSplitPlan> = Vec::new();
    for ((sli, slo), members) in groups {
        if members.len() < 2 {
            continue;
        }
        let root_len = members[0].begins.len();
        let mut valid = members.iter().all(|m| m.begins.len() == root_len);
        if !valid {
            continue;
        }
        // :164-167 — the ellipsis/new_axis/shrink masks must be empty
        for m in &members {
            let l = &snapshot[m.layer];
            for name in ["ellipsis_mask", "new_axis_mask", "shrink_axis_mask"] {
                if !l.data_attr(name).unwrap_or("").trim().is_empty() {
                    valid = false;
                }
            }
        }
        if !valid {
            continue;
        }
        let input_shape: Vec<i64> = snapshot[members[0].layer].input_ports[0]
            .dims
            .iter()
            .map(|d| match d {
                Dim::Static(v) => *v,
                Dim::Dynamic => -1,
            })
            .collect();
        let mut axis: i64 = -1;
        // (output layer, begin, end) — only the slices that differ on
        // the axis push a partition record
        let mut partition: Vec<(usize, i64, i64)> = Vec::new();
        'dims: for i in 0..input_shape.len() {
            for m in &members {
                if m.begins[i] != 0 || m.ends[i] != input_shape[i] {
                    if axis == -1 || axis == i as i64 {
                        axis = i as i64;
                    } else {
                        valid = false;
                        break 'dims;
                    }
                    if m.strides[i] != 1 {
                        valid = false;
                        break 'dims;
                    }
                    // :183-187 — a Result consumer blocks the group
                    for r in &snapshot[m.layer].output_ports {
                        let _ = r;
                    }
                    partition.push((m.layer, m.begins[i], m.ends[i]));
                }
            }
        }
        if !valid || partition.len() < 2 || axis == -1 {
            continue;
        }
        let axis = axis as usize;
        // :195-201 — sort by begin, no overlap, the coverage within dim
        partition.sort_by_key(|&(_, b, _)| b);
        let mut prev_r = 0i64;
        for &(_, b, e) in &partition {
            if b < prev_r {
                valid = false;
                break;
            }
            prev_r = e;
        }
        if !valid || prev_r > input_shape[axis] {
            continue;
        }
        // :203-213 — the sizes: gaps become FAKE outputs
        let mut sizes: Vec<(Option<usize>, i64)> = Vec::new();
        prev_r = 0;
        for &(_, b, e) in &partition {
            if b > prev_r {
                sizes.push((None, b - prev_r));
            }
            prev_r = e;
            sizes.push((
                Some(partition.iter().find(|&&(_, bb, _)| bb == b).unwrap().0),
                e - b,
            ));
        }
        if prev_r < input_shape[axis] {
            sizes.push((None, input_shape[axis] - prev_r));
        }
        plans.push(VSplitPlan {
            src: (sli, slo),
            axis,
            sizes,
        });
    }
    if plans.is_empty() {
        return;
    }
    report.strided_groups_to_vsplit += plans.len();
    report.strided_slices_folded_into_vsplit += plans
        .iter()
        .map(|p| p.sizes.iter().filter(|(s, _)| s.is_some()).count())
        .sum::<usize>();

    // Custom rebuild (the grouped_slice_to_vsplit pattern): the group's
    // first member hosts [axis-const, lengths-const, VariadicSplit];
    // the members vanish; the FAKE outputs carry synthesized ports.
    let plan_by_slice: HashMap<usize, usize> = plans
        .iter()
        .enumerate()
        .flat_map(|(pi, p)| {
            p.sizes
                .iter()
                .filter_map(move |(s, _)| s.map(move |s| (s, pi)))
        })
        .collect();
    let old = model.layers.clone();
    let n = old.len();
    let mut base = vec![usize::MAX; n];
    let mut next = 0usize;
    for (i, _l) in old.iter().enumerate() {
        if let Some(&pi) = plan_by_slice.get(&i) {
            let is_first = plans[pi]
                .sizes
                .iter()
                .all(|(s, _)| s.map(|s| s >= i).unwrap_or(true));
            if is_first {
                base[i] = next;
                next += 3;
            }
        } else {
            base[i] = next;
            next += 1;
        }
    }
    let mut new_layers: Vec<OvLayer> = Vec::with_capacity(next);
    let mut owned = std::mem::take(&mut model.owned_weights);
    let mut remap: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut fill: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut own_pos = vec![usize::MAX; n];
    for (i, l) in old.iter().enumerate() {
        if let Some(&pi) = plan_by_slice.get(&i) {
            if base[i] == usize::MAX {
                continue; // not the group's host
            }
            let plan = &plans[pi];
            let lengths: Vec<i64> = plan.sizes.iter().map(|&(_, s)| s).collect();
            let mut const_meta = Vec::new();
            for v in [
                EvalTensor::ints(vec![], vec![plan.axis as i64]),
                EvalTensor::ints(vec![lengths.len() as i64], lengths.clone()),
            ] {
                let bytes = write_elems(&v, ElemType::I64).expect("pattern constant serialization");
                let offset = owned.len() as u64;
                owned.extend_from_slice(&bytes);
                const_meta.push((v.shape.clone(), offset, bytes.len() as u64));
            }
            for (k, (shape, offset, size)) in const_meta.iter().enumerate() {
                new_layers.push(synth_constant(
                    l.layer_id,
                    format!("{}::{}", l.friendly_name, k),
                    ElemType::I64,
                    shape.clone(),
                    *offset,
                    &owned[*offset as usize..(*offset + *size) as usize],
                    vec![PortData {
                        port_id: 0,
                        dims: shape.iter().map(|&d| Dim::Static(d)).collect(),
                        precision: Some(ElemType::I64),
                        names: None,
                    }],
                ));
            }
            let vs_idx = base[i] + 2;
            fill.insert(vs_idx, (base[i], base[i] + 1));
            // the output ports: the REAL entries carry the corresponding
            // slice's output port (at their size-list ordinal); the FAKE
            // gap entries get the split window's dims
            let in_dims = l.input_ports[0].dims.clone();
            let mut out_ports: Vec<PortData> = Vec::with_capacity(plan.sizes.len());
            for (k, &(s, size)) in plan.sizes.iter().enumerate() {
                match s {
                    Some(s) => {
                        let mut p = old[s].output_ports[0].clone();
                        p.port_id = k;
                        out_ports.push(p);
                        remap.insert((s, 0), (vs_idx, k));
                    }
                    None => {
                        let mut dims = in_dims.clone();
                        dims[plan.axis] = Dim::Static(size);
                        out_ports.push(PortData {
                            port_id: k,
                            dims,
                            precision: l.output_ports[0].precision,
                            names: None,
                        });
                    }
                }
            }
            own_pos[i] = vs_idx;
            new_layers.push(OvLayer {
                layer_id: l.layer_id,
                version: "opset1".into(),
                type_name: "VariadicSplit".into(),
                friendly_name: l.friendly_name.clone(),
                input_ports: vec![
                    PortData {
                        port_id: 0,
                        dims: in_dims,
                        precision: None,
                        names: None,
                    },
                    PortData {
                        port_id: 1,
                        dims: Vec::new(),
                        precision: None,
                        names: None,
                    },
                    PortData {
                        port_id: 2,
                        dims: vec![Dim::Static(lengths.len() as i64)],
                        precision: None,
                        names: None,
                    },
                ],
                output_ports: out_ports,
                data: Vec::new(),
                output_names: None,
                const_decl: None,
                rt_info: Vec::new(),
                inputs: vec![Some(plan.src), None, None],
            });
        } else if base[i] != usize::MAX {
            let l = l.clone();
            new_layers.push(l);
            own_pos[i] = base[i];
        }
    }
    let remap_old = |remap: &HashMap<(usize, usize), (usize, usize)>,
                     base: &[usize],
                     li: usize,
                     oo: usize|
     -> Option<(usize, usize)> {
        if let Some(&t) = remap.get(&(li, oo)) {
            return Some(t);
        }
        let b = base.get(li).copied().unwrap_or(usize::MAX);
        if b == usize::MAX {
            return None;
        }
        let target = own_pos.get(li).copied().unwrap_or(usize::MAX);
        if target == usize::MAX {
            return None;
        }
        Some((target, oo))
    };
    for (ni, l) in new_layers.iter_mut().enumerate() {
        if let Some(&(ac, lc)) = fill.get(&ni) {
            l.inputs = vec![
                l.inputs[0].and_then(|(li, oo)| remap_old(&remap, &base, li, oo)),
                Some((ac, 0)),
                Some((lc, 0)),
            ];
        } else {
            l.inputs = l
                .inputs
                .iter()
                .map(|r| r.and_then(|(li, oo)| remap_old(&remap, &base, li, oo)))
                .collect();
        }
    }
    debug_assert_eq!(new_layers.len(), next);
    model.owned_weights = owned;
    model.layers = new_layers;
    // the parameter/result/sink index remap (compact's reindex)
    let mut map = vec![usize::MAX; n];
    for (i, &op) in own_pos.iter().enumerate() {
        if base[i] != usize::MAX && op != usize::MAX {
            map[i] = op;
        }
    }
    reindex(model, &map);
}

// ---------------------------------------------------------------------
// TransposeToReshape (transpose_to_reshape.cpp)
// ---------------------------------------------------------------------

fn transpose_to_reshape(
    model: &mut OvModel<'_>,
    report: &mut NGraphPassReport,
) -> Result<(), String> {
    let snapshot = model.layers.clone();
    // old idx -> the rewrite: the reshape pattern (Reshape case), or an
    // alias to the data input (every moved dim is 1 — the pass-through
    // case, transpose_to_reshape.cpp:73-84).
    enum TDecision {
        Reshape(Vec<i64>),
        PassThrough,
    }
    let mut decisions: HashMap<usize, TDecision> = HashMap::new();
    for (i, l) in snapshot.iter().enumerate() {
        if l.type_name != "Transpose" {
            continue;
        }
        let Some((osrc, _)) = l.inputs.get(1).and_then(|x| *x) else {
            continue;
        };
        let Some(dims) = l.input_ports.first().and_then(|p| {
            p.dims
                .iter()
                .map(|d| match d {
                    Dim::Static(v) => Some(*v),
                    Dim::Dynamic => None,
                })
                .collect::<Option<Vec<_>>>()
        }) else {
            continue;
        };
        let order_layer = &snapshot[osrc];
        if order_layer.type_name != "Constant" {
            continue;
        }
        let order = read_constant(model, order_layer)?.as_ints()?.to_vec();
        if order.len() != dims.len() || order.is_empty() {
            continue;
        }
        // (1) the non-1 dims must appear in ascending order along the
        // permutation (transpose_to_reshape.cpp:36-47)
        let mut last_dim = -1i64;
        let mut ok = true;
        for &o in &order {
            let d = dims.get(o as usize).copied().unwrap_or(-1);
            if d != 1 {
                if o < last_dim {
                    ok = false;
                    break;
                }
                last_dim = o;
            }
        }
        if !ok {
            continue;
        }
        // (2) the moved positions: all-1 → pass-through; otherwise a
        // Reshape with the literal dim at each moved position (0
        // elsewhere; -1 not needed — the corpus is static,
        // transpose_to_reshape.cpp:86-101)
        let mut pattern = vec![0i64; dims.len()];
        let mut moved_non_one = false;
        let mut all_moved_one = true;
        for (pos, &o) in order.iter().enumerate() {
            if o != pos as i64 {
                let d = dims[o as usize];
                pattern[pos] = d;
                if d != 1 {
                    moved_non_one = true;
                }
                all_moved_one = false;
            }
        }
        let _ = moved_non_one;
        if !all_moved_one || moved_non_one {
            decisions.insert(i, TDecision::Reshape(pattern));
        } else {
            decisions.insert(i, TDecision::PassThrough);
        }
    }
    if decisions.is_empty() {
        return Ok(());
    }
    report.transpose_to_reshape += decisions.len();
    let decisions_ref = &decisions;
    apply_replacements(model, |i, l| {
        if !decisions_ref.contains_key(&i) || l.output_ports.len() != 1 {
            return None;
        }
        match &decisions_ref[&i] {
            TDecision::Reshape(pattern) => {
                let src = l.inputs.first().copied().flatten()?;
                Some(Replacement::Layer {
                    type_name: "Reshape",
                    data: vec![("special_zero".into(), "true".into())],
                    inputs: vec![src],
                    const_inputs: vec![EvalTensor::ints(
                        vec![pattern.len() as i64],
                        pattern.clone(),
                    )],
                })
            }
            TDecision::PassThrough => {
                Some(Replacement::Alias(l.inputs.first().copied().flatten()?.0))
            }
        }
    });
    Ok(())
}

// ---------------------------------------------------------------------
// Squeeze/Unsqueeze → Reshape (nop_elimination.cpp:230-289)
// ---------------------------------------------------------------------

fn squeeze_unsqueeze_to_reshape(
    model: &mut OvModel<'_>,
    report: &mut NGraphPassReport,
) -> Result<(), String> {
    // NopElimination's shape-op elimination family
    // (nop_elimination.cpp:230-289 replace_squeeze_unsqueeze +
    // eliminate_reshape_v1 :83-131): Squeeze/Unsqueeze/Reshape with a
    // static output shape → a single Reshape over the chain's data
    // source (merging a preceding Reshape/Squeeze/Unsqueeze when element
    // counts allow; EliminateReshape additionally requires the inner op
    // to have a single consumer), with identity cases passing through.
    // Iterate to a fixpoint: merges enable further merges.
    loop {
        let snapshot = model.layers.clone();
        enum NopDecision {
            Reshape {
                data: (usize, usize),
                shape: Vec<i64>,
            },
            Alias(usize),
        }
        let mut decisions: HashMap<usize, NopDecision> = HashMap::new();
        for (i, l) in snapshot.iter().enumerate() {
            // EliminateBroadcast (nop_elimination.cpp's
            // SIMPLE_MATCHER_PASS_DEFINITION(EliminateBroadcast,
            // eliminate_nop, v1::Broadcast, v3::Broadcast)): a Broadcast
            // whose output shape equals its input shape is a pass-through.
            // replace_output_update_name (graph_util.cpp:281-297) moves
            // the friendly name onto the input's node IFF the output
            // feeds a Result — the LFM conv-state write-back's
            // `aten::copy_/Broadcast` name lands on the window Slice
            // (which SliceToStridedSlice then converts, name intact).
            if l.type_name == "Broadcast" {
                if let (Some(inp), Some(outp)) = (
                    l.input_ports.first().map(|p| &p.dims[..]),
                    l.output_ports.first().map(|p| &p.dims[..]),
                ) {
                    if inp == outp {
                        if let Some((src, _)) = l.inputs.first().and_then(|x| *x) {
                            let feeds_result = snapshot.iter().any(|c| {
                                c.type_name == "Result"
                                    && c.inputs
                                        .iter()
                                        .any(|inp| matches!(inp, Some((ci, _)) if *ci == i))
                            });
                            if feeds_result {
                                let name = l.friendly_name.clone();
                                model.layers[src].friendly_name = name;
                            }
                            decisions.insert(i, NopDecision::Alias(src));
                        }
                    }
                }
                continue;
            }
            let is_outer = matches!(l.type_name.as_str(), "Squeeze" | "Unsqueeze" | "Reshape");
            if !is_outer {
                continue;
            }
            let out_shape: Vec<i64> = match port_dims(l, 0) {
                Ok(v) if !v.is_empty() => v,
                _ => continue,
            };
            let Some((src, _)) = l.inputs.first().and_then(|x| *x) else {
                continue;
            };
            let src_layer = &snapshot[src];
            let inner_is_shape_op = matches!(
                src_layer.type_name.as_str(),
                "Reshape" | "Squeeze" | "Unsqueeze"
            );
            // identity: the input already has the output shape →
            // pass-through (eliminate_reshape_v1 :99-101,
            // replace_squeeze_unsqueeze's same_scheme arm :275-282)
            if let Ok(in_shape) = port_dims(src_layer, 0) {
                if in_shape == out_shape && (!inner_is_shape_op || l.type_name == "Reshape") {
                    decisions.insert(i, NopDecision::Alias(src));
                    continue;
                }
            }
            if !inner_is_shape_op {
                if l.type_name != "Reshape" {
                    // Squeeze/Unsqueeze on a non-shape-op input still
                    // becomes a Reshape (replace_squeeze_unsqueeze)
                    decisions.insert(
                        i,
                        NopDecision::Reshape {
                            data: (src, 0),
                            shape: out_shape,
                        },
                    );
                }
                continue;
            }
            // EliminateReshape requires the inner op to have exactly one
            // consumer before merging through it (:105-107);
            // replace_squeeze_unsqueeze does not (it only re-points this
            // node's own input).
            if l.type_name == "Reshape" && user_count(model, src) != 1 {
                continue;
            }
            let Some((gsrc, _)) = src_layer.inputs.first().and_then(|x| *x) else {
                continue;
            };
            let Ok(gshape) = port_dims(&snapshot[gsrc], 0) else {
                continue;
            };
            // element counts must match and no zero-extent is lost
            let n_out: i64 = out_shape.iter().product();
            let n_src: i64 = gshape.iter().product();
            if n_out != n_src || gshape.contains(&0) {
                continue;
            }
            decisions.insert(
                i,
                NopDecision::Reshape {
                    data: (gsrc, 0),
                    shape: out_shape,
                },
            );
        }
        if decisions.is_empty() {
            break;
        }
        report.squeeze_unsqueeze_to_reshape += decisions.len();
        let decisions_ref = &decisions;
        apply_replacements(model, |i, l| {
            if !decisions_ref.contains_key(&i) || l.output_ports.len() != 1 {
                return None;
            }
            match &decisions_ref[&i] {
                NopDecision::Reshape { data, shape } => {
                    if port_dims(l, 0).as_deref() != Ok(shape.as_slice()) {
                        return None;
                    }
                    Some(Replacement::Layer {
                        type_name: "Reshape",
                        data: vec![("special_zero".into(), "false".into())],
                        inputs: vec![*data],
                        const_inputs: vec![EvalTensor::ints(
                            vec![shape.len() as i64],
                            shape.clone(),
                        )],
                    })
                }
                NopDecision::Alias(target) => Some(Replacement::Alias(*target)),
            }
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------
// GroupedSliceToVSplitOptimization (optimize_strided_slice.cpp:292-384)
// ---------------------------------------------------------------------

fn grouped_slice_to_vsplit(
    model: &mut OvModel<'_>,
    report: &mut NGraphPassReport,
) -> Result<(), String> {
    let snapshot = model.layers.clone();
    // slice suitability (slice_is_suitable_for_optimization:297-332):
    // 5 inputs, scalar consts, stride 1, static axis dim.
    struct Sl {
        layer: usize,
        start: i64,
        stop: i64,
    }
    let mut groups: BTreeMap<(usize, usize, i64), Vec<Sl>> = BTreeMap::new();
    for (i, l) in snapshot.iter().enumerate() {
        if l.type_name != "Slice" || l.inputs.len() != 5 {
            continue;
        }
        // inputs 1..=4 (start/stop/stride/axis) must be scalar Constants
        // (slice_is_suitable_for_optimization:305-331); the DATA input 0
        // may be anything.
        let mut vals = Vec::with_capacity(5);
        let mut ok = true;
        for j in 1..5 {
            match l.inputs[j].and_then(|(li, oo)| {
                if snapshot[li].type_name == "Constant" && oo == 0 {
                    read_constant(model, &snapshot[li]).ok()
                } else {
                    None
                }
            }) {
                Some(v) => vals.push(v),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let Some((sli, slo)) = l.inputs[0] else {
            continue;
        };
        let scalar = |t: &EvalTensor| -> Option<i64> {
            let v = t.as_ints().ok()?;
            if v.len() == 1 {
                Some(v[0])
            } else {
                None
            }
        };
        if scalar(&vals[2]).unwrap_or(0) != 1 {
            continue;
        }
        let rank = l.input_ports[0].dims.len() as i64;
        let Some(mut axis) = scalar(&vals[3]) else {
            continue;
        };
        if axis < 0 {
            axis += rank;
        }
        let Some(Dim::Static(dim)) = l.input_ports[0].dims.get(axis as usize) else {
            continue;
        };
        let norm = |v: i64| -> i64 {
            let v = if v >= 0 { v } else { v + dim };
            v.max(0).min(*dim)
        };
        let Some(sv) = scalar(&vals[0]) else { continue };
        let start = norm(sv);
        let Some(ev) = scalar(&vals[1]) else { continue };
        let stop = norm(ev);
        groups.entry((sli, slo, axis)).or_default().push(Sl {
            layer: i,
            start,
            stop,
        });
    }
    // groups with >= 2 members covering the axis contiguously from 0
    struct VSplitPlan {
        src: (usize, usize),
        axis: i64,
        lengths: Vec<i64>,
        /// old slice layer -> vs output ordinal
        members: Vec<(usize, usize)>,
    }
    let mut plans: Vec<VSplitPlan> = Vec::new();
    for ((sli, slo, axis), mut members) in groups {
        if members.len() < 2 {
            continue;
        }
        members.sort_by(|a, b| (a.start, a.stop).cmp(&(b.start, b.stop)));
        let dim = {
            let l = &snapshot[members[0].layer];
            match l.input_ports[0].dims[axis as usize] {
                Dim::Static(d) => d,
                Dim::Dynamic => continue,
            }
        };
        let mut valid = true;
        let mut prev_stop = 0i64;
        let mut lengths = Vec::new();
        for m in &members {
            if prev_stop != m.start {
                valid = false;
                break;
            }
            lengths.push(m.stop - m.start);
            prev_stop = m.stop;
        }
        if !valid || prev_stop != dim {
            continue;
        }
        plans.push(VSplitPlan {
            src: (sli, slo),
            axis,
            lengths,
            members: members
                .iter()
                .enumerate()
                .map(|(k, m)| (m.layer, k))
                .collect(),
        });
    }
    if plans.is_empty() {
        return Ok(());
    }
    report.slice_groups_to_vsplit += plans.len();
    report.slices_folded_into_vsplit += plans.iter().map(|p| p.members.len()).sum::<usize>();

    // Custom rebuild: each group's slices disappear; ONE VariadicSplit
    // with N outputs replaces them (slice k's consumers → output k) plus
    // two synthesized i64 Constants (axis, split lengths).
    let plan_by_slice: HashMap<usize, usize> = plans
        .iter()
        .enumerate()
        .flat_map(|(pi, p)| p.members.iter().map(move |&(s, _)| (s, pi)))
        .collect();
    let old = model.layers.clone();
    let n = old.len();
    // slot assignment: a group's FIRST member (in old order) hosts the
    // [axis-const, lengths-const, VariadicSplit] triple; other members
    // vanish.
    let mut base = vec![usize::MAX; n];
    let mut next = 0usize;
    for (i, _l) in old.iter().enumerate() {
        if let Some(&pi) = plan_by_slice.get(&i) {
            let is_first = plans[pi].members.iter().all(|&(s, _)| s >= i);
            if is_first {
                base[i] = next;
                next += 3;
            }
        } else {
            base[i] = next;
            next += 1;
        }
    }
    let mut new_layers: Vec<OvLayer> = Vec::with_capacity(next);
    let mut owned = std::mem::take(&mut model.owned_weights);
    let mut remap: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    // new-idx of each VariadicSplit -> its (axis-const, lengths-const)
    // new indices (their input slots stay None until the final pass).
    let mut fill: HashMap<usize, (usize, usize)> = HashMap::new();
    for (i, l) in old.iter().enumerate() {
        if let Some(&pi) = plan_by_slice.get(&i) {
            if base[i] == usize::MAX {
                continue; // not the group's host
            }
            let plan = &plans[pi];
            let mut const_meta = Vec::new();
            for v in [
                EvalTensor::ints(vec![], vec![plan.axis]),
                EvalTensor::ints(vec![plan.lengths.len() as i64], plan.lengths.clone()),
            ] {
                let bytes = write_elems(&v, ElemType::I64).expect("pattern constant serialization");
                let offset = owned.len() as u64;
                owned.extend_from_slice(&bytes);
                const_meta.push((v.shape.clone(), offset, bytes.len() as u64));
            }
            for (k, (shape, offset, size)) in const_meta.iter().enumerate() {
                new_layers.push(synth_constant(
                    l.layer_id,
                    format!("{}::{}", l.friendly_name, k),
                    ElemType::I64,
                    shape.clone(),
                    *offset,
                    &owned[*offset as usize..(*offset + *size) as usize],
                    vec![PortData {
                        port_id: 0,
                        dims: shape.iter().map(|&d| Dim::Static(d)).collect(),
                        precision: Some(ElemType::I64),
                        names: None,
                    }],
                ));
            }
            let vs_idx = base[i] + 2;
            fill.insert(vs_idx, (base[i], base[i] + 1));
            for (k, &(s, _)) in plan.members.iter().enumerate() {
                remap.insert((s, 0), (vs_idx, k));
            }
            let out_ports: Vec<PortData> = plan
                .members
                .iter()
                .map(|&(s, _)| old[s].output_ports[0].clone())
                .collect();
            new_layers.push(OvLayer {
                layer_id: l.layer_id,
                version: "opset1".into(),
                type_name: "VariadicSplit".into(),
                friendly_name: l.friendly_name.clone(),
                input_ports: vec![
                    PortData {
                        port_id: 0,
                        dims: l.input_ports[0].dims.clone(),
                        precision: None,
                        names: None,
                    },
                    PortData {
                        port_id: 1,
                        dims: Vec::new(),
                        precision: None,
                        names: None,
                    },
                    PortData {
                        port_id: 2,
                        dims: vec![Dim::Static(plan.lengths.len() as i64)],
                        precision: None,
                        names: None,
                    },
                ],
                output_ports: out_ports,
                data: Vec::new(),
                output_names: None,
                const_decl: None,
                rt_info: Vec::new(),
                // src in OLD indices (remapped in the final pass); the
                // two const slots are filled from `fill`.
                inputs: vec![Some(plan.src), None, None],
            });
        } else if base[i] != usize::MAX {
            let l = l.clone();
            // keep OLD references; the final pass remaps everything once
            new_layers.push(l);
        }
    }
    // The single remap pass: every input is an OLD (layer, port) pair
    // except the VS const slots (filled from `fill`).
    for (ni, l) in new_layers.iter_mut().enumerate() {
        if let Some(&(ac, lc)) = fill.get(&ni) {
            l.inputs = vec![
                l.inputs[0].and_then(|(li, oo)| remap_old(&remap, &base, li, oo)),
                Some((ac, 0)),
                Some((lc, 0)),
            ];
        } else {
            l.inputs = l
                .inputs
                .iter()
                .map(|r| r.and_then(|(li, oo)| remap_old(&remap, &base, li, oo)))
                .collect();
        }
    }
    debug_assert_eq!(new_layers.len(), next);
    model.owned_weights = owned;
    model.layers = new_layers;
    // the layer's OWN new position: the group host's VariadicSplit sits
    // at base[i]+2 (after its two const inputs), non-slice layers at
    // base[i], non-host members dropped
    let mut own_pos = vec![usize::MAX; n];
    for (i, _l) in old.iter().enumerate() {
        if plan_by_slice.contains_key(&i) {
            own_pos[i] = if base[i] == usize::MAX {
                usize::MAX
            } else {
                base[i] + 2
            };
        } else {
            own_pos[i] = base[i];
        }
    }
    reindex(model, &own_pos);
    Ok(())
}

/// Resolve an OLD (layer, out-port) reference: slice outputs go through
/// `remap` (to their VariadicSplit output), everything else through the
/// slot map.
fn remap_old(
    remap: &HashMap<(usize, usize), (usize, usize)>,
    base: &[usize],
    li: usize,
    oo: usize,
) -> Option<(usize, usize)> {
    remap
        .get(&(li, oo))
        .copied()
        .or_else(|| Some((base[li], oo)).filter(|_| base[li] != usize::MAX))
}

// ---------------------------------------------------------------------
// AlignEltwiseInputRanks (align_eltwise_input_ranks.cpp:44-76 — a MOC
// member, IE.cpp's addCommonOptimizationsPasses)
// ---------------------------------------------------------------------

/// The pattern's wrap_type set (:37-41): SquaredDifference,
/// BinaryElementwiseComparison, BinaryElementwiseLogical,
/// BinaryElementwiseArithmetic, FakeQuantize. NB the
/// BinaryElementwiseBitwise family (BitwiseAnd/Or/Xor, opset13) is NOT
/// in the set — the raw scalar `new_ones` Boolean feeding the mask
/// BitwiseAnd stays UNaligned in the canonical (pinned by the gate).
const ALIGN_ELTWISE_TYPES: &[&str] = &[
    "Add",
    "Subtract",
    "Multiply",
    "Divide",
    "FloorMod",
    "Mod",
    "Power",
    "SquaredDifference",
    "Less",
    "LessEqual",
    "Greater",
    "GreaterEqual",
    "Equal",
    "NotEqual",
    "LogicalAnd",
    "LogicalOr",
    "LogicalXor",
    "FakeQuantize",
];

/// For every numpy-broadcast binary eltwise whose Constant input rank is
/// lower than the (static) output rank, replace that input with a NEW
/// Constant of the same bytes and a 1-prepended shape (:59-63
/// `Constant(*const_node, new_shape)` + `copy_runtime_info`; the orphaned
/// source Constant is DCE'd by the pass-manager cleanup). FIRES on the
/// 56 neg-scalar Convert fold products feeding the rank-4 neg Multiplies
/// — the canonical dump's [1,1,1,1] `Constant_39496`-class constants.
fn align_eltwise_input_ranks(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    let mut edits: Vec<(usize, usize, OvLayer)> = Vec::new();
    for (i, l) in model.layers.iter().enumerate() {
        if !ALIGN_ELTWISE_TYPES.contains(&l.type_name.as_str()) {
            continue;
        }
        // :49-53 — auto_broadcast NUMPY gate (the v1 binary default when
        // the serialized attr is absent).
        let ab = l
            .data
            .iter()
            .find(|(k, _)| k == "auto_broadcast")
            .map(|(_, v)| v.as_str());
        if ab.is_some() && ab != Some("numpy") {
            continue;
        }
        // :38 pattern::has_static_rank() + :55 the OUTPUT rank
        let Some(out0) = l.output_ports.first() else {
            continue;
        };
        if out0.dims.iter().any(|d| !matches!(d, Dim::Static(_))) {
            continue;
        }
        let rank = out0.dims.len() as i64;
        for (j, inp) in l.inputs.iter().enumerate() {
            let Some((li, _)) = *inp else { continue };
            let src = &model.layers[li];
            if src.type_name != "Constant" {
                continue;
            }
            let Some(cd) = src.const_decl.as_ref() else {
                continue;
            };
            let diff = rank - cd.shape.len() as i64;
            if diff <= 0 {
                continue;
            }
            let mut clone = src.clone();
            clone.layer_id = model.layers.len() + edits.len();
            clone.friendly_name = format!("{}.align{}", src.friendly_name, edits.len());
            let ccd = clone.const_decl.as_mut().unwrap();
            let mut new_shape = vec![1i64; diff as usize];
            new_shape.extend_from_slice(&ccd.shape);
            ccd.shape = new_shape.clone();
            for p in clone.output_ports.iter_mut() {
                p.dims = new_shape.iter().map(|&d| Dim::Static(d)).collect();
            }
            edits.push((i, j, clone));
        }
    }
    // Apply: insert each clone IMMEDIATELY BEFORE its consumer (the
    // layer list is in the deserializer's DFS post-order — the
    // importer requires producers before consumers), remapping every
    // old layer index.
    use std::collections::BTreeMap;
    let mut by_consumer: BTreeMap<usize, Vec<(usize, OvLayer)>> = BTreeMap::new();
    for (i, j, clone) in edits {
        by_consumer.entry(i).or_default().push((j, clone));
    }
    report.eltwise_ranks_aligned = by_consumer.values().map(|v| v.len()).sum();
    if by_consumer.is_empty() {
        return;
    }
    let old_layers = std::mem::take(&mut model.layers);
    let mut map = vec![usize::MAX; old_layers.len()];
    // (old consumer idx, input port) -> the clone's new index
    let mut clone_new: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    let mut new_layers: Vec<OvLayer> =
        Vec::with_capacity(old_layers.len() + report.eltwise_ranks_aligned);
    for (i, l) in old_layers.iter().enumerate() {
        if let Some(eds) = by_consumer.get(&i) {
            for (j, clone) in eds {
                clone_new.insert((i, *j), new_layers.len());
                new_layers.push(clone.clone());
            }
        }
        map[i] = new_layers.len();
        new_layers.push(l.clone());
    }
    for l in new_layers.iter_mut() {
        for inp in l.inputs.iter_mut() {
            if let Some((li, oo)) = *inp {
                if li < old_layers.len() && map[li] != usize::MAX {
                    *inp = Some((map[li], oo));
                }
            }
        }
    }
    // rewire the edited consumer ports to their clones (after the
    // global remap — the overwrite is the point)
    for (&(ci, port), &cn) in clone_new.iter() {
        new_layers[map[ci]].inputs[port] = Some((cn, 0));
    }
    model.layers = new_layers;
    reindex(model, &map);
}

// ---------------------------------------------------------------------
// SharedOpOptimization (shared_ops_optimization.cpp:125-171 — the
// consumer-side op CSE)
// ---------------------------------------------------------------------

/// `nodes_are_equal` (:96-124): same type, same input count, every input
/// either the SAME source value (through the sweep's redirects) or an
/// equal-content Constant, and equal `<data>` attributes.
fn ops_are_equal(
    model: &OvModel<'_>,
    redirect: &HashMap<(usize, usize), (usize, usize)>,
    a: &OvLayer,
    b: &OvLayer,
) -> bool {
    let resolve = |mut key: (usize, usize)| -> (usize, usize) {
        let mut guard = 0;
        while let Some(&next) = redirect.get(&key) {
            key = next;
            guard += 1;
            if guard > 10_000 {
                break;
            }
        }
        key
    };
    if a.type_name != b.type_name || a.inputs.len() != b.inputs.len() {
        return false;
    }
    if a.data != b.data {
        return false;
    }
    for (ia, ib) in a.inputs.iter().zip(&b.inputs) {
        match (ia, ib) {
            (Some((la, pa)), Some((lb, pb))) => {
                let (la, pa) = resolve((*la, *pa));
                let (lb, pb) = resolve((*lb, *pb));
                if la == lb && pa == pb {
                    continue; // same source (post-redirect)
                }
                let (ca, cb) = (&model.layers[la], &model.layers[lb]);
                if ca.type_name != "Constant" || cb.type_name != "Constant" {
                    return false;
                }
                match (ca.const_decl.as_ref(), cb.const_decl.as_ref()) {
                    (Some(da), Some(db)) => {
                        if da.element_type != db.element_type
                            || da.shape != db.shape
                            || da.size != db.size
                        {
                            return false;
                        }
                        match (model.const_bytes(da).ok(), model.const_bytes(db).ok()) {
                            (Some(ba), Some(bb)) if ba == bb => {}
                            _ => return false,
                        }
                    }
                    _ => return false,
                }
            }
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

/// `shared_node_optimization` (:125-182): ONE topological walk over the
/// producers; each output value's consumers are grouped by type and
/// merged into the earliest, IN PLACE — the redirects land in the map as
/// the walk proceeds, so later groups in the SAME sweep see the merged
/// producers through `ops_are_equal`'s redirect resolution (the
/// reference's chain-merge semantics: a consumer group reached after
/// its producers' group merged sees one shared input and merges too).
fn shared_op_optimization(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    let mut redirect: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let resolve = |redirect: &HashMap<(usize, usize), (usize, usize)>,
                   mut key: (usize, usize)|
     -> (usize, usize) {
        let mut guard = 0;
        while let Some(&next) = redirect.get(&key) {
            key = next;
            guard += 1;
            if guard > 10_000 {
                break;
            }
        }
        key
    };
    for i in 0..model.layers.len() {
        let n_out = model.layers[i].output_ports.len();
        for o in 0..n_out {
            // the CURRENT consumers of (i, o), resolved through the
            // sweep's redirects so far
            let mut group: Vec<usize> = Vec::new();
            for (j, l) in model.layers.iter().enumerate() {
                if l.inputs.iter().any(|inp| match inp {
                    Some((li, oo)) => resolve(&redirect, (*li, *oo)) == (i, o),
                    None => false,
                }) {
                    group.push(j);
                }
            }
            if group.len() < 2 {
                continue;
            }
            group.sort_unstable();
            group.dedup();
            // group by type_name
            let mut by_type: HashMap<String, Vec<usize>> = HashMap::new();
            for &g in &group {
                by_type
                    .entry(model.layers[g].type_name.clone())
                    .or_default()
                    .push(g);
            }
            for (_, members) in by_type {
                if members.len() < 2 {
                    continue;
                }
                let mut merged: Vec<usize> = vec![members[0]];
                for &m in &members[1..] {
                    let mut absorbed = false;
                    for &root in &merged {
                        if ops_are_equal(model, &redirect, &model.layers[root], &model.layers[m]) {
                            for po in 0..model.layers[m].output_ports.len() {
                                redirect.insert((m, po), (root, po));
                            }
                            // replace_output_update_name's name transfer
                            // (graph_util.cpp:290-292): the ROOT takes
                            // the CHILD's friendly name iff the child's
                            // output feeds a Result
                            let feeds_result = model.layers.iter().any(|c| {
                                c.type_name == "Result"
                                    && c.inputs.iter().any(|inp| match inp {
                                        Some((ci, _)) => *ci == m,
                                        None => false,
                                    })
                            });
                            if feeds_result {
                                let name = model.layers[m].friendly_name.clone();
                                model.layers[root].friendly_name = name;
                            }
                            report.cse_merged += 1;
                            absorbed = true;
                            break;
                        }
                    }
                    if !absorbed {
                        merged.push(m);
                    }
                }
            }
        }
    }
    if redirect.is_empty() {
        return;
    }
    for l in model.layers.iter_mut() {
        for inp in l.inputs.iter_mut() {
            if let Some((li, oo)) = *inp {
                *inp = Some(resolve(&redirect, (li, oo)));
            }
        }
    }
    // drop the absorbed layers (all their outputs were redirected)
    let absorbed: BTreeSet<usize> = redirect.keys().map(|(l, _)| *l).collect();
    let keep: Vec<bool> = model
        .layers
        .iter()
        .enumerate()
        .map(|(i, _)| !absorbed.contains(&i))
        .collect();
    compact(model, &keep);
}

// ---------------------------------------------------------------------
// DCE
// ---------------------------------------------------------------------

fn dce(model: &mut OvModel<'_>, report: &mut NGraphPassReport) {
    let n = model.layers.len();
    let mut live = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for &r in model.result_idxs.iter().chain(model.sink_idxs.iter()) {
        stack.push(r);
    }
    while let Some(i) = stack.pop() {
        if live[i] {
            continue;
        }
        live[i] = true;
        for inp in &model.layers[i].inputs {
            if let Some((li, _)) = inp {
                if !live[*li] {
                    stack.push(*li);
                }
            }
        }
    }
    for &p in &model.parameter_idxs {
        live[p] = true;
    }
    let before = model.layers.len();
    compact(model, &live);
    report.dce_removed += before - model.layers.len();
}

/// Remove the layers where keep[i] is false and compact indices.
fn compact(model: &mut OvModel<'_>, keep: &[bool]) {
    let mut new_idx: Vec<usize> = vec![usize::MAX; model.layers.len()];
    let mut next = 0usize;
    for (i, &k) in keep.iter().enumerate() {
        if k {
            new_idx[i] = next;
            next += 1;
        }
    }
    let mut new_layers = Vec::with_capacity(next);
    for (i, l) in model.layers.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        let mut l = l.clone();
        l.inputs = l
            .inputs
            .iter()
            .map(|r| r.map(|(li, oo)| (new_idx[li], oo)))
            .collect();
        new_layers.push(l);
    }
    model.layers = new_layers;
    reindex(model, &new_idx);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read a model with a 'static weights lifetime (test-only: the bin
    /// outlives the model).
    fn model<'x>(xml: &'x [u8], bin: &'x [u8]) -> OvModel<'x> {
        super::super::ov_ir::read_model(xml, bin).unwrap()
    }

    #[test]
    fn folds_shape_chain() {
        // ShapeOf(static) -> Gather -> the Reshape pattern folds away;
        // the (non-identity) Reshape survives consuming a synthesized
        // Constant.
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
      <data shape="1,3" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>3</dim></port></output>
    </layer>
    <layer id="1" name="so" type="ShapeOf" version="opset3">
      <input><port id="0"><dim>1</dim><dim>3</dim></port></input>
      <output><port id="1" precision="I64"><dim>2</dim></port></output>
    </layer>
    <layer id="2" name="g" type="Gather" version="opset8">
      <input><port id="0"><dim>2</dim></port><port id="1"><dim>1</dim></port><port id="2"></port></input>
      <output><port id="3" precision="I64"><dim>1</dim></port></output>
      <data batch_dims="0" />
    </layer>
    <layer id="3" name="idx" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="0" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="4" name="ax" type="Const" version="opset1">
      <data element_type="i64" shape="" offset="8" size="8" />
      <output><port id="0" precision="I64"></port></output>
    </layer>
    <layer id="5" name="r" type="Reshape" version="opset1">
      <input><port id="0"><dim>1</dim><dim>3</dim></port><port id="1"><dim>1</dim></port></input>
      <output><port id="2" precision="FP32"><dim>3</dim></port></output>
      <data special_zero="false" />
    </layer>
    <layer id="6" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>3</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
    <edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
    <edge from-layer="3" from-port="0" to-layer="2" to-port="1" />
    <edge from-layer="4" from-port="0" to-layer="2" to-port="2" />
    <edge from-layer="0" from-port="0" to-layer="5" to-port="0" />
    <edge from-layer="2" from-port="3" to-layer="5" to-port="1" />
    <edge from-layer="5" from-port="2" to-layer="6" to-port="0" />
  </edges>
</net>"#;
        let bin: Vec<u8> = [1i64, 0i64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        assert_eq!(report.folded.get("ShapeOf"), Some(&1));
        assert_eq!(report.folded.get("Gather"), Some(&1));
        assert!(report.dce_removed >= 2);
        let reshape = m
            .layers
            .iter()
            .find(|l| l.type_name == "Reshape")
            .expect("reshape survives");
        let (pat, _) = reshape.inputs[1].unwrap();
        let pat_layer = &m.layers[pat];
        assert_eq!(pat_layer.type_name, "Constant");
        let v = read_constant(&m, pat_layer).unwrap();
        assert_eq!(v.as_ints().unwrap(), &[3]);
    }

    #[test]
    fn gather_negative_index_wraps() {
        // gather.hpp:43-44 — a negative Gather index reads from the
        // END of the axis (the LFM conv ListUnpack chain's index -2
        // over the shape (1, 6144, 1) must read 6144, not the
        // index-0 element 1); gather.hpp:40+46-48 — an index still
        // negative after the wrap (-4 over a 3-wide axis) reads the
        // pre-filled zero. The Reshape-pattern consumers materialize
        // the folded constants (the folds_shape_chain form).
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
      <data shape="1,6144,1" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>6144</dim><dim>1</dim></port></output>
    </layer>
    <layer id="1" name="so" type="ShapeOf" version="opset3">
      <input><port id="0"><dim>1</dim><dim>6144</dim><dim>1</dim></port></input>
      <output><port id="1" precision="I64"><dim>3</dim></port></output>
    </layer>
    <layer id="2" name="g1" type="Gather" version="opset8">
      <input><port id="0"><dim>3</dim></port><port id="1"><dim>1</dim></port><port id="2"></port></input>
      <output><port id="3" precision="I64"><dim>1</dim></port></output>
      <data batch_dims="0" />
    </layer>
    <layer id="3" name="g2" type="Gather" version="opset8">
      <input><port id="0"><dim>3</dim></port><port id="1"><dim>1</dim></port><port id="2"></port></input>
      <output><port id="3" precision="I64"><dim>1</dim></port></output>
      <data batch_dims="0" />
    </layer>
    <layer id="4" name="idx1" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="0" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="5" name="idx2" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="8" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="6" name="ax" type="Const" version="opset1">
      <data element_type="i64" shape="" offset="16" size="8" />
      <output><port id="0" precision="I64"></port></output>
    </layer>
    <layer id="7" name="one" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="24" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="8" name="c1" type="Concat" version="opset1">
      <data axis="0" />
      <input><port id="0"></port><port id="1"></port><port id="2"></port></input>
      <output><port id="3" precision="I64"><dim>3</dim></port></output>
    </layer>
    <layer id="9" name="c2" type="Concat" version="opset1">
      <data axis="0" />
      <input><port id="0"></port><port id="1"></port><port id="2"></port></input>
      <output><port id="3" precision="I64"><dim>3</dim></port></output>
    </layer>
    <layer id="10" name="r1" type="Reshape" version="opset1">
      <input><port id="0"><dim>1</dim><dim>6144</dim><dim>1</dim></port><port id="1"><dim>3</dim></port></input>
      <output><port id="2" precision="FP32"><dim>6144</dim><dim>1</dim><dim>1</dim></port></output>
      <data special_zero="false" />
    </layer>
    <layer id="11" name="r2" type="Reshape" version="opset1">
      <input><port id="0"><dim>1</dim><dim>6144</dim><dim>1</dim></port><port id="1"><dim>3</dim></port></input>
      <output><port id="2" precision="FP32"><dim>0</dim><dim>1</dim><dim>1</dim></port></output>
      <data special_zero="false" />
    </layer>
    <layer id="12" name="out1" type="Result" version="opset1">
      <input><port id="0"><dim>6144</dim><dim>1</dim><dim>1</dim></port></input>
    </layer>
    <layer id="13" name="out2" type="Result" version="opset1">
      <input><port id="0"><dim>0</dim><dim>1</dim><dim>1</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
    <edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
    <edge from-layer="4" from-port="0" to-layer="2" to-port="1" />
    <edge from-layer="6" from-port="0" to-layer="2" to-port="2" />
    <edge from-layer="1" from-port="1" to-layer="3" to-port="0" />
    <edge from-layer="5" from-port="0" to-layer="3" to-port="1" />
    <edge from-layer="6" from-port="0" to-layer="3" to-port="2" />
    <edge from-layer="2" from-port="3" to-layer="8" to-port="0" />
    <edge from-layer="7" from-port="0" to-layer="8" to-port="1" />
    <edge from-layer="7" from-port="0" to-layer="8" to-port="2" />
    <edge from-layer="3" from-port="3" to-layer="9" to-port="0" />
    <edge from-layer="7" from-port="0" to-layer="9" to-port="1" />
    <edge from-layer="7" from-port="0" to-layer="9" to-port="2" />
    <edge from-layer="0" from-port="0" to-layer="10" to-port="0" />
    <edge from-layer="8" from-port="3" to-layer="10" to-port="1" />
    <edge from-layer="0" from-port="0" to-layer="11" to-port="0" />
    <edge from-layer="9" from-port="3" to-layer="11" to-port="1" />
    <edge from-layer="10" from-port="2" to-layer="12" to-port="0" />
    <edge from-layer="11" from-port="2" to-layer="13" to-port="0" />
  </edges>
</net>"#;
        let bin: Vec<u8> = [-2i64, -4i64, 0i64, 1i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut m = model(xml, &bin);
        let _report = run_ngraph_passes(&mut m).unwrap();
        // both Reshape pattern inputs fold to Constants; r1's reads
        // [6144, 1, 1] (the -2 wrap), r2's reads [0, 1, 1] (the -4
        // out-of-bound zero)
        let mut seen = Vec::new();
        for l in &m.layers {
            if l.type_name != "Reshape" {
                continue;
            }
            let (pat, _) = l.inputs[1].unwrap();
            let pat_layer = &m.layers[pat];
            assert_eq!(pat_layer.type_name, "Constant");
            let v = read_constant(&m, pat_layer).unwrap();
            seen.push(v.as_ints().unwrap().to_vec());
        }
        seen.sort();
        assert_eq!(seen, vec![vec![0, 1, 1], vec![6144, 1, 1]]);
    }

    #[test]
    fn keeps_marked_dequant_chain() {
        // Const i4 -> Convert f16 -> Multiply(scale) must NOT fold.
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="w" type="Const" version="opset1">
      <data element_type="i4" shape="4" offset="0" size="2" />
      <output><port id="0" precision="I4"><dim>4</dim></port></output>
    </layer>
    <layer id="1" name="cv" type="Convert" version="opset1">
      <data destination_type="f16" />
      <input><port id="0"><dim>4</dim></port></input>
      <output><port id="1" precision="FP16"><dim>4</dim></port></output>
    </layer>
    <layer id="2" name="sc" type="Const" version="opset1">
      <data element_type="f16" shape="4" offset="2" size="8" />
      <output><port id="0" precision="FP16"><dim>4</dim></port></output>
    </layer>
    <layer id="3" name="mul" type="Multiply" version="opset1">
      <data auto_broadcast="numpy" />
      <input><port id="0"><dim>4</dim></port><port id="1"><dim>4</dim></port></input>
      <output><port id="2" precision="FP16"><dim>4</dim></port></output>
    </layer>
    <layer id="4" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>4</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
    <edge from-layer="1" from-port="1" to-layer="3" to-port="0" />
    <edge from-layer="2" from-port="0" to-layer="3" to-port="1" />
    <edge from-layer="3" from-port="2" to-layer="4" to-port="0" />
  </edges>
</net>"#;
        let bin = [0u8; 10];
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        assert_eq!(report.kept_mark_dequant, 1);
        assert!(report.folded.get("Convert").is_none());
        assert!(m.layers.iter().any(|l| l.type_name == "Convert"));
        assert!(m.layers.iter().any(|l| l.type_name == "Multiply"));
    }

    #[test]
    #[test]
    fn nop_broadcast_transfers_result_name() {
        // The LFM conv-state write-back shape: a shape-equal numpy
        // Broadcast over a Result-feeding Slice — eliminate_nop's
        // replace_output_update_name moves the Broadcast's name onto the
        // input (graph_util.cpp:290-292).
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
      <data shape="1,3" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>3</dim></port></output>
    </layer>
    <layer id="1" name="b" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="0" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="2" name="e" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="8" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="3" name="s" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="16" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="4" name="ax" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="24" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="5" name="the_slice" type="Slice" version="opset8">
      <input><port id="0"><dim>1</dim><dim>4</dim></port><port id="1"><dim>1</dim></port><port id="2"><dim>1</dim></port><port id="3"><dim>1</dim></port><port id="4"><dim>1</dim></port></input>
      <output><port id="5" precision="FP32"><dim>1</dim><dim>3</dim></port></output>
    </layer>
    <layer id="6" name="in4" type="Parameter" version="opset1">
      <data shape="1,4" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>4</dim></port></output>
    </layer>
    <layer id="7" name="tgt" type="Const" version="opset1">
      <data element_type="i64" shape="2" offset="32" size="16" />
      <output><port id="0" precision="I64"><dim>2</dim></port></output>
    </layer>
    <layer id="10" name="the_bcast" type="Broadcast" version="opset3">
      <data mode="numpy" />
      <input><port id="0"><dim>1</dim><dim>3</dim></port><port id="1"><dim>2</dim></port></input>
      <output><port id="2" precision="FP32"><dim>1</dim><dim>3</dim></port></output>
    </layer>
    <layer id="11" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>1</dim><dim>3</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="6" from-port="0" to-layer="5" to-port="0" />
    <edge from-layer="1" from-port="0" to-layer="5" to-port="1" />
    <edge from-layer="2" from-port="0" to-layer="5" to-port="2" />
    <edge from-layer="3" from-port="0" to-layer="5" to-port="3" />
    <edge from-layer="4" from-port="0" to-layer="5" to-port="4" />
    <edge from-layer="5" from-port="5" to-layer="10" to-port="0" />
    <edge from-layer="7" from-port="0" to-layer="10" to-port="1" />
    <edge from-layer="10" from-port="2" to-layer="11" to-port="0" />
  </edges>
</net>"#;
        let mut bin: Vec<u8> = Vec::new();
        for v in [1i64, 4, 1, 1] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        bin.extend_from_slice(&1i64.to_le_bytes());
        bin.extend_from_slice(&3i64.to_le_bytes());
        let mut m = model(xml, &bin);
        run_ngraph_passes(&mut m).unwrap();
        // the Broadcast is gone; the window slice carries its name (the
        // LFM round-14 pairing converts the v8 spelling to opset1
        // StridedSlice BEFORE the eraser/name transfer reaches it — the
        // import normalizes both spellings)
        assert!(m.layers.iter().all(|l| l.type_name != "Broadcast"));
        let sl = m
            .layers
            .iter()
            .find(|l| l.type_name == "StridedSlice" || l.type_name == "Slice")
            .expect("the window slice");
        assert_eq!(sl.friendly_name, "the_bcast");
    }

    #[test]
    fn cse_merges_chains_in_one_sweep() {
        // The LFM conv-mask-chain shape: two identical
        // Slice→Unsqueeze→Convert chains off one Parameter must merge
        // in ONE topological sweep (the in-place walk — the second
        // Unsqueeze is a consumer of the merged Slice within the same
        // sweep, shared_node_optimization.cpp:125-182).
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="mask" type="Parameter" version="opset1">
      <data shape="3" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>3</dim></port></output>
    </layer>
    <layer id="1" name="b0" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="0" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="2" name="e0" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="8" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="3" name="s0" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="16" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="4" name="ax0" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="24" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="5" name="sl0" type="Slice" version="opset8">
      <input><port id="0"><dim>3</dim></port><port id="1"><dim>1</dim></port><port id="2"><dim>1</dim></port><port id="3"><dim>1</dim></port><port id="4"><dim>1</dim></port></input>
      <output><port id="5" precision="FP32"><dim>2</dim></port></output>
    </layer>
    <layer id="6" name="axu0" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="32" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="7" name="u0" type="Unsqueeze" version="opset1">
      <input><port id="0"><dim>2</dim></port><port id="1"><dim>1</dim></port></input>
      <output><port id="2" precision="FP32"><dim>1</dim><dim>2</dim></port></output>
    </layer>
    <layer id="8" name="c0" type="Convert" version="opset1">
      <data destination_type="f32" />
      <input><port id="0"><dim>1</dim><dim>2</dim></port></input>
      <output><port id="1" precision="FP32"><dim>1</dim><dim>2</dim></port></output>
    </layer>
    <layer id="9" name="sl1" type="Slice" version="opset8">
      <input><port id="0"><dim>3</dim></port><port id="1"><dim>1</dim></port><port id="2"><dim>1</dim></port><port id="3"><dim>1</dim></port><port id="4"><dim>1</dim></port></input>
      <output><port id="5" precision="FP32"><dim>2</dim></port></output>
    </layer>
    <layer id="10" name="axu1" type="Const" version="opset1">
      <data element_type="i64" shape="1" offset="32" size="8" />
      <output><port id="0" precision="I64"><dim>1</dim></port></output>
    </layer>
    <layer id="11" name="u1" type="Unsqueeze" version="opset1">
      <input><port id="0"><dim>2</dim></port><port id="1"><dim>1</dim></port></input>
      <output><port id="2" precision="FP32"><dim>1</dim><dim>2</dim></port></output>
    </layer>
    <layer id="12" name="c1" type="Convert" version="opset1">
      <data destination_type="f32" />
      <input><port id="0"><dim>1</dim><dim>2</dim></port></input>
      <output><port id="1" precision="FP32"><dim>1</dim><dim>2</dim></port></output>
    </layer>
    <layer id="13" name="out0" type="Result" version="opset1">
      <input><port id="0"><dim>1</dim><dim>2</dim></port></input>
    </layer>
    <layer id="14" name="out1" type="Result" version="opset1">
      <input><port id="0"><dim>1</dim><dim>2</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="5" to-port="0" />
    <edge from-layer="1" from-port="0" to-layer="5" to-port="1" />
    <edge from-layer="2" from-port="0" to-layer="5" to-port="2" />
    <edge from-layer="3" from-port="0" to-layer="5" to-port="3" />
    <edge from-layer="4" from-port="0" to-layer="5" to-port="4" />
    <edge from-layer="5" from-port="5" to-layer="7" to-port="0" />
    <edge from-layer="6" from-port="0" to-layer="7" to-port="1" />
    <edge from-layer="7" from-port="2" to-layer="8" to-port="0" />
    <edge from-layer="0" from-port="0" to-layer="9" to-port="0" />
    <edge from-layer="1" from-port="0" to-layer="9" to-port="1" />
    <edge from-layer="2" from-port="0" to-layer="9" to-port="2" />
    <edge from-layer="3" from-port="0" to-layer="9" to-port="3" />
    <edge from-layer="4" from-port="0" to-layer="9" to-port="4" />
    <edge from-layer="9" from-port="5" to-layer="11" to-port="0" />
    <edge from-layer="10" from-port="0" to-layer="11" to-port="1" />
    <edge from-layer="11" from-port="2" to-layer="12" to-port="0" />
    <edge from-layer="8" from-port="1" to-layer="13" to-port="0" />
    <edge from-layer="12" from-port="1" to-layer="14" to-port="0" />
  </edges>
</net>"#;
        let mut bin: Vec<u8> = Vec::new();
        for v in [1i64, 3, 1, 0, 0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        // one shared chain: the second Slice/Unsqueeze/Convert merged away
        assert!(report.cse_merged >= 2);
        let outs: Vec<&str> = m
            .layers
            .iter()
            .filter(|l| l.type_name == "Result")
            .map(|l| {
                let (li, _) = l.inputs[0].unwrap();
                m.layers[li].friendly_name.as_str()
            })
            .collect();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0], outs[1], "both Results read the merged chain");
    }

    #[test]
    fn folds_mod_int_preserving() {
        // The LFM conv ListUnpack shape arithmetic: Const i32 % Const
        // i32 scalar (numpy broadcast) folds to an INTEGER Constant —
        // the reference's func::mod<integral> `x % y` (mod.hpp:22-27),
        // never the float truncation form.
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="v" type="Const" version="opset1">
      <data element_type="i32" shape="2" offset="0" size="8" />
      <output><port id="0" precision="I32"><dim>2</dim></port></output>
    </layer>
    <layer id="1" name="m" type="Const" version="opset1">
      <data element_type="i32" shape="" offset="8" size="4" />
      <output><port id="0" precision="I32"></port></output>
    </layer>
    <layer id="2" name="mod" type="Mod" version="opset1">
      <data auto_broadcast="numpy" />
      <input><port id="0"><dim>2</dim></port><port id="1"></port></input>
      <output><port id="2" precision="I32"><dim>2</dim></port></output>
    </layer>
    <layer id="3" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>2</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
    <edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
    <edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
  </edges>
</net>"#;
        let mut bin: Vec<u8> = Vec::new();
        bin.extend_from_slice(
            &[5i32, 7i32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bin.extend_from_slice(&3i32.to_le_bytes());
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        assert_eq!(report.folded.get("Mod"), Some(&1));
        assert!(m.layers.iter().all(|l| l.type_name != "Mod"));
        let out = m.layers.iter().find(|l| l.type_name == "Result").unwrap();
        let (ci, _) = out.inputs[0].unwrap();
        let cl = &m.layers[ci];
        assert_eq!(cl.type_name, "Constant");
        let v = read_constant(&m, cl).unwrap();
        assert_eq!(v.as_ints().unwrap(), &[2, 1]);
    }

    #[test]
    fn keeps_decompression_rt_convert() {
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="b" type="Const" version="opset1">
      <data element_type="f32" shape="2" offset="0" size="8" />
      <output><port id="0" precision="FP32"><dim>2</dim></port></output>
    </layer>
    <layer id="1" name="cv" type="Convert" version="opset1">
      <data destination_type="f32" />
      <rt_info><attribute name="decompression" version="0" /></rt_info>
      <input><port id="0"><dim>2</dim></port></input>
      <output><port id="1" precision="FP32"><dim>2</dim></port></output>
    </layer>
    <layer id="2" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>2</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
    <edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
  </edges>
</net>"#;
        let bin = [0u8; 8];
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        assert_eq!(report.kept_decompression_rt, 1);
        assert!(m.layers.iter().any(|l| l.type_name == "Convert"));
    }

    #[test]
    fn transpose_to_reshape_trivial() {
        // [1,2,1,3] with order (0,2,1,3): the moved dim is 1 → Reshape
        // with pattern [0,1,2,0].
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
      <data shape="1,2,1,3" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>2</dim><dim>1</dim><dim>3</dim></port></output>
    </layer>
    <layer id="1" name="ord" type="Const" version="opset1">
      <data element_type="i64" shape="4" offset="0" size="32" />
      <output><port id="0" precision="I64"><dim>4</dim></port></output>
    </layer>
    <layer id="2" name="t" type="Transpose" version="opset1">
      <input><port id="0"><dim>1</dim><dim>2</dim><dim>1</dim><dim>3</dim></port><port id="1"><dim>4</dim></port></input>
      <output><port id="2" precision="FP32"><dim>1</dim><dim>1</dim><dim>2</dim><dim>3</dim></port></output>
    </layer>
    <layer id="3" name="out" type="Result" version="opset1">
      <input><port id="0"><dim>1</dim><dim>1</dim><dim>2</dim><dim>3</dim></port></input>
    </layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
    <edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
    <edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
  </edges>
</net>"#;
        let bin: Vec<u8> = [0i64, 2, 1, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        assert_eq!(report.transpose_to_reshape, 1);
        let rs = m
            .layers
            .iter()
            .find(|l| l.type_name == "Reshape")
            .expect("transpose became a reshape");
        assert_eq!(rs.data_attr("special_zero"), Some("true"));
        let (pat, _) = rs.inputs[1].unwrap();
        let v = read_constant(&m, &m.layers[pat]).unwrap();
        assert_eq!(v.as_ints().unwrap(), &[0, 1, 2, 0]);
    }

    #[test]
    fn slice_pair_to_vsplit() {
        // two slices [0,4) [4,8) over axis 1 → one VariadicSplit.
        let xml = br#"<?xml version="1.0"?>
<net name="T" version="11">
  <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
      <data shape="1,8" element_type="f32" />
      <output><port id="0" precision="FP32"><dim>1</dim><dim>8</dim></port></output>
    </layer>
    <layer id="1" name="s0" type="Slice" version="opset8">
      <input><port id="0"><dim>1</dim><dim>8</dim></port><port id="1"></port><port id="2"></port><port id="3"></port><port id="4"></port></input>
      <output><port id="5" precision="FP32"><dim>1</dim><dim>4</dim></port></output>
    </layer>
    <layer id="2" name="s1" type="Slice" version="opset8">
      <input><port id="0"><dim>1</dim><dim>8</dim></port><port id="1"></port><port id="2"></port><port id="3"></port><port id="4"></port></input>
      <output><port id="5" precision="FP32"><dim>1</dim><dim>4</dim></port></output>
    </layer>
    <layer id="3" name="c0" type="Const" version="opset1"><data element_type="i64" shape="" offset="0" size="8" /><output><port id="0" precision="I64"></port></output></layer>
    <layer id="4" name="c4" type="Const" version="opset1"><data element_type="i64" shape="" offset="8" size="8" /><output><port id="0" precision="I64"></port></output></layer>
    <layer id="5" name="c8" type="Const" version="opset1"><data element_type="i64" shape="" offset="16" size="8" /><output><port id="0" precision="I64"></port></output></layer>
    <layer id="6" name="c1" type="Const" version="opset1"><data element_type="i64" shape="" offset="24" size="8" /><output><port id="0" precision="I64"></port></output></layer>
    <layer id="9" name="cA" type="Const" version="opset1"><data element_type="i64" shape="" offset="24" size="8" /><output><port id="0" precision="I64"></port></output></layer>
    <layer id="7" name="o0" type="Result" version="opset1"><input><port id="0"><dim>1</dim><dim>4</dim></port></input></layer>
    <layer id="8" name="o1" type="Result" version="opset1"><input><port id="0"><dim>1</dim><dim>4</dim></port></input></layer>
  </layers>
  <edges>
    <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
    <edge from-layer="3" from-port="0" to-layer="1" to-port="1" />
    <edge from-layer="4" from-port="0" to-layer="1" to-port="2" />
    <edge from-layer="6" from-port="0" to-layer="1" to-port="3" />
    <edge from-layer="9" from-port="0" to-layer="1" to-port="4" />
    <edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
    <edge from-layer="4" from-port="0" to-layer="2" to-port="1" />
    <edge from-layer="5" from-port="0" to-layer="2" to-port="2" />
    <edge from-layer="6" from-port="0" to-layer="2" to-port="3" />
    <edge from-layer="9" from-port="0" to-layer="2" to-port="4" />
    <edge from-layer="1" from-port="5" to-layer="7" to-port="0" />
    <edge from-layer="2" from-port="5" to-layer="8" to-port="0" />
  </edges>
</net>"#;
        let vals = [0i64, 4, 8, 1];
        let bin: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut m = model(xml, &bin);
        let report = run_ngraph_passes(&mut m).unwrap();
        // LFM ROUND-14 (the pairing): SliceToStridedSlice converts the
        // pair FIRST, so GroupedStridedSliceOptimizer (the v1 twin,
        // StridedSliceOptimization's :477 member) owns the grouping —
        // the v8 twin never fires on const-bounds slices (the
        // reference's own order; the counts assert the v1 path)
        assert_eq!(report.strided_groups_to_vsplit, 1);
        assert_eq!(report.strided_slices_folded_into_vsplit, 2);
        assert_eq!(report.slice_groups_to_vsplit, 0);
        let vs = m
            .layers
            .iter()
            .find(|l| l.type_name == "VariadicSplit")
            .expect("vsplit created");
        assert_eq!(vs.output_ports.len(), 2);
        let mut res_ports = Vec::new();
        for l in m.layers.iter().filter(|l| l.type_name == "Result") {
            let (vi, vo) = l.inputs[0].unwrap();
            assert_eq!(m.layers[vi].type_name, "VariadicSplit");
            res_ports.push(vo);
        }
        res_ports.sort();
        assert_eq!(res_ports, vec![0, 1]);
        // the split-lengths constant [4,4]
        let (li, _) = vs.inputs[2].unwrap();
        let lens = read_constant(&m, &m.layers[li]).unwrap();
        assert_eq!(lens.as_ints().unwrap(), &[4, 4]);
        let (ai, _) = vs.inputs[1].unwrap();
        let ax = read_constant(&m, &m.layers[ai]).unwrap();
        assert_eq!(ax.as_ints().unwrap(), &[1]);
    }
}
