//! The ConstantFolding reprise for the shape-computation subgraph (wave 4).
//!
//! The reference frontend runs nGraph passes BEFORE the import
//! (`NGraphPasses::runNGraphPasses`, IE.cpp:6272-6345, called at
//! IE.cpp:6561): `ov::pass::ConstantFolding` (+ the common-optimization
//! fusions) collapses the shape-computation chains — ShapeOf of static
//! inputs, Gather/Concat/Slice of shapes, arithmetic on them — into plain
//! Constant nodes. The per-op `parseNode` importers then read those folded
//! values at the inputs where they require constants:
//!   - `IE::Gather::parseAxis` (gather.cpp:31-43),
//!   - `IE::Reshape::parseOutShape` (reshape.cpp:31-37),
//!   - `vpux::IE::getReduceAxes` (reduce_infer.cpp:228-243),
//!   - `ov::pass::SliceToStridedSlice`'s `get_constant_from_source`
//!     (convert_slice_to_strided_slice.cpp:66-77),
//!   - `parseNode(ov::opset4::Range)`'s `getParentNodeAs<ov::op::v0::
//!     Constant>` (IE.cpp:4888-4893).
//!
//! Our reader keeps the RAW deserialized graph (the passes are a later
//! wave), so those chains are still ops. This module evaluates them on
//! demand — backward from the requiring layer, memoized — reproducing the
//! folded values the reference's parsers observe. Each op's arithmetic is
//! the ov nGraph semantics of the same name; `ShapeOf` reads the
//! SERIALIZED input-port dims (the OV deserializer's shape inference
//! wrote exactly those — for a static graph they are the evaluated
//! shapes), which short-circuits the weight-decompression chains before
//! any large constant is ever read.
//!
//! Honest scope: only the ops the corpus shape-chains use are evaluated
//! (the closure over the constant-requiring inputs of the genai export —
//! 73 layers: Constant/ShapeOf/Gather/Reshape/Squeeze/Unsqueeze/Concat/
//! Add/Subtract/Multiply/Divide/Power/Sqrt/Convert/ReduceMean/ReduceProd/
//! Split). Anything else fails with a named error. Values are carried as
//! i64 or f64 vectors (`cast_vector` semantics); f16 constants are read
//! through f32 (ngraph reads f16 data as float).

use super::ov_ir::{Dim, ElemType, OvLayer, OvModel};
use std::collections::HashMap;

/// One evaluated tensor: the shape plus the flat data (`cast_vector<T>`
/// domain — integers or floats; boolean maps to 0/1 integers, matching
/// ngraph's u1 representation).
#[derive(Clone, Debug, PartialEq)]
pub struct EvalTensor {
    pub shape: Vec<i64>,
    pub data: EvalData,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EvalData {
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

impl EvalTensor {
    pub fn ints(shape: Vec<i64>, values: Vec<i64>) -> EvalTensor {
        EvalTensor {
            shape,
            data: EvalData::Ints(values),
        }
    }

    pub fn as_ints(&self) -> Result<&[i64], String> {
        match &self.data {
            EvalData::Ints(v) => Ok(v),
            EvalData::Floats(_) => Err("expected integer data".into()),
        }
    }

    pub fn as_f64s(&self, out: &mut Vec<f64>) -> Result<(), String> {
        match &self.data {
            EvalData::Ints(v) => {
                out.extend(v.iter().map(|&i| i as f64));
            }
            EvalData::Floats(v) => out.extend_from_slice(v),
        }
        Ok(())
    }

    fn num_elems(&self) -> usize {
        self.shape.iter().map(|&d| d.max(0)).product::<i64>() as usize
    }
}

/// The memoized evaluator over a deserialized model. Keys are
/// (layer index, output ordinal) — Split is multi-output.
pub struct ShapeEval<'m, 'a> {
    model: &'m OvModel<'a>,
    memo: HashMap<(usize, usize), Option<EvalTensor>>,
}

impl<'m, 'a> ShapeEval<'m, 'a> {
    pub fn new(model: &'m OvModel<'a>) -> ShapeEval<'m, 'a> {
        ShapeEval {
            model,
            memo: HashMap::new(),
        }
    }

    /// Evaluate a layer's output; `None` in the memo means "not a constant
    /// expression" (a Parameter or an op on non-constant data).
    pub fn eval(&mut self, layer_idx: usize, out_ordinal: usize) -> Result<EvalTensor, String> {
        if let Some(cached) = self.memo.get(&(layer_idx, out_ordinal)) {
            return cached
                .clone()
                .ok_or_else(|| "not a constant expression".to_string());
        }
        let layer = &self.model.layers[layer_idx];
        let result = self.eval_inner(layer, out_ordinal);
        self.memo
            .insert((layer_idx, out_ordinal), result.clone().ok());
        result
    }

    /// Evaluate an INPUT of a layer (the producer's output value).
    pub fn eval_input(&mut self, layer: &OvLayer, input_idx: usize) -> Result<EvalTensor, String> {
        let (from, out_ordinal) = layer
            .inputs
            .get(input_idx)
            .copied()
            .flatten()
            .ok_or_else(|| format!("input {input_idx} of '{}' is missing", layer.friendly_name))?;
        self.eval(from, out_ordinal)
    }

    fn eval_inner(&mut self, layer: &'m OvLayer, out_ordinal: usize) -> Result<EvalTensor, String> {
        match layer.type_name.as_str() {
            "Constant" => self.eval_constant(layer),
            "ShapeOf" => self.eval_shapeof(layer),
            "Gather" => self.eval_gather(layer),
            "Reshape" => self.eval_reshape(layer),
            "Squeeze" => self.eval_layout(layer),
            "Unsqueeze" => self.eval_layout(layer),
            "Concat" => self.eval_concat(layer),
            "Add" | "Subtract" | "Multiply" | "Divide" | "Power" => {
                self.eval_arith(layer, layer.type_name.as_str())
            }
            "Convert" => self.eval_convert(layer),
            "Sqrt" => self.eval_sqrt(layer),
            "ReduceProd" => self.eval_reduce(layer, out_ordinal),
            "ReduceMean" => self.eval_reduce(layer, out_ordinal),
            "Split" => self.eval_split(layer, out_ordinal),
            other => Err(format!(
                "ConstantFolding reprise: '{}' ({}) is not a shape-computation op",
                layer.friendly_name, other
            )),
        }
    }

    /// A Constant: the `.bin` window read as its element type.
    fn eval_constant(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let decl = layer
            .const_decl
            .as_ref()
            .ok_or_else(|| format!("'{}' is not a Constant", layer.friendly_name))?;
        let bytes = self.model.const_bytes(decl)?;
        let shape = decl.shape.clone();
        let data = match decl.element_type {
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
            // f16 data read as float (cast_vector<float> semantics)
            ElemType::F16 => EvalData::Floats(
                bytes
                    .chunks_exact(2)
                    .map(|c| f16_to_f64(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect(),
            ),
            other => {
                return Err(format!(
                    "ConstantFolding reprise: Constant '{}' has element type {other:?}",
                    layer.friendly_name
                ))
            }
        };
        Ok(EvalTensor { shape, data })
    }

    /// ShapeOf: the value is the input's shape — for the static corpus the
    /// SERIALIZED input-port dims (what the OV deserializer's shape
    /// inference produced). This is the short-circuit that keeps the
    /// weight-decompression chains out of value evaluation.
    fn eval_shapeof(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let dims: Vec<i64> = layer
            .input_ports
            .first()
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => Ok(*v),
                        Dim::Dynamic => Err("dynamic shape".to_string()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let rank = dims.len() as i64;
        Ok(EvalTensor::ints(vec![rank], dims))
    }

    /// Gather (batch_dims=0 — the shape chains' form): out =
    /// data[..., indices, ...] along the constant axis.
    fn eval_gather(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let indices = self.eval_input(layer, 1)?;
        let axis = self.const_axis(layer, 2, data.shape.len())?;
        let idx = indices.as_ints()?;
        if axis < 0 || axis as usize >= data.shape.len() {
            return Err(format!(
                "Gather '{}' axis {axis} out of range",
                layer.friendly_name
            ));
        }
        let axis = axis as usize;
        let outer: i64 = data.shape[..axis].iter().product();
        let inner: i64 = data.shape[axis + 1..].iter().product();
        let idx_count = idx.len() as i64;
        let mut shape = data.shape[..axis].to_vec();
        shape.extend_from_slice(&indices.shape);
        shape.extend_from_slice(&data.shape[axis + 1..]);
        let data_len = (outer * data.shape[axis] * inner) as usize;
        // gather.hpp:42-48 — the negative-index wrap + the zero-filled
        // out-of-bound read (the ngraph_passes::gather twin)
        let dim = data.shape[axis];
        let norm_idx = |mut i: i64| -> Option<i64> {
            if i < 0 {
                i += dim;
            }
            if i < 0 || i >= dim {
                None
            } else {
                Some(i)
            }
        };
        match &data.data {
            EvalData::Ints(v) => {
                if data_len != v.len() {
                    return Err(format!(
                        "Gather '{}': constant shape/data mismatch",
                        layer.friendly_name
                    ));
                }
                let v = v.clone();
                let mut out = Vec::with_capacity((outer * idx_count * inner) as usize);
                for o in 0..outer {
                    for &i in idx {
                        for n in 0..inner {
                            let e = match norm_idx(i) {
                                Some(i) => v[((o * dim + i) * inner + n) as usize],
                                None => 0,
                            };
                            out.push(e);
                        }
                    }
                }
                Ok(EvalTensor {
                    shape,
                    data: EvalData::Ints(out),
                })
            }
            EvalData::Floats(v) => {
                if data_len != v.len() {
                    return Err(format!(
                        "Gather '{}': constant shape/data mismatch",
                        layer.friendly_name
                    ));
                }
                let v = v.clone();
                let mut out = Vec::with_capacity((outer * idx_count * inner) as usize);
                for o in 0..outer {
                    for &i in idx {
                        for n in 0..inner {
                            let e = match norm_idx(i) {
                                Some(i) => v[((o * dim + i) * inner + n) as usize],
                                None => 0.0,
                            };
                            out.push(e);
                        }
                    }
                }
                Ok(EvalTensor {
                    shape,
                    data: EvalData::Floats(out),
                })
            }
        }
    }

    /// Reshape: the values are a pure reinterpretation; the output shape
    /// is the SERIALIZED output dims (the evaluated shape the serializer
    /// wrote).
    fn eval_reshape(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let out_shape: Vec<i64> = layer
            .output_ports
            .first()
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => Ok(*v),
                        Dim::Dynamic => Err("dynamic shape".to_string()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        if data.num_elems() != out_shape.iter().map(|&d| d.max(0)).product::<i64>() as usize {
            return Err(format!(
                "Reshape '{}': element count mismatch",
                layer.friendly_name
            ));
        }
        Ok(EvalTensor {
            shape: out_shape,
            data: data.data,
        })
    }

    /// Squeeze/Unsqueeze: layout-only — data carried, shape from the
    /// serialized output dims.
    fn eval_layout(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let out_shape: Vec<i64> = layer
            .output_ports
            .first()
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => Ok(*v),
                        Dim::Dynamic => Err("dynamic shape".to_string()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        if data.num_elems() != out_shape.iter().map(|&d| d.max(0)).product::<i64>() as usize {
            return Err(format!("'{}': element count mismatch", layer.friendly_name));
        }
        Ok(EvalTensor {
            shape: out_shape,
            data: data.data,
        })
    }

    /// Concat along the constant axis.
    fn eval_concat(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let axis: i64 = layer
            .data_attr("axis")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Concat '{}' without axis", layer.friendly_name))?;
        let axis = if axis < 0 {
            axis + layer.input_ports[0].dims.len() as i64
        } else {
            axis
        } as usize;
        let mut inputs = Vec::with_capacity(layer.inputs.len());
        for i in 0..layer.inputs.len() {
            inputs.push(self.eval_input(layer, i)?);
        }
        let first = &inputs[0];
        let axis = if first.shape.len() == 0 { 0 } else { axis };
        let mut shape = first.shape.clone();
        let mut is_float = matches!(first.data, EvalData::Floats(_));
        for t in &inputs[1..] {
            if matches!(t.data, EvalData::Floats(_)) {
                is_float = true;
            }
            shape[axis] += t.shape.get(axis).copied().unwrap_or(0);
        }
        let mut ints: Vec<Vec<i64>> = Vec::new();
        let mut floats: Vec<Vec<f64>> = Vec::new();
        for t in &inputs {
            match &t.data {
                EvalData::Ints(v) => ints.push(v.clone()),
                EvalData::Floats(v) => floats.push(v.clone()),
            }
        }
        let outer: i64 = first.shape[..axis].iter().product();
        let inner: i64 = first.shape[axis + 1..].iter().product();
        let data = if is_float {
            let mut srcs = Vec::with_capacity(inputs.len());
            for t in &inputs {
                let mut f = Vec::new();
                t.as_f64s(&mut f)?;
                srcs.push(f);
            }
            let mut out = Vec::new();
            for o in 0..outer {
                for src in &srcs {
                    let n = (src.len() as i64 / (outer * inner).max(1)) as i64;
                    for k in 0..(n * inner) {
                        out.push(src[(o * n * inner + k) as usize]);
                    }
                }
            }
            EvalData::Floats(out)
        } else {
            let mut out = Vec::new();
            for o in 0..outer {
                for src in &ints {
                    let n = (src.len() as i64 / (outer * inner).max(1)) as i64;
                    for k in 0..(n * inner) {
                        out.push(src[(o * n * inner + k) as usize]);
                    }
                }
            }
            EvalData::Ints(out)
        };
        Ok(EvalTensor { shape, data })
    }

    /// The binary arithmetic with numpy broadcasting (auto_broadcast=
    /// numpy — the corpus spelling).
    fn eval_arith(&mut self, layer: &'m OvLayer, op: &str) -> Result<EvalTensor, String> {
        let a = self.eval_input(layer, 0)?;
        let b = self.eval_input(layer, 1)?;
        let out_shape = broadcast_shapes(&a.shape, &b.shape)?;
        let a_bc = broadcast_to(&a, &out_shape)?;
        let b_bc = broadcast_to(&b, &out_shape)?;
        let is_float =
            matches!(a_bc.data, EvalData::Floats(_)) || matches!(b_bc.data, EvalData::Floats(_));
        let n = out_shape.iter().map(|&d| d.max(0)).product::<i64>() as usize;
        let data = if is_float {
            let mut av = Vec::with_capacity(n);
            let mut bv = Vec::with_capacity(n);
            a_bc.as_f64s(&mut av)?;
            b_bc.as_f64s(&mut bv)?;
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
            let av = match a_bc.data {
                EvalData::Ints(v) => v,
                _ => unreachable!(),
            };
            let bv = match b_bc.data {
                EvalData::Ints(v) => v,
                _ => unreachable!(),
            };
            EvalData::Ints(
                av.iter()
                    .zip(&bv)
                    .map(|(&x, &y)| match op {
                        "Add" => x.wrapping_add(y),
                        "Subtract" => x.wrapping_sub(y),
                        "Multiply" => x.wrapping_mul(y),
                        // ngraph integer division (pythondiv on the
                        // corpus chains never fires on integers)
                        "Divide" => {
                            if y == 0 {
                                0
                            } else if (x < 0) != (y < 0) && x % y != 0 {
                                x / y + 1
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
        Ok(EvalTensor {
            shape: out_shape,
            data,
        })
    }

    /// Convert: the element cast per destination_type (ngraph
    /// ConvertSemantics — float→int truncates toward zero).
    fn eval_convert(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let dst = layer
            .data_attr("destination_type")
            .and_then(ElemType::from_data_str)
            .ok_or_else(|| format!("Convert '{}' without destination_type", layer.friendly_name))?;
        let shape: Vec<i64> = layer
            .output_ports
            .first()
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => Ok(*v),
                        Dim::Dynamic => Err("dynamic shape".to_string()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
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
        Ok(EvalTensor { shape, data })
    }

    fn eval_sqrt(&mut self, layer: &'m OvLayer) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let mut v = Vec::new();
        data.as_f64s(&mut v)?;
        Ok(EvalTensor {
            shape: data.shape,
            data: EvalData::Floats(v.iter().map(|&f| f.sqrt()).collect()),
        })
    }

    /// ReduceProd/ReduceMean over the constant axes (getReduceAxes
    /// semantics: negative normalized, sorted).
    fn eval_reduce(
        &mut self,
        layer: &'m OvLayer,
        _out_ordinal: usize,
    ) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let axes_const = self.eval_input(layer, 1)?;
        let mut axes: Vec<i64> = axes_const.as_ints()?.to_vec();
        let rank = data.shape.len() as i64;
        for a in axes.iter_mut() {
            if *a < 0 {
                *a += rank;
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
                    return Err(format!(
                        "ConstantFolding reprise: integer ReduceMean at '{}'",
                        layer.friendly_name
                    ));
                }
                let out = reduce_over(v, &data.shape, &axes, |a, b| a.wrapping_mul(b), 1i64);
                Ok(EvalTensor {
                    shape,
                    data: EvalData::Ints(out),
                })
            }
            EvalData::Floats(v) => {
                let out = if is_mean {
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
                    data: EvalData::Floats(out),
                })
            }
        }
    }

    /// Split: output ordinal k of num_splits pieces along the axis.
    fn eval_split(&mut self, layer: &'m OvLayer, out_ordinal: usize) -> Result<EvalTensor, String> {
        let data = self.eval_input(layer, 0)?;
        let num_splits: i64 = layer
            .data_attr("num_splits")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Split '{}' without num_splits", layer.friendly_name))?;
        let axis = self.const_axis(layer, 1, data.shape.len())? as usize;
        let dim = data.shape[axis];
        if dim % num_splits != 0 {
            return Err(format!(
                "Split '{}': dim {dim} not divisible by {num_splits}",
                layer.friendly_name
            ));
        }
        let piece = dim / num_splits;
        let lo = out_ordinal as i64 * piece;
        let outer: i64 = data.shape[..axis].iter().product();
        let inner: i64 = data.shape[axis + 1..].iter().product();
        let mut shape = data.shape.clone();
        shape[axis] = piece;
        match &data.data {
            EvalData::Ints(v) => {
                let mut out = Vec::with_capacity((outer * piece * inner) as usize);
                for o in 0..outer {
                    for d in lo..lo + piece {
                        for n in 0..inner {
                            out.push(v[((o * dim + d) * inner + n) as usize]);
                        }
                    }
                }
                Ok(EvalTensor {
                    shape,
                    data: EvalData::Ints(out),
                })
            }
            EvalData::Floats(v) => {
                let mut out = Vec::with_capacity((outer * piece * inner) as usize);
                for o in 0..outer {
                    for d in lo..lo + piece {
                        for n in 0..inner {
                            out.push(v[((o * dim + d) * inner + n) as usize]);
                        }
                    }
                }
                Ok(EvalTensor {
                    shape,
                    data: EvalData::Floats(out),
                })
            }
        }
    }

    /// A constant axis input (the folded-axis convention: i64/i32
    /// constant, negative normalized against the rank).
    fn const_axis(
        &mut self,
        layer: &'m OvLayer,
        input_idx: usize,
        rank: usize,
    ) -> Result<i64, String> {
        let t = self.eval_input(layer, input_idx)?;
        let v = t.as_ints()?;
        if v.len() != 1 {
            return Err(format!("'{}': expected a scalar axis", layer.friendly_name));
        }
        let mut axis = v[0];
        if axis < 0 {
            axis += rank as i64;
        }
        Ok(axis)
    }
}

/// numpy broadcasting shape (auto_broadcast=numpy).
pub(crate) fn broadcast_shapes(a: &[i64], b: &[i64]) -> Result<Vec<i64>, String> {
    let rank = a.len().max(b.len());
    let mut out = vec![0i64; rank];
    for i in 0..rank {
        let da = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        }
        .max(0);
        let db = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        }
        .max(0);
        out[i] = if da == 1 {
            db
        } else if db == 1 || da == db {
            da
        } else {
            return Err(format!("shapes {a:?} and {b:?} not broadcastable"));
        };
    }
    Ok(out)
}

pub(crate) fn broadcast_to(t: &EvalTensor, shape: &[i64]) -> Result<EvalTensor, String> {
    if &t.shape == shape {
        return Ok(t.clone());
    }
    let src_len = t.num_elems();
    if src_len == 0 || src_len == 1 {
        let splat = match &t.data {
            EvalData::Ints(v) => EvalData::Ints(vec![
                *v.first().unwrap_or(&0);
                shape.iter().map(|&d| d.max(0)).product::<i64>()
                    as usize
            ]),
            EvalData::Floats(v) => EvalData::Floats(vec![
                *v.first().unwrap_or(&0.0);
                shape.iter().map(|&d| d.max(0)).product::<i64>()
                    as usize
            ]),
        };
        return Ok(EvalTensor {
            shape: shape.to_vec(),
            data: splat,
        });
    }
    // general right-aligned broadcast with dim-1 replication
    let n: usize = shape.iter().map(|&d| d.max(0)).product::<i64>() as usize;
    let rank = shape.len();
    let mut src_strides = vec![1i64; t.shape.len()];
    for i in (0..t.shape.len().saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * t.shape[i + 1].max(0);
    }
    // coordinate map: dst coord i is the src coord at the right-aligned
    // dim (0 when the src dim is 1 — numpy replication)
    let coord_map = |flat: usize| -> usize {
        let mut dst_coord = vec![0i64; rank];
        let mut rem = flat as i64;
        for i in (0..rank).rev() {
            let dim = shape[i].max(0);
            dst_coord[i] = rem % dim;
            rem /= dim;
        }
        let mut src = 0i64;
        for i in 0..rank {
            let s_off = i + rank - t.shape.len();
            if s_off < t.shape.len() {
                let sc = if t.shape[s_off] == 1 { 0 } else { dst_coord[i] };
                src += sc * src_strides[s_off];
            }
        }
        src as usize
    };
    match &t.data {
        EvalData::Ints(v) => Ok(EvalTensor {
            shape: shape.to_vec(),
            data: EvalData::Ints((0..n).map(|f| v[coord_map(f)]).collect()),
        }),
        EvalData::Floats(v) => Ok(EvalTensor {
            shape: shape.to_vec(),
            data: EvalData::Floats((0..n).map(|f| v[coord_map(f)]).collect()),
        }),
    }
}

pub(crate) fn reduce_over<T: Clone>(
    v: &[T],
    shape: &[i64],
    axes: &[i64],
    f: impl Fn(T, T) -> T,
    unit: T,
) -> Vec<T> {
    let outer: i64 = shape
        .iter()
        .enumerate()
        .filter(|(i, _)| !axes.contains(&(*i as i64)))
        .map(|(_, &d)| d.max(0))
        .product();
    let inner: i64 = shape
        .iter()
        .enumerate()
        .filter(|(i, _)| axes.contains(&(*i as i64)))
        .map(|(_, &d)| d.max(0))
        .product();
    if inner == 0 {
        return Vec::new();
    }
    // iterate in the reduced layout: outer groups of `inner` contiguous?
    // Only correct when the reduced axes form a contiguous suffix OR we
    // gather strides properly — do the general stride walk.
    let rank = shape.len();
    let mut strides = vec![1i64; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1].max(0);
    }
    let out_coords: Vec<Vec<i64>> = {
        let mut acc = vec![vec![]]; // coordinate lists of non-reduced dims
        for (i, &d) in shape.iter().enumerate() {
            if axes.contains(&(i as i64)) {
                continue;
            }
            let mut next = Vec::new();
            for c in &acc {
                for k in 0..d.max(0) {
                    let mut c2 = c.clone();
                    c2.push(k);
                    next.push(c2);
                }
            }
            acc = next;
        }
        acc
    };
    let red_coords: Vec<Vec<i64>> = {
        let mut acc = vec![vec![]];
        for (i, &d) in shape.iter().enumerate() {
            if !axes.contains(&(i as i64)) {
                continue;
            }
            let mut next = Vec::new();
            for c in &acc {
                for k in 0..d.max(0) {
                    let mut c2 = c.clone();
                    c2.push(k);
                    next.push(c2);
                }
            }
            acc = next;
        }
        acc
    };
    let flat = |coords: &[i64]| -> usize {
        coords
            .iter()
            .zip(&strides)
            .map(|(&c, &s)| c * s)
            .sum::<i64>() as usize
    };
    let mut out = Vec::with_capacity(out_coords.len());
    for oc in &out_coords {
        let mut acc = unit.clone();
        for rc in &red_coords {
            let mut full = oc.clone();
            // merge the reduced coords back at their dims
            let mut it = 0;
            let mut merged = Vec::with_capacity(rank);
            for i in 0..rank {
                if axes.contains(&(i as i64)) {
                    merged.push(rc[it]);
                    it += 1;
                } else {
                    merged.push(full.remove(0));
                }
            }
            acc = f(acc, v[flat(&merged)].clone());
        }
        out.push(acc);
    }
    let _ = (outer, inner);
    out
}

/// f16 (IEEE half) → f64 — ngraph reads f16 constants as float.
pub(crate) fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f64;
    if exp == 0 {
        sign * frac * 2f64.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + frac / 1024.0) * 2f64.powi(exp - 15)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_read() {
        // 0x3C00 = 1.0, 0x4000 = 2.0, 0x3800 = 0.5
        assert_eq!(f16_to_f64(0x3C00), 1.0);
        assert_eq!(f16_to_f64(0x4000), 2.0);
        assert_eq!(f16_to_f64(0x3800), 0.5);
        assert_eq!(f16_to_f64(0xBC00), -1.0);
    }

    #[test]
    fn broadcast_shapes_numpy() {
        assert_eq!(broadcast_shapes(&[1, 64, 1], &[3]).unwrap(), vec![1, 64, 3]);
        assert_eq!(broadcast_shapes(&[1], &[1152]).unwrap(), vec![1152]);
        assert!(broadcast_shapes(&[2], &[3]).is_err());
    }

    #[test]
    fn broadcast_splat_and_dims() {
        let t = EvalTensor::ints(vec![1], vec![7]);
        let b = broadcast_to(&t, &[1, 1, 1152]).unwrap();
        assert_eq!(b.shape, vec![1, 1, 1152]);
        assert_eq!(b.as_ints().unwrap().len(), 1152);
        // dim-1 replication: [1,3] -> [2,3]
        let t = EvalTensor::ints(vec![1, 3], vec![1, 2, 3]);
        let b = broadcast_to(&t, &[2, 3]).unwrap();
        assert_eq!(b.as_ints().unwrap(), vec![1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn reduce_prod_axis0() {
        // ShapeOf value [1,1152] reduced over axis 0 keep_dims → [1152]
        let t = EvalTensor::ints(vec![2], vec![1, 1152]);
        let out = reduce_over(
            t.as_ints().unwrap(),
            &t.shape,
            &[0],
            |a, b| a.wrapping_mul(b),
            1i64,
        );
        assert_eq!(out, vec![1152]);
    }
}
