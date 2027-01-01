//! The IE-dialect import (wave 2): `OvModel` → `IeModule`, a 1:1
//! transcription of `NGraphImporter` from
//! npu_compiler `src/vpux_compiler/src/frontend/IE.cpp` (@0ce4ad625).
//!
//! Structure mirrors the reference:
//! - [`import_network`]  — `vpux::IE::importNetwork` (IE.cpp:6544-6603):
//!   module + NetworkInfo + the main func;
//! - [`Importer::build_main_func`] — `NGraphImporter::buildMainFunc`
//!   (IE.cpp:822-965): parameter block args, the ordered-op dispatch loop,
//!   func.return;
//! - `parse_node_*`       — the per-op `parseNode` overloads, each citing
//!   its IE.cpp lines;
//! - constant folding / shape inference ONLY where the reference does it in
//!   the frontend: `IE::Gather::parseAxis` (dialect/IE/IR/ops/gather.cpp:
//!   23-51) and `IE::Reshape::parseOutShape` (dialect/IE/IR/ops/reshape.cpp:
//!   25-87). No extra passes, no reordering.
//!
//! NOT translated here (honest): the nGraph passes run before import
//! (`NGraphPasses::runNGraphPasses`, IE.cpp:6572 — a later wave records
//! which of them fire on the corpus), the sparsity statistics op
//! (addSparsityStatistics, IE.cpp:6498-6520 — only when the OV rt_info
//! carries activation_sparsity_statistic), and the location/timing
//! instrumentation.

use super::ir_ext::ValueId;
use super::ir_ext::{Content, DataInfo, IeAttr, IeModule, IeOp, Loc, TensorType, K_DYNAMIC};
use super::ov_ir::{Dim, ElemType, OvLayer, OvModel, PortData};
use crate::vpux::ir::OpName;

/// `vpux::IE::ImportNetworkConfig` (frontend/IE.hpp:53-65) — the defaults
/// are the reference's defaults.
#[derive(Clone, Debug)]
pub struct ImportNetworkConfig {
    pub shared_constants: bool,
    pub enable_profiling: bool,
    /// DummyOpMode::DISABLED (unsupported ops THROW, IE.cpp:899-907).
    pub stub_layers_disabled: bool,
    pub dynamic_shape_to_static: bool,
}

impl Default for ImportNetworkConfig {
    fn default() -> Self {
        ImportNetworkConfig {
            shared_constants: false,
            enable_profiling: false,
            stub_layers_disabled: true,
            dynamic_shape_to_static: false,
        }
    }
}

/// `vpux::IE::buildOVResults` (IE.cpp:6628-6653) — the PRE-PASS Results
/// snapshot. The reference freezes each Result's tensor-name set into a
/// copied node wired onto a fake Parameter (`copy_with_new_inputs`),
/// taken BEFORE `runNGraphPasses` mutates the graph (compiler.cpp:769),
/// and `addNetworkInfoOp` reads the names from that snapshot. The
/// nop-elimination passes bypass identity producers (the LFM
/// conv-state write-back's `aten::copy_/Broadcast`): a post-pass
/// producer resolution picks up the bypassed producer's port names
/// ("270,new_conv_state.1" where the golden carries the Broadcast's
/// "cache_params.present.conv.0,conv_state.1"), so the snapshot is
/// load-bearing. The name set frozen here is the deserialized state:
/// sorted(producer port names ∪ Result output_names) — the
/// DeepSeek-pinned union semantics (IE.cpp:6388-6397 over the
/// deserialized ov::Model).
pub fn build_ov_results(model: &OvModel) -> Vec<Vec<String>> {
    model
        .result_idxs
        .iter()
        .map(|&ridx| {
            let result = &model.layers[ridx];
            let mut tensor_names: Vec<String> = result.output_names.clone().unwrap_or_default();
            if let Some(Some((from, out_ordinal))) = result.inputs.first().map(|x| *x) {
                if let Some(p) = model.layers[from].output_ports.get(out_ordinal) {
                    if let Some(n) = &p.names {
                        tensor_names.extend(n.iter().cloned());
                    }
                }
            }
            tensor_names.sort();
            tensor_names.dedup();
            tensor_names
        })
        .collect()
}

/// `vpux::IE::importNetwork` (IE.cpp:6544-6603). Returns the module or the
/// VPUX_THROW message (the error strings are part of the equivalence
/// contract — the vcl log surface carries them).
///
/// `original_result_names`: the `buildOVResults` snapshot taken BEFORE
/// the nGraph passes (None on the no-pass paths — the post-pass model
/// IS the original there). `addNetworkInfoOp` reads the tensor names
/// from the snapshot (IE.cpp:6476-6478) and everything else from the
/// passed model.
pub fn import_network<'a>(
    model: &OvModel<'a>,
    original_result_names: Option<Vec<Vec<String>>>,
    cfg: &ImportNetworkConfig,
) -> Result<IeModule<'a>, String> {
    let mut importer = Importer {
        model,
        original_result_names,
        cfg,
        cur: 0,
        defs: vec![None; model.layers.len()],
        ops: Vec::new(),
        input_infos: Vec::new(),
        output_infos: Vec::new(),
        output_values: Vec::new(),
        eval: super::shape_eval::ShapeEval::new(model),
    };
    // IE.cpp:6560-6562: dynamicToStaticShape — apply parameter upper bounds.
    // (The corpus inputs are static; the dynamic path is exercised by the
    // DeepSeek entry — recorded gap, see the module docs.)
    importer.build_network_info();
    importer.build_main_func()?;
    Ok(IeModule {
        net_name: model.name.clone(),
        input_infos: std::mem::take(&mut importer.input_infos),
        output_infos: std::mem::take(&mut importer.output_infos),
        num_args: model.parameter_idxs.len(),
        ops: importer.ops,
        output_values: importer.output_values,
        func_name: "main".to_string(),
    })
}

struct Importer<'m, 'a> {
    model: &'m OvModel<'a>,
    /// The buildOVResults name snapshot (None on the no-pass paths).
    original_result_names: Option<Vec<Vec<String>>>,
    #[allow(dead_code)]
    cfg: &'m ImportNetworkConfig,
    /// The layer currently being parsed (the def-map index).
    cur: usize,
    /// Per layer: the defining value (block arg for Parameters, op result
    /// otherwise) — `_importedVals` (IE.cpp:889).
    defs: Vec<Option<ValueId>>,
    ops: Vec<IeOp<'a>>,
    input_infos: Vec<DataInfo>,
    output_infos: Vec<DataInfo>,
    output_values: Vec<ValueId>,
    /// The ConstantFolding reprise over the raw graph (shape_eval) —
    /// evaluates the shape-computation chains at the inputs where the
    /// reference's parsers read folded constants.
    eval: super::shape_eval::ShapeEval<'m, 'a>,
}

/// Where a layer's output-0 value lives.
#[derive(Clone, Copy)]
#[allow(dead_code)]
enum Def {
    Arg(usize),
    Op(usize),
}

impl<'m, 'a> Importer<'m, 'a> {
    /// `importShape` (IE.cpp:354-363): static dims pass through, dynamic
    /// dims become the mlir sentinel.
    fn import_shape(dims: &[Dim]) -> Vec<i64> {
        dims.iter()
            .map(|d| match d {
                Dim::Static(v) => *v,
                Dim::Dynamic => K_DYNAMIC,
            })
            .collect()
    }

    fn tensor_type(&self, port: &PortData, fallback_elem: ElemType) -> TensorType {
        TensorType::new(
            Self::import_shape(&port.dims),
            port.precision.unwrap_or(fallback_elem),
        )
    }

    /// The output-port element type, falling back to the Constant `<data>`
    /// element_type when the port precision is unspecified.
    fn out_elem(&self, layer: &OvLayer, ordinal: usize) -> ElemType {
        layer
            .output_ports
            .get(ordinal)
            .and_then(|p| p.precision)
            .or_else(|| layer.const_decl.as_ref().map(|c| c.element_type))
            .unwrap_or(ElemType::Dynamic)
    }

    fn result_types(&self, layer: &OvLayer) -> Vec<TensorType> {
        (0..layer.output_ports.len())
            .map(|i| {
                TensorType::new(
                    Self::import_shape(&layer.output_ports[i].dims),
                    self.out_elem(layer, i),
                )
            })
            .collect()
    }

    fn loc(&self, layer: &OvLayer) -> Loc {
        // createLocation — createLayerLocation(name, type_name)
        // (IE.cpp:5296-5298).
        Loc {
            name: layer.friendly_name.clone(),
            node_type: layer.type_name.clone(),
        }
    }

    fn operand(&self, layer: &OvLayer, input_idx: usize) -> Result<ValueId, String> {
        // getInputs — the input's source output through _importedVals.
        layer
            .inputs
            .get(input_idx)
            .and_then(|i| *i)
            .map(|(from, out_ordinal)| self.value_of(from, out_ordinal))
            .ok_or_else(|| {
                format!(
                    "nGraph node '{}' has unsupported number of inputs '{}' (input {} missing)",
                    layer.friendly_name,
                    layer.inputs.len(),
                    input_idx
                )
            })
    }

    fn value_of(&self, layer_idx: usize, out_ordinal: usize) -> ValueId {
        match self.defs[layer_idx] {
            Some(ValueId::BlockArg { index, .. }) => {
                debug_assert_eq!(out_ordinal, 0);
                ValueId::BlockArg { block: 0, index }
            }
            Some(ValueId::OpResult { op, .. }) => ValueId::OpResult {
                op,
                index: out_ordinal,
            },
            _ => unreachable!("def not registered for layer {layer_idx}"),
        }
    }

    /// The constant feeding an input, for the frontend's in-importer
    /// constant reads (Gather axis / Reshape shape / Conv filter shape).
    fn input_const(&self, layer: &OvLayer, input_idx: usize) -> Option<&'m OvLayer> {
        let (from, _) = layer.inputs.get(input_idx).copied().flatten()?;
        let producer = &self.model.layers[from];
        if producer.type_name == "Constant" {
            Some(producer)
        } else {
            None
        }
    }

    /// Read an i64 vector constant (Const::getConstArrValue class).
    fn const_i64_vec(&self, layer: &'m OvLayer) -> Result<Vec<i64>, String> {
        let decl = layer
            .const_decl
            .as_ref()
            .ok_or_else(|| format!("'{}' is not a Constant", layer.friendly_name))?;
        let bytes = self.model.const_bytes(decl)?;
        // `Constant::cast_vector<int64_t>` (constant.hpp:242-253 ->
        // data::cast_n constant.cpp:761-775 -> ConstCast :664-670 ->
        // reference::convert): reads every element in the CONSTANT'S OWN
        // element type and statically casts it to int64_t — an i32
        // split_lengths vector (the LFM conv ListUnpack's [B, C, ~h])
        // widens, exactly like the reference's importer accepts it
        // (IE.cpp:5179-5190).
        let et = decl.element_type;
        let width: usize = match et {
            ElemType::I64 | ElemType::U64 | ElemType::F64 => 8,
            ElemType::I32 | ElemType::U32 | ElemType::F32 => 4,
            ElemType::I16 | ElemType::U16 | ElemType::F16 => 2,
            ElemType::I8 | ElemType::U8 | ElemType::Boolean => 1,
            other => {
                return Err(format!(
                    "Constant '{}' has element type {other:?} outside cast_vector<int64_t>'s decode set",
                    layer.friendly_name
                ))
            }
        };
        if bytes.len() % width != 0 {
            return Err(format!(
                "Constant '{}' is not aligned to element type {:?}",
                layer.friendly_name, et
            ));
        }
        let widen = |raw: &[u8]| -> i64 {
            match et {
                ElemType::I64 => i64::from_le_bytes(raw.try_into().unwrap()),
                ElemType::I32 => i32::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::I16 => i16::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::I8 => raw[0] as i8 as i64,
                ElemType::U8 => raw[0] as i64,
                ElemType::U16 => u16::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::U32 => u32::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::U64 => u64::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::Boolean => (raw[0] != 0) as i64,
                ElemType::F32 => f32::from_le_bytes(raw.try_into().unwrap()) as i64,
                ElemType::F64 => f64::from_le_bytes(raw.try_into().unwrap()) as i64,
                // f16 reads through f32 (the reference's element
                // iterator decodes the half, then reference::convert
                // casts) — shape_eval.rs's read_elems convention.
                ElemType::F16 => {
                    super::shape_eval::f16_to_f64(u16::from_le_bytes(raw.try_into().unwrap()))
                        as i64
                }
                _ => unreachable!("the width match gates the decode set"),
            }
        };
        Ok(bytes.chunks_exact(width).map(widen).collect())
    }

    fn push_op(
        &mut self,
        layer: &'m OvLayer,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<TensorType>,
        attrs: Vec<(&'static str, IeAttr<'a>)>,
    ) -> usize {
        let index = self.ops.len();
        self.ops.push(IeOp {
            name,
            loc: self.loc(layer),
            operands,
            result_types,
            attrs,
            index,
        });
        self.defs[self.cur] = Some(ValueId::OpResult {
            op: index,
            index: 0,
        });
        index
    }

    /// `addNetworkInfoOp` (IE.cpp:6443-6490): the net.NetworkInfoOp with one
    /// net.DataInfoOp per parameter and per result.
    fn build_network_info(&mut self) {
        for &pidx in &self.model.parameter_idxs {
            let param = &self.model.layers[pidx];
            // createPrimaryNameAttr / createInputNameAttr: for a Parameter,
            // make_tensor_output_name(output(0)) = the friendly name (params
            // are single-output; IE.cpp:177-184, 6366-6381).
            let primary_name = param.friendly_name.clone();
            let user_type = self.tensor_type(
                param.output_ports.first().unwrap(),
                param
                    .const_decl
                    .as_ref()
                    .map(|c| c.element_type)
                    .unwrap_or(ElemType::Dynamic),
            );
            // createTensorNamesAttr (IE.cpp:6388-6397): output tensor names,
            // SORTED, or nullptr when absent.
            let tensor_names = param
                .output_ports
                .first()
                .and_then(|p| p.names.clone())
                .map(|mut n| {
                    n.sort();
                    n
                })
                .unwrap_or_default();
            self.input_infos.push(DataInfo {
                primary_name,
                loc_name: param.friendly_name.clone(),
                user_type,
                original_shape: None,
                friendly_name: None,
                input_name: None,
                tensor_names,
            });
        }
        for (ri, &ridx) in self.model.result_idxs.iter().enumerate() {
            let result = &self.model.layers[ridx];
            // For a Result the primary name is the producing output's name
            // (make_tensor_output_name(node.input_value(0)), IE.cpp:6366-
            // 6372); the ORIGINAL node (the xml Result layer) keeps its own
            // friendly name in the friendlyName attr when it differs
            // (IE.cpp:6421-6424).
            let (from, out_ordinal) = result.inputs[0].expect("Result without input");
            let producer = &self.model.layers[from];
            let mut primary_name = producer.friendly_name.clone();
            if producer.output_ports.len() != 1 {
                primary_name.push_str(&format!(".{out_ordinal}"));
            }
            let user_type = self.tensor_type(
                result.input_ports.first().unwrap(),
                self.out_elem(producer, out_ordinal),
            );
            let friendly_name =
                (result.friendly_name != primary_name).then(|| result.friendly_name.clone());
            // createTensorNamesAttr (IE.cpp:6388-6397): the node's
            // output-tensor names, SORTED. For a Result the output
            // tensor ALIASES the producer's output tensor, which the
            // deserializer already named from the producer port's
            // `names` attr (xml_deserialize_util.cpp:1346-1348
            // ovNode->get_output_tensor(i).set_names(port names)); the
            // Result layer's own output_names attr adds its names on
            // top (xml_deserialize_util.cpp:1410-1416 — the
            // output_names-present arm set_names on the SAME shared
            // tensor, the absent arm add_not_parameter_names copies the
            // producer's). The Result's tensor-name set is therefore
            // the UNION — golden-pinned on the DeepSeek genai entry:
            // OVResult['447','448','hidden_states.9','present.0.key']
            // = sorted(producer port names ∪ Result output_names),
            // 57/57 results.
            //
            // LFM ROUND 36: the names come from the buildOVResults
            // PRE-PASS snapshot when one was taken (the reference's
            // addNetworkInfoOp reads the frozen copy — the
            // nop-eliminated producer's port names must not leak in).
            let mut tensor_names: Vec<String> = result.output_names.clone().unwrap_or_default();
            if let Some(p) = producer.output_ports.get(out_ordinal) {
                if let Some(n) = &p.names {
                    tensor_names.extend(n.iter().cloned());
                }
            }
            tensor_names.sort();
            tensor_names.dedup();
            // the snapshot (buildOVResults) wins when present
            if let Some(snap) = self.original_result_names.as_ref().and_then(|s| s.get(ri)) {
                tensor_names = snap.clone();
            }
            self.output_infos.push(DataInfo {
                primary_name,
                // IE.cpp:6402-6422 — the DataInfo loc is the RESULT
                // node's friendly name (the xml Result layer's name),
                // not the producer's
                loc_name: result.friendly_name.clone(),
                user_type,
                original_shape: None,
                friendly_name,
                input_name: None,
                tensor_names,
            });
        }
    }

    /// `buildMainFunc` (IE.cpp:822-965).
    fn build_main_func(&mut self) -> Result<(), String> {
        // IE.cpp:866-893: parameters become the function's block arguments
        // (in xml order — get_parameters() order).
        for (arg, &pidx) in self.model.parameter_idxs.iter().enumerate() {
            self.defs[pidx] = Some(ValueId::BlockArg {
                block: 0,
                index: arg,
            });
        }

        // IE.cpp:895-911: the ordered-op loop (`get_ordered_ops()`), parser
        // dispatch per node; Parameter/Result have the null parser
        // (parseEmpty, IE.cpp:391-392).
        for (li, layer) in self.model.layers.iter().enumerate() {
            self.cur = li;
            match layer.type_name.as_str() {
                "Parameter" | "Result" => {} // parseEmpty — no op
                _ => {
                    self.parse_node(layer)?;
                }
            }
        }

        // IE.cpp:924-937: func.return over the results' inputs.
        for &ridx in &self.model.result_idxs {
            let result = &self.model.layers[ridx];
            if result.inputs.len() != 1 {
                return Err(format!(
                    "nGraph Result {} has unsupported number of inputs {}",
                    result.friendly_name,
                    result.inputs.len()
                ));
            }
            let (from, out_ordinal) = result.inputs[0].unwrap();
            self.output_values.push(self.value_of(from, out_ordinal));
        }
        Ok(())
    }

    /// The parser dispatch (`getParser`, IE.cpp:382-604, restricted to the
    /// corpus opset; unknown ops take the default-dispatch throw).
    fn parse_node(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        match layer.type_name.as_str() {
            "Constant" => self.parse_constant(layer),
            // The binary elementwise family — every member takes
            // (input, input, auto_broadcast) and differs only in the IE op
            // name and the error-string spelling.
            "Add" | "Multiply" | "Power" | "Divide" | "Subtract" | "LessEqual" | "BitwiseAnd"
            | "Maximum" | "Equal" | "Greater" | "GreaterEqual" => {
                self.parse_binary_elementwise(layer)
            }
            // The single-input elementwise family (Relu IE.cpp:1366-1378,
            // Sigmoid 2666-2679, Sqrt 2806-2820, Sin 2779-2792, Cos
            // 2792-2806).
            "Relu" => self.parse_unary(layer, OpName::new("IE", "ReLU"), ""),
            "Sigmoid" => self.parse_unary(layer, OpName::new("IE", "Sigmoid"), "Sigmoid"),
            "Sqrt" => self.parse_unary(layer, OpName::new("IE", "Sqrt"), "Sqrt"),
            "Sin" => self.parse_unary(layer, OpName::new("IE", "Sin"), "Sin"),
            "Cos" => self.parse_unary(layer, OpName::new("IE", "Cos"), "Cos"),
            "MatMul" => self.parse_matmul(layer),
            "Softmax" => self.parse_softmax(layer),
            "Split" => self.parse_split(layer),
            "VariadicSplit" => self.parse_variadic_split(layer),
            "Convolution" => self.parse_convolution(layer),
            // `parseNode(ov::opset1::GroupConvolution)` (IE.cpp:1486-1509):
            // 2 inputs, the same int-array attrs as Convolution, groups
            // = nullptr (the opset1 op has no groups attr — the group
            // count rides the filter shape [G, C/G, ...]). No auto_pad
            // handling: the reference reads the explicit attrs only.
            "GroupConvolution" => self.parse_group_convolution(layer),
            "MaxPool" => self.parse_max_pool(layer),
            "Gather" => self.parse_gather(layer),
            "Reshape" => self.parse_reshape(layer),
            "Transpose" => self.parse_transpose(layer),
            "RoPE" => self.parse_rope(layer),
            "GroupQueryAttention" => self.parse_gqa(layer),
            // wave 4 (the DeepSeek IE-import surface):
            "Convert" => self.parse_convert(layer),
            "Concat" => self.parse_concat(layer),
            "Unsqueeze" => self.parse_unsqueeze(layer),
            "Squeeze" => self.parse_squeeze(layer),
            "Broadcast" => self.parse_broadcast(layer),
            "Swish" => self.parse_swish(layer),
            "Select" => self.parse_select(layer),
            "ScatterNDUpdate" => self.parse_scatternd_update(layer),
            "ScaledDotProductAttention" => self.parse_sdpa(layer),
            // `parseNode(ov::opset1::StridedSlice)` (IE.cpp:3103-3123):
            // 4 inputs, the five masks as int-array attrs.
            "StridedSlice" => self.parse_strided_slice(layer),
            // `parseNode(ov::op::v1::Pad)` (IE.cpp:3554-3589; the
            // MAP_ENTRY dispatches v1::Pad, which opset12::Pad derives
            // from): 3 or 4 inputs (data, pads_begin, pads_end,
            // [pad_value]), mode via importPadMode (IE.cpp:5694-5712);
            // the dynamic-path output_shape/output_bounds attrs stay
            // null on the static post-reshape graph.
            "Pad" => self.parse_pad(layer),
            "ReduceMean" => self.parse_reduce(layer, OpName::new("IE", "ReduceMean"), "ReduceMean"),
            "ReduceProd" => self.parse_reduce(layer, OpName::new("IE", "ReduceProd"), "ReduceProd"),
            "ShapeOf" => self.parse_shapeof(layer),
            "Slice" => self.parse_slice(layer),
            "Range" => self.parse_range(layer),
            other => Err(format!(
                "[NOT IMPLEMENTED] Unsupported operation {0} with type {1} and version {2}. \
                 Try to update the driver to the latest version. If the error persists, \
                 please submit a bug report in https://github.com/openvinotoolkit/openvino/issues",
                layer.friendly_name, other, layer.version
            )),
        }
    }

    /// `parseNode(ov::opset1::Constant)` (IE.cpp:1189-1275): a
    /// const.DeclareOp carrying the raw buffer as its content attr.
    fn parse_constant(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if !layer.inputs.is_empty() {
            return Err(format!(
                "nGraph Constant node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let decl = layer
            .const_decl
            .as_ref()
            .ok_or_else(|| format!("Constant '{}' without a data window", layer.friendly_name))?;
        let tensor_type = TensorType::new(
            Self::import_shape(
                &layer
                    .output_ports
                    .first()
                    .map(|p| p.dims.clone())
                    .unwrap_or_default(),
            ),
            decl.element_type,
        );
        // IE.cpp:1219-1223 — the buffer size must equal the expectation.
        let expected = tensor_type.expected_buffer_size();
        if expected != decl.size {
            return Err(format!(
                "Unexpected OV constant buffer size. Expected {expected} bytes, actual {} bytes ('{}')",
                decl.size, layer.friendly_name
            ));
        }
        // THE MILE-15 PAYLOAD FIX: a pass-synthesized Constant
        // (`decl.owned` — the ConstantFolding reprise's folded values,
        // e.g. the lm_head/embed zp/scale Converts of the compressed
        // export) has NO `.bin` window: `decl.offset` indexes
        // `model.owned_weights`. Routing those through the `.bin`
        // window read garbage (bin offset 351988 landed inside
        // embed_tokens.weight, not the folded zp payload). The owned
        // consts are small (folded shape/zp/scale values — the
        // multi-GB weights are never `owned`), so the copy is bounded;
        // the `.bin`-backed majority stays the zero-copy Content
        // window (IE.cpp:1219-1223 — the buffer window contract).
        let content = if decl.owned {
            IeAttr::OwnedContent {
                elem: decl.element_type,
                shape: tensor_type.shape.clone(),
                bytes: self.model.const_bytes(decl)?.to_vec(),
            }
        } else {
            IeAttr::Content(Content {
                bytes: self.model.weights,
                offset: decl.offset,
                size: decl.size,
            })
        };
        self.push_op(
            layer,
            OpName::new("const", "Declare"),
            Vec::new(),
            vec![tensor_type],
            vec![("content", content)],
        );
        Ok(())
    }

    /// `parseNode(ov::opset7::Add)` (IE.cpp:1734-1750),
    /// `parseNode(ov::opset1::Multiply)` (IE.cpp:1414-1430) and the other
    /// binary elementwise members the corpus uses: Power (IE.cpp:1398-1414),
    /// Divide (1752-1768), Subtract (3701-3717), LessEqual (4134-4150),
    /// BitwiseAnd (4221-4237), Maximum (2256-2267), Equal (3749-3764),
    /// Greater (4152-4167), GreaterEqual (4169-4185). Every member is
    /// `IE::<Op>Op::create(loc, in0, in1, importBroadcastType(autob))` —
    /// only the op name and the error-string spelling differ.
    fn parse_binary_elementwise(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        let (op_name, who) = match layer.type_name.as_str() {
            "Add" => (OpName::new("IE", "Add"), ""),
            "Multiply" => (OpName::new("IE", "Multiply"), ""),
            "Power" => (OpName::new("IE", "Power"), "Power"),
            "Divide" => (OpName::new("IE", "Divide"), ""),
            "Subtract" => (OpName::new("IE", "Subtract"), ""),
            "LessEqual" => (OpName::new("IE", "LessEqual"), "LessEqual"),
            "BitwiseAnd" => (OpName::new("IE", "BitwiseAnd"), "BitwiseAnd"),
            "Maximum" => (OpName::new("IE", "Maximum"), "Maximum"),
            "Equal" => (OpName::new("IE", "Equal"), ""),
            "Greater" => (OpName::new("IE", "Greater"), "Greater"),
            "GreaterEqual" => (OpName::new("IE", "GreaterEqual"), "GreaterEqual"),
            _ => unreachable!("dispatch"),
        };
        if layer.inputs.len() != 2 {
            // The reference's per-op spellings: Power/LessEqual/BitwiseAnd
            // name the op in the message, the others say "nGraph node".
            let subject = if who.is_empty() {
                "nGraph node".to_string()
            } else {
                format!("nGraph {who} node")
            };
            return Err(format!(
                "{subject} '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        // importBroadcastType (IE.cpp:5308-5319): the auto_broadcast attr —
        // the ov spellings map onto the IE enum spellings.
        let autob = layer.data_attr("auto_broadcast").unwrap_or("none");
        let broadcast = match autob {
            "none" => "NONE_OR_EXPLICIT",
            "numpy" => "NUMPY",
            "pdpd" => "PDPD",
            other => return Err(format!("Unknown AutoBroadcastType {other}")),
        };
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            op_name,
            vec![a, b],
            self.result_types(layer),
            vec![("auto_broadcast", IeAttr::Enum(broadcast))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::MatMul)` (IE.cpp:1431-1445).
    fn parse_matmul(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let ta = parse_bool(layer.data_attr("transpose_a").unwrap_or("false"))?;
        let tb = parse_bool(layer.data_attr("transpose_b").unwrap_or("false"))?;
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "MatMul"),
            vec![a, b],
            self.result_types(layer),
            vec![
                ("transpose_a", IeAttr::Bool(ta)),
                ("transpose_b", IeAttr::Bool(tb)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset8::Softmax)` (IE.cpp:1308-1324).
    fn parse_softmax(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            return Err(format!(
                "nGraph Softmax node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let axis: i64 = layer
            .data_attr("axis")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Softmax '{}' without axis", layer.friendly_name))?;
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            OpName::new("IE", "SoftMax"),
            vec![input],
            self.result_types(layer),
            vec![("axis", IeAttr::I64(axis))],
        );
        Ok(())
    }

    /// The single-input elementwise parsers: Relu (IE.cpp:1366-1378),
    /// Sigmoid (2666-2679), Sqrt (2806-2820), Sin (2779-2792), Cos
    /// (2792-2806). `who` is the op-name word of the error string
    /// ("" for the ops the reference spells "nGraph node").
    fn parse_unary(&mut self, layer: &'m OvLayer, name: OpName, who: &str) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            let subject = if who.is_empty() {
                "nGraph node".to_string()
            } else {
                format!("nGraph {who} node")
            };
            return Err(format!(
                "{subject} '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            name,
            vec![input],
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Split)` (IE.cpp:1380-1396).
    /// `parseNode(ov::opset1::VariadicSplit)` (IE.cpp:5169-5197): the
    /// axis and split_lengths inputs must be Constants (folded into
    /// attrs, `getIntArrayAttr`); reached after the
    /// GroupedSliceToVSplitOptimization reprise (ngraph_passes.rs).
    fn parse_variadic_split(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let axis = self
            .input_const(layer, 1)
            .and_then(|c| self.const_i64_vec(c).ok())
            .and_then(|v| v.first().copied())
            .ok_or_else(|| {
                format!(
                    "nGraph VariadicSplit node '{}' has unsupported axis input. It must be a Constant node.",
                    layer.friendly_name
                )
            })?;
        let split_lengths = self
            .input_const(layer, 2)
            .and_then(|c| self.const_i64_vec(c).ok())
            .ok_or_else(|| {
                format!(
                    "nGraph VariadicSplit node '{}' has unsupported split_lengths input. It must be a Constant node.",
                    layer.friendly_name
                )
            })?;
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            OpName::new("IE", "VariadicSplit"),
            vec![input],
            self.result_types(layer),
            vec![
                ("axis", IeAttr::I64(axis)),
                ("split_lengths", IeAttr::I64Array(split_lengths)),
            ],
        );
        Ok(())
    }

    fn parse_split(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph Split node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let num_splits: i64 = layer
            .data_attr("num_splits")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Split '{}' without num_splits", layer.friendly_name))?;
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "Split"),
            vec![a, b],
            self.result_types(layer),
            vec![("num_splits", IeAttr::I64(num_splits))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Convolution)` (IE.cpp:1446-1484).
    fn parse_convolution(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let strides = parse_i64_vec(layer.data_attr("strides").unwrap_or(""))?;
        let mut pads_begin = parse_i64_vec(layer.data_attr("pads_begin").unwrap_or(""))?;
        let mut pads_end = parse_i64_vec(layer.data_attr("pads_end").unwrap_or(""))?;
        let dilations = parse_i64_vec(layer.data_attr("dilations").unwrap_or(""))?;

        // IE.cpp:1465-1476 + tryConvertSameUpperToExplicitPads (IE.cpp:189-
        // 235): SAME_UPPER converts to explicit pads in the limited case
        // (static filter spatial shape, stride 1).
        if layer.data_attr("auto_pad").unwrap_or("explicit") == "same_upper" {
            let filter_dims = self
                .input_const(layer, 1)
                .and_then(|c| c.const_decl.as_ref())
                .map(|c| c.shape.clone())
                .ok_or_else(|| {
                    format!(
                        "Convolution '{}' uses auto_pad=SAME_UPPER that cannot be converted to explicit pads in frontend. Supported limited case: static filter spatial shape and stride=1",
                        layer.friendly_name
                    )
                })?;
            let explicit = try_convert_same_upper_to_explicit_pads(
                &filter_dims, &strides, &dilations, 2,
            )
            .ok_or_else(|| {
                format!(
                    "Convolution '{}' uses auto_pad=SAME_UPPER that cannot be converted to explicit pads in frontend. Supported limited case: static filter spatial shape and stride=1",
                    layer.friendly_name
                )
            })?;
            pads_begin = explicit.0;
            pads_end = explicit.1;
        }

        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "Convolution"),
            vec![a, b],
            self.result_types(layer),
            vec![
                ("strides", IeAttr::I64Array(strides)),
                ("pads_begin", IeAttr::I64Array(pads_begin)),
                ("pads_end", IeAttr::I64Array(pads_end)),
                ("dilations", IeAttr::I64Array(dilations)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::GroupConvolution)` (IE.cpp:1486-1509): 2
    /// inputs, strides/pads_begin/pads_end/dilations int-array attrs,
    /// groups = nullptr (the group count is implicit in the filter shape
    /// [G, C/G, ...]; the IE op's optional attr stays unset).
    fn parse_group_convolution(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let strides = parse_i64_vec(layer.data_attr("strides").unwrap_or(""))?;
        let pads_begin = parse_i64_vec(layer.data_attr("pads_begin").unwrap_or(""))?;
        let pads_end = parse_i64_vec(layer.data_attr("pads_end").unwrap_or(""))?;
        let dilations = parse_i64_vec(layer.data_attr("dilations").unwrap_or(""))?;
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "GroupConvolution"),
            vec![a, b],
            self.result_types(layer),
            vec![
                ("strides", IeAttr::I64Array(strides)),
                ("pads_begin", IeAttr::I64Array(pads_begin)),
                ("pads_end", IeAttr::I64Array(pads_end)),
                ("dilations", IeAttr::I64Array(dilations)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset8::MaxPool)` (IE.cpp:1652-1676). (The v1 parser
    /// at 1629-1651 lacks dilations/index_element_type; the corpus uses v8.)
    fn parse_max_pool(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let kernel = parse_i64_vec(layer.data_attr("kernel").unwrap_or(""))?;
        let strides = parse_i64_vec(layer.data_attr("strides").unwrap_or(""))?;
        let dilations = parse_i64_vec(layer.data_attr("dilations").unwrap_or(""))?;
        let pads_begin = parse_i64_vec(layer.data_attr("pads_begin").unwrap_or(""))?;
        let pads_end = parse_i64_vec(layer.data_attr("pads_end").unwrap_or(""))?;
        // importRoundingType (IE.cpp:5334-5347); CEIL_TORCH maps to CEIL.
        let rounding = match layer.data_attr("rounding_type").unwrap_or("floor") {
            "floor" => "FLOOR",
            "ceil" | "ceil_torch" => "CEIL",
            other => return Err(format!("Unknown RoundingType {other}")),
        };
        let index_elem = layer.data_attr("index_element_type").unwrap_or("i64");
        let axis: i64 = layer
            .data_attr("axis")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            OpName::new("IE", "MaxPool8"),
            vec![input],
            self.result_types(layer),
            vec![
                ("kernel", IeAttr::I64Array(kernel)),
                ("strides", IeAttr::I64Array(strides)),
                ("dilations", IeAttr::I64Array(dilations)),
                ("pads_begin", IeAttr::I64Array(pads_begin)),
                ("pads_end", IeAttr::I64Array(pads_end)),
                ("rounding_type", IeAttr::Enum(rounding)),
                ("index_element_type", IeAttr::Str(index_elem.to_string())),
                ("axis", IeAttr::I64(axis)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset8::Gather)` (IE.cpp:1833-1858) +
    /// `IE::Gather::parseAxis` (dialect/IE/IR/ops/gather.cpp:23-51) — the
    /// axis constant is folded HERE, in the frontend.
    fn parse_gather(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph Gather node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let mut batch_dims: i64 = layer
            .data_attr("batch_dims")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let idx_rank = layer.input_ports.get(1).map(|p| p.dims.len()).unwrap_or(0) as i64;
        if batch_dims < 0 {
            batch_dims += idx_rank;
        }
        if batch_dims < 0 {
            return Err(format!("Invalid batch_dims value '{batch_dims}'"));
        }

        // gather.cpp:31-43: the axis comes from the (possibly Reshape-
        // wrapped) constant input; splat, normalized by the input rank.
        // getSplatValue<int64_t> reads ANY integer element type (the
        // corpus feeds i32 axes).
        let axis_const = self.input_const(layer, 2).ok_or_else(|| {
            format!(
                "nGraph Gather node '{}' has non-constant axis",
                layer.friendly_name
            )
        })?;
        let mut values = self.const_int_vec(axis_const)?;
        if values.len() != 1 {
            return Err(format!(
                "nGraph Gather node '{}' has non-scalar axis",
                layer.friendly_name
            ));
        }
        let mut axis = values.pop().unwrap();
        if axis < 0 {
            let in_rank = layer.input_ports[0].dims.len() as i64;
            axis += in_rank;
            if !(0..in_rank).contains(&axis) {
                return Err(format!("Wrong Gather axis {axis}"));
            }
        }

        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        // NOTE: the axis OPERAND is dropped in favor of the folded attr —
        // the reference creates IE::GatherOp with (input, indices, axisAttr,
        // batchDims, idxRank) and NO axis operand (IE.cpp:1855-1857).
        self.push_op(
            layer,
            OpName::new("IE", "Gather"),
            vec![a, b],
            self.result_types(layer),
            vec![
                ("axis", IeAttr::I64(axis)),
                ("batch_dims", IeAttr::I64(batch_dims)),
                ("indices_rank", IeAttr::I64(idx_rank)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Reshape)` (IE.cpp:2177-2237) +
    /// `IE::Reshape::parseOutShape` (dialect/IE/IR/ops/reshape.cpp:25-87):
    /// the static-shape path folds the shape constant into the attr.
    fn parse_reshape(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph Reshape node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let out_type = self
            .result_types(layer)
            .into_iter()
            .next()
            .ok_or("Reshape without output")?;
        if out_type.is_static() {
            let special_zero = parse_bool(layer.data_attr("special_zero").unwrap_or("false"))?;
            // reshape.cpp:31-37: the shape must come from a const.Declare.
            // The value read is the FOLDED constant's (the reference graph
            // post-ConstantFolding carries a plain Constant where the raw
            // graph has the shape-computation chain — the ConstantFolding
            // reprise evaluates it).
            let shape_vec = match self.input_const(layer, 1) {
                Some(c) => self.const_int_vec(c)?,
                None => match self.eval_layer_input(layer, 1) {
                    Ok(t) => t.as_ints()?.to_vec(),
                    Err(e) => {
                        return Err(format!(
                            "nGraph Reshape node '{}' has non-constant shape ({e})",
                            layer.friendly_name
                        ))
                    }
                },
            };
            // reshape.cpp:39-87: special_zero / -1 resolution against the
            // input shape.
            let in_shape = layer
                .input_ports
                .first()
                .map(|p| Self::import_shape(&p.dims))
                .unwrap_or_default();
            let parsed_shape = parse_out_shape(&shape_vec, &in_shape, special_zero)
                .map_err(|e| format!("Failed to import IE.ReshapeOp with static shape: {e}"))?;
            let a = self.operand(layer, 0)?;
            let b = self.operand(layer, 1)?;
            self.push_op(
                layer,
                OpName::new("IE", "Reshape"),
                vec![a, b],
                vec![out_type],
                vec![("shape", IeAttr::I64Array(parsed_shape))],
            );
        } else {
            // IE.cpp:2190-2236: the dynamic path builds IE.DynamicReshapeOp
            // with output bounds — the bounds arithmetic needs the OV
            // partial-shape inference results (recorded gap: our reader
            // carries the SERIALIZED dims; OV re-infers them — see the
            // ov_ir module docs).
            return Err(format!(
                "nGraph Reshape node '{}' has a dynamic output shape (the DynamicReshape \
                 bounds path needs OV partial-shape re-inference — recorded wave-2 gap)",
                layer.friendly_name
            ));
        }
        Ok(())
    }

    /// `parseNode(ov::opset1::Transpose)` (IE.cpp:2737-2762).
    fn parse_transpose(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph Transpose node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "Transpose"),
            vec![a, b],
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::op::internal::RoPE)` (IE.cpp:3928-3942) +
    /// `importRoPEMode` (IE.cpp:5556-5570).
    fn parse_rope(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph RoPE node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        // The ov RoPE::Config (ov-src ov_ops/rotary_positional_embeddings.hpp:
        // 23-48): cos_sin_ndims defaults to 0 and is not serialized, so the
        // pairwise test degenerates on the IR round-trip.
        let is_interleaved =
            parse_bool(layer.data_attr("config.is_interleaved").unwrap_or("false"))?;
        let rotary_ndims: i64 = layer
            .data_attr("config.rotary_ndims")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let cos_sin_ndims: i64 = 0;
        let is_pairwise = cos_sin_ndims > 0 && rotary_ndims == 2 * cos_sin_ndims;
        let mode = if is_interleaved && is_pairwise {
            "PAIRWISE_INTERLEAVED"
        } else if is_interleaved {
            "INTERLEAVED"
        } else if is_pairwise {
            "PAIRWISE"
        } else {
            "SPLIT_HALF"
        };
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        let c = self.operand(layer, 2)?;
        self.push_op(
            layer,
            OpName::new("IE", "RoPE"),
            vec![a, b, c],
            self.result_types(layer),
            vec![("mode", IeAttr::Enum(mode))],
        );
        Ok(())
    }

    /// `parseNode(ov::op::internal::GroupQueryAttention)` (IE.cpp:4016-4064).
    fn parse_gqa(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.output_ports.len() != 3 {
            return Err(format!(
                "nGraph GroupQueryAttention node '{}' has unsupported number of outputs '{}'",
                layer.friendly_name,
                layer.output_ports.len()
            ));
        }
        // The optional-input mapping (IE.cpp:4026-4032): an input is present
        // iff the ov op was constructed with it; the xml input-port count is
        // that presence set, in the fixed GQAInputs order (query, key,
        // value, past_key, past_value, seq_lens_k, total_sequence_length,
        // cos_cache, sin_cache, position_ids, attention_bias, head_sink,
        // k_scale, v_scale).
        const GQA_INPUT_ORDER: [&str; 14] = [
            "query",
            "key",
            "value",
            "past_key",
            "past_value",
            "seq_lens_k",
            "total_sequence_length",
            "cos_cache",
            "sin_cache",
            "position_ids",
            "attention_bias",
            "head_sink",
            "k_scale",
            "v_scale",
        ];
        // The corpus GQA ops list their inputs as a PREFIX of the fixed
        // order (the ov serializer omits trailing optionals). Inputs beyond
        // the port count are absent (nullptr operands, IE.cpp:4026-4030).
        let n_present = layer.inputs.len();
        let mut operands = Vec::with_capacity(14);
        for i in 0..14 {
            if i < n_present {
                operands.push(self.operand(layer, i)?);
            } else {
                // nullptr operand — carried as a hole. The substrate
                // ValueId has no null; represent absent optional operands by
                // stopping at the LAST present input (the reference passes
                // nullptrs; wave 3's use-lists model them).
                break;
            }
        }
        let _ = GQA_INPUT_ORDER;

        let num_heads: i64 = layer
            .data_attr("num_heads")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let kv_num_heads: i64 = layer
            .data_attr("kv_num_heads")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let scale: f32 = layer
            .data_attr("scale")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let unit = |name: &str| {
            parse_bool(layer.data_attr(name).unwrap_or("false"))
                .map(|b| b.then_some(IeAttr::Unit))
                .unwrap_or(None)
        };
        let kv_cache_bit_width: i64 = layer
            .data_attr("kv_cache_bit_width")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let local_window_size: i64 = layer
            .data_attr("local_window_size")
            .and_then(|v| v.parse().ok())
            .unwrap_or(-1);
        let k_quant = layer.data_attr("k_quant_type").unwrap_or("NONE");
        let v_quant = layer.data_attr("v_quant_type").unwrap_or("NONE");

        let result_types = self.result_types(layer);
        self.push_op(
            layer,
            OpName::new("IE", "GroupQueryAttention"),
            operands,
            result_types,
            vec![
                ("num_heads", IeAttr::I64(num_heads)),
                ("kv_num_heads", IeAttr::I64(kv_num_heads)),
                ("scale", IeAttr::F32(scale)),
                (
                    "do_rotary",
                    unit("do_rotary").unwrap_or(IeAttr::Bool(false)),
                ),
                (
                    "rotary_interleaved",
                    unit("rotary_interleaved").unwrap_or(IeAttr::Bool(false)),
                ),
                ("kv_cache_bit_width", IeAttr::I64(kv_cache_bit_width)),
                ("k_quant_type", IeAttr::Str(k_quant.to_string())),
                ("v_quant_type", IeAttr::Str(v_quant.to_string())),
                ("local_window_size", IeAttr::I64(local_window_size)),
                (
                    "sliding_window_cache",
                    unit("sliding_window_cache").unwrap_or(IeAttr::Bool(false)),
                ),
                (
                    "smooth_softmax",
                    unit("smooth_softmax").unwrap_or(IeAttr::Bool(false)),
                ),
                ("causal", unit("causal").unwrap_or(IeAttr::Bool(false))),
            ],
        );
        Ok(())
    }

    /// Push an op whose result is NOT the layer's def (the second op of a
    /// multi-op import: ShapeOf+Convert, Range's const+RangeOp). Returns
    /// the op index. The layer's def stays whatever a previous push set.
    fn push_op_nodef(
        &mut self,
        layer: &'m OvLayer,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<TensorType>,
        attrs: Vec<(&'static str, IeAttr<'a>)>,
    ) -> usize {
        let index = self.ops.len();
        self.ops.push(IeOp {
            name,
            loc: self.loc(layer),
            operands,
            result_types,
            attrs,
            index,
        });
        index
    }

    /// Read an integer constant (i64 or i32 — `cast_vector<int64_t>`
    /// semantics, reduce_infer.cpp:231) as i64s.
    fn const_int_vec(&self, layer: &'m OvLayer) -> Result<Vec<i64>, String> {
        let decl = layer
            .const_decl
            .as_ref()
            .ok_or_else(|| format!("'{}' is not a Constant", layer.friendly_name))?;
        let bytes = self.model.const_bytes(decl)?;
        match decl.element_type {
            ElemType::I64 => Ok(bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            ElemType::I32 => Ok(bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            other => Err(format!(
                "Constant '{}' has unsupported element type {:?} (expected an integer type)",
                layer.friendly_name, other
            )),
        }
    }

    /// `parseNode(ov::opset1::Convert)` (IE.cpp:1278-1293): the destination
    /// element type rides as a TypeAttr (`importPrecision(
    /// origNode->get_destination_type())`, IE.cpp:1286-1287).
    fn parse_convert(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            return Err(format!(
                "nGraph Convert node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let dst = layer
            .data_attr("destination_type")
            .and_then(ElemType::from_data_str)
            .ok_or_else(|| {
                format!(
                    "Convert '{}' without a destination_type",
                    layer.friendly_name
                )
            })?;
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            OpName::new("IE", "Convert"),
            vec![input],
            self.result_types(layer),
            vec![("dst_type", IeAttr::ElemType(dst))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Concat)` (IE.cpp:3190-3206). The attr key is
    /// the op's own `per_axis` (data_movement.td:70, the IE_ConcatAttr):
    /// `IE::ConcatOp::create(builder, loc, inputs, axisAttr)` resolves to
    /// the IntegerAttr build (concat.cpp:50-54) whose ConcatAttr::get
    /// (concat.cpp:45-49) sets the axis with offset/stride at their null
    /// defaults — the substrate's per_axis Int form.
    fn parse_concat(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.is_empty() {
            return Err(format!(
                "nGraph Concat node '{}' has unsupported number of inputs '0'",
                layer.friendly_name
            ));
        }
        let axis: i64 = layer
            .data_attr("axis")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Concat '{}' without axis", layer.friendly_name))?;
        let operands = (0..layer.inputs.len())
            .map(|i| self.operand(layer, i))
            .collect::<Result<Vec<_>, _>>()?;
        self.push_op(
            layer,
            OpName::new("IE", "Concat"),
            operands,
            self.result_types(layer),
            vec![("per_axis", IeAttr::I64(axis))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Unsqueeze)` (IE.cpp:2338-2355). NB: the
    /// reference's error string says "Squeeze" in the Unsqueeze parser
    /// (IE.cpp:2344) — a copy-paste quirk kept verbatim.
    fn parse_unsqueeze(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph Squeeze node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        self.push_op(
            layer,
            OpName::new("IE", "Unsqueeze"),
            vec![a, b],
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Squeeze)` (IE.cpp:2700-2736): the static path
    /// (1 or 2 inputs). The dynamic path builds IE.DynamicReshapeOp — the
    /// same recorded wave-2 gap as the dynamic Reshape.
    fn parse_squeeze(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.is_empty() || layer.inputs.len() > 2 {
            return Err(format!(
                "nGraph Squeeze node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        if !self.result_types(layer).iter().all(|t| t.is_static()) {
            return Err(format!(
                "nGraph Squeeze node '{}' has a dynamic output shape (the DynamicReshape \
                 bounds path needs OV partial-shape re-inference — recorded wave-2 gap)",
                layer.friendly_name
            ));
        }
        let mut operands = vec![self.operand(layer, 0)?];
        if layer.inputs.len() == 2 {
            operands.push(self.operand(layer, 1)?);
        }
        self.push_op(
            layer,
            OpName::new("IE", "Squeeze"),
            operands,
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::opset3::Broadcast)` (IE.cpp:2432-2468) +
    /// `importBroadcastMode` (IE.cpp:5321-5333). The opset1 variant
    /// (2376-2431) differs only in the mode mapping and the axes-mapping
    /// i64 Convert — not exercised by this corpus (recorded). The dynamic
    /// path builds IE.DynamicBroadcastOp — recorded wave-2 gap.
    fn parse_broadcast(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 2 && layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph Broadcast node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let mode = match layer.data_attr("mode").unwrap_or("numPy") {
            "numpy" | "numPy" => "NUMPY",
            "explicit" => "EXPLICIT",
            "bidirectional" => "BIDIRECTIONAL",
            other => return Err(format!("Unknown BroadcastMode {other}")),
        };
        if !self.result_types(layer).iter().all(|t| t.is_static()) {
            return Err(format!(
                "nGraph Broadcast node '{}' has a dynamic output shape (the DynamicBroadcast \
                 bounds path needs OV partial-shape re-inference — recorded wave-2 gap)",
                layer.friendly_name
            ));
        }
        let mut operands = vec![self.operand(layer, 0)?, self.operand(layer, 1)?];
        if layer.inputs.len() >= 3 {
            operands.push(self.operand(layer, 2)?);
        }
        self.push_op(
            layer,
            OpName::new("IE", "Broadcast"),
            operands,
            self.result_types(layer),
            vec![("mode", IeAttr::Enum(mode))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset4::Swish)` (IE.cpp:3453-3472): 1 or 2 inputs
    /// (the optional beta input).
    fn parse_swish(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() > 2 {
            return Err(format!(
                "nGraph Swish node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let mut operands = vec![self.operand(layer, 0)?];
        if layer.inputs.len() == 2 {
            operands.push(self.operand(layer, 1)?);
        }
        self.push_op(
            layer,
            OpName::new("IE", "Swish"),
            operands,
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::Select)` (IE.cpp:3766-3782).
    fn parse_select(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph Select node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let autob = layer.data_attr("auto_broadcast").unwrap_or("none");
        let broadcast = match autob {
            "none" => "NONE_OR_EXPLICIT",
            "numpy" => "NUMPY",
            "pdpd" => "PDPD",
            other => return Err(format!("Unknown AutoBroadcastType {other}")),
        };
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        let c = self.operand(layer, 2)?;
        self.push_op(
            layer,
            OpName::new("IE", "Select"),
            vec![a, b, c],
            self.result_types(layer),
            vec![("auto_broadcast", IeAttr::Enum(broadcast))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset4::ScatterNDUpdate)` (IE.cpp:2093-2105) and
    /// `parseNode(ov::opset15::ScatterNDUpdate)` (IE.cpp:2107-2126): a
    /// plain 3-input op; opset15 carries a reduction attr that must be
    /// NONE (the reference throws with the reduction as an int).
    fn parse_scatternd_update(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph ScatterNDUpdate node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        if layer.version == "opset15" {
            let reduction = layer.data_attr("reduction").unwrap_or("none");
            if reduction != "none" {
                // the reference prints the ov enum's integer value; "none"
                // is the only spelling the deserializer emits for value 0
                let code = match reduction {
                    "sum" => 1,
                    "prod" => 2,
                    "min" => 3,
                    "max" => 4,
                    _ => 0,
                };
                return Err(format!(
                    "nGraph ScatterNDUpdate node '{}' has unsupported reduction type '{}'",
                    layer.friendly_name, code
                ));
            }
        }
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        let c = self.operand(layer, 2)?;
        self.push_op(
            layer,
            OpName::new("IE", "ScatterNDUpdate"),
            vec![a, b, c],
            self.result_types(layer),
            Vec::new(),
        );
        Ok(())
    }

    /// `parseNode(ov::opset14::ScaledDotProductAttention)` (IE.cpp:3944-
    /// 3992). 3-6 inputs; the optional mask/scale/sink mapping: at size 4
    /// the 4th input is the mask unconditionally; at size 5/6 a SCALAR
    /// (totalSize <= 1) 4th input means "no mask" (the ov SDPA layer has
    /// no no-mask+scale constructor — it passes scalar 0 as the mask,
    /// IE.cpp:3960-3963).
    /// `parseNode(ov::op::v1::Pad)` (IE.cpp:3554-3589; opset12::Pad
    /// dispatches here through the v1::Pad MAP_ENTRY): 3 or 4 inputs
    /// (data, pads_begin, pads_end, [pad_value]) passed as OPERANDS (the
    /// *_attr fields stay null — the canonicalizer moves const pads into
    /// them downstream), mode via importPadMode (IE.cpp:5694-5712 — the
    /// ov lowercase spellings map onto the IE enum spellings).
    fn parse_pad(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        let size = layer.inputs.len();
        if !(3..=4).contains(&size) {
            return Err(format!(
                "nGraph Pad node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name, size
            ));
        }
        let mode = match layer.data_attr("pad_mode").unwrap_or("constant") {
            "constant" => "#IE.pad_mode<CONSTANT>",
            "edge" => "#IE.pad_mode<EDGE>",
            "reflect" => "#IE.pad_mode<REFLECT>",
            "symmetric" => "#IE.pad_mode<SYMMETRIC>",
            other => return Err(format!("Unknown PadMode {other}")),
        };
        let mut operands = Vec::with_capacity(size);
        for i in 0..size {
            operands.push(self.operand(layer, i)?);
        }
        self.push_op(
            layer,
            OpName::new("IE", "Pad"),
            operands,
            self.result_types(layer),
            vec![("mode", IeAttr::Opaque(mode))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::StridedSlice)` (IE.cpp:3103-3123): 4 inputs
    /// (data, begin, end, strides), the five masks as I64Array attrs (the
    /// canonical's `begin_mask="1, 1, 0"` spellings).
    fn parse_strided_slice(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 4 {
            return Err(format!(
                "nGraph StridedSlice node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let parse_mask = |name: &str| -> Result<Vec<i64>, String> {
            let s = layer.data_attr(name).unwrap_or("");
            if s.trim().is_empty() {
                return Ok(Vec::new());
            }
            s.split(',')
                .map(|p| {
                    p.trim().parse::<i64>().map_err(|e| {
                        format!("StridedSlice '{}' mask parse: {e}", layer.friendly_name)
                    })
                })
                .collect()
        };
        let begin = parse_mask("begin_mask")?;
        let end = parse_mask("end_mask")?;
        let new_axis = parse_mask("new_axis_mask")?;
        let shrink = parse_mask("shrink_axis_mask")?;
        let ellipsis = parse_mask("ellipsis_mask")?;
        let data = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        let e = self.operand(layer, 2)?;
        let s = self.operand(layer, 3)?;
        self.push_op(
            layer,
            OpName::new("IE", "StridedSlice"),
            vec![data, b, e, s],
            self.result_types(layer),
            vec![
                ("begin_mask", IeAttr::I64Array(begin)),
                ("end_mask", IeAttr::I64Array(end)),
                ("new_axis_mask", IeAttr::I64Array(new_axis)),
                ("shrink_axis_mask", IeAttr::I64Array(shrink)),
                ("ellipsis_mask", IeAttr::I64Array(ellipsis)),
            ],
        );
        Ok(())
    }

    fn parse_sdpa(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        let size = layer.inputs.len();
        if !(3..=6).contains(&size) {
            return Err(format!(
                "nGraph ScaledDotProductAttention node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name, size
            ));
        }
        let mut operands = vec![
            self.operand(layer, 0)?,
            self.operand(layer, 1)?,
            self.operand(layer, 2)?,
        ];
        let mask_total_size: i64 = layer
            .input_ports
            .get(3)
            .map(|p| {
                p.dims
                    .iter()
                    .map(|d| match d {
                        Dim::Static(v) => *v,
                        Dim::Dynamic => 1,
                    })
                    .product()
            })
            .unwrap_or(0);
        match size {
            4 => operands.push(self.operand(layer, 3)?),
            5 | 6 => {
                if mask_total_size > 1 {
                    operands.push(self.operand(layer, 3)?);
                }
                operands.push(self.operand(layer, 4)?);
                if size == 6 {
                    operands.push(self.operand(layer, 5)?);
                }
            }
            _ => unreachable!(),
        }
        let causal = parse_bool(layer.data_attr("causal").unwrap_or("false"))?;
        let mut attrs = Vec::new();
        if causal {
            attrs.push(("causal", IeAttr::Unit));
        }
        self.push_op(
            layer,
            OpName::new("IE", "SDPA"),
            operands,
            self.result_types(layer),
            attrs,
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::ReduceMean)` (IE.cpp:2507-2526) /
    /// `parseNode(ov::opset1::ReduceProd)` (IE.cpp:2567-2586): the axes
    /// input is folded into the attr via `vpux::IE::getReduceAxes`
    /// (dialect/IE/utils/reduce_infer.cpp:228-243) — constant data,
    /// negative axes normalized against the input rank, sorted.
    fn parse_reduce(&mut self, layer: &'m OvLayer, name: OpName, who: &str) -> Result<(), String> {
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph {who} node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let axes_const = self.input_const(layer, 1).ok_or_else(|| {
            format!(
                "nGraph {who} node '{}' has non-constant axes",
                layer.friendly_name
            )
        })?;
        let mut axes = self.const_int_vec(axes_const)?;
        let in_rank = layer.input_ports.first().map(|p| p.dims.len()).unwrap_or(0) as i64;
        for axis in axes.iter_mut() {
            if *axis < 0 {
                *axis += in_rank;
            }
        }
        axes.sort_unstable();
        let keep_dims = parse_bool(layer.data_attr("keep_dims").unwrap_or("false"))?;
        let input = self.operand(layer, 0)?;
        self.push_op(
            layer,
            name,
            vec![input],
            self.result_types(layer),
            vec![
                // MILE-3 DSIE2: the .td attr spelling (reduce.td:
                // axes_value:I64ArrayAttr) — the pass readers
                // (fuse_rms_norm, convert_shape_to_4d, optimize_reorders)
                // parse `axes_value`; the OV-side `axes` operand is what
                // the reference importer folds into the attr.
                ("axes_value", IeAttr::I64Array(axes)),
                ("keep_dims", IeAttr::Bool(keep_dims)),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset1::ShapeOf)` (IE.cpp:4943-4959) + the pre-import
    /// `ov::pass::ConvertShapeOf3` reprise (ov-src
    /// src/common/transformations/src/transformations/op_conversions/
    /// convert_shapeof3.cpp:26-56, registered in runNGraphPasses via
    /// addCommonOptimizationsPasses): an opset3 ShapeOf becomes a v1
    /// ShapeOf (i64 output) plus a Convert to the requested output type
    /// when it differs — the users connect to the Convert. We import the
    /// XML layer directly, so one layer emits both ops and the def is the
    /// Convert's result (the reference sees two nodes post-pass).
    fn parse_shapeof(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let input = self.operand(layer, 0)?;
        let out_type = TensorType::new(vec![layer.input_ports[0].dims.len() as i64], ElemType::I64);
        // IE.cpp:4950-4951: the out elem type attr (the v1 ShapeOf output).
        let shapeof = self.push_op_nodef(
            layer,
            OpName::new("IE", "ShapeOf"),
            vec![input],
            vec![out_type],
            vec![("out_elem_type", IeAttr::ElemType(ElemType::I64))],
        );
        // ConvertShapeOf3: only the opset3 spelling carries output_type;
        // a non-i64 type inserts the Convert and re-points the users.
        let out_elem = match layer.version.as_str() {
            "opset3" => layer
                .data_attr("output_type")
                .and_then(ElemType::from_data_str)
                .unwrap_or(ElemType::I64),
            _ => ElemType::I64,
        };
        if out_elem == ElemType::I64 {
            self.defs[self.cur] = Some(ValueId::OpResult {
                op: shapeof,
                index: 0,
            });
        } else {
            let shapeof_val = ValueId::OpResult {
                op: shapeof,
                index: 0,
            };
            let conv_type =
                TensorType::new(Self::import_shape(&layer.output_ports[0].dims), out_elem);
            let convert = self.push_op_nodef(
                layer,
                OpName::new("IE", "Convert"),
                vec![shapeof_val],
                vec![conv_type],
                vec![("dst_type", IeAttr::ElemType(out_elem))],
            );
            self.defs[self.cur] = Some(ValueId::OpResult {
                op: convert,
                index: 0,
            });
        }
        Ok(())
    }

    /// `parseNode(ov::opset1::StridedSlice)` (IE.cpp:3105-3130) — reached
    /// through `ov::pass::SliceToStridedSlice` (ov-src
    /// src/common/transformations/src/transformations/op_conversions/
    /// convert_slice_to_strided_slice.cpp:56-135, registered in
    /// runNGraphPasses' addCommonOptimizationsPasses BEFORE
    /// MOCTransformations, IE.cpp:6317-6319): the reference has NO parser
    /// for the opset8 Slice — the pass rewrites it to a StridedSlice and
    /// the importer never sees a Slice. This parser performs the pass's
    /// rewrite on the raw layer:
    /// - start/stop/step/axes via `get_constant_from_source` (use_shapes=
    ///   true — the ConstantFolding reprise evaluates the chains);
    /// - negative axes normalized against the data rank
    ///   (try_normalize_axes, convert_slice_to_strided_slice.cpp:86-95);
    /// - `axes_to_mask` (cpp:51-56): begin/end masks are 1 everywhere
    ///   except the sliced axes;
    /// - the unaligned case (cpp:97-110): start/stop extended with the
    ///   fill values 0/0/1 at the non-sliced axes (align_indices'
    ///   ScatterUpdate on a splat, folded to a Constant); the aligned
    ///   case passes the inputs through unchanged.
    ///
    /// The other masks (new_axis/shrink_axis/ellipsis) are zero — the
    /// pass constructs StridedSlice with only begin/end masks
    /// (cpp:124-128).
    fn parse_slice(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() < 4 {
            // The pass returns false (keeps the Slice) — the import then
            // takes the default dispatch's NOT IMPLEMENTED throw.
            return Err(format!(
                "[NOT IMPLEMENTED] Unsupported operation {0} with type {1} and version {2}. \
                 Try to update the driver to the latest version. If the error persists, \
                 please submit a bug report in https://github.com/openvinotoolkit/openvino/issues",
                layer.friendly_name, "Slice", layer.version
            ));
        }
        let data = self.operand(layer, 0)?;
        let data_rank = layer.input_ports.first().map(|p| p.dims.len()).unwrap_or(0) as i64;
        // The axes constant (input 4 when present, else the default
        // 0..len(start) — get_default_const_axes).
        let axes_vec: Vec<i64> = if layer.inputs.len() > 4 {
            match self.eval_layer_input(layer, 4) {
                Ok(t) => t.as_ints()?.to_vec(),
                // axes_const == nullptr → the pass returns false.
                Err(_) => {
                    return Err(format!(
                        "[NOT IMPLEMENTED] Unsupported operation {0} with type {1} and version {2}. \
                         Try to update the driver to the latest version. If the error persists, \
                         please submit a bug report in https://github.com/openvinotoolkit/openvino/issues",
                        layer.friendly_name, "Slice", layer.version
                    ))
                }
            }
        } else {
            let n = self
                .eval_layer_input(layer, 1)
                .ok()
                .and_then(|t| t.as_ints().ok().map(|v| v.len()))
                .unwrap_or(0);
            (0..n as i64).collect()
        };
        // try_normalize_axes against the data rank.
        let mut axes = axes_vec;
        for a in axes.iter_mut() {
            if *a < 0 {
                *a += data_rank;
            }
        }
        let slice_indices_length = axes.iter().copied().max().map(|m| m + 1).unwrap_or(0) as usize;
        // axes_to_mask: 1 everywhere except the sliced axes.
        let mut mask = vec![1i64; slice_indices_length];
        for &a in &axes {
            if (a as usize) < slice_indices_length {
                mask[a as usize] = 0;
            }
        }
        let are_axes_sorted = windows_sorted(&axes);
        let are_indices_aligned = are_axes_sorted && axes.len() == slice_indices_length;
        let (start_op, stop_op, step_op) = if are_indices_aligned {
            (
                self.operand(layer, 1)?,
                self.operand(layer, 2)?,
                self.operand(layer, 3)?,
            )
        } else {
            // The unaligned path folds align_indices' ScatterUpdate into a
            // Constant — only valid when start/stop/step are constant
            // (the corpus form). A runtime value here would need the
            // pass's live ScatterUpdate ops (recorded honest gap).
            let mut eval_ints = |i: usize| -> Result<Vec<i64>, String> {
                match self.eval_layer_input(layer, i) {
                    Ok(t) => Ok(t.as_ints()?.to_vec()),
                    Err(e) => Err(format!(
                        "SliceToStridedSlice: '{}' input {i} is not a foldable constant ({e}) \
                         — the runtime ScatterUpdate path is a recorded gap",
                        layer.friendly_name
                    )),
                }
            };
            let start_vals = eval_ints(1)?;
            let stop_vals = eval_ints(2)?;
            let step_vals = eval_ints(3)?;
            // align_indices: value at position i is the original value at
            // i's axis slot when i is sliced, else the fill (0/0/1).
            let align = |vals: &[i64], fill: i64| -> Vec<i64> {
                let mut out = vec![fill; slice_indices_length];
                for (slot, &a) in axes.iter().enumerate() {
                    if (a as usize) < slice_indices_length {
                        out[a as usize] = vals.get(slot).copied().unwrap_or(fill);
                    }
                }
                out
            };
            (
                self.push_synth_const(layer, &align(&start_vals, 0)),
                self.push_synth_const(layer, &align(&stop_vals, 0)),
                self.push_synth_const(layer, &align(&step_vals, 1)),
            )
        };
        self.push_op(
            layer,
            OpName::new("IE", "StridedSlice"),
            vec![data, start_op, stop_op, step_op],
            self.result_types(layer),
            vec![
                ("begin_mask", IeAttr::I64Array(mask.clone())),
                ("end_mask", IeAttr::I64Array(mask)),
                ("new_axis_mask", IeAttr::I64Array(Vec::new())),
                ("shrink_axis_mask", IeAttr::I64Array(Vec::new())),
                ("ellipsis_mask", IeAttr::I64Array(Vec::new())),
            ],
        );
        Ok(())
    }

    /// `parseNode(ov::opset4::Range)` (IE.cpp:4868-4905) + the
    /// `calRangeOutputAttr` content (utils/cal_range_data.hpp:19-31: `for
    /// (float data = start; data < stop; data += step) push (T)data` —
    /// f32 arithmetic, cast per the output element type). The static case
    /// creates a const.Declare AND the IE.RangeOp — but `addOutputs`
    /// uses `_importedVals.emplace` (IE.cpp:5289-5292), which does NOT
    /// overwrite: the const.Declare's addOutputs wins, so the node's users
    /// read the CONSTANT and the RangeOp is dead in the body. Both ops
    /// are emitted, def = the const (1:1 with the reference's module).
    fn parse_range(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        if layer.inputs.len() != 3 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
                layer.friendly_name,
                layer.inputs.len()
            ));
        }
        let out_type = self
            .result_types(layer)
            .into_iter()
            .next()
            .ok_or("Range without output")?;
        let a = self.operand(layer, 0)?;
        let b = self.operand(layer, 1)?;
        let c = self.operand(layer, 2)?;
        if out_type.is_static() {
            // IE.cpp:4880-4893: the start/stop/step constants (the folded
            // values — getParentNodeAs<Constant> on the post-pass graph).
            let mut sf = Vec::new();
            self.eval_layer_input(layer, 0)?.as_f64s(&mut sf)?;
            let mut ef = Vec::new();
            self.eval_layer_input(layer, 1)?.as_f64s(&mut ef)?;
            let mut pf = Vec::new();
            self.eval_layer_input(layer, 2)?.as_f64s(&mut pf)?;
            // calRangeOutputAttr: f32 loop, cast to the out elem type.
            let mut values_i64 = Vec::new();
            let mut data = sf[0] as f32;
            while (data as f64) < ef[0] {
                values_i64.push(data as i64);
                data += pf[0] as f32;
            }
            let bytes: Vec<u8> = values_i64.iter().flat_map(|v| v.to_le_bytes()).collect();
            let const_decl = self.push_op_nodef(
                layer,
                OpName::new("const", "Declare"),
                Vec::new(),
                vec![out_type.clone()],
                vec![(
                    "content",
                    IeAttr::OwnedContent {
                        elem: out_type.elem,
                        shape: out_type.shape.clone(),
                        bytes,
                    },
                )],
            );
            self.defs[self.cur] = Some(ValueId::OpResult {
                op: const_decl,
                index: 0,
            });
        }
        // IE.cpp:4895-4904: the RangeOp is created UNCONDITIONALLY (dead
        // when the const exists — the emplace order above).
        self.push_op_nodef(
            layer,
            OpName::new("IE", "Range"),
            vec![a, b, c],
            self.result_types(layer),
            vec![("output_type", IeAttr::ElemType(out_type.elem))],
        );
        Ok(())
    }

    /// Evaluate a layer input through the ConstantFolding reprise.
    fn eval_layer_input(
        &mut self,
        layer: &'m OvLayer,
        input_idx: usize,
    ) -> Result<super::shape_eval::EvalTensor, String> {
        let (from, out_ordinal) = layer
            .inputs
            .get(input_idx)
            .copied()
            .flatten()
            .ok_or_else(|| format!("input {input_idx} of '{}' is missing", layer.friendly_name))?;
        self.eval.eval(from, out_ordinal)
    }

    /// A synthesized i64 constant (the folded align_indices result) — a
    /// const.Declare with an owned payload.
    fn push_synth_const(&mut self, layer: &'m OvLayer, values: &[i64]) -> ValueId {
        let shape = vec![values.len() as i64];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx = self.push_op_nodef(
            layer,
            OpName::new("const", "Declare"),
            Vec::new(),
            vec![TensorType::new(shape, ElemType::I64)],
            vec![(
                "content",
                IeAttr::OwnedContent {
                    elem: ElemType::I64,
                    shape: vec![values.len() as i64],
                    bytes,
                },
            )],
        );
        ValueId::OpResult { op: idx, index: 0 }
    }
}

/// std::is_sorted over the axes (convert_slice_to_strided_slice.cpp:112).
fn windows_sorted(v: &[i64]) -> bool {
    v.windows(2).all(|w| w[0] <= w[1])
}

/// `tryConvertSameUpperToExplicitPads` (IE.cpp:189-235).
fn try_convert_same_upper_to_explicit_pads(
    filter_shape: &[i64],
    strides: &[i64],
    dilations: &[i64],
    spatial_start_idx: usize,
) -> Option<(Vec<i64>, Vec<i64>)> {
    let filter_rank = filter_shape.len();
    if filter_rank <= spatial_start_idx {
        return None;
    }
    let spatial_rank = filter_rank - spatial_start_idx;
    if strides.len() != spatial_rank || dilations.len() != spatial_rank {
        return None;
    }
    if !strides.iter().all(|&s| s == 1) {
        return None;
    }
    let mut pads_begin = Vec::with_capacity(spatial_rank);
    let mut pads_end = Vec::with_capacity(spatial_rank);
    for i in 0..spatial_rank {
        let kernel = *filter_shape.get(spatial_start_idx + i)?;
        if kernel <= 0 {
            return None;
        }
        let effective_kernel = (kernel - 1) * dilations[i] + 1;
        let total_pad = effective_kernel - 1;
        let begin_pad = total_pad / 2;
        pads_begin.push(begin_pad);
        pads_end.push(total_pad - begin_pad);
    }
    Some((pads_begin, pads_end))
}

/// `IE::Reshape::parseOutShape` (dialect/IE/IR/ops/reshape.cpp:25-87).
fn parse_out_shape(
    shape_vec: &[i64],
    in_shape: &[i64],
    special_zero: bool,
) -> Result<Vec<i64>, String> {
    let negative_dims = shape_vec.iter().filter(|&&v| v == -1).count();
    if negative_dims > 1 {
        return Err("Shape can not contain more than 1 negative value".into());
    }
    let zero_dims = shape_vec.iter().filter(|&&v| v == 0).count();
    if !(zero_dims != 0 && special_zero) && negative_dims == 0 {
        return Ok(shape_vec.to_vec());
    }
    let mut shape_vec = shape_vec.to_vec();
    let mut dividend: i64 = in_shape.iter().product();
    for (i, v) in shape_vec.iter_mut().enumerate() {
        if *v == 0 && special_zero {
            if i >= in_shape.len() {
                return Err(format!(
                    "Shape value at '{i}' is out of range '{}'",
                    in_shape.len()
                ));
            }
            *v = in_shape[i];
        }
        if *v > 0 {
            if dividend % *v != 0 {
                return Err(format!("Shape value at '{i}' ('{v}') is invalid"));
            }
            dividend /= *v;
        }
    }
    if negative_dims > 0 {
        let it = shape_vec.iter_mut().find(|v| **v == -1).unwrap();
        *it = dividend;
    }
    Ok(shape_vec)
}

fn parse_bool(s: &str) -> Result<bool, String> {
    match s {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(format!("invalid bool literal {other:?}")),
    }
}

fn parse_i64_vec(s: &str) -> Result<Vec<i64>, String> {
    s.split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            p.trim()
                .parse::<i64>()
                .map_err(|_| format!("invalid integer list element {p:?}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::frontend::ov_ir::read_model;

    fn import<'a>(xml: &'a [u8], bin: &'a [u8]) -> IeModule<'a> {
        let model = read_model(xml, bin).unwrap();
        match import_network(&model, None, &ImportNetworkConfig::default()) {
            Ok(m) => m,
            Err(e) => panic!("import failed: {e}"),
        }
    }

    const M4_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="Model0" version="11">
	<layers>
		<layer id="0" name="input" type="Parameter" version="opset1">
			<data shape="4,128" element_type="f16" />
			<output><port id="0" precision="FP16"><dim>4</dim><dim>128</dim></port></output>
		</layer>
		<layer id="1" name="Constant_2" type="Const" version="opset1">
			<data element_type="f16" shape="128, 8" offset="0" size="2048" />
			<output><port id="0" precision="FP16"><dim>128</dim><dim>8</dim></port></output>
		</layer>
		<layer id="2" name="mm_m4" type="MatMul" version="opset1">
			<data transpose_a="false" transpose_b="false" />
			<input>
				<port id="0" precision="FP16">
					<dim>4</dim>
					<dim>128</dim>
				</port>
				<port id="1" precision="FP16">
					<dim>128</dim>
					<dim>8</dim>
				</port>
			</input>
			<output><port id="2" precision="FP16"><dim>4</dim><dim>8</dim></port></output>
		</layer>
		<layer id="3" name="output" type="Result" version="opset1">
			<input><port id="0" precision="FP16"><dim>4</dim><dim>8</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
	</edges>
	<rt_info />
</net>
"#;

    /// The Result tensor-name UNION (mile-42): the producer port's
    /// `names` attr survives onto the Result's output tensor next to
    /// the Result layer's own `output_names` — golden-pinned on the
    /// DeepSeek genai entry's OVResult
    /// ['447','448','hidden_states.9','present.0.key'] (57/57 results).
    #[test]
    fn result_tensor_names_are_the_producer_union() {
        let xml: &[u8] = br#"<?xml version="1.0"?>
<net name="Model0" version="11">
	<layers>
		<layer id="0" name="input" type="Parameter" version="opset1">
			<data shape="4,128" element_type="f16" />
			<output><port id="0" precision="FP16"><dim>4</dim><dim>128</dim></port></output>
		</layer>
		<layer id="1" name="Constant_2" type="Const" version="opset1">
			<data element_type="f16" shape="128, 8" offset="0" size="2048" />
			<output><port id="0" precision="FP16"><dim>128</dim><dim>8</dim></port></output>
		</layer>
		<layer id="2" name="mm" type="MatMul" version="opset1">
			<data transpose_a="false" transpose_b="false" />
			<input>
				<port id="0" precision="FP16"><dim>4</dim><dim>128</dim></port>
				<port id="1" precision="FP16"><dim>128</dim><dim>8</dim></port>
			</input>
			<output>
				<port id="2" precision="FP16" names="447,448,hidden_states.9,present.0.key"><dim>4</dim><dim>8</dim></port>
			</output>
		</layer>
		<layer id="3" name="present.0.key" type="Result" version="opset1" output_names="present.0.key">
			<input><port id="0" precision="FP16"><dim>4</dim><dim>8</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
	</edges>
	<rt_info />
</net>
"#;
        let bin = vec![0xCDu8; 2048];
        let m = import(xml, &bin);
        assert_eq!(m.output_infos.len(), 1);
        assert_eq!(
            m.output_infos[0].tensor_names,
            vec![
                "447".to_string(),
                "448".to_string(),
                "hidden_states.9".to_string(),
                "present.0.key".to_string()
            ]
        );
        // the single-name form (output_names == the producer's only
        // name) stays a singleton — the corpus entries' shape
        assert_eq!(m.output_infos[0].primary_name, "mm");
    }

    #[test]
    fn m4_import() {
        let bin = vec![0xCDu8; 2048];
        let m = import(M4_XML, &bin);
        // ops: const.Declare + IE.MatMul (Parameter/Result produce none)
        assert_eq!(m.ops.len(), 2);
        assert_eq!(m.ops[0].name.to_string(), "const.Declare");
        assert_eq!(m.ops[1].name.to_string(), "IE.MatMul");
        assert_eq!(m.num_args, 1);
        // MatMul operands: %arg0 + const result 0
        assert!(m.ops[1].operands[0] == ValueId::BlockArg { block: 0, index: 0 });
        assert!(m.ops[1].operands[1] == ValueId::OpResult { op: 0, index: 0 });
        // result type from the serialized output port
        assert_eq!(m.ops[1].result_types[0].shape, vec![4, 8]);
        assert_eq!(m.ops[1].result_types[0].elem, ElemType::F16);
        // content is the zero-copy bin window
        match m.ops[0].attr("content") {
            Some(IeAttr::Content(c)) => {
                assert_eq!(c.as_slice().len(), 2048);
                assert_eq!(c.as_slice()[0], 0xCD);
            }
            other => panic!("bad content attr {other:?}"),
        }
        // NetworkInfo: 1 in (input: [4,128] f16), 1 out (mm_m4: [4,8])
        assert_eq!(m.input_infos.len(), 1);
        assert_eq!(m.input_infos[0].primary_name, "input");
        assert_eq!(m.input_infos[0].user_type.shape, vec![4, 128]);
        assert_eq!(m.output_infos[0].primary_name, "mm_m4");
        assert_eq!(m.output_infos[0].user_type.shape, vec![4, 8]);
        // func.return
        assert!(m.output_values == vec![ValueId::OpResult { op: 1, index: 0 }]);
    }

    #[test]
    fn unsupported_op_error_is_the_reference_string() {
        let xml = br#"<net name="n" version="11"><layers>
		<layer id="0" name="x" type="FancyOp" version="opset1">
			<output><port id="0" precision="FP16"><dim>1</dim></port></output>
		</layer>
		<layer id="1" name="r" type="Result" version="opset1">
			<input><port id="0" precision="FP16"><dim>1</dim></port></input>
		</layer>
	</layers>
	<edges><edge from-layer="0" from-port="0" to-layer="1" to-port="0" /></edges></net>"#;
        let model = read_model(xml, b"").unwrap();
        let err = match import_network(&model, None, &ImportNetworkConfig::default()) {
            Err(e) => e,
            Ok(_) => panic!("expected the unsupported-op error"),
        };
        assert_eq!(
            err,
            "[NOT IMPLEMENTED] Unsupported operation x with type FancyOp and version opset1. \
             Try to update the driver to the latest version. If the error persists, \
             please submit a bug report in https://github.com/openvinotoolkit/openvino/issues"
        );
    }

    #[test]
    fn same_upper_pads() {
        // IE.cpp:189-235: kernel 3, dilation 1 → totalPad 2, begin 1, end 1.
        let (b, e) =
            try_convert_same_upper_to_explicit_pads(&[8, 8, 3, 3], &[1, 1], &[1, 1], 2).unwrap();
        assert_eq!(b, vec![1, 1]);
        assert_eq!(e, vec![1, 1]);
        // kernel 2 → totalPad 1, begin 0, end 1 (SAME_UPPER asymmetry)
        let (b, e) =
            try_convert_same_upper_to_explicit_pads(&[8, 8, 2, 2], &[1, 1], &[1, 1], 2).unwrap();
        assert_eq!(b, vec![0, 0]);
        assert_eq!(e, vec![1, 1]);
        // stride != 1 → not convertible
        assert!(
            try_convert_same_upper_to_explicit_pads(&[8, 8, 3, 3], &[2, 2], &[1, 1], 2).is_none()
        );
    }

    #[test]
    fn out_shape_resolution() {
        // reshape.cpp:39-87: zero dims with special_zero copy the input dim;
        // -1 takes the residual product.
        let s = parse_out_shape(&[0, 0, -1], &[2, 3, 4, 5], true).unwrap();
        assert_eq!(s, vec![2, 3, 20]);
        let s = parse_out_shape(&[2, -1], &[2, 3, 4], false).unwrap();
        assert_eq!(s, vec![2, 12]);
        // more than one -1 → error
        assert!(parse_out_shape(&[-1, -1], &[4], false).is_err());
    }

    // ---- wave 4: the DeepSeek IE-import surface ----

    const RMS_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="RmsNet" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="1,4,8" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>1</dim><dim>4</dim><dim>8</dim></port></output>
		</layer>
		<layer id="1" name="c_axes" type="Const" version="opset1">
			<data element_type="i32" shape="1" offset="0" size="4" />
			<output><port id="0" precision="I32"><dim>1</dim></port></output>
		</layer>
		<layer id="2" name="rm" type="ReduceMean" version="opset1">
			<data keep_dims="true" />
			<input>
				<port id="0"><dim>1</dim><dim>4</dim><dim>8</dim></port>
				<port id="1"><dim>1</dim></port>
			</input>
			<output><port id="2" precision="FP32"><dim>1</dim><dim>4</dim><dim>1</dim></port></output>
		</layer>
		<layer id="3" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>1</dim><dim>4</dim><dim>1</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn reduce_mean_folds_axes() {
        // axes const = -1 (i32) → normalized to 2 (the input rank 3),
        // sorted (reduce_infer.cpp:228-243).
        let bin = (-1i32).to_le_bytes().to_vec();
        let m = import(RMS_XML, &bin);
        let rm = &m.ops[1];
        assert_eq!(rm.name.to_string(), "IE.ReduceMean");
        assert_eq!(rm.attr("axes_value"), Some(&IeAttr::I64Array(vec![2])));
        assert_eq!(rm.attr("keep_dims"), Some(&IeAttr::Bool(true)));
        assert_eq!(rm.operands.len(), 1);
    }

    const SHAPEOF_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="ShapeNet" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="2,3" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>2</dim><dim>3</dim></port></output>
		</layer>
		<layer id="1" name="sh" type="ShapeOf" version="opset3">
			<data output_type="i32" />
			<input><port id="0"><dim>2</dim><dim>3</dim></port></input>
			<output><port id="1" precision="I32"><dim>2</dim></port></output>
		</layer>
		<layer id="2" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>2</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
		<edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn shapeof_opset3_emits_convert() {
        // ConvertShapeOf3: v3(i32) → IE.ShapeOf (i64) + IE.Convert (i32);
        // the node's users read the Convert (ie.rs parse_shapeof).
        let m = import(SHAPEOF_XML, b"");
        assert_eq!(m.ops.len(), 2);
        assert_eq!(m.ops[0].name.to_string(), "IE.ShapeOf");
        assert_eq!(
            m.ops[0].attr("out_elem_type"),
            Some(&IeAttr::ElemType(ElemType::I64))
        );
        assert_eq!(m.ops[0].result_types[0].shape, vec![2]);
        assert_eq!(m.ops[1].name.to_string(), "IE.Convert");
        assert_eq!(
            m.ops[1].attr("dst_type"),
            Some(&IeAttr::ElemType(ElemType::I32))
        );
        // func.return reads the Convert's result, not the ShapeOf's
        assert_eq!(m.output_values, vec![ValueId::OpResult { op: 1, index: 0 }]);
    }

    const SDPA_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="SdpaNet" version="11">
	<layers>
		<layer id="0" name="q" type="Parameter" version="opset1">
			<data shape="1,2,1,8" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>1</dim><dim>2</dim><dim>1</dim><dim>8</dim></port></output>
		</layer>
		<layer id="1" name="k" type="Parameter" version="opset1">
			<data shape="1,2,4,8" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>1</dim><dim>2</dim><dim>4</dim><dim>8</dim></port></output>
		</layer>
		<layer id="2" name="v" type="Parameter" version="opset1">
			<data shape="1,2,4,8" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>1</dim><dim>2</dim><dim>4</dim><dim>8</dim></port></output>
		</layer>
		<layer id="3" name="m" type="Parameter" version="opset1">
			<data shape="1,1,1,4" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>1</dim><dim>1</dim><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="4" name="c_scale" type="Const" version="opset1">
			<data element_type="f32" shape="1" offset="0" size="4" />
			<output><port id="0" precision="FP32"><dim>1</dim></port></output>
		</layer>
		<layer id="5" name="sdpa" type="ScaledDotProductAttention" version="opset13">
			<data causal="false" />
			<input>
				<port id="0"><dim>1</dim><dim>2</dim><dim>1</dim><dim>8</dim></port>
				<port id="1"><dim>1</dim><dim>2</dim><dim>4</dim><dim>8</dim></port>
				<port id="2"><dim>1</dim><dim>2</dim><dim>4</dim><dim>8</dim></port>
				<port id="3"><dim>1</dim><dim>1</dim><dim>1</dim><dim>4</dim></port>
				<port id="4"><dim>1</dim></port>
			</input>
			<output><port id="6" precision="FP32"><dim>1</dim><dim>2</dim><dim>1</dim><dim>8</dim></port></output>
		</layer>
		<layer id="6" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>1</dim><dim>2</dim><dim>1</dim><dim>8</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="5" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="5" to-port="1" />
		<edge from-layer="2" from-port="0" to-layer="5" to-port="2" />
		<edge from-layer="3" from-port="0" to-layer="5" to-port="3" />
		<edge from-layer="4" from-port="0" to-layer="5" to-port="4" />
		<edge from-layer="5" from-port="6" to-layer="6" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn sdpa_five_inputs_scalar_scale() {
        // IE.cpp:3966-3975: at 5 inputs the mask (totalSize 4 > 1) is kept
        // and input 4 is the scale — 5 operands; causal=false → no attr.
        let m = import(SDPA_XML, &[0u8; 4]);
        let sdpa = &m.ops[1];
        assert_eq!(sdpa.name.to_string(), "IE.SDPA");
        assert_eq!(sdpa.operands.len(), 5);
        assert_eq!(sdpa.attr("causal"), None);
        // the scalar-mask drop: the same net with a scalar mask port
        // (totalSize 1) keeps only q,k,v,scale.
        let scalar_mask = String::from_utf8(SDPA_XML.to_vec())
            .unwrap()
            .replace(
                "<port id=\"3\"><dim>1</dim><dim>1</dim><dim>1</dim><dim>4</dim></port>",
                "<port id=\"3\" precision=\"FP32\" />",
            )
            .into_bytes();
        let m2 = import(&scalar_mask, &[0u8; 4]);
        let sdpa2 = &m2.ops[1];
        assert_eq!(sdpa2.operands.len(), 4);
    }

    const SLICE_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="SliceNet" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="4,6" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>4</dim><dim>6</dim></port></output>
		</layer>
		<layer id="1" name="c_start" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="0" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="2" name="c_stop" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="8" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="3" name="c_step" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="16" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="4" name="c_axes" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="24" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="5" name="sl" type="Slice" version="opset8">
			<input>
				<port id="0"><dim>4</dim><dim>6</dim></port>
				<port id="1"><dim>1</dim></port>
				<port id="2"><dim>1</dim></port>
				<port id="3"><dim>1</dim></port>
				<port id="4"><dim>1</dim></port>
			</input>
			<output><port id="5" precision="FP32"><dim>4</dim><dim>2</dim></port></output>
		</layer>
		<layer id="6" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>4</dim><dim>2</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="5" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="5" to-port="1" />
		<edge from-layer="2" from-port="0" to-layer="5" to-port="2" />
		<edge from-layer="3" from-port="0" to-layer="5" to-port="3" />
		<edge from-layer="4" from-port="0" to-layer="5" to-port="4" />
		<edge from-layer="5" from-port="5" to-layer="6" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn slice_to_strided_slice_unaligned() {
        // start=[1] stop=[3] step=[1] axes=[1]: NOT the aligned prefix
        // (axes.len() 1 != slice_indices_length 2) → the unaligned path:
        // masks [1,0] (axes_to_mask), begin [0,1], end [0,3], step [1,1]
        // (align_indices fills), each a synthesized const.Declare.
        let mut bin = Vec::new();
        bin.extend_from_slice(&1i64.to_le_bytes());
        bin.extend_from_slice(&3i64.to_le_bytes());
        bin.extend_from_slice(&1i64.to_le_bytes());
        bin.extend_from_slice(&1i64.to_le_bytes());
        let m = import(SLICE_XML, &bin);
        // ops: 4 raw consts + 3 synthesized + IE.StridedSlice
        assert_eq!(m.ops.len(), 8);
        assert_eq!(m.ops[4].name.to_string(), "const.Declare");
        assert_eq!(m.ops[5].name.to_string(), "const.Declare");
        assert_eq!(m.ops[6].name.to_string(), "const.Declare");
        let ss = &m.ops[7];
        assert_eq!(ss.name.to_string(), "IE.StridedSlice");
        assert_eq!(ss.attr("begin_mask"), Some(&IeAttr::I64Array(vec![1, 0])));
        assert_eq!(ss.attr("end_mask"), Some(&IeAttr::I64Array(vec![1, 0])));
        assert_eq!(
            ss.attr("shrink_axis_mask"),
            Some(&IeAttr::I64Array(Vec::new()))
        );
        // the synthesized aligned constants
        fn synth<'a>(op: &IeOp<'a>) -> Vec<i64> {
            match op.attr("content") {
                Some(IeAttr::OwnedContent { bytes, .. }) => bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                other => panic!("bad content {other:?}"),
            }
        }
        assert_eq!(synth(&m.ops[4]), vec![0, 1]);
        assert_eq!(synth(&m.ops[5]), vec![0, 3]);
        assert_eq!(synth(&m.ops[6]), vec![1, 1]);
        // operands: data (param) + the three synthesized consts
        assert!(ss.operands[0] == ValueId::BlockArg { block: 0, index: 0 });
        assert_eq!(ss.operands[1], ValueId::OpResult { op: 4, index: 0 });
    }

    const RANGE_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="RangeNet" version="11">
	<layers>
		<layer id="0" name="c_start" type="Const" version="opset1">
			<data element_type="i32" shape="1" offset="0" size="4" />
			<output><port id="0" precision="I32"><dim>1</dim></port></output>
		</layer>
		<layer id="1" name="c_stop" type="Const" version="opset1">
			<data element_type="i32" shape="1" offset="4" size="4" />
			<output><port id="0" precision="I32"><dim>1</dim></port></output>
		</layer>
		<layer id="2" name="c_step" type="Const" version="opset1">
			<data element_type="i32" shape="1" offset="8" size="4" />
			<output><port id="0" precision="I32"><dim>1</dim></port></output>
		</layer>
		<layer id="3" name="rg" type="Range" version="opset4">
			<data output_type="i64" />
			<input>
				<port id="0"><dim>1</dim></port>
				<port id="1"><dim>1</dim></port>
				<port id="2"><dim>1</dim></port>
			</input>
			<output><port id="3" precision="I64"><dim>4</dim></port></output>
		</layer>
		<layer id="4" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>4</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="3" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="3" to-port="1" />
		<edge from-layer="2" from-port="0" to-layer="3" to-port="2" />
		<edge from-layer="3" from-port="3" to-layer="4" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn range_static_folds_const() {
        // start=0 stop=4 step=1 → the folded const.Declare [0,1,2,3] wins
        // the value map (addOutputs uses emplace — IE.cpp:5289-5292); the
        // IE.RangeOp is emitted after it, dead.
        let mut bin = Vec::new();
        bin.extend_from_slice(&0i32.to_le_bytes());
        bin.extend_from_slice(&4i32.to_le_bytes());
        bin.extend_from_slice(&1i32.to_le_bytes());
        let m = import(RANGE_XML, &bin);
        // ops: 3 raw consts + const.Declare + IE.Range
        assert_eq!(m.ops.len(), 5);
        assert_eq!(m.ops[3].name.to_string(), "const.Declare");
        match m.ops[3].attr("content") {
            Some(IeAttr::OwnedContent { bytes, .. }) => {
                let v: Vec<i64> = bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(v, vec![0, 1, 2, 3]);
            }
            other => panic!("bad content {other:?}"),
        }
        assert_eq!(m.ops[4].name.to_string(), "IE.Range");
        // the node's users read the CONST (emplace order)
        assert_eq!(m.output_values, vec![ValueId::OpResult { op: 3, index: 0 }]);
    }

    const RESHAPE_CHAIN_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="ChainNet" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="6" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>6</dim></port></output>
		</layer>
		<layer id="1" name="c_a" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="0" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="2" name="c_b" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="8" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
		<layer id="3" name="shape_cat" type="Concat" version="opset1">
			<data axis="0" />
			<input>
				<port id="0"><dim>1</dim></port>
				<port id="1"><dim>1</dim></port>
			</input>
			<output><port id="2" precision="I64"><dim>2</dim></port></output>
		</layer>
		<layer id="4" name="rs" type="Reshape" version="opset1">
			<data special_zero="false" />
			<input>
				<port id="0"><dim>6</dim></port>
				<port id="1"><dim>2</dim></port>
			</input>
			<output><port id="2" precision="FP32"><dim>2</dim><dim>3</dim></port></output>
		</layer>
		<layer id="5" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>2</dim><dim>3</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="4" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="3" to-port="0" />
		<edge from-layer="2" from-port="0" to-layer="3" to-port="1" />
		<edge from-layer="3" from-port="2" to-layer="4" to-port="1" />
		<edge from-layer="4" from-port="2" to-layer="5" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn reshape_shape_from_chain() {
        // The shape comes from Concat(Const[2], Const[3]) — not a direct
        // Constant; the ConstantFolding reprise evaluates it to [2,3].
        let mut bin = Vec::new();
        bin.extend_from_slice(&2i64.to_le_bytes());
        bin.extend_from_slice(&3i64.to_le_bytes());
        let m = import(RESHAPE_CHAIN_XML, &bin);
        // ops: 2 consts + IE.Concat + IE.Reshape
        assert_eq!(m.ops.len(), 4);
        assert_eq!(m.ops[2].name.to_string(), "IE.Concat");
        assert_eq!(m.ops[2].attr("per_axis"), Some(&IeAttr::I64(0)));
        let rs = &m.ops[3];
        assert_eq!(rs.name.to_string(), "IE.Reshape");
        assert_eq!(rs.attr("shape"), Some(&IeAttr::I64Array(vec![2, 3])));
    }

    #[test]
    fn binary_and_unary_error_strings() {
        // The reference's per-op spellings (IE.cpp:1398-1414, 2338-2355).
        let xml = br#"<net name="n" version="11"><layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="2" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>2</dim></port></output>
		</layer>
		<layer id="1" name="p" type="Power" version="opset1">
			<data auto_broadcast="numpy" />
			<input><port id="0"><dim>2</dim></port></input>
			<output><port id="1" precision="FP32"><dim>2</dim></port></output>
		</layer>
		<layer id="2" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>2</dim></port></input>
		</layer>
	</layers>
	<edges><edge from-layer="0" from-port="0" to-layer="1" to-port="0" /><edge from-layer="1" from-port="1" to-layer="2" to-port="0" /></edges></net>"#;
        let model = read_model(xml, b"").unwrap();
        let err = match import_network(&model, None, &ImportNetworkConfig::default()) {
            Err(e) => e,
            Ok(_) => panic!("expected the Power arity error"),
        };
        assert!(err.starts_with("nGraph Power node 'p' has unsupported number of inputs '1'"));
    }

    const MISC_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="MiscNet" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="2,2" element_type="f32" />
			<output><port id="0" precision="FP32"><dim>2</dim><dim>2</dim></port></output>
		</layer>
		<layer id="1" name="cv" type="Convert" version="opset1">
			<data destination_type="f16" />
			<input><port id="0"><dim>2</dim><dim>2</dim></port></input>
			<output><port id="1" precision="FP16"><dim>2</dim><dim>2</dim></port></output>
		</layer>
		<layer id="2" name="cc" type="Concat" version="opset1">
			<data axis="0" />
			<input>
				<port id="0"><dim>2</dim><dim>2</dim></port>
				<port id="1"><dim>2</dim><dim>2</dim></port>
			</input>
			<output><port id="2" precision="FP16"><dim>4</dim><dim>2</dim></port></output>
		</layer>
		<layer id="3" name="uq" type="Unsqueeze" version="opset1">
			<input>
				<port id="0"><dim>4</dim><dim>2</dim></port>
				<port id="1"><dim>1</dim></port>
			</input>
			<output><port id="2" precision="FP16"><dim>4</dim><dim>2</dim><dim>1</dim></port></output>
		</layer>
		<layer id="4" name="bc" type="Broadcast" version="opset3">
			<data mode="bidirectional" />
			<input>
				<port id="0"><dim>4</dim><dim>2</dim><dim>1</dim></port>
				<port id="1"><dim>3</dim></port>
			</input>
			<output><port id="2" precision="FP16"><dim>4</dim><dim>2</dim><dim>1</dim></port></output>
		</layer>
		<layer id="5" name="sw" type="Swish" version="opset4">
			<input><port id="0"><dim>4</dim><dim>2</dim><dim>1</dim></port></input>
			<output><port id="1" precision="FP16"><dim>4</dim><dim>2</dim><dim>1</dim></port></output>
		</layer>
		<layer id="6" name="r" type="Result" version="opset1">
			<input><port id="0"><dim>4</dim><dim>2</dim><dim>1</dim></port></input>
		</layer>
		<layer id="7" name="c_ax" type="Const" version="opset1">
			<data element_type="i64" shape="1" offset="0" size="8" />
			<output><port id="0" precision="I64"><dim>1</dim></port></output>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
		<edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
		<edge from-layer="1" from-port="1" to-layer="2" to-port="1" />
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
		<edge from-layer="7" from-port="0" to-layer="3" to-port="1" />
		<edge from-layer="3" from-port="2" to-layer="4" to-port="0" />
		<edge from-layer="3" from-port="2" to-layer="4" to-port="1" />
		<edge from-layer="4" from-port="2" to-layer="5" to-port="0" />
		<edge from-layer="5" from-port="1" to-layer="6" to-port="0" />
	</edges>
</net>
"#;

    #[test]
    fn misc_ops_import() {
        let bin = 2i64.to_le_bytes().to_vec();
        let m = import(MISC_XML, &bin);
        // const.Declare + Convert + Concat + Unsqueeze + Broadcast + Swish
        assert_eq!(m.ops.len(), 6);
        let find = |n: &str| m.ops.iter().position(|o| o.name.to_string() == n).unwrap();
        let cv = find("IE.Convert");
        let cc = find("IE.Concat");
        let uq = find("IE.Unsqueeze");
        let bc = find("IE.Broadcast");
        let sw = find("IE.Swish");
        assert_eq!(
            m.ops[cv].attr("dst_type"),
            Some(&IeAttr::ElemType(ElemType::F16))
        );
        assert_eq!(m.ops[cc].attr("per_axis"), Some(&IeAttr::I64(0)));
        assert_eq!(m.ops[cc].operands.len(), 2);
        assert_eq!(m.ops[uq].operands.len(), 2);
        assert_eq!(m.ops[bc].attr("mode"), Some(&IeAttr::Enum("BIDIRECTIONAL")));
        assert_eq!(m.ops[sw].operands.len(), 1);
    }
}
