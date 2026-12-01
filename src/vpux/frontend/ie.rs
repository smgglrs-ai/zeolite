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

/// `vpux::IE::importNetwork` (IE.cpp:6544-6603). Returns the module or the
/// VPUX_THROW message (the error strings are part of the equivalence
/// contract — the vcl log surface carries them).
pub fn import_network<'a>(
    model: &OvModel<'a>,
    cfg: &ImportNetworkConfig,
) -> Result<IeModule<'a>, String> {
    let mut importer = Importer {
        model,
        cfg,
        cur: 0,
        defs: vec![None; model.layers.len()],
        ops: Vec::new(),
        input_infos: Vec::new(),
        output_infos: Vec::new(),
        output_values: Vec::new(),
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
}

/// Where a layer's output-0 value lives.
#[derive(Clone, Copy)]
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
        if decl.element_type != ElemType::I64 {
            return Err(format!(
                "Constant '{}' has unsupported element type {:?} (expected i64)",
                layer.friendly_name, decl.element_type
            ));
        }
        if bytes.len() % 8 != 0 {
            return Err(format!(
                "Constant '{}' is not i64-aligned",
                layer.friendly_name
            ));
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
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
                user_type,
                original_shape: None,
                friendly_name: None,
                input_name: None,
                tensor_names,
            });
        }
        for &ridx in &self.model.result_idxs {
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
            // output-tensor names, SORTED. For a Result the deserializer
            // put the layer's output_names on the output tensor
            // (xml_deserialize_util.cpp:1411-1419); when the attr is
            // absent the input tensor's names are inherited
            // (add_not_parameter_names — the producer's output-port
            // names).
            let mut tensor_names = match &result.output_names {
                Some(n) => n.clone(),
                None => producer
                    .output_ports
                    .get(out_ordinal)
                    .and_then(|p| p.names.clone())
                    .unwrap_or_default(),
            };
            tensor_names.sort();
            self.output_infos.push(DataInfo {
                primary_name,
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
            "Add" | "Multiply" => self.parse_binary_elementwise(layer),
            "MatMul" => self.parse_matmul(layer),
            "Softmax" => self.parse_softmax(layer),
            "Relu" => self.parse_unary(layer, OpName::new("IE", "ReLU")),
            "Sigmoid" => self.parse_unary(layer, OpName::new("IE", "Sigmoid")),
            "Split" => self.parse_split(layer),
            "Convolution" => self.parse_convolution(layer),
            "MaxPool" => self.parse_max_pool(layer),
            "Gather" => self.parse_gather(layer),
            "Reshape" => self.parse_reshape(layer),
            "Transpose" => self.parse_transpose(layer),
            "RoPE" => self.parse_rope(layer),
            "GroupQueryAttention" => self.parse_gqa(layer),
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
                "Unexpected OV constant buffer size. Expected {expected} bytes, actual {} bytes",
                decl.size
            ));
        }
        let content = Content {
            bytes: self.model.weights,
            offset: decl.offset,
            size: decl.size,
        };
        self.push_op(
            layer,
            OpName::new("const", "Declare"),
            Vec::new(),
            vec![tensor_type],
            vec![("content", IeAttr::Content(content))],
        );
        Ok(())
    }

    /// `parseNode(ov::opset7::Add)` (IE.cpp:1734-1750) and
    /// `parseNode(ov::opset1::Multiply)` (IE.cpp:1414-1430).
    fn parse_binary_elementwise(&mut self, layer: &'m OvLayer) -> Result<(), String> {
        let op_name = if layer.type_name == "Add" {
            OpName::new("IE", "Add")
        } else {
            OpName::new("IE", "Multiply")
        };
        if layer.inputs.len() != 2 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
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
    /// Sigmoid (IE.cpp:2666-2679).
    fn parse_unary(&mut self, layer: &'m OvLayer, name: OpName) -> Result<(), String> {
        if layer.inputs.len() != 1 {
            return Err(format!(
                "nGraph node '{}' has unsupported number of inputs '{}'",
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
        // wrapped) constant input; splat i64, normalized by the input rank.
        let axis_const = self.input_const(layer, 2).ok_or_else(|| {
            format!(
                "nGraph Gather node '{}' has non-constant axis",
                layer.friendly_name
            )
        })?;
        let mut values = self.const_i64_vec(axis_const)?;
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
            let shape_const = self.input_const(layer, 1).ok_or_else(|| {
                format!(
                    "nGraph Reshape node '{}' has non-constant shape",
                    layer.friendly_name
                )
            })?;
            let shape_vec = self.const_i64_vec(shape_const)?;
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
        match import_network(&model, &ImportNetworkConfig::default()) {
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
        let err = match import_network(&model, &ImportNetworkConfig::default()) {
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
}
