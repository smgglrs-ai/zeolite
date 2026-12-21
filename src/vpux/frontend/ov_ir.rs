//! The OV IR reader (wave 2): `.xml` + `.bin` → the `OvModel`, mirroring the
//! reference's own reader semantics.
//!
//! The reference chain is:
//! 1. `npu_compiler/src/vpux_compiler/src/frontend/xml_deserializer.cpp:76-169`
//!    (`deserializeIrModelBase`) — splits the vcl-marshalled model stream into
//!    the xml text + the weights tensor (the `.bin`), then
//! 2. `ov::Core::read_model` → `ov::util::XmlDeserializer::on_attribute("net",
//!    model)` (ov-src `src/core/xml_util/src/xml_deserialize_util.cpp:930-1089`)
//!    — the layers/edges walk, the DFS topological order, node construction
//!    from the opsets, weights-provider constant buffers and rt_info.
//!
//! This module transcribes step 2's observable semantics (the parts the IE
//! import consumes): generic layer params (`parse_generic_params`,
//! xml_deserialize_util.cpp:1145-1202), the type-name translation
//! (xml_deserialize_util.cpp:1206-1216), the edge map + DFS order
//! (xml_deserialize_util.cpp:944-1065), the meta-data read
//! (xml_deserialize_util.cpp:1091-1111) and the constant weights access
//! (`set_constant_num_buffer` — npu_compiler xml_deserializer.cpp:297-319 +
//! xml_deserialize_util.cpp:429-438: a Const's buffer is the `.bin` bytes at
//! `[offset, offset+size)`).
//!
//! What is NOT mirrored (recorded, honest): OV-core's per-op
//! `visit_attributes` + `constructor_validate_and_infer_types` re-inference —
//! the `<data>` attributes are carried verbatim (the IE importers read the
//! same fields), and node output shapes/precisions are taken from the
//! serialized `<output><port>` dims (for a static graph these are exactly the
//! evaluated shapes the serializer wrote). Dynamic-shape re-inference (the
//! DeepSeek rejection path) is a recorded gap — see docs/vpux-frontend.md.

use super::xml::{parse_document, XmlNode};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// `ov::element::Type_t` — the subset the corpus uses, plus the dynamic
/// sentinel (ov-src `src/core/include/openvino/core/type/element_type.hpp`;
/// string spellings as in the IR `<data element_type=...>` and the port
/// `precision` attribute).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemType {
    Dynamic,
    Boolean,
    Bf16,
    F16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    F4E2M1,
    I4,
    I8,
    I16,
    I32,
    I64,
    U4,
    U8,
    U16,
    U32,
    U64,
    Nf4,
    String,
}

impl ElemType {
    /// `<data element_type="f16">` spellings (element_type_traits).
    pub fn from_data_str(s: &str) -> Option<ElemType> {
        Some(match s {
            "dynamic" => ElemType::Dynamic,
            "boolean" => ElemType::Boolean,
            "bf16" => ElemType::Bf16,
            "f16" => ElemType::F16,
            "f32" => ElemType::F32,
            "f64" => ElemType::F64,
            "f8e4m3" => ElemType::F8E4M3,
            "f8e5m2" => ElemType::F8E5M2,
            "f4e2m1" => ElemType::F4E2M1,
            "nf4" => ElemType::Nf4,
            "i4" => ElemType::I4,
            "i8" => ElemType::I8,
            "i16" => ElemType::I16,
            "i32" => ElemType::I32,
            "i64" => ElemType::I64,
            "u4" => ElemType::U4,
            "u8" => ElemType::U8,
            "u16" => ElemType::U16,
            "u32" => ElemType::U32,
            "u64" => ElemType::U64,
            "string" => ElemType::String,
            _ => return None,
        })
    }

    /// `<port precision="FP16">` spellings (the IR writer's uppercase forms,
    /// serialize.cpp `get_precision`).
    pub fn from_port_str(s: &str) -> Option<ElemType> {
        Some(match s {
            "UNSPECIFIED" | "DYNAMIC" => ElemType::Dynamic,
            "BOOLEAN" | "BOOL" => ElemType::Boolean,
            "BF16" => ElemType::Bf16,
            "FP16" => ElemType::F16,
            "FP32" => ElemType::F32,
            "FP64" => ElemType::F64,
            "F8E4M3" => ElemType::F8E4M3,
            "F8E5M2" => ElemType::F8E5M2,
            "F4E2M1" => ElemType::F4E2M1,
            "NF4" => ElemType::Nf4,
            "I4" => ElemType::I4,
            "I8" => ElemType::I8,
            "I16" => ElemType::I16,
            "I32" => ElemType::I32,
            "I64" => ElemType::I64,
            "U4" => ElemType::U4,
            "U8" => ElemType::U8,
            "U16" => ElemType::U16,
            "U32" => ElemType::U32,
            "U64" => ElemType::U64,
            _ => return None,
        })
    }

    /// `ov::element::Type::bitwidth()` — the IE Constant importer's buffer
    /// size check divides by this (IE.cpp getElemTypeSize path).
    pub fn bit_width(self) -> u32 {
        match self {
            ElemType::Dynamic | ElemType::String => 0,
            ElemType::Boolean => 1,
            ElemType::Bf16 | ElemType::F16 | ElemType::F8E4M3 | ElemType::F8E5M2 => 16,
            ElemType::F4E2M1 | ElemType::I4 | ElemType::U4 | ElemType::Nf4 => 4,
            ElemType::I8 | ElemType::U8 => 8,
            ElemType::I16 | ElemType::U16 => 16,
            ElemType::I32 | ElemType::U32 | ElemType::F32 => 32,
            ElemType::I64 | ElemType::U64 | ElemType::F64 => 64,
        }
    }

    /// The blob-side `OVNodeType` wire value (metadata_primitives.hpp) — the
    /// NETDESC ground-truth comparison in the frontend gate.
    pub fn ov_node_type(self) -> u32 {
        match self {
            ElemType::Dynamic => 1,
            ElemType::Boolean => 2,
            ElemType::Bf16 => 3,
            ElemType::F16 => 4,
            ElemType::F32 => 5,
            ElemType::F64 => 6,
            ElemType::I4 => 7,
            ElemType::I8 => 8,
            ElemType::I16 => 9,
            ElemType::I32 => 10,
            ElemType::I64 => 11,
            ElemType::U8 => 12,
            ElemType::U16 => 13,
            ElemType::U32 => 14,
            ElemType::U64 => 15,
            _ => 0, // not representable in OVNodeType
        }
    }
}

/// `ov::Dimension`: static, or dynamic (`-1` in the IR xml dims; the reader
/// rejects values < -1 — xml_deserialize_util.cpp:1154-1164).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Static(i64),
    Dynamic,
}

impl Dim {
    fn parse(text: &str) -> Result<Dim, String> {
        let v: i64 = text
            .trim()
            .parse()
            .map_err(|_| format!("dimension ({text}) must be an integer"))?;
        if v < -1 {
            // xml_deserialize_util.cpp:1157-1164
            return Err(format!("dimension ({text}) must be greater or equal to -1"));
        }
        if v == -1 {
            Ok(Dim::Dynamic)
        } else {
            Ok(Dim::Static(v))
        }
    }
}

/// `GenericLayerParams::LayerPortData` (xml_deserialize_util.cpp:160-170).
#[derive(Clone, Debug)]
pub struct PortData {
    pub port_id: usize,
    pub dims: Vec<Dim>,
    /// None on input ports (no precision in the IR; the producing output
    /// port carries it) — xml_deserialize_util.cpp:1168-1173.
    pub precision: Option<ElemType>,
    /// `names` attribute (comma-separated tensor names, deserialize_tensor_
    /// names) — None when absent.
    pub names: Option<Vec<String>>,
}

/// A Const layer's `<data>` declaration: the weights-provider window
/// (npu_compiler xml_deserializer.cpp:297-319), or — for a Constant
/// synthesized by the nGraph pass pipeline (the ConstantFolding reprise,
/// `frontend/ngraph_passes.rs`) — a window into the model's OWNED buffer
/// (`OvModel::owned_weights`).
#[derive(Clone, Debug)]
pub struct ConstDecl {
    pub element_type: ElemType,
    pub shape: Vec<i64>,
    pub offset: u64,
    pub size: u64,
    /// True when `offset`/`size` index `OvModel::owned_weights` (a
    /// pass-synthesized Constant) instead of the serialized `.bin`.
    pub owned: bool,
}

/// One parsed layer — the `GenericLayerParams` (xml_deserialize_util.cpp:
/// 158-186) plus the resolved inputs and the raw `<data>` attributes.
#[derive(Clone, Debug)]
pub struct OvLayer {
    pub layer_id: usize,
    pub version: String,
    /// AFTER translate_type_name (Const→Constant etc.,
    /// xml_deserialize_util.cpp:1206-1216) — this is `get_type_name()`.
    pub type_name: String,
    pub friendly_name: String,
    pub input_ports: Vec<PortData>,
    pub output_ports: Vec<PortData>,
    /// `<data>` attributes in document order (the OV op's visit_attributes
    /// reads them by name; order preserved for the custom-op attr path).
    pub data: Vec<(String, String)>,
    /// The Result layer's `output_names` xml attr
    /// (xml_deserialize_util.cpp:1413-1419: a Result's output tensor
    /// takes these names; when the attr is absent the input tensor's
    /// names are inherited). None on non-Result layers / absent attrs.
    pub output_names: Option<Vec<String>>,
    /// The `.bin` window when this is a Constant.
    pub const_decl: Option<ConstDecl>,
    /// Per-layer rt_info attribute NAMES (xml_deserialize_util.cpp's
    /// rt_info deserialization — the nGraph pass pipeline reads marks
    /// back, e.g. the `decompression` flag the compressed export set on
    /// the bf16 bias Converts, consumed by `ov::pass::
    /// KeepConstAndDecompression` IE.cpp:6300). Values are not needed by
    /// any consumer today (only presence checks) — recorded honestly.
    pub rt_info: Vec<String>,
    /// Producer per real input port: (ordered-op index, output port id
    /// resolved to the producer's port ordinal). Built during the ordered
    /// creation pass (xml_deserialize_util.cpp:1014-1030).
    pub inputs: Vec<Option<(usize, usize)>>,
}

impl OvLayer {
    pub fn data_attr(&self, name: &str) -> Option<&str> {
        self.data
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    #[allow(dead_code)]
    fn real_input_port_id(&self, id: usize) -> Option<usize> {
        // xml_deserialize_util.cpp:175-183
        self.input_ports
            .iter()
            .position(|p| p.port_id == id)
            .or(Some(usize::MAX))
            .filter(|&i| i != usize::MAX)
    }
}

/// The read model: layers in the ov::Model topological order the frontend's
/// `get_ordered_ops()` iterates (IE.cpp:883), parameters and results vectors
/// (`get_parameters()` / `get_results()`), rt_info map, and the weights.
pub struct OvModel<'a> {
    pub name: String,
    /// model rt_info string entries (read_meta_data,
    /// xml_deserialize_util.cpp:1091-1111).
    pub rt_info: BTreeMap<String, String>,
    /// Layers in the `get_ordered_ops()` order (model.cpp:283-320 — the
    /// second topological sort with roots [results, sinks, parameters];
    /// see the sort at the end of `parse`): the order IE.cpp:895-911
    /// iterates and every ov::pass walks.
    pub layers: Vec<OvLayer>,
    /// Indices into `layers` of the Parameter ops, get_parameters()
    /// order (the xml order).
    pub parameter_idxs: Vec<usize>,
    /// Indices into `layers` of the Result ops, get_results() order
    /// (the xml output order).
    pub result_idxs: Vec<usize>,
    /// Indices into `layers` of the sink (Assign) ops.
    pub sink_idxs: Vec<usize>,
    /// The `.bin` bytes (the weights tensor, xml_deserializer.cpp:157-160).
    pub weights: &'a [u8],
    /// Constants synthesized by the nGraph pass pipeline (folded values,
    /// TransposeToReshape/VSplit pattern constants) live here; their
    /// `ConstDecl::owned` windows index this buffer. Empty on a plain
    /// read_model.
    pub owned_weights: Vec<u8>,
}

impl<'a> OvModel<'a> {
    /// The Constant buffer: `set_constant_num_buffer`
    /// (npu_compiler xml_deserializer.cpp:297-319 — the weights provider
    /// hands out the `.bin` window `[offset, offset+size)`).
    pub fn const_bytes<'s>(&'s self, decl: &ConstDecl) -> Result<&'s [u8], String> {
        let (buf, what) = if decl.owned {
            (&self.owned_weights[..], "the pass-synthesized buffer")
        } else {
            (self.weights, "the weights buffer")
        };
        let end = decl
            .offset
            .checked_add(decl.size)
            .ok_or_else(|| "constant offset+size overflow".to_string())?;
        if end > buf.len() as u64 {
            return Err(format!(
                "constant window [{}, {}) outside {what} ({} bytes)",
                decl.offset,
                end,
                buf.len()
            ));
        }
        Ok(&buf[decl.offset as usize..end as usize])
    }
}

/// `deserializeIrModelBase` (npu_compiler xml_deserializer.cpp:76-169): split
/// the vcl-marshalled model stream into (xml, bin). The layout is pinned by
/// [`super::marshal_ov_ir`]. Bounds/validation mirrors the reference's
/// `isInRange` checks (xml_deserializer.cpp:33-36, 88-148).
pub fn deserialize_ir_model_base<'a>(
    serialized_model: &'a [u8],
    current_api_version: (u16, u16),
) -> Result<(&'a [u8], &'a [u8]), String> {
    if serialized_model.len() < 4 {
        // "The IR is too small to contain the API version!"
        return Err(format!(
            "The IR is too small to contain the API version! Buffer size: {}",
            serialized_model.len()
        ));
    }
    let api_major = u16::from_le_bytes([serialized_model[0], serialized_model[1]]);
    let api_minor = u16::from_le_bytes([serialized_model[2], serialized_model[3]]);
    if (api_major, api_minor) != current_api_version {
        // xml_deserializer.cpp:93-96
        return Err(format!(
            "Unsupported IR API version! Val: {api_major}.{api_minor}"
        ));
    }
    let mut offset = 4usize;
    if serialized_model.len() < offset + 4 {
        return Err("The IR is too small to contain the elements number!".into());
    }
    let num_elements = u32::from_le_bytes(serialized_model[offset..offset + 4].try_into().unwrap());
    // MAX_NUMBER_OF_ELEMENTS = 10 (xml_deserializer.cpp:29)
    if num_elements >= 10 {
        return Err("Bad elements number in IR!".into());
    }
    offset += 4;
    if serialized_model.len() < offset + 8 {
        return Err("The IR is too small to contain the buffer size!".into());
    }
    let buffer_size = u64::from_le_bytes(serialized_model[offset..offset + 8].try_into().unwrap());
    if buffer_size == 0 {
        return Err("Bad buffer size in IR!".into());
    }
    offset += 8;
    let buffer_offset = offset;
    let buffer_end = buffer_offset
        .checked_add(buffer_size as usize)
        .ok_or_else(|| "The XML buffer does not fit in the IR!".to_string())?;
    if buffer_end > serialized_model.len() {
        // xml_deserializer.cpp:123-128
        return Err(format!(
            "The XML buffer does not fit in the IR! Buffer size: {}, bufferOffset: {}, declared bufferSize: {}",
            serialized_model.len(),
            buffer_offset,
            buffer_size
        ));
    }
    let xml = &serialized_model[buffer_offset..buffer_end];
    offset = buffer_end;
    if serialized_model.len() < offset + 8 {
        return Err("The IR is too small to contain the weights size!".into());
    }
    let weights_size = u64::from_le_bytes(serialized_model[offset..offset + 8].try_into().unwrap());
    offset += 8;
    let weights_offset = offset;
    let weights_end = weights_offset
        .checked_add(weights_size as usize)
        .ok_or_else(|| "The weights buffer does not fit in the IR!".to_string())?;
    if weights_end > serialized_model.len() {
        return Err(format!(
            "The weights buffer does not fit in the IR! Buffer size: {}, weightsOffset: {}, declared weightsSize: {}",
            serialized_model.len(),
            weights_offset,
            weights_size
        ));
    }
    Ok((xml, &serialized_model[weights_offset..weights_end]))
}

/// `translate_type_name` (xml_deserialize_util.cpp:1206-1216).
fn translate_type_name(name: &str) -> &str {
    match name {
        "Const" => "Constant",
        "PReLU" => "PRelu",
        "ReLU" => "Relu",
        "SoftMax" => "Softmax",
        _ => name,
    }
}

/// `parse_generic_params` (xml_deserialize_util.cpp:1145-1202).
fn parse_port(parent: &XmlNode, input: bool) -> Result<PortData, String> {
    let port_id: usize = parent
        .attr("id")
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| "port without id".to_string())?;
    let mut dims = Vec::new();
    for dim in parent.children_named("dim") {
        dims.push(Dim::parse(&dim.text)?);
    }
    let precision = if input {
        None
    } else {
        let pre_str = parent.attr("precision").unwrap_or("UNSPECIFIED");
        Some(
            ElemType::from_port_str(pre_str)
                .ok_or_else(|| format!("unknown port precision {pre_str}"))?,
        )
    };
    let names = parent.attr("names").map(|n| {
        // deserialize_tensor_names: comma-separated
        n.split(',').map(|s| s.to_string()).collect()
    });
    Ok(PortData {
        port_id,
        dims,
        precision,
        names,
    })
}

#[derive(Clone)]
struct Edge {
    from_layer_id: usize,
    from_port_id: usize,
    to_port_id: usize,
}

/// `ov::Core::read_model(xml, bin)` → the OvModel: the XmlDeserializer
/// "net" walk (xml_deserialize_util.cpp:930-1089).
pub fn read_model<'a>(xml: &'a [u8], bin: &'a [u8]) -> Result<OvModel<'a>, String> {
    let root = parse_document(xml).map_err(|e| e.to_string())?;
    if root.name != "net" {
        return Err(format!("unexpected root element <{}>", root.name));
    }
    let net_name = root.str_attr_or("name", "").to_string();

    // xml_deserialize_util.cpp:944-965: read layers, collect outputs
    // (Result + Assign), seed the order with Parameters in xml order.
    struct RawLayer {
        xml: XmlNode,
        layer_id: usize,
        version: String,
        type_name: String,
        friendly_name: String,
        input_ports: Vec<PortData>,
        output_ports: Vec<PortData>,
    }
    let mut params: BTreeMap<usize, RawLayer> = BTreeMap::new();
    let mut outputs: Vec<usize> = Vec::new();
    let mut order: Vec<usize> = Vec::new();
    let mut dfs_used_nodes: BTreeSet<usize> = BTreeSet::new();
    let layers_node = root.child("layers").ok_or("missing <layers>")?;
    for node in layers_node.children_named("layer") {
        let layer_id: usize = node
            .attr("id")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| "layer without id".to_string())?;
        let version = node.attr("version").unwrap_or("").to_string();
        let raw_type = node.attr("type").ok_or("layer without type")?.to_string();
        let friendly_name = node.attr("name").ok_or("layer without name")?.to_string();
        let type_name = translate_type_name(&raw_type).to_string();
        let mut input_ports = Vec::new();
        let mut output_ports = Vec::new();
        if let Some(out_node) = node.child("output") {
            for p in out_node.children_named("port") {
                output_ports.push(parse_port(p, false)?);
            }
        }
        if let Some(inp_node) = node.child("input") {
            for p in inp_node.children_named("port") {
                input_ports.push(parse_port(p, true)?);
            }
        }
        if type_name == "Result" || type_name == "Assign" {
            outputs.push(layer_id);
        }
        if type_name == "Parameter" {
            // Save Parameters order according to order in XML
            // (xml_deserialize_util.cpp:958-964).
            dfs_used_nodes.insert(layer_id);
            order.push(layer_id);
        }
        params.insert(
            layer_id,
            RawLayer {
                xml: node.clone(),
                layer_id,
                version,
                type_name,
                friendly_name,
                input_ports,
                output_ports,
            },
        );
    }

    // xml_deserialize_util.cpp:967-974: edges keyed by to-layer.
    let mut edges: BTreeMap<usize, Vec<Edge>> = BTreeMap::new();
    if let Some(edges_node) = root.child("edges") {
        for ec in edges_node.children_named("edge") {
            let from_layer: usize = ec
                .attr("from-layer")
                .and_then(|v| v.parse().ok())
                .ok_or("edge without from-layer")?;
            let from_port: usize = ec
                .attr("from-port")
                .and_then(|v| v.parse().ok())
                .ok_or("edge without from-port")?;
            let to_layer: usize = ec
                .attr("to-layer")
                .and_then(|v| v.parse().ok())
                .ok_or("edge without to-layer")?;
            let to_port: usize = ec
                .attr("to-port")
                .and_then(|v| v.parse().ok())
                .ok_or("edge without to-port")?;
            edges.entry(to_layer).or_default().push(Edge {
                from_layer_id: from_layer,
                from_port_id: from_port,
                to_port_id: to_port,
            });
        }
    }
    // Parameters get an (empty) edge entry (xml_deserialize_util.cpp:963).
    for &p in &order {
        edges.entry(p).or_default();
    }

    // xml_deserialize_util.cpp:976-1001: iterative DFS from the outputs —
    // post-order emission into `order`.
    for &start_id in &outputs {
        let mut stack = vec![start_id];
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        while let Some(&id) = stack.last() {
            if dfs_used_nodes.contains(&id) {
                stack.pop();
                continue;
            }
            if visited.contains(&id) {
                dfs_used_nodes.insert(id);
                order.push(id);
                stack.pop();
                continue;
            }
            visited.insert(id);
            if let Some(es) = edges.get(&id) {
                for e in es.iter().rev() {
                    if !dfs_used_nodes.contains(&e.from_layer_id) {
                        stack.push(e.from_layer_id);
                    }
                }
            }
        }
    }

    // The ordered creation pass (xml_deserialize_util.cpp:1008-1065):
    // build the layer list with resolved inputs.
    let mut index_of: HashMap<usize, usize> = HashMap::new();
    let mut layers: Vec<OvLayer> = Vec::new();
    let mut parameter_idxs = Vec::new();
    let mut result_idxs = Vec::new();
    let mut sink_idxs = Vec::new();
    for &layer_id in &order {
        let raw = params
            .get(&layer_id)
            .ok_or_else(|| format!("Attempt to access node {layer_id} that not in graph."))?;
        let layer_edges = edges.get(&layer_id).cloned().unwrap_or_default();
        let mut inputs: Vec<Option<(usize, usize)>> = vec![None; layer_edges.len()];
        for e in &layer_edges {
            let from_idx = *index_of.get(&e.from_layer_id).ok_or_else(|| {
                format!(
                    "Attempt to access node {} that not in graph.",
                    e.from_layer_id
                )
            })?;
            let real_input_port_id = raw
                .input_ports
                .iter()
                .position(|p| p.port_id == e.to_port_id)
                .ok_or_else(|| {
                    format!(
                        "Can not find input port with id {} in layer {}",
                        e.to_port_id, raw.friendly_name
                    )
                })?;
            if real_input_port_id >= inputs.len() {
                return Err(format!(
                    "{} layer {} with id: {} is inconsistent!",
                    raw.type_name, raw.friendly_name, raw.layer_id
                ));
            }
            let from_raw = &params[&e.from_layer_id];
            let out_ordinal = from_raw
                .output_ports
                .iter()
                .position(|p| p.port_id == e.from_port_id)
                .ok_or_else(|| {
                    format!(
                        "Can not find output port with id {} in layer {}",
                        e.from_port_id, from_raw.friendly_name
                    )
                })?;
            inputs[real_input_port_id] = Some((from_idx, out_ordinal));
        }

        // Constant decl from the <data> window
        // (xml_deserialize_util.cpp:429-438 + npu_compiler
        // xml_deserializer.cpp:297-319).
        let const_decl = if raw.type_name == "Constant" {
            let dn = raw.xml.child("data").ok_or("Constant without <data>")?;
            let element_type = ElemType::from_data_str(dn.attr("element_type").unwrap_or(""))
                .ok_or_else(|| format!("unknown element_type in Constant {}", raw.friendly_name))?;
            let shape: Vec<i64> = dn
                .attr("shape")
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "bad Constant shape".to_string())?;
            let offset: u64 = dn.attr("offset").unwrap_or("0").parse().unwrap_or(0);
            let size: u64 = dn.attr("size").unwrap_or("0").parse().unwrap_or(0);
            Some(ConstDecl {
                element_type,
                shape,
                offset,
                size,
                owned: false,
            })
        } else {
            None
        };

        // <data> attributes in document order.
        let data: Vec<(String, String)> = raw
            .xml
            .child("data")
            .map(|dn| dn.attrs.iter().cloned().collect())
            .unwrap_or_default();

        // xml_deserialize_util.cpp:1411-1419 — the Result's
        // output_names layer attr (deserialize_tensor_names:
        // comma-separated).
        let output_names = if raw.type_name == "Result" {
            raw.xml
                .attr("output_names")
                .map(|n| n.split(',').map(|s| s.to_string()).collect::<Vec<_>>())
        } else {
            None
        };

        // Per-layer rt_info attribute names (presence checks only —
        // e.g. `decompression` on the bf16 bias Converts).
        let rt_info: Vec<String> = raw
            .xml
            .child("rt_info")
            .map(|rt| {
                rt.children_named("attribute")
                    .filter_map(|a| a.attr("name").map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let layer = OvLayer {
            layer_id: raw.layer_id,
            version: raw.version.clone(),
            type_name: raw.type_name.clone(),
            friendly_name: raw.friendly_name.clone(),
            input_ports: raw.input_ports.clone(),
            output_ports: raw.output_ports.clone(),
            data,
            output_names,
            const_decl,
            rt_info,
            inputs,
        };
        index_of.insert(layer_id, layers.len());
        if layer.type_name == "Parameter" {
            parameter_idxs.push(layers.len());
        }
        if layer.type_name == "Result" {
            result_idxs.push(layers.len());
        }
        if layer.type_name == "Assign" {
            sink_idxs.push(layers.len());
        }
        layers.push(layer);
    }

    // ov::Model::get_ordered_ops (model.cpp:283-320): the ordered-op
    // vector IE.cpp:895-911 iterates is NOT the xml_deserialize
    // creation order — it is a SECOND topological sort with the roots
    // pushed as [results (m_results order), sinks, parameters]
    // (model.cpp:297-305), so the LAST network result sits on top of
    // the traversal stack and its producer chain is emitted FIRST.
    // On the DeepSeek genai graph this is the layer-27 network-result
    // boundary order: past_key_values.27.value (the last result) hoists
    // the v_proj chain before k/q — the (j.49) layer-27 boundary
    // rotation, position-for-position the reference FA-entry order.
    // The sort itself is ov::topological_sort (graph_util.hpp:240-286):
    // an iterative stack DFS that re-scans the node's inputs (in
    // REVERSE input order) every time it is topped, emits a node only
    // when every input is done, and throws on a node topped more than
    // twice (the loop detector).
    {
        let n = layers.len();
        let mut stack: Vec<usize> = Vec::with_capacity(n);
        for &r in &result_idxs {
            stack.push(r);
        }
        for &s in &sink_idxs {
            stack.push(s);
        }
        for &p in &parameter_idxs {
            stack.push(p);
        }
        let mut done = vec![false; n];
        let mut visited = vec![0u8; n];
        let mut order: Vec<usize> = Vec::with_capacity(n);
        while let Some(&node) = stack.last() {
            if !done[node] {
                visited[node] += 1;
                if visited[node] > 2 {
                    // graph_util.hpp:256-262 — a node topped more than
                    // twice before completion is a loop
                    return Err(format!(
                        "Loop detected during topological sort starting from '{}' node.",
                        layers[node].friendly_name
                    ));
                }
                let mut can_add = true;
                let arg_count = layers[node].inputs.len();
                for i in 0..arg_count {
                    // graph_util.hpp:266-272 — inputs scanned in reverse
                    let dep = layers[node].inputs[arg_count - i - 1];
                    if let Some((from, _)) = dep {
                        if !done[from] {
                            can_add = false;
                            stack.push(from);
                        }
                    }
                }
                // control dependencies (graph_util.hpp:273-278): a
                // deserialized model carries none
                if can_add {
                    order.push(node);
                    done[node] = true;
                    stack.pop();
                }
            } else {
                stack.pop();
            }
        }
        debug_assert_eq!(order.len(), n, "get_ordered_ops left nodes unemitted");

        // Permute the layer list into the ordered-op order; the
        // producer indices in `inputs` and the parameter/result/sink
        // index lists remap through the same permutation (their LIST
        // order — get_parameters()/get_results() order — is preserved:
        // only the values move).
        let mut pos_of = vec![0usize; n];
        for (new_pos, &old) in order.iter().enumerate() {
            pos_of[old] = new_pos;
        }
        layers = order.iter().map(|&old| layers[old].clone()).collect();
        for l in layers.iter_mut() {
            for inp in l.inputs.iter_mut() {
                if let Some((from, port)) = inp {
                    *inp = Some((pos_of[*from], *port));
                }
            }
        }
        for idxs in [&mut parameter_idxs, &mut result_idxs, &mut sink_idxs] {
            for idx in idxs.iter_mut() {
                *idx = pos_of[*idx];
            }
        }
    }

    // read_meta_data (xml_deserialize_util.cpp:1077-1086 + 1091-1111).
    let mut rt_info = BTreeMap::new();
    if let Some(meta) = root.child("rt_info") {
        for child in &meta.children {
            if child.children.is_empty() && child.text.trim().is_empty() {
                continue;
            }
            let node_name = child
                .attr("name")
                .map(|s| s.to_string())
                .unwrap_or_else(|| child.name.clone());
            if let Some(v) = child.attr("value") {
                rt_info.insert(node_name, v.to_string());
            }
        }
    }

    Ok(OvModel {
        name: net_name,
        rt_info,
        layers,
        parameter_idxs,
        result_idxs,
        sink_idxs,
        weights: bin,
        owned_weights: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const M4_XML: &[u8] = br#"<?xml version="1.0"?>
<net name="Model0" version="11">
	<layers>
		<layer id="0" name="input" type="Parameter" version="opset1">
			<data shape="4,128" element_type="f16" />
			<output>
				<port id="0" precision="FP16">
					<dim>4</dim>
					<dim>128</dim>
				</port>
			</output>
		</layer>
		<layer id="1" name="Constant_2" type="Const" version="opset1">
			<data element_type="f16" shape="128, 8" offset="0" size="2048" />
			<output>
				<port id="0" precision="FP16">
					<dim>128</dim>
					<dim>8</dim>
				</port>
			</output>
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
			<output>
				<port id="2" precision="FP16">
					<dim>4</dim>
					<dim>8</dim>
				</port>
			</output>
		</layer>
		<layer id="3" name="output" type="Result" version="opset1">
			<input>
				<port id="0" precision="FP16">
					<dim>4</dim>
					<dim>8</dim>
				</port>
			</input>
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
    fn reads_m4_shape() {
        let bin = [0xABu8; 2048];
        let m = read_model(M4_XML, &bin).unwrap();
        assert_eq!(m.name, "Model0");
        assert_eq!(m.layers.len(), 4);
        // DFS order: Parameter(0) first, then Result-driven post-order:
        // Constant(1), MatMul(2), Result(3).
        let order: Vec<&str> = m.layers.iter().map(|l| l.type_name.as_str()).collect();
        assert_eq!(order, vec!["Parameter", "Constant", "MatMul", "Result"]);
        assert_eq!(m.parameter_idxs, vec![0]);
        assert_eq!(m.result_idxs, vec![3]);
        // MatMul inputs: (Constant idx 1, out 0), (Parameter idx 0, out 0)
        // — input port 0 comes from layer 0, port 1 from layer 1.
        let mm = &m.layers[2];
        assert_eq!(mm.inputs[0], Some((0, 0)));
        assert_eq!(mm.inputs[1], Some((1, 0)));
        // Const decl + positional weights window
        let decl = m.layers[1].const_decl.as_ref().unwrap();
        assert_eq!(decl.shape, vec![128, 8]);
        assert_eq!(m.const_bytes(decl).unwrap().len(), 2048);
        assert_eq!(m.const_bytes(decl).unwrap()[0], 0xAB);
        // translate_type_name applied
        assert_eq!(m.layers[1].type_name, "Constant");
        // data attrs preserved in order
        assert_eq!(m.layers[2].data_attr("transpose_a"), Some("false"));
    }

    #[test]
    fn vcl_stream_split() {
        use super::super::marshal_ov_ir;
        let ir = marshal_ov_ir((8, 5), M4_XML, b"BIN");
        let (xml, bin) = deserialize_ir_model_base(&ir, (8, 5)).unwrap();
        assert_eq!(xml, M4_XML);
        assert_eq!(bin, b"BIN");
        // version mismatch is the reference's exact error
        let err = deserialize_ir_model_base(&ir, (8, 4)).unwrap_err();
        assert_eq!(err, "Unsupported IR API version! Val: 8.5");
    }
}
