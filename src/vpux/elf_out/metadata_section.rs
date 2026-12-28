//! The MetadataSection emitter — VPUASM::NetworkMetadataOp::serialize
//! (VPUASM/ops/network_metadata.cpp:14-24) over
//! `elf::MetadataSerialization::serialize` (serial_metadata.hpp:13-28 +
//! serial_struct_base.hpp: the SerialDescriptor chain) and
//! `ELFNPU37XX::constructMetadata` (ELFNPU37XX/metadata.cpp:379-530),
//! corpus-scoped 1:1.
//!
//! THE FORMAT (vpux_headers/metadata.hpp + metadata_primitives.hpp,
//! byte-proven against the golden rope's 39056-B section): ten serial
//! elements, each `[SerialDescriptor(32 B: dataOffset, nextDescOffset,
//! elementCount, elementSize)] [element data...]`, the descriptors
//! 8-aligned, the buffer sized `sum(alignUp(32 + count*elemSize, 8))`:
//! 1. Identification (512 B: ArchName + BlobName, 256-B char arrays)
//! 2. ResourceRequirements (12 B)
//! 3. mNetInputs (TensorRef[384] per input)
//! 4. mNetOutputs
//! 5. mInTensorDescriptors
//! 6. mOutTensorDescriptors
//! 7. mProfilingOutputs (0 on the corpus)
//! 8. mPreprocessingInfo (0)
//! 9. mOVParameters (OVNode[8784] per input)
//! 10. mOVResults
//!
//! TensorRef (metadata_primitives.hpp:124-152): strides[9] u64 (BITS,
//! elem size first), dimensions[8] u32, name[256], order u64 (the
//! nibble-packed DimsOrder code), data_type DType, dimensions_size,
//! strides_size, flags, pad.
//! OVNode (:180-204): tensor_names[32][256], shape[8] u64,
//! friendly_name[256], input_name[256], type OVNodeType, shape_size,
//! tensor_names_count, pad.
//!
//! The corpus inputs to the emitter: the IeModule's DataInfos (the
//! net::DataInfoOp content our substrate drops at to_substrate — the
//! emitter re-attaches them: primary_name/friendly_name/input_name/
//! tensor_names/user_type), the platform string, and the resource
//! requirements.

use crate::vpux::frontend::ir_ext::{DataInfo, TensorType};
use crate::vpux::frontend::ov_ir::ElemType;

/// copy_str (metadata.cpp:25-31): truncate at MAX_STRING_LEN (256),
/// NUL-terminate.
fn copy_str(dst: &mut [u8], src: &str) {
    let n = src.len().min(255);
    dst[..n].copy_from_slice(&src.as_bytes()[..n]);
    dst[n] = 0;
}

/// The DType enum values the corpus types map to (createDType,
/// metadata.cpp:35-89).
fn dtype_of_user(elem: &ElemType) -> u32 {
    use crate::vpux::frontend::ov_ir::ElemType::*;
    match elem {
        F64 => 1,
        F32 => 2,
        F16 => 3,
        Bf16 => 19,
        I64 => 9,
        I32 => 10,
        I16 => 11,
        I8 => 12,
        U64 => 5,
        U32 => 6,
        U16 => 7,
        U8 => 8,
        _ => 0,
    }
}

/// The OVNodeType values (createOVNodeType, metadata.cpp:196-231).
#[allow(non_snake_case)]
fn ovNodeType(elem: &ElemType) -> u32 {
    use crate::vpux::frontend::ov_ir::ElemType::*;
    match elem {
        F64 => 5,
        F32 => 5,
        F16 => 4,
        Bf16 => 3,
        I64 => 11,
        I32 => 10,
        I16 => 9,
        I8 => 8,
        U64 => 17,
        U32 => 16,
        U16 => 15,
        U8 => 14,
        _ => 0,
    }
}

/// createTensorRef (metadata.cpp:91-130) — the corpus surface: the
/// name, the dims (the shape — the BoundedTensorType arm has no
/// dynamic corpus form), the strides (the elem size + the compact
/// mem strides, in BITS), the dimsOrder code, the DType.
fn tensor_ref(name: &str, user_type: &TensorType, flags: u8) -> Vec<u8> {
    let mut b = vec![0u8; 384];
    copy_str(&mut b[104..360], name);
    // dimensions (+72): the shape
    let shape = &user_type.shape;
    for (i, &d) in shape.iter().enumerate().take(8) {
        b[72 + 4 * i..76 + 4 * i].copy_from_slice(&(d as u32).to_le_bytes());
    }
    let dims_size = shape.len().min(8) as u32;
    // strides (+0): the elem type size in bits first, then the compact
    // mem strides in bits (major-to-min: dims[i+1..].product * elem)
    // temp = [elemSize] ++ getStrides() (metadata.cpp:117-122): the
    // elem size FIRST, then the compact mem strides — rank+1 values
    // written, while strides_size = the RANK (getStrides().size(), the
    // golden's own quirk: the array carries one more entry than the
    // size declares)
    let elem_bits = user_type.elem.bit_width() as u64;
    b[0..8].copy_from_slice(&elem_bits.to_le_bytes());
    for i in 1..=shape.len().min(8) {
        let s: u64 = shape
            .get(i..)
            .map(|rest| rest.iter().map(|&d| d as u64).product::<u64>())
            .unwrap_or(1)
            * elem_bits;
        b[8 * i..8 * i + 8].copy_from_slice(&s.to_le_bytes());
    }
    let strides_size = shape.len().min(9) as u32;
    // order (+360): the dimsOrder code — the identity for the corpus
    // (from_num_dims nibble packing, dims_order.cpp:29-75)
    let rank = shape.len();
    let mut code = 0u64;
    for i in 0..rank {
        code |= ((i + 1) as u64) << (4 * (rank - 1 - i));
    }
    b[360..368].copy_from_slice(&code.to_le_bytes());
    // data_type (+368)
    b[368..372].copy_from_slice(&dtype_of_user(&user_type.elem).to_le_bytes());
    // dimensions_size (+372), strides_size (+376)
    b[372..376].copy_from_slice(&dims_size.to_le_bytes());
    b[376..380].copy_from_slice(&strides_size.to_le_bytes());
    // flags (+380)
    b[380] = flags;
    b
}

/// createOVNodes + setOVNodeType/Names/Shape (metadata.cpp:206-285).
fn ov_node(info: &DataInfo) -> Vec<u8> {
    let mut b = vec![0u8; 8784];
    // tensor_names[32] at +0..8192 (sorted, capped at 32)
    let n_names = info.tensor_names.len().min(32);
    for (i, t) in info.tensor_names.iter().take(32).enumerate() {
        copy_str(&mut b[256 * i..256 * (i + 1)], t);
    }
    // shape at +8192 (the originalShape when set, else the user shape)
    let shape = info
        .original_shape
        .as_ref()
        .map(|t| t.shape.clone())
        .unwrap_or_else(|| info.user_type.shape.clone());
    for (i, &d) in shape.iter().enumerate().take(8) {
        let v = if d >= 0 {
            d as u64
        } else {
            u64::MAX // mlir::ShapedType::isDynamic
        };
        b[8192 + 8 * i..8200 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    // friendly_name at +8256, input_name at +8512 — each falls back to
    // the primary name when unset (metadata.cpp:214-223)
    copy_str(
        &mut b[8256..8512],
        info.friendly_name.as_deref().unwrap_or(&info.primary_name),
    );
    copy_str(
        &mut b[8512..8768],
        info.input_name.as_deref().unwrap_or(&info.primary_name),
    );
    // type at +8768, shape_size at +8772, tensor_names_count at +8776
    b[8768..8772].copy_from_slice(&ovNodeType(&info.user_type.elem).to_le_bytes());
    b[8772..8776].copy_from_slice(&(shape.len() as u32).to_le_bytes());
    b[8776..8780].copy_from_slice(&(n_names as u32).to_le_bytes());
    b
}

/// The emitter's input: everything constructMetadata reads.
pub struct NetworkMetadataInput<'a> {
    /// stringifyPlatform(module) — "NPU4000" for the 40XX target.
    pub arch_name: &'a str,
    /// module.getName() — the OV IR net name ("Model0").
    pub blob_name: &'a str,
    pub inputs: &'a [DataInfo],
    pub outputs: &'a [DataInfo],
    /// setResourceRequirement (VPUASM/utils.cpp:136-141):
    /// nn_barriers_ = getNumAvailableBarriers, nn_slice_count_ =
    /// getNumTilesUsed, nn_slice_length_ = the available CMX bytes
    /// (0x17FC00 - 0x18000 = 0x167C00 on the golden corpus).
    pub nn_barriers: u8,
    pub nn_slice_count: u8,
    pub nn_slice_length: u32,
}

/// SerialStructBase::serialize (serial_struct_base.hpp:130-160) over
/// the ten SerialMetadata elements: the descriptor chain with the
/// 8-aligned descriptors; each element appends count x elemSize bytes.
fn serialize_elements(elements: &[(u64, u64, Vec<u8>)]) -> Vec<u8> {
    // (elementCount, elementSize, the raw data) — SerialElement vs
    // SerialElementVector: the vectors carry count = the ITEM count and
    // elementSize = the ITEM size (the golden: mNetInputs count=3
    // esize=384), the scalars count=1 esize=sizeof.
    // calculateBufferSize (:117-126): alignUp(32 + size, 8) per element
    let total: usize = elements
        .iter()
        .map(|&(_, _, ref d)| (32 + d.len() + 7) & !7)
        .sum();
    let mut buf = vec![0u8; total];
    let mut off = 0usize;
    let mut prev_desc: Option<usize> = None;
    for &(count, esize, ref e) in elements {
        // getNextBufferSlice(32, alignof(SerialDescriptor)=8)
        off = (off + 7) & !7;
        let desc_at = off;
        off += 32;
        let data_at = off;
        // serializeElement (:141-159): mDataOffset is only assigned
        // when the element has items (the count>0 branch) — the empty
        // elements' descriptors carry the zero-initialized value
        let data_off = if count > 0 { data_at as u64 } else { 0 };
        buf[desc_at..desc_at + 8].copy_from_slice(&data_off.to_le_bytes());
        if let Some(p) = prev_desc {
            buf[p + 8..p + 16].copy_from_slice(&(desc_at as u64).to_le_bytes());
        }
        buf[desc_at + 16..desc_at + 24].copy_from_slice(&count.to_le_bytes());
        buf[desc_at + 24..desc_at + 32].copy_from_slice(&esize.to_le_bytes());
        buf[data_at..data_at + e.len()].copy_from_slice(e);
        off += e.len();
        prev_desc = Some(desc_at);
    }
    buf
}

/// The MetadataSection payload (the 39056-B rope form).
pub fn emit_network_metadata(input: &NetworkMetadataInput) -> Vec<u8> {
    // Identification (512 B)
    let mut ident = vec![0u8; 512];
    copy_str(&mut ident[..256], input.arch_name);
    copy_str(&mut ident[256..512], input.blob_name);
    // ResourceRequirements (12 B): nn_slice_length_ u32, pad[6],
    // nn_slice_count_ u8, nn_barriers_ u8
    let mut rr = vec![0u8; 12];
    rr[0..4].copy_from_slice(&u32::to_le_bytes(input.nn_slice_length));
    rr[10] = input.nn_slice_count;
    rr[11] = input.nn_barriers;
    // the TensorRefs: netInputs/outputs AND the in/out descriptors —
    // on the corpus (static shapes, no declared-input divergence) all
    // four vectors carry the same per-io content
    let in_refs: Vec<Vec<u8>> = input
        .inputs
        .iter()
        .map(|d| tensor_ref(&d.primary_name, &d.user_type, 0))
        .collect();
    let out_refs: Vec<Vec<u8>> = input
        .outputs
        .iter()
        .map(|d| tensor_ref(&d.primary_name, &d.user_type, 0))
        .collect();
    // the OVNodes (the state/shape/init-weights skip prefixes have no
    // corpus form)
    let in_nodes: Vec<Vec<u8>> = input.inputs.iter().map(ov_node).collect();
    let out_nodes: Vec<Vec<u8>> = input.outputs.iter().map(ov_node).collect();

    let mut elements: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(10);
    elements.push((1, 512, ident));
    elements.push((1, 12, rr));
    // the vectors: count = the item count, elementSize = the item size
    elements.push((in_refs.len() as u64, 384, in_refs.concat()));
    elements.push((out_refs.len() as u64, 384, out_refs.concat()));
    elements.push((in_refs.len() as u64, 384, in_refs.concat()));
    elements.push((out_refs.len() as u64, 384, out_refs.concat()));
    elements.push((0, 0, Vec::new())); // mProfilingOutputs
    elements.push((0, 0, Vec::new())); // mPreprocessingInfo
    elements.push((in_nodes.len() as u64, 8784, in_nodes.concat()));
    elements.push((out_nodes.len() as u64, 8784, out_nodes.concat()));
    serialize_elements(&elements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::frontend::ir_ext::{DataInfo, TensorType};
    use crate::vpux::frontend::ov_ir::ElemType;

    fn f16(shape: Vec<i64>) -> TensorType {
        TensorType::new(shape, ElemType::F16)
    }

    fn rope_input() -> (Vec<DataInfo>, Vec<DataInfo>) {
        let mk = |name: &str, n: i64, friendly: Option<String>| DataInfo {
            primary_name: name.to_string(),
            loc_name: name.to_string(),
            user_type: f16(vec![1, 1, 1, n]),
            original_shape: None,
            friendly_name: friendly,
            input_name: None,
            tensor_names: vec![],
        };
        (
            vec![
                mk("input", 256, None),
                mk("cos", 128, None),
                mk("sin", 128, None),
            ],
            vec![mk("rope", 256, Some("output".to_string()))],
        )
    }

    /// THE METADATA GATE (golden-pinned): the rope form — 39056 B with
    /// the exact serial-element geometry the golden's section carries
    /// (the descriptor chain offsets byte-proven in the module doc).
    #[test]
    fn the_rope_metadata_geometry() {
        let (ins, outs) = rope_input();
        let input = NetworkMetadataInput {
            arch_name: "NPU4000",
            blob_name: "Model0",
            inputs: &ins,
            outputs: &outs,
            nn_barriers: 0,
            nn_slice_count: 1,
            nn_slice_length: 0x167C00,
        };
        let md = emit_network_metadata(&input);
        assert_eq!(md.len(), 39056, "the golden rope's MetadataSection size");
        // the descriptor chain: desc@0 -> data@0x20 (Identification
        // 512), desc@0x220 -> ResourceRequirements, desc@0x250 -> 3
        // TensorRefs, ... (the golden's own offsets)
        let u64at = |o: usize| u64::from_le_bytes(md[o..o + 8].try_into().unwrap());
        assert_eq!(u64at(0), 0x20); // data offset
        assert_eq!(u64at(8), 0x220); // next desc
        assert_eq!(u64at(16), 1); // count
        assert_eq!(u64at(24), 512); // elem size
        assert_eq!(&md[0x20..0x28], b"NPU4000\0");
        assert_eq!(&md[0x120..0x127], b"Model0\0");
        // RR: nn_slice_length 0x167c00, count 1, barriers 0
        assert_eq!(
            u32::from_le_bytes(md[0x240..0x244].try_into().unwrap()),
            0x167C00
        );
        assert_eq!(md[0x24a], 1);
        assert_eq!(md[0x24b], 0);
        // the input TensorRef: name 'input', dims [1,1,1,256], strides
        // [16,4096,4096,4096], order 0x1234, dtype 3
        let tr = &md[0x270..0x270 + 384];
        assert_eq!(&tr[104..110], b"input\0");
        assert_eq!(u64::from_le_bytes(tr[0..8].try_into().unwrap()), 16);
        assert_eq!(u64::from_le_bytes(tr[8..16].try_into().unwrap()), 4096);
        assert_eq!(u32::from_le_bytes(tr[72..76].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(tr[84..88].try_into().unwrap()), 256);
        assert_eq!(u64::from_le_bytes(tr[360..368].try_into().unwrap()), 0x1234);
        assert_eq!(u32::from_le_bytes(tr[368..372].try_into().unwrap()), 3);
        // the output TensorRef at the golden's mNetOutputs position
        let out_tr = &md[0x710..0x710 + 384];
        assert_eq!(&out_tr[104..109], b"rope\0");
        // the OVParameters: friendly=input/cos/sin, type 4 (F16)
        let node = &md[0xf30..0xf30 + 8784];
        assert_eq!(&node[8256..8262], b"input\0");
        assert_eq!(u32::from_le_bytes(node[8768..8772].try_into().unwrap()), 4);
        // the OVResults: friendly=output, input_name=rope
        let res = &md[0x7640..0x7640 + 8784];
        assert_eq!(&res[8256..8263], b"output\0");
        assert_eq!(&res[8512..8517], b"rope\0");
    }
}
