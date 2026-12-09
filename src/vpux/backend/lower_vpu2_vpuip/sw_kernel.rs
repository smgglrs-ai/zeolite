//! The SW-layer bufferization path — `bufferizeSWLayerOp`
//! (conversion/passes/VPU2VPUIP/bufferize_sw_ops_interface.cpp:109-224)
//! and the kernel-info table it consumes
//! (dialect/VPUIP/IR/ops/sw_kernel.cpp:1188-3363 `SwKernelOp::getKernelInfo`).
//!
//! Translated 1:1 for the corpus op set (the ops the corpus entries
//! carry at the bufferization input): VPU.MatMul, VPU.RoPE, VPU.Add,
//! VPU.Gather, VPU.AttentionDMA, VPU.Convolution, VPU.MemPermute,
//! VPU.SoftMax, VPU.Swish, VPU.Multiply. Every other
//! SoftwareLayerOpInterface member (the :341-547 attach list) is a
//! LOUD gap — no stand-ins.
//!
//! The shared helpers (`createBuiltInFunction` :66-175,
//! `initSwKernelRuntime` :246-252, `createRuntimeKernelDefinition`
//! :177-221, `initSwKernel` :254-324, `computeReverseMemDim` :348-359,
//! `optionalIoAttr` for AttentionDMA :204-248) are translated with the
//! corpus-scoped branches; the DMA-convertible CMX-move arm
//! (`isDMAConvertibleSwOp` = {MemPermute, SpaceToDepth, DepthToSpace,
//! PerAxisTile} → `moveSwOpToCMX` :151-210) is a NAMED gap — see the
//! `bufferize_sw_layer_op` doc (MemPermute takes the plain-SW path,
//! the golden-evidenced corpus outcome; the others fail loudly).
//!
//! Substrate modeling judgments (the byte gate arbitrates each):
//! - mlir SymbolRefAttr's nested form `@VPU.SW::@builtin_X` is carried
//!   as `Attribute::Str` with exactly that spelling.
//! - The builtin kernel functions' `FunctionType` (unranked memrefs ->
//!   none, sw_kernel.cpp:139-171 `convertToUnrankedTypes`) is carried
//!   as the `function_type_args` StrArray attr — one spelling per arg
//!   (`memref<*xf16@DDR>`, `i32`, `none`) until the ELF wave models
//!   the unranked-memref type properly.
//! - `KernelInfo.args` ride on the SwKernelRun op as the `attrs`
//!   ArrayAttr (mlir heterogeneous ArrayAttr — the substrate
//!   `Attribute::Array` form).

use crate::vpux::ir::types::{ElemType, MemoryKind};
use crate::vpux::ir::{Attribute, BlockId, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{PassContext, PassError};

/// The pass name prefix for every error this module raises.
const PASS: &str = "OneShotBufferizeVPU2VPUIP";

/// ops_interfaces.hpp:83-100 `VPUIP::KernelInfo` — {args, entryName,
/// sourceFileName, layerName}. The 2-field constructor
/// (ops_interfaces.hpp:98-101) sets sourceFileName = entry + ".cpp" and
/// layerName = entry.
pub struct KernelInfo {
    pub args: Vec<Attribute>,
    pub entry_name: String,
    pub source_file_name: String,
    pub layer_name: String,
}

impl KernelInfo {
    /// The `KernelInfo{attrs, {"name"}}` form (2-field ctor).
    fn with_entry(args: Vec<Attribute>, entry: &str) -> KernelInfo {
        KernelInfo {
            args,
            entry_name: entry.to_string(),
            source_file_name: format!("{entry}.cpp"),
            layer_name: entry.to_string(),
        }
    }

    /// The `KernelInfo{attrs, {entry}, {src}}` form (3-field ctor,
    /// layerName = entry).
    #[allow(dead_code)]
    fn with_entry_src(args: Vec<Attribute>, entry: &str, src: &str) -> KernelInfo {
        KernelInfo {
            args,
            entry_name: entry.to_string(),
            source_file_name: src.to_string(),
            layer_name: entry.to_string(),
        }
    }

    /// The 4-field ctor.
    fn with_entry_src_layer(
        args: Vec<Attribute>,
        entry: &str,
        src: &str,
        layer: &str,
    ) -> KernelInfo {
        KernelInfo {
            args,
            entry_name: entry.to_string(),
            source_file_name: src.to_string(),
            layer_name: layer.to_string(),
        }
    }
}

/// sw_kernel.cpp:348-359 `computeReverseMemDim` — the kernel-FW-side
/// dimension index: memory-order position counted from the MINOR end.
fn compute_reverse_mem_dim(ctx: &IrContext, value: ValueId, mut dim_idx: i64) -> i64 {
    let ty = ctx.value(value).ty.clone();
    let in_order = ty.order;
    if dim_idx < 0 {
        dim_idx += in_order.num_dims() as i64;
    }
    let md = in_order
        .to_mem_dim(crate::vpux::ir::Dim(dim_idx))
        .expect("dim in order");
    (ty.shape.rank() as i64) - 1 - md.ind()
}

/// The `IE::RoPEMode` numeric values (IE/attributes.td:741-751).
fn rope_mode_value(mode_str: &str) -> i64 {
    match mode_str {
        "INTERLEAVED" => 1,
        "PAIRWISE" => 2,
        "PAIRWISE_INTERLEAVED" => 3,
        _ => 0, // SPLIT_HALF
    }
}

/// The substrate RoPE `mode` attr — the importer lowers the ov config
/// to the IE.RoPEMode enum (frontend/ie.rs parse_rope, IE.cpp:5556-5570)
/// and the enum rides as an Opaque attr on this substrate.
fn rope_mode_of(ctx: &IrContext, op: OpId) -> Result<i64, PassError> {
    let raw = match ctx.get_attr(op, "mode") {
        Some(Attribute::Opaque(s)) => s.clone(),
        Some(Attribute::Str(s)) => s.clone(),
        other => {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "VPU.RoPE at '{:?}' has no parsable mode attr ({other:?}) — \
                     sw_kernel.cpp:3282-3306 needs the IE.RoPEMode value",
                    ctx.op(op).loc
                ),
            })
        }
    };
    // the Opaque spelling is the frontend's Enum debug form
    // ("Enum(\"SPLIT_HALF\")") — recover the symbol
    let sym = if raw.contains("SPLIT_HALF") {
        "SPLIT_HALF"
    } else if raw.contains("PAIRWISE_INTERLEAVED") {
        "PAIRWISE_INTERLEAVED"
    } else if raw.contains("PAIRWISE") {
        "PAIRWISE"
    } else if raw.contains("INTERLEAVED") {
        "INTERLEAVED"
    } else {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.RoPE at '{:?}' carries an unrecognized mode form ({raw})",
                ctx.op(op).loc
            ),
        });
    };
    Ok(rope_mode_value(sym))
}

/// The softmax-mask-aware threshold default
/// (dialect/VPU/transforms/passes.hpp:383-387):
/// `float16::lowest() + SOFTMAX_MASK_DISABLED_NOISE_MARGIN` with the
/// margin 500.0 (core/pipelines_options.hpp:27) = -65504.0 + 500.0.
const SOFTMAX_MASK_AWARE_THRESHOLD_DEFAULT: f64 = -65504.0 + 500.0;

/// The AttentionDMA io mask (sw_kernel.cpp:204-221 + the
/// `optionalIoAttr` epilogue :245-248 — `[INT64_MIN, mask]`).
///
/// The substrate's optional-operand prefix form: the translated GQA
/// converter emits [q, k, v, pastK, pastV, scale, (sink), (bias),
/// seqLenK, (kScale), (vScale)] with mask always null
/// (convert_gqa_to_attention_dma.rs:466-484, the importer's prefix
/// rule). The optional tail slots are positionally ambiguous, so this
/// decoder pins the CORPUS emission (no sink/bias/kScale/vScale —
/// the gqa-rot GQA carries none) and fails loudly on any other count.
fn attention_dma_io_mask(ctx: &IrContext, op: OpId) -> Result<Attribute, PassError> {
    let n = ctx.op(op).operands.len();
    // fixed prefix q,k,v,pastK,pastV + scale + seqLenK = 7 operands
    if n != 7 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.AttentionDMA at '{:?}' has {n} operands — the substrate \
                 optional-operand form pins the corpus emission at 7 \
                 (q,k,v,pastK,pastV,scale,seqLenK); other presence sets are a \
                 recorded gap (sw_kernel.cpp:204-221)",
                ctx.op(op).loc
            ),
        });
    }
    let mut mask: i64 = 0;
    mask |= 1 << 0; // InputQ
    mask |= 1 << 1; // InputK
    mask |= 1 << 2; // InputV
    mask |= 1 << 3; // pastK
    mask |= 1 << 4; // pastV
                    // inputMask (bit 5): never present on this substrate form
    mask |= 1 << 6; // InputScale
                    // inputSink (7) / inputBias (8): absent on the corpus emission
    mask |= 1 << 9; // AuxBuffer — the substrate op has no aux operand
                    // (the DefaultHW member that inserts it is skipped);
                    // the reference mask carries the bit for the kernel ABI
    mask |= 1 << 10; // seqLenK
    mask |= 1 << 13; // output
    mask |= 1 << 14; // presentK (a result on this op)
    mask |= 1 << 15; // presentV
    Ok(Attribute::IntArray(vec![i64::MIN, mask]))
}

/// getKernelImpl(VPU::AttentionDMAOp) (sw_kernel.cpp:1025-1047) — the
/// kernel variant selection. `fitsAndLegalForNonFlashKernel`
/// (dialect/VPU/IR/ops/attention_dma.cpp:117+) rejects KV-cached,
/// sink-carrying, quantized, unbounded, or layout-mismatched forms; the
/// full predicate set is a loud gap — the corpus m4/gqa AttentionDMA
/// (static f16, no past/present cache on the flash check inputs) is
/// derived against the checks this substrate can evaluate, and any
/// op that fails them selects the flash fallback exactly as the
/// reference does.
fn attention_dma_kernel_impl(ctx: &IrContext, op: OpId) -> (String, String, String) {
    // attention_dma.cpp:123-135 — pastK&&pastV rejects non-flash; the
    // substrate emission always carries pastK/pastV, so the non-flash
    // kernel is REJECTED on this path and the tSL shape rules decide
    // between the flash variants (seqLenK present, mask absent — the
    // pinned corpus emission).
    let q_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let t_sl = q_shape[q_shape.len() - 2];
    let has_seq_len_k = true;
    let has_mask = false;
    if t_sl == 1 && has_seq_len_k && !has_mask {
        return (
            "attention_dma_flash_tsl1".into(),
            "attention_dma_flash_tsl1.cpp".into(),
            "attention_dma".into(),
        );
    }
    (
        "attention_dma_flash".into(),
        "attention_dma_flash.cpp".into(),
        "attention_dma".into(),
    )
}

/// SwKernelOp::getKernelInfo (sw_kernel.cpp:1188-3363) — the corpus
/// op set. The Default case's VPUX_THROW becomes the loud PassError.
pub fn get_kernel_info(ctx: &IrContext, op: OpId) -> Result<KernelInfo, PassError> {
    let name = ctx.op(op).name.clone();
    let loc = ctx.op(op).loc.clone();
    match (name.dialect.as_str(), name.op.as_str()) {
        // :1749-1751
        ("VPU", "Add") => Ok(KernelInfo::with_entry(vec![], "eltwise_add")),
        // :1623-1638
        ("VPU", "MatMul") => {
            let ta = ctx.get_attr(op, "transpose_a").is_some() as i64;
            let tb = ctx.get_attr(op, "transpose_b").is_some() as i64;
            // :1628-1629 — transpose attrs must be false
            let ta_set = matches!(ctx.get_attr(op, "transpose_a"), Some(Attribute::Bool(true)));
            let tb_set = matches!(ctx.get_attr(op, "transpose_b"), Some(Attribute::Bool(true)));
            if ta_set || tb_set {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "MatMul sw kernel does not support transpose at '{loc:?}' (sw_kernel.cpp:1628-1629)"
                    ),
                });
            }
            // :1630-1635 — both inputs NCHW or CHW
            for (i, operand) in ctx.op(op).operands.iter().enumerate() {
                let order = ctx.value(*operand).ty.order;
                if order != crate::vpux::ir::DimsOrder::NCHW
                    && order != crate::vpux::ir::DimsOrder::CHW
                {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "MatMul sw kernel layout not supported at '{loc:?}': input {i} order {} \
                             (sw_kernel.cpp:1630-1635)",
                            order.canonical_name()
                        ),
                    });
                }
            }
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::Int {
                        value: ta,
                        width: 64,
                    },
                    Attribute::Int {
                        value: tb,
                        width: 64,
                    },
                ],
                "matmul",
            ))
        }
        // :1253-1262
        ("VPU", "Gather") => {
            let input = ctx.op(op).operands[0];
            let indices = ctx.op(op).operands[1];
            let axis = ctx
                .get_attr(op, "axis")
                .and_then(|a| a.as_int())
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.Gather at '{loc:?}' has no folded axis attr (sw_kernel.cpp:1254)"
                    ),
                })?;
            let axis_param = compute_reverse_mem_dim(ctx, input, axis);
            let batch_dims = ctx
                .get_attr(op, "batch_dims")
                .and_then(|a| a.as_int())
                .unwrap_or(0);
            let indices_rank = ctx
                .get_attr(op, "idx_rank")
                .and_then(|a| a.as_int())
                .unwrap_or(ctx.value(indices).ty.shape.rank() as i64);
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::Int {
                        value: axis_param,
                        width: 64,
                    },
                    Attribute::Int {
                        value: batch_dims,
                        width: 64,
                    },
                    Attribute::Int {
                        value: indices_rank,
                        width: 64,
                    },
                ],
                "gather",
            ))
        }
        // :1928-1932 — ConvertOp: NO kernel attrs; the entry is
        // getKernelImpl's (sw_kernel.cpp:926-985) and the layer name is
        // "convert". NOTE: the reference's isConfigSupported
        // (:800-880, the supportedModes table) is DEAD CODE upstream —
        // defined, never called (grep: zero call sites); the LLM
        // graph's i64->boolean attention-mask Convert bufferizes as
        // the generic convert kernel (dump-pinned: ds27-bufferize.ir
        // counts 118 builtin_Convert kernels). MILE-27: the gate this
        // case carried (rejected i64->boolean) was our own
        // over-translation — removed.
        ("VPU", "Convert") => {
            let in_ty = ctx.value_type(ctx.op(op).operands[0]).elem_type;
            let out_ty = ctx.value_type(ctx.op(op).results[0]).elem_type;
            // getKernelImpl's 40XX arm (:926-985): f16->f32
            // convert_p00; <=1-byte -> f16 convert_p01; the fp64 pairs
            // convert_p02; else the generic "convert"
            let entry = if in_ty == ElemType::F16 && out_ty == ElemType::F32 {
                ("convert_p00", "convert_p00.cpp")
            } else if out_ty == ElemType::F16
                && matches!(
                    in_ty,
                    ElemType::I1 | ElemType::I4 | ElemType::I8 | ElemType::U8
                )
            {
                ("convert_p01", "convert_p01.cpp")
            } else if (in_ty == ElemType::F32 && out_ty == ElemType::F64)
                || (in_ty == ElemType::F64 && out_ty == ElemType::F32)
                || (in_ty == ElemType::F64 && out_ty == ElemType::I32)
                || (in_ty == ElemType::I32 && out_ty == ElemType::F64)
            {
                ("convert_p02", "convert_p02.cpp")
            } else {
                ("convert", "convert.cpp")
            };
            Ok(KernelInfo {
                args: vec![],
                entry_name: entry.0.to_string(),
                source_file_name: entry.1.to_string(),
                layer_name: "convert".to_string(),
            })
        }
        // :2979-3000 — MaxPoolOp: kernel_size/strides/pads_begin/
        // pads_end each identity-padded at the FRONT to size 3, the
        // entry "max_pool"
        ("VPU", "MaxPool") => {
            const MAX_ATTR_SZ: usize = 3;
            let read = |key: &str| -> Vec<i64> {
                ctx.get_attr(op, key)
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default()
            };
            let mut kernel_size = read("kernel_size");
            let mut strides = read("strides");
            let mut pads_begin = read("pads_begin");
            let mut pads_end = read("pads_end");
            // the identity pad at the FRONT (kernel/strides with 1,
            // pads with 0)
            while kernel_size.len() < MAX_ATTR_SZ {
                kernel_size.insert(0, 1);
            }
            while strides.len() < MAX_ATTR_SZ {
                strides.insert(0, 1);
            }
            while pads_begin.len() < MAX_ATTR_SZ {
                pads_begin.insert(0, 0);
            }
            while pads_end.len() < MAX_ATTR_SZ {
                pads_end.insert(0, 0);
            }
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::IntArray(kernel_size),
                    Attribute::IntArray(strides),
                    Attribute::IntArray(pads_begin),
                    Attribute::IntArray(pads_end),
                ],
                "max_pool",
            ))
        }
        // :1280-1285 — ScatterUpdateOp: the axis in the kernel-FW dim
        // encoding (computeReverseMemDim, sw_utils.cpp:348-359 —
        // nDims-1-memDim), the entry "scatter_update"
        ("VPU", "ScatterUpdate") => {
            let axis = match ctx.get_attr(op, "axis_value") {
                Some(Attribute::Int { value, .. }) => *value,
                _ => {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.ScatterUpdate at '{:?}' has no axis_value (sw_kernel.cpp:1282)",
                            ctx.op(op).loc
                        ),
                    })
                }
            };
            let input = ctx.op(op).operands[0];
            let in_ty = ctx.value(input).ty.clone();
            let rank = in_ty.shape.rank() as i64;
            let mut dim = axis;
            if dim < 0 {
                dim += rank;
            }
            // toMemDim(Dim(dim)) — the dim's position in the memory
            // order; the reverse encoding subtracts from nDims-1
            let perm = in_ty.order.to_permutation();
            let mem_dim = perm
                .iter()
                .position(|&p| p.ind() == dim)
                .map(|p| p as i64)
                .unwrap_or(dim);
            let axis_param = rank - 1 - mem_dim;
            Ok(KernelInfo::with_entry(
                vec![Attribute::Int {
                    value: axis_param,
                    width: 64,
                }],
                "scatter_update",
            ))
        }
        // :1773-1775 — GreaterOp: no attrs, the entry
        // "eltwise_greater"
        ("VPU", "Greater") => Ok(KernelInfo::with_entry(Vec::new(), "eltwise_greater")),
        // :1764-1766 — EqualOp: no attrs, the entry "eltwise_equal"
        // (the qwen mask chain's Equal)
        ("VPU", "Equal") => Ok(KernelInfo::with_entry(Vec::new(), "eltwise_equal")),
        // :1604-1606 — ScatterNDUpdateOp: no attrs, the entry
        // "scatter_nd_update" (the qwen KV-window position gating)
        ("VPU", "ScatterNDUpdate") => Ok(KernelInfo::with_entry(Vec::new(), "scatter_nd_update")),
        // :2870-2873 — SelectOp: getKernelImpl (sw_kernel.cpp:1102-1110)
        // — si32 outputs eltwise_select_p01, the f16 default
        // eltwise_select_p00; the layer name "eltwise_select"
        ("VPU", "Select") => {
            let out_ty = ctx.value(ctx.op(op).results[0]).ty.elem_type;
            let (entry, src) = if out_ty == ElemType::I32 {
                ("eltwise_select_p01", "eltwise_select_p01.cpp")
            } else {
                ("eltwise_select_p00", "eltwise_select_p00.cpp")
            };
            Ok(KernelInfo::with_entry_src_layer(
                Vec::new(),
                entry,
                src,
                "eltwise_select",
            ))
        }
        // :3282-3306
        ("VPU", "RoPE") => {
            let mode = rope_mode_of(ctx, op)?;
            let rank = ctx.value(ctx.op(op).operands[0]).ty.shape.rank();
            if rank > 4 {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "Supporting only 3D and 4D input at '{loc:?}', got rank {rank} (sw_kernel.cpp:3284)"
                    ),
                });
            }
            let mode_attr = Attribute::Int {
                value: mode,
                width: 64,
            };
            Ok(match mode {
                1 => KernelInfo::with_entry_src(vec![mode_attr], "rope_ilv", "rope_ilv.cpp"),
                2 => KernelInfo::with_entry_src(
                    vec![mode_attr],
                    "rope_pairwise",
                    "rope_pairwise.cpp",
                ),
                3 => KernelInfo::with_entry_src(
                    vec![mode_attr],
                    "rope_pairwise_ilv",
                    "rope_pairwise_ilv.cpp",
                ),
                _ => KernelInfo::with_entry_src(vec![mode_attr], "rope", "rope.cpp"),
            })
        }
        // :2633-2697
        ("VPU", "AttentionDMA") => {
            // getNumTiles(auxBuffer) = 1 on the substrate (no
            // distributed types; the aux operand itself is absent —
            // the DefaultHW member that inserts it is a recorded skip)
            let num_tiles: i64 = 1;
            // getDuplicatedNumShaves = getNumOfEnginesOnTile(SHAVE_ACT)
            // = MAX_SHAVES_PER_TILE_2 = 2 on NPU40XX
            // (config/IR/attributes.cpp:186-190,
            // utils/platform_resources.hpp:38)
            let num_shaves: i64 = 2;
            let (kernel_entry, kernel_src, kernel_name) = attention_dma_kernel_impl(ctx, op);
            let is_flash_kernel = kernel_entry != "attention_dma";

            // :2643-2655 — padSizeS (absent on the substrate form → 0)
            // + the f32 mask-threshold bits packed high
            let pad_size: u32 = ctx
                .get_attr(op, "pad_size_s")
                .and_then(|a| a.as_int())
                .unwrap_or(0) as u32;
            let threshold = SOFTMAX_MASK_AWARE_THRESHOLD_DEFAULT as f32;
            let threshold_bits = threshold.to_bits();
            let packed_attrs = (pad_size as u64 | (threshold_bits as u64) << 32) as i64;
            let run_info = (num_shaves << 32) | num_tiles;

            // :2665-2694 — the flash-only window/smooth attrs
            let local_window_size: i64 = ctx
                .get_attr(op, "local_window_size")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            let sliding_window_cache = ctx.get_attr(op, "sliding_window_cache").is_some() as i64;
            let window_attrs = (local_window_size as u32 as u64
                | ((sliding_window_cache as u32) as u64) << 32)
                as i64;
            let smooth_softmax = ctx.get_attr(op, "smooth_softmax").is_some() as i64;
            let v_transposed = ctx.get_attr(op, "v_transposed").is_some() as i64;
            let smooth_softmax_attrs =
                (smooth_softmax as u32 as u64 | ((v_transposed as u32) as u64) << 32) as i64;

            let mut params = vec![
                attention_dma_io_mask(ctx, op)?,
                Attribute::Int {
                    value: packed_attrs,
                    width: 64,
                },
            ];
            if is_flash_kernel {
                params.push(Attribute::Int {
                    value: 0,
                    width: 64,
                }); // flashInfoAttr
                params.push(Attribute::Int {
                    value: window_attrs,
                    width: 64,
                });
                params.push(Attribute::Int {
                    value: smooth_softmax_attrs,
                    width: 64,
                });
            }
            params.push(Attribute::Int {
                value: run_info,
                width: 64,
            });
            Ok(KernelInfo::with_entry_src_layer(
                params,
                &kernel_entry,
                &kernel_src,
                &kernel_name,
            ))
        }
        // :3072-3085 — VPU.ConvolutionOp: {strides, padsBegin, padsEnd,
        // dilations, group=1} (checked_cast<int32_t>), entry
        // "convolution". The GroupConvolution arm (:3086-3108) is loud
        // below — no corpus entry carries one.
        ("VPU", "Convolution") => {
            let arr = |key: &str| {
                ctx.get_attr(op, key)
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default()
            };
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::IntArray(arr("strides")),
                    Attribute::IntArray(arr("pads_begin")),
                    Attribute::IntArray(arr("pads_end")),
                    Attribute::IntArray(arr("dilations")),
                    Attribute::Int {
                        value: 1,
                        width: 32,
                    },
                ],
                "convolution",
            ))
        }
        // :1907-1910 — VPU.MemPermuteOp: {reversePermutation(memPerm)},
        // entry "reorder"
        ("VPU", "MemPermute") => {
            let mem_perm = parse_mem_perm(ctx, op)?;
            Ok(KernelInfo::with_entry(
                vec![Attribute::IntArray(reverse_permutation(&mem_perm))],
                "reorder",
            ))
        }
        // :1344-1375 + getKernelImpl :984-1012 — VPU.SoftMaxOp:
        // {axisParam, padSize}, the impl triple from getKernelImpl.
        // The gqa SDPA decomposition's SoftMax carries maskAware (the
        // -inf mask chain) with f16->f16 on the innermost axis — the
        // softmax_inner_mask_aware triple, its padSize carrying the
        // packed threshold (the golden gqa's attrs [0, 16841711] =
        // axisParam 0 + 0x0100fbef). The f16->f32/f32/exp_stabilized
        // triples remain the named loud arms.
        ("VPU", "SoftMax") => {
            let input = ctx.op(op).operands[0];
            let axis = ctx
                .get_attr(op, "axis")
                .and_then(|a| a.as_int())
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.SoftMax at '{loc:?}' has no axis attr (sw_kernel.cpp:1346)"
                    ),
                })?;
            let axis_param = compute_reverse_mem_dim(ctx, input, axis);
            let i_ty = ctx.value(input).ty.clone();
            let o_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
            if ctx.get_attr(op, "SkipNormalization").is_some() {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.SoftMax at '{loc:?}' carries SkipNormalization — the exp_stabilized \
                         kernel triple is not translated (sw_kernel.cpp:990-996)"
                    ),
                });
            }
            if i_ty.elem_type == ElemType::F32 || o_ty.elem_type == ElemType::F32 {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.SoftMax at '{loc:?}' hits the fp32 softmax triple — not translated \
                         (sw_kernel.cpp:1001-1005)"
                    ),
                });
            }
            // getKernelImpl :998-1009 — f16->f16 with the INNERMOST
            // axis and mask-aware (the op's maskAware attr — the gqa
            // SDPA decomposition's -inf mask chain sets it — or the
            // SOFTMAX_MASK_AWARE option) routes to
            // softmax_inner_mask_aware; else the plain softmax triple
            let mask_aware = ctx.get_attr(op, "maskAware").is_some()
                && i_ty.elem_type == ElemType::F16
                && o_ty.elem_type == ElemType::F16
                && axis_param == 0;
            // sw_kernel.cpp:1348-1352 — padSize = the op's own padSize
            // attr (OptimizeSliceExpand's Expand(SoftMax(Slice)) fusion
            // stamps it — the padded tail the softmax must ignore),
            // default 0
            let op_pad_size = ctx
                .get_attr(op, "pad_size")
                .and_then(|a| a.as_int())
                .unwrap_or(0);
            // sw_kernel.cpp:1354-1364 — the mask-aware threshold packs
            // into padSize: bits[15:0] the f16 threshold bits,
            // bits[23:16] the padSize, bits[31:24] the enable 1
            let pad_size = if mask_aware {
                let thr_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    SOFTMAX_MASK_AWARE_THRESHOLD_DEFAULT as f32,
                ) as u32;
                ((thr_f16 & 0xFFFF) | ((op_pad_size as u32 & 0xFF) << 16) | (1u32 << 24)) as i64
            } else {
                op_pad_size
            };
            Ok(KernelInfo::with_entry_src_layer(
                vec![
                    Attribute::Int {
                        value: axis_param,
                        width: 64,
                    },
                    Attribute::Int {
                        value: pad_size,
                        width: 64,
                    },
                ],
                if mask_aware {
                    "softmax_inner_mask_aware"
                } else {
                    "softmax"
                },
                if mask_aware {
                    "softmax_inner_mask_aware.cpp"
                } else {
                    "softmax.cpp"
                },
                "softmax",
            ))
        }
        // :3002-3053 — VPU.MaxPool8Op: the 10-arg max_pool8 form (the
        // 3-element attr padding + the 5-dim initial-dims/offsets
        // padding + the axis shift). The initial_* attrs default to the
        // input/output shapes and zero offsets (the substrate carries
        // none — the getOrDefault defaults).
        ("VPU", "MaxPool8") => {
            const MAX_ATTR_SZ: usize = 3;
            const MAX_DIMS_SZ: usize = 5;
            let arr = |key: &str| {
                ctx.get_attr(op, key)
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default()
            };
            let mut kernel_size = arr("kernel");
            let mut strides = arr("strides");
            let mut dilations = arr("dilations");
            let mut pads_begin = arr("pads_begin");
            let mut pads_end = arr("pads_end");
            let num_to_insert = MAX_ATTR_SZ - kernel_size.len();
            for v in [&mut kernel_size, &mut strides, &mut dilations] {
                let n = num_to_insert;
                for _ in 0..n {
                    v.insert(0, 1);
                }
            }
            for v in [&mut pads_begin, &mut pads_end] {
                let n = num_to_insert;
                for _ in 0..n {
                    v.insert(0, 0);
                }
            }
            let input = ctx.op(op).operands[0];
            let i_shape = ctx.value(input).ty.shape.raw().to_vec();
            let o_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
            let axis = ctx
                .get_attr(op, "axis")
                .and_then(|a| a.as_int())
                .unwrap_or(0)
                + MAX_DIMS_SZ as i64
                - i_shape.len() as i64;
            let mut initial_input_dims = i_shape.clone();
            let mut initial_output_dims = o_shape.clone();
            let mut initial_input_offset = vec![0i64; MAX_DIMS_SZ];
            let mut initial_output_offset = vec![0i64; MAX_DIMS_SZ];
            for (v, unit) in [(&mut initial_input_dims, 1), (&mut initial_output_dims, 1)] {
                let n = MAX_DIMS_SZ - v.len();
                for _ in 0..n {
                    v.insert(0, unit);
                }
            }
            let _ = (&mut initial_input_offset, &mut initial_output_offset);
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::IntArray(kernel_size),
                    Attribute::IntArray(strides),
                    Attribute::IntArray(dilations),
                    Attribute::IntArray(pads_begin),
                    Attribute::IntArray(pads_end),
                    Attribute::Int {
                        value: axis,
                        width: 64,
                    },
                    Attribute::IntArray(initial_input_dims),
                    Attribute::IntArray(initial_output_dims),
                    Attribute::IntArray(initial_input_offset),
                    Attribute::IntArray(initial_output_offset),
                ],
                "max_pool8",
            ))
        }
        // :2323-2325 — VPU.ReLUOp: no args, entry "activation_relu"
        ("VPU", "ReLU") => Ok(KernelInfo::with_entry(vec![], "activation_relu")),
        // :2319-2321 — VPU.SwishOp: {betaValue}, entry "activation_swish"
        ("VPU", "Swish") => {
            let beta = ctx
                .get_attr(op, "beta_value")
                .cloned()
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.Swish at '{loc:?}' has no beta_value attr (sw_kernel.cpp:2320)"
                    ),
                })?;
            Ok(KernelInfo::with_entry(vec![beta], "activation_swish"))
        }
        // :1654-1747 — VPU.MultiplyOp: the quantized-output branches are
        // loud (no quantized corpus entry); the f16 non-quantized path is
        // the innerBcst3-pattern split. Substrate judgment: NdType carries
        // no custom strides — hasCompactStridesIgnoringUnitDims
        // (:1704-1718) is vacuously TRUE.
        ("VPU", "Multiply") => {
            let in1 = ctx.op(op).operands[0];
            let in2 = ctx.op(op).operands[1];
            let out = ctx.op(op).results[0];
            let t1 = ctx.value(in1).ty.clone();
            let t2 = ctx.value(in2).ty.clone();
            let to = ctx.value(out).ty.clone();
            if t1.elem_type != ElemType::F16
                || t2.elem_type != ElemType::F16
                || to.elem_type != ElemType::F16
            {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.Multiply at '{loc:?}' hits the quantized/non-f16 output branches — \
                         not translated (sw_kernel.cpp:1659-1688)"
                    ),
                });
            }
            let is_inner_bcst3 =
                t1.shape.rank() == 4 && t2.shape.rank() == 4 && to.shape.rank() == 4 && {
                    let m1 = t1.mem_shape();
                    let m2 = t2.mem_shape();
                    let mo = to.mem_shape();
                    let inner = mo.len() - 1;
                    let in1_vec = m1[inner] == 3 && m2[inner] == 1;
                    let in2_vec = m1[inner] == 1 && m2[inner] == 3;
                    (in1_vec || in2_vec)
                        && mo[inner] == 3
                        && (0..inner).all(|d| m1[d] == m2[d] && m1[d] == mo[d])
                };
            Ok(KernelInfo::with_entry(
                vec![],
                if is_inner_bcst3 {
                    "eltwise_mul_inner_bcst3"
                } else {
                    "eltwise_mul"
                },
            ))
        }
        // :3196-3210 + getKernelImpl :1068-1082 — VPU.RMSOp:
        // {epsilonAttr, epsModeAttr}, the impl pair from getKernelImpl,
        // the layer name "rms_norm". MILE-27 (the LLM graph's 57 RMS
        // ops — the bufferization boundary's first stop).
        ("VPU", "RMS") => {
            let input = ctx.op(op).operands[0];
            let i_ty = ctx.value(input).ty.clone();
            // VPUX_THROW_UNLESS(iType.getRank() <= 4, "Supporting only
            // 3D and 4D input")
            if i_ty.shape.rank() > 4 {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "Supporting only 3D and 4D input, got {} (sw_kernel.cpp:3199)",
                        i_ty.shape.rank()
                    ),
                });
            }
            // op.getEpsAttr() — the F64Attr carried verbatim
            let eps = ctx.get_attr(op, "eps").cloned().ok_or_else(|| PassError {
                pass: PASS,
                message: format!("VPU.RMS at '{loc:?}' has no eps attr (sw_kernel.cpp:3201)"),
            })?;
            // static_cast<int64_t>(op.getEpsModeAttr().getValue()) — the
            // IE.EpsMode enum (IE/attributes.td:76-81: ADD=0, MAX=1,
            // CONDITIONAL_EPS=2, ADD_SUM=3, MAX_SUM=4,
            // CONDITIONAL_EPS_SUM=5); the substrate attr rides as the
            // Opaque "#IE.eps_mode<SYM>" spelling (fuse_rms_norm's
            // createRMSOp convention)
            let eps_mode = match ctx.get_attr(op, "epsMode") {
                Some(Attribute::Opaque(s)) | Some(Attribute::Str(s)) => {
                    let sym = s.trim_start_matches("#IE.eps_mode<").trim_end_matches('>');
                    match sym {
                        "ADD" => 0,
                        "MAX" => 1,
                        "CONDITIONAL_EPS" => 2,
                        "ADD_SUM" => 3,
                        "MAX_SUM" => 4,
                        "CONDITIONAL_EPS_SUM" => 5,
                        other => {
                            return Err(PassError {
                                pass: PASS,
                                message: format!(
                                    "VPU.RMS at '{loc:?}' carries an unrecognized epsMode \
                                     form ({other}) — the IE.EpsMode enum value does not \
                                     resolve (sw_kernel.cpp:3203)"
                                ),
                            })
                        }
                    }
                }
                _ => {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.RMS at '{loc:?}' has no parsable epsMode attr (sw_kernel.cpp:3203)"
                        ),
                    })
                }
            };
            // getKernelImpl :1068-1082 — the arch is NPU40XX (this
            // substrate's only target) and the substrate NdType is
            // always static, so the arm reduces to: F16 input in NCHW
            // with W in {64,128,256} → rms_norm_p00. DUMP-PINNED on the
            // LLM graph: every RMS input is [1,1,1,1536] f16 — W=1536
            // ∉ the set, so all 57 take the plain rms_norm pair
            // (ds27-bufferize.ir's @builtin_RMS carries kernel_entry
            // "rms_norm")
            let shape = i_ty.shape.raw();
            let w = shape.get(3).copied().unwrap_or(0);
            let (entry, src) = if i_ty.elem_type == ElemType::F16
                && i_ty.order == crate::vpux::ir::DimsOrder::NCHW
                && matches!(w, 64 | 128 | 256)
            {
                ("rms_norm_p00", "rms_norm_p00.cpp")
            } else {
                ("rms_norm", "rms_norm.cpp")
            };
            Ok(KernelInfo::with_entry_src_layer(
                vec![
                    eps,
                    Attribute::Int {
                        value: eps_mode,
                        width: 64,
                    },
                ],
                entry,
                src,
                "rms_norm",
            ))
        }
        // :1803-1810 + getKernelImpl :1113-1158 — VPU.BitwiseAndOp: no
        // attrs, the impl pair from getBitwiseKernelImpl (the broadcast
        // shape check), the layer name "eltwise_bitwise_and"
        ("VPU", "BitwiseAnd") => {
            // getBitwiseKernelImpl :1140-1158 — differing input shapes
            // with a NON-INNER broadcast dim select the p00 variant
            let i1 = ctx.op(op).operands[0];
            let i2 = ctx.op(op).operands[1];
            let out = ctx.op(op).results[0];
            let s1 = ctx.value(i1).ty.shape.raw().to_vec();
            let s2 = ctx.value(i2).ty.shape.raw().to_vec();
            // IE::getDiffInOutSizeDims (slice_utils.cpp:14-26): the
            // dims where the sizes differ
            let mut has_non_inner_broadcast = false;
            if s1 != s2 && s1.len() == s2.len() {
                for d in 0..s1.len() {
                    if s1[d] == s2[d] {
                        continue;
                    }
                    let is_broadcast_dim = (s1[d] == 1 && s2[d] > 1) || (s2[d] == 1 && s1[d] > 1);
                    if is_broadcast_dim && compute_reverse_mem_dim(ctx, out, d as i64) != 0 {
                        has_non_inner_broadcast = true;
                    }
                }
            }
            // BitwiseKernelNames<BitwiseAndOp> (:1116-1121)
            let (entry, src) = if has_non_inner_broadcast {
                ("eltwise_bitwise_and_p00", "eltwise_bitwise_and_p00.cpp")
            } else {
                ("eltwise_bitwise_and", "eltwise_bitwise_and.cpp")
            };
            Ok(KernelInfo::with_entry_src_layer(
                Vec::new(),
                entry,
                src,
                "eltwise_bitwise_and",
            ))
        }
        // :2585-2587 — VPU.SinOp: no attrs, entry "activation_sin"
        ("VPU", "Sin") => Ok(KernelInfo::with_entry(vec![], "activation_sin")),
        // :2588-2590 — VPU.CosOp: no attrs, entry "activation_cos"
        ("VPU", "Cos") => Ok(KernelInfo::with_entry(vec![], "activation_cos")),
        // :2603-2608 — VPU.TileOp: {repeats_size, repeatsValues}, the
        // entry "tile". Substrate judgment: the repeats ride as
        // `repeats_value` (the convert_broadcast_to_tile spelling —
        // the SDPA mask_add broadcast's product) or the td spelling
        // `repeats_values` — the two spellings of the same I64ArrayAttr
        ("VPU", "Tile") => {
            let repeats = ctx
                .get_attr(op, "repeats_value")
                .or_else(|| ctx.get_attr(op, "repeats_values"))
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.Tile at '{loc:?}' has no repeats attr (sw_kernel.cpp:2604)"
                    ),
                })?;
            let repeats_size = repeats.len() as i64;
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::Int {
                        value: repeats_size,
                        width: 64,
                    },
                    Attribute::IntArray(repeats),
                ],
                "tile",
            ))
        }
        // CASE_REDUCE (VPU::ReduceSumOp, "reduce_sum") :1171-1186 +
        // :2577 — {keepDims, axesValueSize, axesValue} with each axis
        // mapped through computeReverseMemDim
        ("VPU", "ReduceSum") => {
            const MAX_AXES_DIMS: usize = 4; // sw_kernel.cpp:58
            let keep_dims = ctx.get_attr(op, "keep_dims").is_some() as i64;
            let mut axes = ctx
                .get_attr(op, "axes_value")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or_else(|| PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.ReduceSum at '{loc:?}' has no axes_value attr (sw_kernel.cpp:1174)"
                    ),
                })?;
            if axes.len() > MAX_AXES_DIMS {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "Axes size {} bigger than max axis size {MAX_AXES_DIMS} (sw_kernel.cpp:1176)",
                        axes.len()
                    ),
                });
            }
            let input = ctx.op(op).operands[0];
            for a in axes.iter_mut() {
                *a = compute_reverse_mem_dim(ctx, input, *a);
            }
            let axes_value_size = axes.len() as i64;
            Ok(KernelInfo::with_entry(
                vec![
                    Attribute::Int {
                        value: keep_dims,
                        width: 64,
                    },
                    Attribute::Int {
                        value: axes_value_size,
                        width: 64,
                    },
                    Attribute::IntArray(axes),
                ],
                "reduce_sum",
            ))
        }
        other => Err(PassError {
            pass: PASS,
            message: format!(
                "Operation 'VPU.{}' at '{loc:?}' is attached to \
                 SoftwareLayerOpBufferizeModel (bufferize_sw_ops_interface.cpp:341-547) \
                 but its SwKernelOp::getKernelInfo case is not translated ({other:?})",
                name.op
            ),
        }),
    }
}

/// sw_utils.cpp:326-341 `reversePermutation` — the kernel-side perm
/// form: for each srcInd, revPerm[n-1-srcInd] = n-1-origPerm[srcInd].
/// Substrate judgment: the op's `mem_perm` rides as the Opaque
/// `"[0, 2, 3, 1]"` spelling (convert_to_mem_permute's convention); the
/// DimsOrder::fromAffineMap(map).toPermutation() entries .ind()s ARE
/// that array (the coverity two-step is identity on the permutation
/// form) — verified against the [0,1,2,3]→[0,2,3,1] ⇒ [2,0,1,3]
/// example in convert_to_dma_utils.cpp:34-42.
/// example in convert_to_dma_utils.cpp:34-42.
pub(crate) fn reverse_permutation(perm: &[i64]) -> Vec<i64> {
    let n = perm.len();
    let mut rev = vec![0i64; n];
    for (src, &p) in perm.iter().enumerate() {
        rev[n - 1 - src] = (n - 1 - p as usize) as i64;
    }
    rev
}

/// The canonical-name → DimsOrder table (canonical_name's inverse,
/// dims_order.cpp:29-75's fromName surface).
fn dims_order_from_name(name: &str) -> Option<crate::vpux::ir::DimsOrder> {
    use crate::vpux::ir::DimsOrder as D;
    Some(match name {
        "C" => D::C,
        "NC" => D::NC,
        "CN" => D::CN,
        "CHW" => D::CHW,
        "HWC" => D::HWC,
        "HCW" => D::HCW,
        "WHC" => D::WHC,
        "CWH" => D::CWH,
        "NCHW" => D::NCHW,
        "NHWC" => D::NHWC,
        "NHCW" => D::NHCW,
        "CHWN" => D::CHWN,
        // GQA2 RECONCILE: the general letter decode — every 4-D
        // permutation has a canonical name (dims_order.cpp:20-70: the
        // code digits spell the name, N=1/C=2/H=3/W=4 — NCWH=0x1243,
        // NWHC=0x1432, ...); the table above covers only the members
        // the earlier corpus reached. The letters map to dims
        // N=0/C=1/H=2/W=3 (toPermutation), the same array the
        // reference's DimsOrder::fromAffineMap produces.
        other => {
            let letter = |c: u8| match c {
                b'N' => Some(0i64),
                b'C' => Some(1),
                b'H' => Some(2),
                b'W' => Some(3),
                _ => None,
            };
            let bytes = other.as_bytes();
            if bytes.len() == 4 && bytes.iter().all(|&c| letter(c).is_some()) && {
                let mut seen = [false; 4];
                let mut ok = true;
                for &c in bytes {
                    let d = letter(c).unwrap() as usize;
                    if seen[d] {
                        ok = false;
                    }
                    seen[d] = true;
                }
                ok
            } {
                match D::from_permutation(
                    &bytes
                        .iter()
                        .map(|&c| crate::vpux::ir::types::Dim(letter(c).unwrap()))
                        .collect::<Vec<_>>(),
                ) {
                    Ok(d) => d,
                    Err(_) => return None,
                }
            } else {
                return None;
            }
        }
    })
}

/// The op's `mem_perm` Opaque "[a, b, c]" spelling → the int vector
/// (sw_kernel.cpp:1908's DimsOrder::fromAffineMap(mem_perm).
/// toPermutation() .ind()s). The substrate attr ALSO rides as the
/// CANONICAL-NAME spelling (order_attr_str's other arm, ie.rs:493-500 —
/// e.g. "CN" for a rank-2 order): that form converts through
/// DimsOrder::from_name → to_permutation — the same array.
pub(crate) fn parse_mem_perm(ctx: &IrContext, op: OpId) -> Result<Vec<i64>, PassError> {
    let raw = match ctx.get_attr(op, "mem_perm") {
        Some(crate::vpux::ir::Attribute::Opaque(s)) => s.clone(),
        Some(crate::vpux::ir::Attribute::Str(s)) => s.clone(),
        _ => {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "VPU.MemPermute at '{:?}' has no mem_perm attr (sw_kernel.cpp:1908)",
                    ctx.op(op).loc
                ),
            })
        }
    };
    let inner = raw.trim_start_matches('[').trim_end_matches(']');
    let parsed: Result<Vec<i64>, _> = inner.split(',').map(|t| t.trim().parse::<i64>()).collect();
    match parsed {
        Ok(v) => Ok(v),
        Err(array_err) => {
            // the canonical-name spelling
            if let Some(order) = dims_order_from_name(&raw) {
                return Ok(order.to_permutation().iter().map(|d| d.0).collect());
            }
            Err(PassError {
                pass: PASS,
                message: format!("VPU.MemPermute mem_perm '{raw}' does not parse: {array_err}"),
            })
        }
    }
}

/// sw_utils.cpp:52-64 `getVPUSWModule` — find or create the @VPU.SW
/// module at the ROOT module's block begin.
fn get_vpusw_module(ctx: &mut IrContext) -> OpId {
    let mb = ctx.module_block();
    for &o in &ctx.block(mb).ops {
        if ctx.op(o).name.dialect == "builtin" && ctx.op(o).name.op == "module" {
            if ctx.get_attr(o, "sym_name").and_then(|a| a.as_str()) == Some("VPU.SW") {
                return o;
            }
        }
    }
    let sw = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("builtin", "module"),
        vec![],
        vec![],
        None,
        InsertPos::BlockStart(mb),
    );
    // mlir ModuleOp::create — one region with one block
    let region = ctx.create_region(Some(sw));
    ctx.op_mut(sw).regions.push(region);
    let block = ctx.create_block(region);
    ctx.regions[region.0 as usize].blocks.push(block);
    ctx.set_attr(sw, "sym_name", Attribute::Str("VPU.SW".into()));
    sw
}

/// The unranked-memref spelling of one kernel-function argument
/// (sw_kernel.cpp:139-158 `convertToUnrankedTypes`).
fn unranked_spelling(ty: &crate::vpux::ir::NdType) -> String {
    format!(
        "memref<*x{}@{}>",
        ty.elem_type.name(),
        ty.mem_kind.stringify()
    )
}

/// sw_utils.cpp:66-121 `createBuiltInFunction` (the module+layer
/// overload :123-175 builds the name "builtin_" + op name and the
/// unranked input types).
#[allow(clippy::too_many_arguments)]
fn create_builtin_function(
    ctx: &mut IrContext,
    op: OpId,
    operands: &[ValueId],
    results: &[ValueId],
    kernel_info: &KernelInfo,
) -> Attribute {
    let sw_module = get_vpusw_module(ctx);
    // :128-137 — "builtin_" + the op name without the dialect prefix
    let func_name = format!("builtin_{}", ctx.op(op).name.op);

    // :79-99 — reuse when the existing func's kernel_entry matches;
    // else DISAMBIGUATE by appending "." + the entry point to the name
    // (sw_utils.cpp:74-108: "builtin_Convert" keeps the first entry,
    // the mismatching one becomes "builtin_Convert.convert_p01" — the
    // gqa corpus hits this: the si32->i64/i32->f16 Converts take the
    // generic "convert" entry while the i8->f16 io-copy takes
    // "convert_p01"; the golden's shave.text carries BOTH windows)
    let mut final_name = func_name.clone();
    let sw_block = ctx.exec_body_block_of_module(sw_module);
    for &f in &ctx.block(sw_block).ops {
        if ctx.op(f).name.dialect == "func" && ctx.op(f).name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(final_name.as_str()) {
                let entry = ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .unwrap_or("");
                if entry == kernel_info.entry_name {
                    return Attribute::Str(format!("@VPU.SW::@{final_name}"));
                }
                // :88-99 — the suffixed name, itself reusable
                final_name = format!("{}.{}", func_name, kernel_info.entry_name);
                for &f2 in &ctx.block(sw_block).ops {
                    if ctx.op(f2).name.dialect == "func" && ctx.op(f2).name.op == "func" {
                        if ctx.get_attr(f2, "sym_name").and_then(|a| a.as_str())
                            == Some(final_name.as_str())
                        {
                            return Attribute::Str(format!("@VPU.SW::@{final_name}"));
                        }
                    }
                }
                break;
            }
        }
    }

    // :160-171 — the function type: unranked memrefs for operands and
    // results, then the typed kernel args (i32 for IntAttr, none
    // otherwise)
    let mut arg_spellings: Vec<String> = Vec::new();
    for &v in operands.iter().chain(results.iter()) {
        arg_spellings.push(unranked_spelling(&ctx.value(v).ty.clone()));
    }
    for a in &kernel_info.args {
        arg_spellings.push(match a {
            Attribute::Int { .. } => "i32".into(),
            Attribute::IntArray(_) => "i64[]".into(),
            // the F64Attr's TypedAttr type (the RMS epsilon — the
            // reference's func type spells it f64, ds27-bufferize.ir's
            // @builtin_RMS(..., f64, i64))
            Attribute::Float(_) => "f64".into(),
            _ => "none".into(),
        });
    }

    // :106-108 — at the VPU.SW block begin (mlir FuncOp: one body
    // region with one block — the substrate func convention)
    let f = create_func_at_block_begin(ctx, sw_block);
    ctx.set_attr(f, "sym_name", Attribute::Str(final_name.clone()));
    ctx.set_attr(f, "sym_visibility", Attribute::Str("nested".into()));
    ctx.set_attr(
        f,
        "VPU.kernel_entry",
        Attribute::Str(kernel_info.entry_name.clone()),
    );
    ctx.set_attr(
        f,
        "VPU.kernel_code",
        Attribute::Str(kernel_info.source_file_name.clone()),
    );
    ctx.set_attr(
        f,
        "VPU.kernel_name",
        Attribute::Str(kernel_info.layer_name.clone()),
    );
    ctx.set_attr(f, "VPU.task_type", Attribute::Str("COMPUTE".into()));
    ctx.set_attr(f, "function_type_args", Attribute::StrArray(arg_spellings));
    Attribute::Str(format!("@VPU.SW::@{final_name}"))
}

/// A `func.func` at the block begin with one empty body region+block
/// (the substrate func convention — ir_ext.rs to_substrate /
/// OpBuilder::create_with_body).
fn create_func_at_block_begin(ctx: &mut IrContext, block: BlockId) -> OpId {
    let f = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("func", "func"),
        vec![],
        vec![],
        None,
        InsertPos::BlockStart(block),
    );
    let region = ctx.create_region(Some(f));
    ctx.op_mut(f).regions.push(region);
    let body = ctx.create_block(region);
    ctx.regions[region.0 as usize].blocks.push(body);
    f
}

impl IrContext {
    /// The single body block of a `builtin.module` op (module ops have
    /// exactly one region with one block — mlir ModuleOp).
    fn exec_body_block_of_module(&self, module: OpId) -> BlockId {
        let region = self.op(module).regions[0];
        self.region(region).blocks[0]
    }
}

/// sw_utils.cpp:177-221 `createRuntimeKernelDefinition` + :246-252
/// `initSwKernelRuntime` — the "runtime" kernel func + the
/// VPURT.SWRunTime op with the per-shave stacks. NPU40XX: NO prefetch
/// kernel (the :249-251 arch check).
pub fn init_sw_kernel_runtime(ctx: &mut IrContext) {
    let sw_module = get_vpusw_module(ctx);
    let sw_block = ctx.exec_body_block_of_module(sw_module);
    // :184-188 — reuse check
    let exists = ctx.block(sw_block).ops.iter().any(|&f| {
        ctx.op(f).name.dialect == "func"
            && ctx.op(f).name.op == "func"
            && ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some("runtime")
    });
    if exists {
        return;
    }
    // :194-204 — the runtime kernel function
    let f = create_func_at_block_begin(ctx, sw_block);
    ctx.set_attr(f, "sym_name", Attribute::Str("runtime".into()));
    ctx.set_attr(f, "sym_visibility", Attribute::Str("nested".into()));
    ctx.set_attr(f, "VPU.kernel_code", Attribute::Str("nnActEntry".into()));
    ctx.set_attr(f, "function_type_args", Attribute::StrArray(vec![]));

    // :210-220 — the stacks array: [4096; tilesUsed * numShavesPerTile]
    // = 1 * 2 on the NPU40XX single-cluster golden config
    let stacks = vec![4096i64; 2];
    let rt = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPURT", "SWRunTime"),
        vec![],
        vec![],
        None,
        InsertPos::BlockStart(ctx.module_block()),
    );
    ctx.set_attr(
        rt,
        "runtime_symbol",
        Attribute::Str("@VPU.SW::@runtime".into()),
    );
    ctx.set_attr(rt, "stacks", Attribute::IntArray(stacks));
}

/// sw_utils.cpp:254-324 `initSwKernel` (the swKernelRunOp == nullptr
/// path, :320-323): the SW.Kernel body block with args = inputs ++
/// output buffs and ONE SwKernelRun over them, attrs = the kernel args.
fn init_sw_kernel(
    ctx: &mut IrContext,
    sw_kernel_op: OpId,
    inputs: &[ValueId],
    output_buffs: &[ValueId],
    args: &[Attribute],
) {
    let region = ctx.create_region(Some(sw_kernel_op));
    ctx.op_mut(sw_kernel_op).regions.push(region);
    let block = ctx.create_block(region);
    ctx.regions[region.0 as usize].blocks.push(block);

    // :262-269 — block args mirror the operands (same types)
    let mut block_args: Vec<ValueId> = Vec::new();
    for &v in inputs.iter().chain(output_buffs.iter()) {
        let ty = ctx.value(v).ty.clone();
        block_args.push(ctx.add_block_arg(block, ty));
    }
    // :321-322 — SwKernelRun over the block args, attrs when non-empty
    let run = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SwKernelRun"),
        block_args.clone(),
        vec![],
        None,
        InsertPos::BlockEnd(block),
    );
    if !args.is_empty() {
        ctx.set_attr(run, "attrs", Attribute::Array(args.to_vec()));
    }
}

/// bufferizeSWLayerOp (bufferize_sw_ops_interface.cpp:109-224), the
/// non-DMA-convertible path. The `isDMAConvertibleSwOp` arm (:99-101,
/// :214-218 — MemPermute/SpaceToDepth/DepthToSpace/PerAxisTile →
/// `moveSwOpToCMX` under the `isLegalAndBeneficialConvertToDMA` gate,
/// convert_to_dma_utils.cpp:892-920) is a NAMED GAP: the gate's
/// isBeneficialForUsingPermuteDMA cost model + the later
/// ConvertSWLayersToDMA machinery are not translated. The corpus
/// evidence scopes it: zdec2's golden carries 21 shave tasks against
/// our 28-SW-op inventory (13 non-permute + 15 MemPermute) — the
/// MemPermutes largely land on the shave path in the reference too (the
/// plain-SW arm below IS the reference's outcome when the gate is
/// false); the remainder is the named split. SpaceToDepth/
/// DepthToSpace/PerAxisTile fail loudly — none reaches bufferization
/// on the corpus.
pub fn bufferize_sw_layer_op(
    ctx: &mut IrContext,
    op: OpId,
    pc: &PassContext,
) -> Result<(), PassError> {
    let name = ctx.op(op).name.clone();
    if matches!(
        name.op.as_str(),
        "SpaceToDepth" | "DepthToSpace" | "PerAxisTile"
    ) {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.{} at '{:?}' is isDMAConvertibleSwOp (bufferize_sw_ops_interface.cpp:99-101) \
                 — the moveSwOpToCMX/isLegalAndBeneficialConvertToDMA path is not translated",
                name.op,
                ctx.op(op).loc
            ),
        });
    }
    let _ = pc;

    // :118-121 — AuxiliaryBufferOpInterface: none of the corpus ops
    // carries aux buffers on this substrate (the AttentionDMA aux
    // operand is inserted by a skipped DefaultHW member — recorded in
    // the divergence ledger)
    // :123-128 — one output buffer per result (result mem space; DDR
    // on the corpus)
    let result_tys: Vec<crate::vpux::ir::NdType> = ctx
        .op(op)
        .results
        .iter()
        .map(|&r| ctx.value(r).ty.clone())
        .collect();
    let mut output_buffers: Vec<ValueId> = Vec::with_capacity(result_tys.len());
    for ty in &result_tys {
        // allocateBuffersOfType → memref.alloc (allocate_buffers.cpp:60-61);
        // the strided-layout drop (:29-32) is vacuous on the compact
        // corpus types
        let alloc = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty.clone()],
            ctx.op(op).loc.clone(),
            InsertPos::Before(op),
        );
        output_buffers.push(ctx.op(alloc).results[0]);
    }

    // :134 — the runtime kernel definition (idempotent)
    init_sw_kernel_runtime(ctx);

    // :139-142 — the builtin kernel function
    let kernel_info = get_kernel_info(ctx, op)?;
    let operands: Vec<ValueId> = ctx.op(op).operands.clone();
    let kernel_function =
        create_builtin_function(ctx, op, &operands, &output_buffers, &kernel_info);

    // :144-145 — VPUIP.SW.Kernel (ops.td:1135: inputs ++ output_buffs,
    // results mirror the output buffs; AttrSizedOperandSegments)
    let sw_kernel_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SW.Kernel"),
        operands
            .iter()
            .chain(output_buffers.iter())
            .copied()
            .collect(),
        result_tys,
        ctx.op(op).loc.clone(),
        InsertPos::Before(op),
    );
    ctx.set_attr(sw_kernel_op, "kernel_function", kernel_function);
    ctx.set_attr(
        sw_kernel_op,
        "tile_index",
        Attribute::Int {
            value: 0,
            width: 64,
        }, // :137 — TODO tile 0
    );
    ctx.set_attr(
        sw_kernel_op,
        "operandSegmentSizes",
        Attribute::IntArray(vec![
            operands.len() as i64,
            0,
            output_buffers.len() as i64,
            0,
        ]),
    );

    // :147-148 — the SwKernelRun body
    init_sw_kernel(
        ctx,
        sw_kernel_op,
        &operands,
        &output_buffers,
        &kernel_info.args,
    );

    // :212-218 — isDMAConvertibleSwOp is false on the corpus path, so
    // finalResults = the SW.Kernel's results (:212-213)
    // :220-222 — copyLoopAttributes/copyCustomKernelAttributes: no
    // loop/custom attrs exist on the corpus ops (vacuous, cited)
    let new_results: Vec<ValueId> = ctx.op(sw_kernel_op).results.clone();
    let old_results: Vec<ValueId> = ctx.op(op).results.clone();
    for (i, &old) in old_results.iter().enumerate() {
        ctx.replace_all_uses_with(old, new_results[i]);
    }
    ctx.erase_op(op);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn i8(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::I8, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// sw_kernel.cpp:3196-3210 + getKernelImpl :1068-1082 — the LLM
    /// form: [1,1,1,1536] f16 NCHW (W=1536 ∉ {64,128,256}) takes the
    /// plain rms_norm pair; the args are [eps, epsMode=ADD(0)].
    #[test]
    fn rms_kernel_info_the_llm_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 1, 1536], DimsOrder::NCHW));
        let gamma = ctx.add_block_arg(body, f16(vec![1536], DimsOrder::C));
        let mut b = OpBuilder::new(&mut ctx);
        let rms = b.create(
            OpName::new("VPU", "RMS"),
            vec![arg, gamma],
            vec![f16(vec![1, 1, 1, 1536], DimsOrder::NCHW)],
            body,
        );
        b.ctx()
            .set_attr(rms, "eps", crate::vpux::ir::Attribute::Float(1e-6));
        b.ctx().set_attr(
            rms,
            "epsMode",
            crate::vpux::ir::Attribute::Opaque("#IE.eps_mode<ADD>".into()),
        );
        let info = get_kernel_info(&ctx, rms).unwrap();
        assert_eq!(info.entry_name, "rms_norm");
        assert_eq!(info.source_file_name, "rms_norm.cpp");
        assert_eq!(info.layer_name, "rms_norm");
        assert_eq!(info.args.len(), 2);
        assert_eq!(
            info.args[0],
            crate::vpux::ir::Attribute::Float(1e-6),
            "the epsilon attr carried verbatim"
        );
        assert_eq!(
            info.args[1],
            crate::vpux::ir::Attribute::Int {
                value: 0,
                width: 64
            },
            "epsMode ADD = 0 (IE/attributes.td:76)"
        );
    }

    /// getKernelImpl :1075-1080 — F16 + NCHW + W in {64,128,256}
    /// selects rms_norm_p00 (not fired on the LLM graph — W=1536).
    #[test]
    fn rms_kernel_info_the_p00_arm() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 8, 1, 128], DimsOrder::NCHW));
        let gamma = ctx.add_block_arg(body, f16(vec![128], DimsOrder::C));
        let mut b = OpBuilder::new(&mut ctx);
        let rms = b.create(
            OpName::new("VPU", "RMS"),
            vec![arg, gamma],
            vec![f16(vec![1, 8, 1, 128], DimsOrder::NCHW)],
            body,
        );
        b.ctx()
            .set_attr(rms, "eps", crate::vpux::ir::Attribute::Float(1e-6));
        b.ctx().set_attr(
            rms,
            "epsMode",
            crate::vpux::ir::Attribute::Opaque("#IE.eps_mode<ADD>".into()),
        );
        let info = get_kernel_info(&ctx, rms).unwrap();
        assert_eq!(info.entry_name, "rms_norm_p00");
        assert_eq!(info.source_file_name, "rms_norm_p00.cpp");
    }

    /// getBitwiseKernelImpl :1140-1158 — the LLM form: [1,1,1,1] vs
    /// [1,1,1,1152] with the broadcast on the INNERMOST dim takes the
    /// plain eltwise_bitwise_and pair.
    #[test]
    fn bitwise_and_kernel_info_the_llm_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let i1 = ctx.add_block_arg(body, i8(vec![1, 1, 1, 1], DimsOrder::NCHW));
        let i2 = ctx.add_block_arg(body, i8(vec![1, 1, 1, 1152], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let and = b.create(
            OpName::new("VPU", "BitwiseAnd"),
            vec![i1, i2],
            vec![i8(vec![1, 1, 1, 1152], DimsOrder::NCHW)],
            body,
        );
        let info = get_kernel_info(&ctx, and).unwrap();
        assert_eq!(info.entry_name, "eltwise_bitwise_and");
        assert_eq!(info.source_file_name, "eltwise_bitwise_and.cpp");
        assert_eq!(info.layer_name, "eltwise_bitwise_and");
        assert!(info.args.is_empty());
    }

    /// Sin/Cos (:2585-2590), Tile (:2603-2608 — the repeats_value
    /// substrate spelling), ReduceSum (CASE_REDUCE :1171-1186 — the
    /// axes mapped through computeReverseMemDim).
    #[test]
    fn sin_cos_tile_reduce_sum_kernel_info() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 1, 128], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let sin = b.create(
            OpName::new("VPU", "Sin"),
            vec![arg],
            vec![f16(vec![1, 1, 1, 128], DimsOrder::NCHW)],
            body,
        );
        let info = get_kernel_info(b.ctx(), sin).unwrap();
        assert_eq!(info.entry_name, "activation_sin");
        assert_eq!(info.layer_name, "activation_sin");
        assert_eq!(info.source_file_name, "activation_sin.cpp");

        let cos = b.create(
            OpName::new("VPU", "Cos"),
            vec![arg],
            vec![f16(vec![1, 1, 1, 128], DimsOrder::NCHW)],
            body,
        );
        let info = get_kernel_info(b.ctx(), cos).unwrap();
        assert_eq!(info.entry_name, "activation_cos");

        // Tile: input [1,1,1,1152] -> [1,12,1,1152] with repeats
        // [1,12,1,1] (the SDPA mask_add broadcast's product)
        let mut b = OpBuilder::new(&mut ctx);
        let tile = b.create(
            OpName::new("VPU", "Tile"),
            vec![arg],
            vec![f16(vec![1, 12, 1, 1152], DimsOrder::NCHW)],
            body,
        );
        b.ctx().set_attr(
            tile,
            "repeats_value",
            crate::vpux::ir::Attribute::IntArray(vec![1, 12, 1, 1]),
        );
        let info = get_kernel_info(b.ctx(), tile).unwrap();
        assert_eq!(info.entry_name, "tile");
        assert_eq!(
            info.args[0],
            crate::vpux::ir::Attribute::Int {
                value: 4,
                width: 64
            },
            "repeats_size = 4"
        );
        assert_eq!(
            info.args[1],
            crate::vpux::ir::Attribute::IntArray(vec![1, 12, 1, 1])
        );

        // ReduceSum over axis 2 of an NCHW input: computeReverseMemDim
        // (logical 2 = H = mem position 2 of NCHW) -> 4-1-2 = 1
        let mut b = OpBuilder::new(&mut ctx);
        let rs = b.create(
            OpName::new("VPU", "ReduceSum"),
            vec![arg],
            vec![f16(vec![1, 1, 1, 128], DimsOrder::NCHW)],
            body,
        );
        b.ctx()
            .set_attr(rs, "keep_dims", crate::vpux::ir::Attribute::Bool(true));
        b.ctx().set_attr(
            rs,
            "axes_value",
            crate::vpux::ir::Attribute::IntArray(vec![2]),
        );
        let info = get_kernel_info(b.ctx(), rs).unwrap();
        assert_eq!(info.entry_name, "reduce_sum");
        assert_eq!(
            info.args[0],
            crate::vpux::ir::Attribute::Int {
                value: 1,
                width: 64
            },
            "keepDims"
        );
        assert_eq!(
            info.args[1],
            crate::vpux::ir::Attribute::Int {
                value: 1,
                width: 64
            },
            "axesValueSize"
        );
        assert_eq!(
            info.args[2],
            crate::vpux::ir::Attribute::IntArray(vec![1]),
            "the reverse-mem-dim mapped axis"
        );
    }
}
