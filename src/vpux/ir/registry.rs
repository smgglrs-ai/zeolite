//! The dialect registry: op definitions transcribed from the vpux tablegen
//! (.td) files. Per the substrate decision (docs/vpux-translation.md §3),
//! each entry cites BOTH the .td def (`npu_compiler/src/vpux_compiler/
//! tblgen/vpux/...`) and the semantic .cpp. The reference's codegen step
//! (mlir-tblgen → C++ Op classes) is a hand-transcription whose fidelity is
//! gated by the golden-blob byte-diff.
//!
//! Coverage policy (wave 3): the ops the CORPUS uses (the OV IR layer types
//! of the five compilable goldens map 1:1 onto IE op names through the
//! frontend's IE.cpp import) + the async/func infrastructure ops the CORE
//! ANALYSES walk + the VPU/VPUIP/VPURT core ops the scheduler-facing
//! analyses dispatch on. The full IE/VPU opsets (~220 ops each) are wave 4/5
//! work — `DialectRegistry::lookup` returning None is the honest signal.

use crate::vpux::ir::OpName;

/// What kind of tablegen def a registry entry transcribes. The supply
/// census counts interface/trait defs as "ops" (its mnemonic regex
/// matches any base whose name contains "Op" — 16 of IE's 237 rows are
/// `OpInterface<...>`/`NativeOpTrait<...>` defs in ops_interfaces.td);
/// the registry carries them with their true kind so pass-level
/// dispatch on an interface (`lookup_dialect("IE",
/// "LayerWithPostOpInterface")`) is first-class, not faked as an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Op,
    Interface,
    Trait,
}

/// One dialect's op registry entry, translated from tablegen. `td` cites
/// the .td def; `cpp` cites the semantic implementation the transcription
/// was checked against (OpInterface methods, verifiers, builders).
///
/// stage39-opsie: the tablegen STRUCTURE — the trait list, the
/// operand/result tuples, the attribute list, the region list — is
/// carried by the machine-transcribed entries (ie_ops_generated.rs);
/// the wave-3 curated entries leave it empty (their .td citations
/// carry it textually). The pass-level BEHAVIOR (inferReturnTypes,
/// verifiers) is separate work — see
/// docs/data/census/ie-behavioral-followups.tsv.
#[derive(Clone, Debug)]
pub struct OpDefinition {
    pub name: OpName,
    pub td: &'static str,
    pub cpp: &'static str,
    pub summary: &'static str,
    pub traits: &'static [&'static str],
    pub operands: &'static str,
    pub attributes: &'static str,
    pub results: &'static str,
    pub regions: &'static str,
    pub kind: OpKind,
}

impl OpDefinition {
    pub fn new(
        dialect: &str,
        op: &str,
        td: &'static str,
        cpp: &'static str,
        summary: &'static str,
    ) -> OpDefinition {
        OpDefinition {
            name: OpName::new(dialect, op),
            td,
            cpp,
            summary,
            traits: &[],
            operands: "",
            attributes: "",
            results: "",
            regions: "",
            kind: OpKind::Op,
        }
    }

    /// The full constructor the transcribed entries use: name,
    /// citations, and the tablegen structure (stage39-opsie).
    #[allow(clippy::too_many_arguments)]
    pub fn transcribed(
        dialect: &str,
        op: &str,
        td: &'static str,
        cpp: &'static str,
        summary: &'static str,
        traits: &'static [&'static str],
        operands: &'static str,
        attributes: &'static str,
        results: &'static str,
        regions: &'static str,
        kind: OpKind,
    ) -> OpDefinition {
        OpDefinition {
            name: OpName::new(dialect, op),
            td,
            cpp,
            summary,
            traits,
            operands,
            attributes,
            results,
            regions,
            kind,
        }
    }

    /// Trait/interface membership — the dispatch a pass consumer does
    /// with C++ `isa<IE::LayerWithPostOpInterface>(op)`. Tablegen
    /// spells the bracket-list members (e.g. `IE_EltwiseOp`,
    /// `Commutative`) and the `DeclareOpInterfaceMethods<X, ["m"]>`
    /// decls (normalized to `X(m1,m2)` by the transcriber).
    pub fn has_trait(&self, t: &str) -> bool {
        self.traits
            .iter()
            .any(|x| *x == t || x.starts_with(&format!("{t}(")))
    }

    /// The reference's IE::isViewLikeOp / ViewLikeOpInterface family
    /// (ops_interfaces.cpp:355) — the view-op passes dispatch on this.
    pub fn is_view_like(&self) -> bool {
        self.has_trait("ViewLikeOpInterface") || self.has_trait("IE_ViewLikeOpInterface")
    }
}

/// The dialect registry (mlir::DialectRegistry — registration only;
/// construction order is load-bearing, see init/ in the reference: the vpux
/// compiler init registers dialects before pipelines).
#[derive(Default)]
pub struct DialectRegistry {
    pub ops: Vec<OpDefinition>,
}

impl DialectRegistry {
    /// Register a def. stage39-opsie: re-registering an already-present
    /// name MERGES instead of duplicating — the transcribed structure
    /// (traits/operands/results) fills a curated entry without
    /// overwriting its citations or summary, and a curated re-register
    /// of a transcribed entry keeps the structure. (OPSVPU RECONCILE:
    /// additive semantics — first registration's citations win.)
    pub fn register(&mut self, def: OpDefinition) {
        if let Some(existing) = self
            .ops
            .iter_mut()
            .find(|d| d.name.dialect == def.name.dialect && d.name.op == def.name.op)
        {
            if existing.traits.is_empty() {
                existing.traits = def.traits;
            }
            if existing.operands.is_empty() {
                existing.operands = def.operands;
            }
            if existing.attributes.is_empty() {
                existing.attributes = def.attributes;
            }
            if existing.results.is_empty() {
                existing.results = def.results;
            }
            if existing.regions.is_empty() {
                existing.regions = def.regions;
            }
            return;
        }
        self.ops.push(def);
    }

    pub fn lookup(&self, name: &OpName) -> Option<&OpDefinition> {
        self.ops
            .iter()
            .find(|d| d.name.dialect == name.dialect && d.name.op == name.op)
    }

    pub fn lookup_dialect(&self, dialect: &str, op: &str) -> Option<&OpDefinition> {
        self.ops
            .iter()
            .find(|d| d.name.dialect == dialect && d.name.op == op)
    }
}

/// The vpux dialects in dependency order (the reference's init chain:
/// src/vpux_compiler/src/init — ELF < VPURT < VPUIP < VPU < IE, per dialect
/// conversion targets). Counts are C++ lines in the reference tree
/// (translation-wave keys, docs/vpux-translation.md §5).
pub const VPUX_DIALECTS: &[(&str, &str, &str)] = &[
    // (dialect, tblgen root, reference .cpp+hpp lines incl. passes)
    ("IE", "tblgen/vpux/compiler/dialect/IE", "157,047"),
    ("VPU", "tblgen/vpux/compiler/dialect/VPU", "140,708"),
    ("VPUIP", "tblgen/vpux/compiler/dialect/VPUIP", "82,153"),
    ("VPURT", "tblgen/vpux/compiler/dialect/VPURT", "11,752"),
    ("const", "tblgen/vpux/compiler/dialect/const", "9,829"),
    (
        "VPUMI40XX",
        "tblgen/vpux/compiler/dialect/VPUMI40XX",
        "6,581",
    ),
    ("Shave", "tblgen/vpux/compiler/dialect/Shave", "2,902"),
    (
        "VPURegMapped",
        "tblgen/vpux/compiler/dialect/VPURegMapped",
        "1,186",
    ),
    ("bytecode", "tblgen/vpux/compiler/dialect/bytecode", "3,805"),
    ("ELF", "tblgen/vpux/compiler/dialect/ELF", "3,441"),
    ("HostExec", "tblgen/vpux/compiler/dialect/HostExec", "2,291"),
];

/// The IE ops used by the CORPUS (zattn-rope/gqa-rot/m4, zdec2, mnist-12,
/// deepseek-r1-1.5b): the layer `type=` strings in the corpus OV IR xmls
/// map through the frontend import (frontend/IE.cpp + the IE op builders)
/// onto these .td defs.
#[allow(dead_code)]
const IE_CORPUS_TD: &str = "tblgen/vpux/compiler/dialect/IE/ops";
#[allow(dead_code)]
const IE_CORPUS_CPP: &str = "src/vpux_compiler/src/dialect/IE";

fn ie_corpus_defs() -> Vec<OpDefinition> {
    use OpDefinition as D;
    vec![
        // eltwise.td — zdec2 (Add/Multiply), mnist-12 (Add), deepseek
        D::new(
            "IE",
            "Add",
            "IE/ops/eltwise.td def IE_AddOp",
            "IE/IR/ops.cpp (eltwise verifiers)",
            "elementwise addition",
        ),
        D::new(
            "IE",
            "Multiply",
            "IE/ops/eltwise.td def IE_MultiplyOp",
            "IE/IR/ops.cpp",
            "elementwise multiplication",
        ),
        D::new(
            "IE",
            "Subtract",
            "IE/ops/eltwise.td def IE_SubtractOp",
            "IE/IR/ops.cpp",
            "elementwise subtraction",
        ),
        D::new(
            "IE",
            "Divide",
            "IE/ops/eltwise.td def IE_DivideOp",
            "IE/IR/ops.cpp",
            "elementwise division",
        ),
        D::new(
            "IE",
            "Power",
            "IE/ops/eltwise.td def IE_PowerOp",
            "IE/IR/ops.cpp",
            "elementwise power (deepseek)",
        ),
        // activation.td — zdec2 (Sigmoid/Swish), mnist-12 (ReLU)
        D::new(
            "IE",
            "ReLU",
            "IE/ops/activation.td def IE_ReLUOp",
            "IE/IR/ops.cpp",
            "rectified linear unit",
        ),
        D::new(
            "IE",
            "Sigmoid",
            "IE/ops/activation.td def IE_SigmoidOp",
            "IE/IR/ops.cpp",
            "sigmoid activation",
        ),
        D::new(
            "IE",
            "Swish",
            "IE/ops/activation.td def IE_SwishOp",
            "IE/IR/ops.cpp",
            "swish activation (deepseek)",
        ),
        D::new(
            "IE",
            "Elu",
            "IE/ops/activation.td def IE_EluOp",
            "IE/IR/ops.cpp",
            "exponential linear unit",
        ),
        D::new(
            "IE",
            "Clamp",
            "IE/ops/arithmetic.td def IE_ClampOp",
            "IE/IR/ops.cpp",
            "clamp to [min,max]",
        ),
        // arithmetic.td — deepseek math ops
        D::new(
            "IE",
            "Sin",
            "IE/ops/arithmetic.td def IE_SinOp",
            "IE/IR/ops.cpp",
            "sine (RoPE internals)",
        ),
        D::new(
            "IE",
            "Cos",
            "IE/ops/arithmetic.td def IE_CosOp",
            "IE/IR/ops.cpp",
            "cosine (RoPE internals)",
        ),
        D::new(
            "IE",
            "Sqrt",
            "IE/ops/arithmetic.td def IE_SqrtOp",
            "IE/IR/ops.cpp",
            "square root (RMSNorm pattern)",
        ),
        D::new(
            "IE",
            "Negative",
            "IE/ops/arithmetic.td def IE_NegativeOp",
            "IE/IR/ops.cpp",
            "negation",
        ),
        D::new(
            "IE",
            "Abs",
            "IE/ops/arithmetic.td def IE_AbsOp",
            "IE/IR/ops.cpp",
            "absolute value",
        ),
        D::new(
            "IE",
            "Log",
            "IE/ops/arithmetic.td def IE_LogOp",
            "IE/IR/ops.cpp",
            "natural logarithm",
        ),
        D::new(
            "IE",
            "Exp",
            "IE/ops/arithmetic.td def IE_ExpOp",
            "IE/IR/ops.cpp",
            "exponential",
        ),
        D::new(
            "IE",
            "Floor",
            "IE/ops/arithmetic.td def IE_FloorOp",
            "IE/IR/ops.cpp",
            "floor",
        ),
        D::new(
            "IE",
            "Ceiling",
            "IE/ops/arithmetic.td def IE_CeilingOp",
            "IE/IR/ops.cpp",
            "ceiling",
        ),
        D::new(
            "IE",
            "Round",
            "IE/ops/arithmetic.td def IE_RoundOp",
            "IE/IR/ops.cpp",
            "round half to even",
        ),
        D::new(
            "IE",
            "Erf",
            "IE/ops/arithmetic.td def IE_ErfOp",
            "IE/IR/ops.cpp",
            "error function (Gelu)",
        ),
        // comparison.td / bitwise.td — deepseek
        D::new(
            "IE",
            "LessEqual",
            "IE/ops/comparison.td def IE_LessEqualOp",
            "IE/IR/ops.cpp",
            "less-or-equal comparison",
        ),
        D::new(
            "IE",
            "BitwiseAnd",
            "IE/ops/bitwise.td def IE_BitwiseAndOp",
            "IE/IR/ops.cpp",
            "bitwise and",
        ),
        // data_movement.td
        D::new(
            "IE",
            "Transpose",
            "IE/ops/data_movement.td def IE_TransposeOp",
            "IE/IR/ops.cpp",
            "dim permutation (zdec2)",
        ),
        D::new(
            "IE",
            "Concat",
            "IE/ops/data_movement.td def IE_ConcatOp",
            "IE/IR/ops.cpp",
            "concatenate along an axis",
        ),
        D::new(
            "IE",
            "Split",
            "IE/ops/data_movement.td def IE_SplitOp",
            "IE/IR/ops.cpp",
            "split along an axis (zdec2 QKV)",
        ),
        D::new(
            "IE",
            "Slice",
            "IE/ops/data_movement.td def IE_SliceOp",
            "IE/IR/ops.cpp",
            "static sub-view (deepseek)",
        ),
        D::new(
            "IE",
            "Gather",
            "IE/ops/data_movement.td def IE_GatherOp",
            "IE/IR/ops.cpp",
            "gather by indices (zdec2 embedding)",
        ),
        D::new(
            "IE",
            "Broadcast",
            "IE/ops/data_movement.td def IE_BroadcastOp",
            "IE/IR/ops.cpp",
            "broadcast to a shape (deepseek)",
        ),
        D::new(
            "IE",
            "Pad",
            "IE/ops/data_movement.td def IE_PadOp",
            "IE/IR/ops.cpp",
            "static padding",
        ),
        // shape_manipulation.td
        D::new(
            "IE",
            "Reshape",
            "IE/ops/shape_manipulation.td def IE_ReshapeOp",
            "IE/IR/ops.cpp",
            "reshape (zdec2, mnist-12)",
        ),
        D::new(
            "IE",
            "Squeeze",
            "IE/ops/shape_manipulation.td def IE_SqueezeOp",
            "IE/IR/ops.cpp",
            "drop unit dims (deepseek)",
        ),
        D::new(
            "IE",
            "Unsqueeze",
            "IE/ops/shape_manipulation.td def IE_UnsqueezeOp",
            "IE/IR/ops.cpp",
            "add unit dims (deepseek)",
        ),
        D::new(
            "IE",
            "ShapeOf",
            "IE/ops/shape_manipulation.td def IE_ShapeOfOp",
            "IE/IR/ops.cpp",
            "shape as a tensor (deepseek)",
        ),
        // data_type.td
        D::new(
            "IE",
            "Convert",
            "IE/ops/data_type.td def IE_ConvertOp",
            "IE/IR/ops.cpp",
            "element-type conversion (deepseek)",
        ),
        // reduce.td — deepseek
        D::new(
            "IE",
            "ReduceMax",
            "IE/ops/reduce.td def IE_ReduceMaxOp",
            "IE/IR/ops.cpp",
            "max reduction",
        ),
        D::new(
            "IE",
            "ReduceMean",
            "IE/ops/reduce.td def IE_ReduceMeanOp",
            "IE/IR/ops.cpp",
            "mean reduction (deepseek norm)",
        ),
        D::new(
            "IE",
            "ReduceProd",
            "IE/ops/reduce.td def IE_ReduceProdOp",
            "IE/IR/ops.cpp",
            "product reduction (deepseek)",
        ),
        // pooling.td / convolution.td — mnist-12, zattn
        D::new(
            "IE",
            "MaxPool",
            "IE/ops/pooling.td def IE_MaxPoolOp",
            "IE/IR/ops.cpp",
            "max pooling (mnist-12)",
        ),
        D::new(
            "IE",
            "Convolution",
            "IE/ops/convolution.td def IE_ConvolutionOp",
            "IE/IR/ops.cpp",
            "2D+ convolution (mnist-12)",
        ),
        D::new(
            "IE",
            "MatMul",
            "IE/ops/convolution.td def IE_MatMulOp",
            "IE/IR/ops.cpp",
            "matrix multiplication (zattn-m4, zdec2)",
        ),
        // specialized.td — the attention ops
        D::new(
            "IE",
            "RoPE",
            "IE/ops/specialized.td def IE_RoPEOp",
            "IE/IR/ops.cpp",
            "rotary position embedding (zattn, zdec2)",
        ),
        D::new(
            "IE",
            "GroupQueryAttention",
            "IE/ops/specialized.td def IE_GroupQueryAttentionOp",
            "IE/IR/ops.cpp",
            "GQA attention (zattn-gqa-rot)",
        ),
        D::new(
            "IE",
            "FlashSDPA",
            "IE/ops/specialized.td def IE_FlashSDPAOp (specialized.td:461-466)",
            "IE/IR/ops.cpp",
            "scaled dot-product attention (deepseek SDPA)",
        ),
        D::new(
            "IE",
            "Range",
            "IE/ops/specialized.td def IE_RangeOp",
            "IE/IR/ops.cpp",
            "arange generation (deepseek)",
        ),
        D::new(
            "IE",
            "Select",
            "IE/ops/specialized.td def IE_SelectOp",
            "IE/IR/ops.cpp",
            "element select by mask (deepseek)",
        ),
        D::new(
            "IE",
            "ReadValue",
            "IE/ops/specialized.td def IE_ReadValueOp",
            "IE/IR/ops.cpp",
            "read variable (deepseek KV init)",
        ),
        D::new(
            "IE",
            "Assign",
            "IE/ops/specialized.td def IE_AssignOp",
            "IE/IR/ops.cpp",
            "assign variable (deepseek KV write)",
        ),
        D::new(
            "IE",
            "Softmax",
            "IE/ops/activation.td def IE_SoftMaxOp",
            "IE/IR/ops.cpp",
            "softmax over an axis (zdec2) — fixed citation: SoftMaxOp is an activation.td def",
        ),
        // ---- wave 4 (IE dialect lowering): the ops the translated IE
        // passes create or match. Citations are the .td defs +
        // semantic .cpp of each op. ----
        D::new(
            "IE",
            "SoftMax",
            "IE/ops/activation.td def IE_SoftMaxOp",
            "IE/IR/ops.cpp",
            "softmax over an axis — the registered op-name spelling (reshape_matmul_inputs.cpp:342 IE::SoftMaxOp)",
        ),
        D::new(
            "IE",
            "FullyConnected",
            "IE/ops/convolution.td def IE_FullyConnectedOp",
            "IE/IR/ops.cpp",
            "2D fully-connected GEMM (CollapseBatch target, reshape_matmul_inputs.cpp:209)",
        ),
        D::new(
            "IE",
            "StridedSlice",
            "IE/ops/data_movement.td def IE_StridedSliceOp",
            "IE/IR/ops.cpp",
            "strided slice (ConvertVariadicSplitToStridedSlice target, convert_variadic_split_to_strided_slice.cpp:70)",
        ),
        D::new(
            "IE",
            "VariadicSplit",
            "IE/ops/data_movement.td def IE_VariadicSplitOp",
            "IE/IR/ops.cpp",
            "variadic split (ConvertVariadicSplitToStridedSlice source)",
        ),
        D::new(
            "IE",
            "PermuteCast",
            "IE/ops/specialized.td def IE_PermuteCastOp",
            "IE/IR/ops.cpp",
            "layout cast (ConvertMatMulToConv wrapper, convert_matmul_to_conv_and_permutecast.cpp:136)",
        ),
        D::new(
            "IE",
            "MaxPool8",
            "IE/ops/pooling.td def IE_MaxPool8Op",
            "IE/IR/ops.cpp",
            "opset8 max pooling (the mnist-12 import spelling)",
        ),
        D::new(
            "IE",
            "AffineReshape",
            "IE/ops/shape_manipulation.td def IE_AffineReshapeOp",
            "IE/IR/ops.cpp",
            "affine reshape (view-like chain pass target)",
        ),
    ]
}

/// The async-dialect + func infrastructure ops the CORE analyses walk
/// (async_deps_info iterates async.execute / async.await; the network body
/// lives in a func.func). These are MLIR-core dialects — cited to the llvm
/// .td the reference pins, NOT translated from them (substrate decision).
fn infrastructure_defs() -> Vec<OpDefinition> {
    use OpDefinition as D;
    vec![
        D::new(
            "async",
            "execute",
            "llvm mlir/include/mlir/Dialect/Async/IR/AsyncOps.td def AsyncExecuteOp",
            "async_deps_info.cpp:161-207 (the consumer this substrate mirrors)",
            "asynchronous region execution — one scheduled task",
        ),
        D::new(
            "async",
            "await",
            "llvm mlir/include/mlir/Dialect/Async/IR/AsyncOps.td def AsyncAwaitOp",
            "async_deps_info.cpp:172-183",
            "await an async token/value",
        ),
        D::new(
            "func",
            "func",
            "llvm mlir/include/mlir/Dialect/Func/IR/FuncOps.td def FuncOp",
            "the network body container (AsyncDepsInfo ctor takes func::FuncOp)",
            "function definition",
        ),
        D::new(
            "builtin",
            "module",
            "llvm mlir/include/mlir/IR/BuiltinOps.td def ModuleOp",
            "allocation_info.cpp:27 getParentOfType<mlir::ModuleOp>",
            "top-level symbol table",
        ),
    ]
}

/// The VPU/VPUIP/VPURT core ops the scheduler-facing analyses dispatch on
/// (execution_group_analysis walks VPUIP::SwKernelOp / NCEClusterTaskOp /
/// DPUTaskOp; mem/control-edge code walks VPUIP::SubViewOp /
/// StaticAllocOp; VPURT task queues key on VPURT::TaskOp).
fn scheduler_facing_defs() -> Vec<OpDefinition> {
    use OpDefinition as D;
    vec![
        // VPU — the scheduler-facing dialect (post IE->VPU lowering)
        D::new(
            "VPU",
            "Convolution",
            "VPU/ops/convolution.td def VPU_ConvolutionOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU convolution",
        ),
        D::new(
            "VPU",
            "MatMul",
            "VPU/ops/convolution.td def VPU_MatMulOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU matmul",
        ),
        D::new(
            "VPU",
            "Add",
            "VPU/ops/eltwise.td def VPU_AddOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU eltwise add",
        ),
        D::new(
            "VPU",
            "Multiply",
            "VPU/ops/eltwise.td def VPU_MultiplyOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU eltwise multiply",
        ),
        D::new(
            "VPU",
            "Subtract",
            "VPU/ops/eltwise.td def VPU_SubtractOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU eltwise subtract",
        ),
        D::new(
            "VPU",
            "Divide",
            "VPU/ops/eltwise.td def VPU_DivideOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU eltwise divide",
        ),
        D::new(
            "VPU",
            "Clamp",
            "VPU/ops/arithmetic.td def VPU_ClampOp",
            "dialect/VPU/IR/ops.cpp",
            "DPU clamp (ReLU class)",
        ),
        D::new(
            "VPU",
            "Concat",
            "VPU/ops/data_movement.td def VPU_ConcatOp",
            "dialect/VPU/IR/ops.cpp",
            "concat (DMA-per-axis)",
        ),
        D::new(
            "VPU",
            "Convert",
            "VPU/ops/data_type.td def VPU_ConvertOp",
            "dialect/VPU/IR/ops.cpp",
            "type conversion",
        ),
        D::new(
            "VPU",
            "Copy",
            "VPU/ops/data_movement.td def VPU_CopyOp",
            "dialect/VPU/IR/ops.cpp",
            "explicit buffer copy",
        ),
        D::new(
            "VPU",
            "Broadcast",
            "VPU/ops/data_movement.td def VPU_BroadcastOp",
            "dialect/VPU/IR/ops.cpp",
            "broadcast",
        ),
        D::new(
            "VPU",
            "AffineReshape",
            "VPU/ops/shape_manipulation.td def VPU_AffineReshapeOp",
            "dialect/VPU/IR/ops.cpp",
            "stride-preserving reshape",
        ),
        D::new(
            "VPU",
            "Attention",
            "VPU/ops/specialized.td def VPU_AttentionOp",
            "dialect/VPU/IR/ops.cpp",
            "SDPA (37XX; 40XX decomposes)",
        ),
        // VPUIP — the inference-pipeline dialect
        D::new(
            "VPUIP",
            "NCEClusterTask",
            "VPUIP/ops.td def VPUIP_NCEClusterTaskOp",
            "dialect/VPUIP/IR/ops.cpp",
            "one DPU cluster task (variants = DPUTask regions)",
        ),
        D::new(
            "VPUIP",
            "DPUTask",
            "VPUIP/ops.td def VPUIP_DPUTaskOp",
            "dialect/VPUIP/IR/ops.cpp",
            "one DPU variant inside a cluster task",
        ),
        D::new(
            "VPUIP",
            "PPETask",
            "VPUIP/ops.td def VPUIP_PPETaskOp",
            "dialect/VPUIP/IR/ops.cpp",
            "post-processing element task",
        ),
        D::new(
            "VPUIP",
            "SwKernel",
            "VPUIP/ops.td def VPUIP_SwKernelOp",
            "dialect/VPUIP/IR/ops.cpp",
            "SHAVE kernel invocation (SW stages)",
        ),
        D::new(
            "VPUIP",
            "SwKernelRun",
            "VPUIP/ops.td def VPUIP_SwKernelRunOp",
            "dialect/VPUIP/IR/ops.cpp",
            "one SHAVE kernel run (execution groups count these)",
        ),
        D::new(
            "VPUIP",
            "NNDMA",
            "VPUIP/ops.td def VPUIP_NNDMAOp",
            "dialect/VPUIP/IR/ops.cpp",
            "NN DMA copy task",
        ),
        D::new(
            "VPUIP",
            "SubView",
            "VPUIP/ops.td def VPUIP_SubViewOp",
            "dialect/VPUIP/IR/ops.cpp",
            "static sub-view of a buffer (control-edge SubView chain)",
        ),
        D::new(
            "VPUIP",
            "StaticAlloc",
            "VPUIP/ops.td def VPUIP_StaticAllocOp",
            "dialect/VPUIP/IR/ops.cpp",
            "fixed-address allocation (linear-scan isFixedAlloc)",
        ),
        // VPURT — the runtime dialect (what the blob encodes)
        D::new(
            "VPURT",
            "task",
            "VPURT/ops.td def VPURT_TaskOp",
            "dialect/VPURT/IR/task.cpp (getTaskOpQueues / TaskQueueType)",
            "runtime task with wait/update barrier lists",
        ),
        D::new(
            "VPURT",
            "DeclareBuffer",
            "VPURT/ops.td def VPURT_DeclareBufferOp",
            "dialect/VPURT/IR/ops.cpp",
            "declared buffer slot",
        ),
        D::new(
            "VPURT",
            "ConfigureBarrier",
            "VPURT/ops.td def VPURT_ConfigureBarrierOp",
            "dialect/VPURT/IR/ops.cpp",
            "barrier config record",
        ),
        D::new(
            "VPURT",
            "DeclareVirtualBarrier",
            "VPURT/ops.td def VPURT_DeclareVirtualBarrierOp",
            "dialect/VPURT/IR/ops.cpp",
            "virtual barrier declaration",
        ),
        D::new(
            "VPURT",
            "SWRunTime",
            "VPURT/ops.td def VPURT_SWRunTimeOp",
            "dialect/VPURT/IR/ops.cpp",
            "SHAVE runtime section op",
        ),
    ]
}

/// The wave-6 backend surface: the VPUIP_TaskOp async-layer family
/// (wrap_into_async_regions dispatches on this interface membership) +
/// the pure-view family + the VPURT alloc pair. Registry presence only —
/// the pass bodies live in backend/vpux_ip + backend/vpurt.
fn backend_task_defs() -> Vec<OpDefinition> {
    use OpDefinition as D;
    let mut v: Vec<OpDefinition> = Vec::new();
    // NOTE: Box::leak turns the formatted .td citation into the
    // &'static str OpDefinition carries — a handful of bytes per registry
    // build (one build per process).
    // the VPUIP_TaskOp class members (ops.td:44-62 attaches
    // VPUIP_AsyncLayerOpInterface to every one)
    for (op, line) in [
        ("NNDMA", 68),
        ("PermuteDMA", 167),
        ("GatherDMA", 232),
        ("ConvertDMA", 329),
        ("DecompressDMA", 392),
        ("CompressDMA", 480),
        ("SyncDMA", 553),
        ("ReadOnlyDMA", 602),
        ("NCEClusterTask", 758),
        ("SW.Kernel", 1135),
        ("SpaceToDepthDMA", 1319),
        ("PerAxisTileDMA", 1382),
        ("DepthToSpaceDMA", 1445),
        ("ExpandDMA", 2316),
        ("UpsamplingDMA", 2380),
        ("BarProgDMA", 2651),
        ("FetchDMA", 2702),
        ("EnqueueDMA", 2753),
        ("SkipDMA", 2804),
    ] {
        v.push(D::new(
            "VPUIP",
            op,
            Box::leak(format!("VPUIP/ops.td:{line} (VPUIP_TaskOp class)").into_boxed_str()),
            "dialect/VPUIP/IR/ops.cpp + ops_interfaces.cpp (AsyncLayerOpInterface)",
            "async-wrappable task op (WrapIntoAsyncRegions)",
        ));
    }
    // the pure-view family (isPureViewOp, ops_interfaces.cpp:363-366)
    for (op, line) in [
        ("DistributedCast", 1512),
        ("NonDistributedCast", 1545),
        ("SubView", 1578),
        ("ConcatView", 1656),
        ("PermuteCast", 1694),
        ("QuantizeCast", 1755),
        ("GenericReshape", 1791),
        ("ShapeCast", 1947),
        ("ViewOp", 2245),
        ("Expand", 2275),
        ("ExtractFlatSlice", 2447),
        ("GroupBoundedBuffer", 2527),
        ("UngroupBoundedBuffer", 2567),
    ] {
        v.push(D::new(
            "VPUIP",
            op,
            Box::leak(format!("VPUIP/ops.td:{line}").into_boxed_str()),
            "dialect/VPUIP/IR/ops.cpp + ops_interfaces.cpp (ViewLikeOpInterface)",
            "pure view op (MoveViewOpsIntoAsyncRegions)",
        ));
    }
    // the VPURT alloc pair (the DeclarationOp trait members of VPURT/
    // ops.td:301/:329 — MoveDeclarationsToTop moves them to the top)
    v.push(D::new(
        "VPURT",
        "Alloc",
        "VPURT/ops.td:301 def VPURT_Alloc",
        "dialect/VPURT/IR/ops/alloc.cpp",
        "runtime buffer alloc (DeclarationOp)",
    ));
    v.push(D::new(
        "VPURT",
        "AllocDistributed",
        "VPURT/ops.td:329 def VPURT_AllocDistributed",
        "dialect/VPURT/IR/ops/alloc_distributed.cpp",
        "distributed alloc (DeclarationOp)",
    ));
    v
}

/// Build the wave-3 registry (corpus + infrastructure + scheduler-facing
/// core). Construction order mirrors the reference init chain:
/// infrastructure < VPURT < VPUIP < VPU < IE. stage39-opsie: the FULL IE
/// def surface (all 237 supply rows — ops + interface/trait defs) is
/// registered after the curated corpus entries; the merge in `register`
/// fills their structure into the curated entries.
pub fn wave3_registry() -> DialectRegistry {
    let mut reg = DialectRegistry::default();
    for d in infrastructure_defs() {
        reg.register(d);
    }
    for d in scheduler_facing_defs() {
        reg.register(d);
    }
    for d in backend_task_defs() {
        reg.register(d);
    }
    // stage39-opsvpu: the FULL VPU op table (242 defs, generated by
    // scripts/vpux-gen-vpu-ops.py) — the vocabulary batch of the
    // 100%-coverage program. Registered AFTER the corpus defs (skipping
    // every name the corpus/infrastructure sets already carry) so the
    // corpus entries — which carry the conversion-pattern citations —
    // win `lookup`; the full table only fills the names nothing else
    // uses. Definitions, not behavior: `lookup` resolving is the honest
    // signal, verifiers/builders are recorded follow-ups.
    // OPSIE/LIT RECONCILE: keep this additive when the IE batch lands.
    for d in vpu_corpus_defs() {
        reg.register(d);
    }
    for d in ie_corpus_defs() {
        reg.register(d);
    }
    // both generated batches, additive (corpus defs registered above
    // win lookup; the full tables only fill unused names)
    for d in crate::vpux::dialect::vpu::op_defs::vpu_op_defs() {
        if reg.lookup(&d.op.name).is_none() {
            reg.register(d.op);
        }
    }
    // register() MERGES on collision: the curated entries (registered
    // above) win the citations, the generated table fills in the
    // structure — the ie_ops_generated tests pin this
    for d in crate::vpux::ir::ie_ops_generated::ie_full_defs() {
        reg.register(d);
    }
    // stage39-opsrest: the FINAL remaining-dialects table (all 473
    // non-IE/VPU supply rows — VPUIP, VPUIPDPU, VPURT, Const, Shave,
    // VPURegMapped, bytecode, ELF, ELFNPU37XX, VPUMI37XX/40XX, VPUASM,
    // Core, Config, Net, HostExec, NPUReg40/50/60XX), generated by
    // scripts/opsrest-td-transcribe.py. Same merge semantics: the
    // curated/infrastructure entries above win their citations, this
    // table fills everything else. Definitions, not behavior —
    // the ledger records the follow-up debt.
    // LIT/DSIMPORT RECONCILE: keep this loop additive; the table is
    // regenerated atomically by the census scripts.
    for d in crate::vpux::ir::opsrest_generated::opsrest_full_defs() {
        reg.register(d);
    }
    reg
}

/// The VPU ops the CORPUS crosses the IE→VPU boundary with — the
/// convert-layers-to-VPU pattern targets (conversion/rewriters/
/// convert_layers_to_VPU.td + convert_layers_to_VPU.cpp's explicit
/// rewrites) — plus the NCE ops the ConvertIEToVPUNCE strategy
/// dispatches on (registry presence only; their conversion patterns are
/// wave-5 gaps).
fn vpu_corpus_defs() -> Vec<OpDefinition> {
    use OpDefinition as D;
    vec![
        D::new(
            "VPU",
            "SoftMax",
            "VPU/ops/normalization.td def VPU_SoftMaxOp",
            "dialect/VPU/IR/ops.cpp",
            "softmax (RewriteSoftMax)",
        ),
        D::new(
            "VPU",
            "ReLU",
            "VPU/ops/activation.td def VPU_ReLUOp",
            "dialect/VPU/IR/ops.cpp",
            "ReLU (RewriteReLU)",
        ),
        D::new(
            "VPU",
            "Sigmoid",
            "VPU/ops/activation.td def VPU_SigmoidOp",
            "dialect/VPU/IR/ops.cpp",
            "sigmoid (RewriteSigmoid)",
        ),
        D::new(
            "VPU",
            "Swish",
            "VPU/ops/activation.td def VPU_SwishOp",
            "dialect/VPU/IR/ops.cpp",
            "swish (RewriteSwish)",
        ),
        D::new(
            "VPU",
            "Reshape",
            "VPU/ops/shape_manipulation.td def VPU_ReshapeOp",
            "dialect/VPU/IR/ops.cpp",
            "reshape (RewriteReshape)",
        ),
        D::new(
            "VPU",
            "PermuteCast",
            "VPU/ops/data_movement.td def VPU_PermuteCastOp",
            "dialect/VPU/IR/ops.cpp",
            "order cast (RewritePermuteCast)",
        ),
        D::new(
            "VPU",
            "Gather",
            "VPU/ops/data_movement.td def VPU_GatherOp",
            "dialect/VPU/IR/ops.cpp",
            "gather (RewriteGather)",
        ),
        D::new(
            "VPU",
            "RoPE",
            "VPU/ops/specialized.td def VPU_RoPEOp",
            "dialect/VPU/IR/ops.cpp",
            "rotary position embedding (RewriteRoPE)",
        ),
        D::new(
            "VPU",
            "Split",
            "VPU/ops/data_movement.td def VPU_SplitOp",
            "dialect/VPU/IR/ops.cpp",
            "split (SplitRewrite)",
        ),
        D::new(
            "VPU",
            "MaxPool8",
            "VPU/ops/pooling.td def VPU_MaxPool8Op",
            "dialect/VPU/IR/ops.cpp",
            "maxpool v8 (MaxPool8Rewrite)",
        ),
        D::new(
            "VPU",
            "AttentionDMA",
            "VPU/ops/specialized.td def VPU_AttentionDMAOp",
            "dialect/VPU/IR/ops.cpp",
            "DMA attention (AttentionDMARewrite)",
        ),
        // The NCE strategy names (ConvertIEToVPUNCE)
        D::new(
            "VPU",
            "NCE.Convolution",
            "VPU/ops/nce.td def VPU_NCEConvolutionOp",
            "dialect/VPU/IR/ops/nce_convolution.cpp",
            "NCE convolution (ConvToNCE)",
        ),
        D::new(
            "VPU",
            "NCE.CompressConvolution",
            "VPU/ops/nce.td def VPU_NCECompressConvolutionOp",
            "dialect/VPU/IR/ops/nce_compress_convolution.cpp",
            "compressed-channel NCE conv (ConvToNCE)",
        ),
        D::new(
            "VPU",
            "NCE.MatMul",
            "VPU/ops/nce.td def VPU_NCEMatMulOp",
            "dialect/VPU/IR/ops/nce_matmul.cpp",
            "NCE matmul (MatMulToNCE; isSupported translated)",
        ),
        D::new(
            "VPU",
            "NCE.Eltwise",
            "VPU/ops/nce.td def VPU_NCEEltwiseOp",
            "dialect/VPU/IR/ops/nce_eltwise.cpp",
            "NCE eltwise (EltwiseToNCE)",
        ),
        D::new(
            "VPU",
            "NCE.Permute",
            "VPU/ops/nce.td def VPU_NCEPermuteOp",
            "dialect/VPU/IR/ops/nce_permute.cpp",
            "NCE permute (PermuteQuantizeToNCEPermute)",
        ),
        D::new(
            "VPU",
            "NCE.MaxPool",
            "VPU/ops/nce.td def VPU_NCEMaxPoolOp",
            "dialect/VPU/IR/ops/nce_max_pool.cpp",
            "NCE maxpool (MaxPoolToNCE)",
        ),
        D::new(
            "VPU",
            "NCE.AveragePool",
            "VPU/ops/nce.td def VPU_NCEAveragePoolOp",
            "dialect/VPU/IR/ops/nce_average_pool.cpp",
            "NCE avgpool (AveragePoolToNCE)",
        ),
        D::new(
            "VPU",
            "NCE.Interpolate",
            "VPU/ops/nce.td def VPU_NCEInterpolateOp",
            "dialect/VPU/IR/ops/nce_interpolate.cpp",
            "NCE interpolate (ConvertNCEInterpolateToDW consumer)",
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_lookup() {
        let reg = wave3_registry();
        // every corpus IE op resolves, with both citations non-empty
        for name in [
            "Add",
            "MatMul",
            "RoPE",
            "GroupQueryAttention",
            "Softmax",
            "Convolution",
            "FlashSDPA",
        ] {
            let def = reg.lookup_dialect("IE", name).expect(name);
            assert!(
                def.td.contains("IE/ops/"),
                "{} td citation: {}",
                name,
                def.td
            );
            assert!(!def.cpp.is_empty());
        }
        assert!(reg.lookup_dialect("IE", "NotARealOp").is_none()); // honest miss
        assert!(reg.lookup_dialect("async", "execute").is_some());
        assert!(reg.lookup_dialect("VPURT", "task").is_some());
        assert!(reg.lookup_dialect("VPUIP", "NCEClusterTask").is_some());
    }

    #[test]
    fn corpus_coverage_matches_goldens() {
        // The layer types present in the corpus OV IR xmls (inventoried
        // 2026-11-29 from ~/.cache/zeolite/compiler-goldens/corpus/*.xml):
        // every one that maps to a DISTINCT IE op must be registered.
        let corpus_layers = [
            "Add",
            "Assign",
            "BitwiseAnd",
            "Broadcast",
            "Concat",
            "Const",
            "Convert",
            "Cos",
            "Divide",
            "Gather",
            "GroupQueryAttention",
            "LessEqual",
            "MatMul",
            "MaxPool",
            "Multiply",
            "Parameter",
            "Power",
            "Range",
            "ReadValue",
            "ReduceMean",
            "ReduceProd",
            "Reshape",
            "Result",
            "ScaledDotProductAttention",
            "Select",
            "ShapeOf",
            "Sin",
            "Slice",
            "SoftMax",
            "Split",
            "Sqrt",
            "Squeeze",
            "Subtract",
            "Swish",
            "Transpose",
            "Unsqueeze",
            "RoPE",
            "ReLU",
            "Sigmoid",
            "Convolution",
        ];
        let reg = wave3_registry();
        for layer in corpus_layers {
            let ie_name = match layer {
                // OV name -> IE op name deltas (frontend/IE.cpp mapping)
                "SoftMax" => "Softmax",
                "ScaledDotProductAttention" => "FlashSDPA",
                // these are IE-network structure ops, not layer ops
                "Const" | "Parameter" | "Result" => continue,
                other => other,
            };
            assert!(
                reg.lookup_dialect("IE", ie_name).is_some(),
                "corpus layer {} -> IE.{} not registered",
                layer,
                ie_name
            );
        }
    }
}
