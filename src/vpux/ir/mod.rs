//! The MLIR-shaped IR substrate (wave 3 fills it 1:1).
//!
//! DECISION (docs/vpux-translation.md §3): vpux_compiler is built ON MLIR —
//! dialects via tablegen (.td), pattern rewrites, a pass manager. We do NOT
//! translate LLVM/MLIR. Instead this module mirrors, in hand-written Rust,
//! the ~6 MLIR core structures the compiler actually relies on:
//!
//!   mlir::Operation / Region / Block / Value / Type / Attribute
//!     (llvm-project mlir/include/mlir/IR/{Operation,Region,Block,Value,
//!      Type,Attributes}.h — shape, not translation)
//!
//! and the vpux dialects' OPS are translated from their tablegen definitions
//! (`npu_compiler/src/vpux_compiler/tblgen/vpux/**.td`) into the
//! [`DialectRegistry`] below, each entry citing BOTH the .td definition and
//! the semantic .cpp (ops.cpp / verification / canonicalization). The
//! reference generation step (mlir-tblgen producing C++ Op classes from
//! .td) becomes a hand-transcription whose fidelity is gated by the
//! golden-blob byte-diff — the strongest available check, since every
//! mis-transcribed op eventually changes emitted bytes.
//!
//! Nothing here is a stand-in for existing translated code: blob emission
//! stays in src/elf (the 1:1 vpux_elf Writer) and blob parsing in
//! src/elf_parser.rs (the 1:1 ElfParser).

use std::collections::HashMap;
use std::fmt;

/// mlir::OperationName — a dialect-qualified op name ("IE.convolution",
/// "VPU.NCEConvolution", "VPUIP.NCEClusterTask", "VPURT.task").
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct OpName {
    pub dialect: &'static str,
    pub op: &'static str,
}

impl OpName {
    pub const fn new(dialect: &'static str, op: &'static str) -> OpName {
        OpName { dialect, op }
    }
}

impl fmt::Display for OpName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.dialect, self.op)
    }
}

/// mlir::Value — either a block argument or an op result. The def-use chains
/// the reference pattern rewrites walk are over this identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueId {
    BlockArg { block: usize, index: usize },
    OpResult { op: usize, index: usize },
}

/// mlir::Type — the vpux type system (NDTypeInterface: shape, order,
/// elemType, strides, memSpace) translates onto this. The concrete type
/// universe is wave-3 work (dialects/core/IR/types).
#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    /// An opaque pass-through for reference types not yet translated.
    Opaque(String),
}

/// mlir::Operation — one op instance with operands, results, attributes and
/// nested regions (structured ops, scf.for over sub-blocks). Trailing
/// location is dropped only if the reference never reads it; the location
/// IS part of some emitted names, so it stays (wave 3 wires the real one).
#[derive(Clone)]
pub struct Operation {
    pub name: OpName,
    pub operands: Vec<ValueId>,
    pub result_types: Vec<Type>,
    pub attributes: HashMap<&'static str, Attribute>,
    pub regions: Vec<Region>,
}

/// mlir::Region — a CFG of blocks (the single-block case is the common one
/// for vpux function bodies).
#[derive(Clone, Default)]
pub struct Region {
    pub blocks: Vec<Block>,
}

/// mlir::Block — a list of ops with entry arguments.
#[derive(Clone, Default)]
pub struct Block {
    pub arg_types: Vec<Type>,
    pub ops: Vec<Operation>,
}

/// mlir::Attribute — the attribute storage. The vpux attribute classes
/// (VPU::PaddingAttr, VPUIP::TaskLocationAttr, ...) are translated from
/// their .td definitions in wave 3+; until then an opaque payload carries
/// them without loss.
#[derive(Clone, Debug, PartialEq)]
pub enum Attribute {
    Unit,
    Opaque(String),
}

/// A module: the top-level symbol table the pass manager runs on
/// (mlir::ModuleOp / vpux::IE::CNNNetworkOp — the entry IE op the
/// frontend's import builds, frontend/IE.cpp:60-120).
#[derive(Clone, Default)]
pub struct Module {
    pub body: Region,
}

/// One dialect's op registry entry, translated from tablegen. `td` cites
/// the .td def; `cpp` cites the semantic implementation the transcription
/// was checked against (OpInterface methods, verifiers, builders).
pub struct OpDefinition {
    pub name: OpName,
    pub td: &'static str,
    pub cpp: &'static str,
    pub summary: &'static str,
}

/// The process-wide dialect registry (mlir::DialectRegistry — registration
/// only; construction order is load-bearing, see init/ in the reference:
/// vpux compiler init registers dialects before pipelines).
#[derive(Default)]
pub struct DialectRegistry {
    pub ops: HashMap<(&'static str, &'static str), OpDefinition>,
}

impl DialectRegistry {
    pub fn register(&mut self, def: OpDefinition) {
        self.ops.insert((def.name.dialect, def.name.op), def);
    }

    pub fn lookup(&self, name: &OpName) -> Option<&OpDefinition> {
        self.ops.get(&(name.dialect, name.op))
    }
}

/// The vpux dialects in dependency order (the reference's init chain:
/// src/vpux_compiler/src/init — ELF < VPURT < VPUIP < VPU < IE, per
/// dialect conversion targets). Counts are C++ lines in the reference
/// tree (translation-wave keys, docs/vpux-translation.md §5).
pub const VPUX_DIALECTS: &[(&str, &str, &str)] = &[
    // (dialect, tblgen root, reference .cpp+hpp lines incl. passes)
    ("IE", "tblgen/vpux/IE", "157,047"),
    ("VPU", "tblgen/vpux/VPU", "140,708"),
    ("VPUIP", "tblgen/vpux/VPUIP", "82,153"),
    ("VPURT", "tblgen/vpux/VPURT", "11,752"),
    ("const", "tblgen/vpux/const", "9,829"),
    ("VPUMI40XX", "tblgen/vpux/VPUMI40XX", "6,581"),
    ("Shave", "tblgen/vpux/Shave", "2,902"),
    ("VPURegMapped", "tblgen/vpux/VPURegMapped", "1,186"),
    ("bytecode", "tblgen/vpux/bytecode", "3,805"),
    ("ELF", "tblgen/vpux/ELF", "3,441"),
    ("HostExec", "tblgen/vpux/HostExec", "2,291"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_name_roundtrip() {
        let n = OpName::new("IE", "convolution");
        assert_eq!(n.to_string(), "IE.convolution");
        let mut reg = DialectRegistry::default();
        reg.register(OpDefinition {
            name: OpName::new("IE", "convolution"),
            td: "tblgen/vpux/IE/IR/ops.td (wave 4)",
            cpp: "dialect/IE/transforms (wave 4)",
            summary: "placeholder registry entry",
        });
        assert!(reg.lookup(&n).is_some());
    }
}
