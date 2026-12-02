#!/usr/bin/env python3
"""Generate the FULL VPU dialect op table (stage39-opsvpu).

The 100%-coverage program, batch 2: transcribe every VPU dialect op def
from the pinned npu_compiler tablegen tree into the zeolite registry
vocabulary. Two outputs, both GENERATED (do not hand-edit):

  src/vpux/dialect/vpu/op_defs.rs    — the 242 op defs (ops/*.td)
  src/vpux/dialect/vpu/interfaces.rs — the 20 OpInterfaces
                                       (ops_interfaces.td)

Each entry carries the .td def citation (file:line + def name), the
semantic .cpp under dialect/VPU/IR/, the .td summary, and the
interface/trait surface the pass families dispatch on (the NCE /
sparsity / view-like / eltwise / VerticalFusion interfaces).

The def/mnemonic discovery replicates scripts/vpux-census-supply.py's
census_ops() EXACTLY (same regexes, same 400-char head window) so the
generated table and the supply-side census count the same set — 242 ops
+ 20 interfaces = the census's 262 VPU rows.

Usage: python3 scripts/vpux-gen-vpu-ops.py [--check]
  --check: verify the committed files are up to date (CI-style guard),
           exit 1 on drift.
"""

import argparse
import os
import re
import sys
import subprocess

REF = os.path.expanduser(
    "~/Code/github.com/openvinotoolkit/npu_compiler"
)
TBLGEN_VPU = os.path.join(
    REF, "src/vpux_compiler/tblgen/vpux/compiler/dialect/VPU"
)
IR_OPS_DIR = os.path.join(
    REF, "src/vpux_compiler/src/dialect/VPU/IR/ops"
)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- the supply-census regexes, verbatim (scripts/vpux-census-supply.py:120) ---
TD_OP_DEF_RE = re.compile(r"def\s+(\w+)\s*:\s*")
TD_OP_MNEMONIC_RE = re.compile(r':\s*(\w*Op\w*)\s*<\s*"([^"]+)"')
HEAD_WINDOW = 400

SUMMARY_RE = re.compile(r'let\s+summary\s*=\s*"((?:[^"\\]|\\.)*)"\s*;', re.S)
DESC_RE = re.compile(r'let\s+description\s*=\s*"((?:[^"\\]|\\.)*)"\s*;', re.S)
TRAITS_BODY_RE = re.compile(r"Traits<\[(.*?)\]>", re.S)
METHOD_RE = re.compile(r'"(\w+)",\s*\(ins')
TRAIT_TOKEN_RE = re.compile(r"\b(?:VPU_)?([A-Z][A-Za-z0-9]+)\b")


def camel_to_snake(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", s)
    return s.lower()


def def_body(text, start):
    """A def body runs to the next top-level `def ` / EOF."""
    m = re.compile(r"\ndef\s+\w+\s*:").search(text, start + 1)
    return text[start : m.start() if m else len(text)]


def find_defs(text, path_rel):
    """(def_name, mnemonic, line, head, body) for every op-shaped def —
    the census_ops discovery (same regexes, same window)."""
    out = []
    for m in TD_OP_DEF_RE.finditer(text):
        name = m.group(1)
        if not name.startswith("VPU_"):
            continue
        head = text[m.start() : m.start() + HEAD_WINDOW]
        mm = TD_OP_MNEMONIC_RE.search(head)
        if not mm:
            continue  # attr/struct/bitfield def — not census ops either
        line = text.count("\n", 0, m.start()) + 1
        body = def_body(text, m.start())
        out.append((name, mm.group(2), line, head, body, path_rel))
    return out


def extract_traits(head, body):
    """The interface/trait surface: the base-class trait list plus any
    in-body Traits<[...]>. DeclareOpInterfaceMethods<VPU_X> collapses to
    X (the interface name the passes dispatch on)."""
    tokens = []
    # the base list: first [...] after the mnemonic — searched in the
    # FULL body (the head window is census-sized, not trait-list-sized)
    mn = TD_OP_MNEMONIC_RE.search(body)
    if mn:
        rest = body[mn.end() :]
        lb = rest.find("[")
        if lb >= 0:
            depth, i = 0, lb
            while i < len(rest):
                if rest[i] == "[":
                    depth += 1
                elif rest[i] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            tokens.append(rest[lb : i + 1])
    tb = TRAITS_BODY_RE.search(body)
    if tb:
        tokens.append(tb.group(1))
    names = set()
    for chunk in tokens:
        chunk = re.sub(r'"(?:[^"\\]|\\.)*"', "", chunk)  # drop descriptions
        for t in TRAIT_TOKEN_RE.finditer(chunk):
            n = t.group(1)
            # skip tablegen/MLIR structural keywords that are not traits
            if n in ("Op", "OpInterface", "NativeOpTrait", "PredOpTrait",
                     "DeclareOpInterfaceMethods", "InterfaceMethod", "AnyTypeOf"):
                continue
            names.add(n)
    return sorted(names)


def rust_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def gen_ops():
    rows = []
    for fn in sorted(os.listdir(os.path.join(TBLGEN_VPU, "ops"))):
        if not fn.endswith(".td"):
            continue
        path = os.path.join(TBLGEN_VPU, "ops", fn)
        text = open(path, errors="replace").read()
        for name, mnem, line, head, body, _ in find_defs(text, fn):
            ms = SUMMARY_RE.search(body)
            summary = ms.group(1) if ms else ""
            # most defs are VPU_XOp; a few (BatchToSpace, ...) omit the
            # suffix — the census counts both (mnemonic-bearing defs)
            base = name[len("VPU_"):]
            stem = base[:-2] if base.endswith("Op") else base
            snake = camel_to_snake(stem)
            cpp_file = f"{snake}.cpp"
            if not os.path.exists(os.path.join(IR_OPS_DIR, cpp_file)):
                cpp = "dialect/VPU/IR/ops.cpp"  # shared verifiers fallback
            else:
                cpp = f"dialect/VPU/IR/ops/{cpp_file}"
            rows.append({
                "name": name,
                "mnem": mnem,
                "td": f"VPU/ops/{fn}:{line} def {name}",
                "cpp": cpp,
                "summary": summary,
                "traits": extract_traits(head, body),
            })
    return rows


def gen_interfaces():
    path = os.path.join(TBLGEN_VPU, "ops_interfaces.td")
    text = open(path, errors="replace").read()
    rows = []
    for name, mnem, line, head, body, _ in find_defs(text, "ops_interfaces.td"):
        # interfaces carry methods; ops_interfaces.td has no op defs, so
        # every def here IS an interface (census counts them as VPU rows)
        md = DESC_RE.search(body)
        methods = METHOD_RE.findall(body)
        rows.append({
            "name": name,
            "mnem": mnem,
            "td": f"VPU/ops_interfaces.td:{line} def {name}",
            "cpp": "dialect/VPU/IR/ops_interfaces.cpp",
            "description": md.group(1) if md else "",
            "methods": sorted(set(methods)),
        })
    return rows


HEADER = """//! GENERATED FILE — scripts/vpux-gen-vpu-ops.py (stage39-opsvpu) from
//! the pinned npu_compiler tree (0ce4ad625). DO NOT EDIT BY HAND; rerun
//! the generator. The discovery replicates scripts/vpux-census-supply.py
//! census_ops() exactly, so this table and the supply census count the
//! same {n} defs.
//!
//! These are DEFINITIONS — the dialect vocabulary (mlir-tblgen's
//! generated Op classes), each with its .td def citation and the
//! semantic .cpp the transcription is checked against. Pass BEHAVIOR is
//! separate and recorded, not faked: an entry here makes the name
//! resolvable (`DialectRegistry::lookup`), it does not claim the op's
//! verifiers/builders/conversion patterns are translated.
"""


def emit_op_defs(rows):
    out = [HEADER.format(n=len(rows)), ""]
    out.append("use crate::vpux::ir::registry::OpDefinition;")
    out.append("")
    out.append("/// One VPU op definition plus the interface/trait surface the")
    out.append("/// pass families dispatch on (NCE / sparsity / view-like /")
    out.append("/// eltwise / VerticalFusion / tiling / clustered interfaces).")
    out.append("pub struct VpuOpDef {")
    out.append("    pub op: OpDefinition,")
    out.append("    pub traits: &'static [&'static str],")
    out.append("}")
    out.append("")
    out.append("/// The greppable registration form (the census's modeled-op")
    out.append("/// scanner matches this invocation — OPSIE RECONCILE: unify")
    out.append("/// with the IE dialect's generator once it lands).")
    out.append("macro_rules! vpux_op_def {")
    out.append("    ($dialect:literal, $mnemonic:literal, $td:literal, $cpp:literal,")
    out.append("     $summary:literal, $traits:expr) => {")
    out.append("        VpuOpDef {")
    out.append("            op: OpDefinition::new($dialect, $mnemonic, $td, $cpp, $summary),")
    out.append("            traits: $traits,")
    out.append("        }")
    out.append("    };")
    out.append("}")
    out.append("")
    out.append("/// The FULL VPU op table (ops/*.td) in file order.")
    out.append("pub fn vpu_op_defs() -> Vec<VpuOpDef> {")
    out.append("    vec![")
    for r in rows:
        traits = ", ".join(rust_str(t) for t in r["traits"])
        out.append(
            "        vpux_op_def!(\"VPU\", {}, {}, {}, {},\n"
            "            &[{}]),".format(
                rust_str(r["mnem"]), rust_str(r["td"]), rust_str(r["cpp"]),
                rust_str(r["summary"]), traits,
            )
        )
    out.append("    ]")
    out.append("}")
    out.append("")
    # tests
    out.append("#[cfg(test)]")
    out.append("mod tests {")
    out.append("    use super::*;")
    out.append("")
    out.append("    fn all() -> Vec<VpuOpDef> {")
    out.append("        vpu_op_defs()")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn vpu_op_count_matches_census_supply() {")
    out.append("        // the committed supply census: 242 VPU op defs in ops/*.td")
    out.append("        assert_eq!(all().len(), 242);")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn every_def_carries_td_citation_and_cpp() {")
    out.append("        for d in all() {")
    out.append("            assert!(d.op.td.starts_with(\"VPU/ops/\"), \"{}\", d.op.td);")
    out.append("            assert!(d.op.td.contains(\" def VPU_\"), \"{}\", d.op.td);")
    out.append("            // file:line + def name — the 1:1 citation form")
    out.append("            let mut parts = d.op.td.split(' ');")
    out.append("            let loc = parts.next().unwrap();")
    out.append("            let def = parts.next_back().unwrap();")
    out.append("            assert!(loc.contains(':'), \"{}\", d.op.td);")
    out.append("            assert!(def.starts_with(\"VPU_\"), \"{}\", d.op.td);")
    out.append("            assert!(d.op.cpp.starts_with(\"dialect/VPU/IR/\"), \"{}\", d.op.cpp);")
    out.append("        }")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn no_duplicate_mnemonics() {")
    out.append("        let mut names: Vec<String> = all().iter().map(|d| d.op.name.op.clone()).collect();")
    out.append("        let n = names.len();")
    out.append("        names.sort();")
    out.append("        names.dedup();")
    out.append("        assert_eq!(names.len(), n);")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn nce_ops_td_surface() {")
    out.append("        // dpu.td: all 10 NCE.* ops declare ClusteredOpInterface +")
    out.append("        // TilingBuilderOpInterface; ShapeInfoOpInterface on 9 of 10")
    out.append("        // and SparseOpInterface on 8 of 10 (NCE.MatMul — dpu.td:266 —")
    out.append("        // declares NEITHER; NCE.Reduce — dpu.td:909 — carries")
    out.append("        // ShapeInfo but not Sparse).")
    out.append("        // NCEOpInterface itself is NOT a tablegen trait — it is")
    out.append("        // attached at RUNTIME by arch-specific external models")
    out.append("        // (NPU37XX/dialect/VPU/impl/nce_op_interfaces.cpp:101-116;")
    out.append("        // NCEConvolution/MatMul/Reduce/Interpolate/CompressConvolution/")
    out.append("        // DepthConvolution/MaxPool/AveragePool/Eltwise/Permute) — the")
    out.append("        // recorded behavioral follow-up (see docs/vpux-opsvpu-report.md).")
    out.append("        let mut nce_count = 0;")
    out.append("        let mut sparse_count = 0;")
    out.append("        let mut shapeinfo_count = 0;")
    out.append("        for d in all() {")
    out.append("            if d.op.name.op.starts_with(\"NCE.\") {")
    out.append("                nce_count += 1;")
    out.append("                assert!(d.traits.contains(&\"ClusteredOpInterface\"), \"{}\", d.op.name.op);")
    out.append("                assert!(d.traits.contains(&\"TilingBuilderOpInterface\"), \"{}\", d.op.name.op);")
    out.append("                if d.traits.contains(&\"ShapeInfoOpInterface\") {")
    out.append("                    shapeinfo_count += 1;")
    out.append("                }")
    out.append("                if d.traits.contains(&\"SparseOpInterface\") {")
    out.append("                    sparse_count += 1;")
    out.append("                }")
    out.append("            }")
    out.append("        }")
    out.append("        assert_eq!(nce_count, 10);")
    out.append("        assert_eq!(shapeinfo_count, 9);")
    out.append("        assert_eq!(sparse_count, 8);")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn spot_checks_against_the_td() {")
    out.append("        // Add (eltwise.td): the six-trait surface")
    out.append("        let add = all().into_iter().find(|d| d.op.name.op == \"Add\").unwrap();")
    out.append("        assert_eq!(")
    out.append("            add.traits,")
    out.append("            &[\"ClusteredOpInterface\", \"Commutative\", \"EltwiseOp\",")
    out.append("              \"SWOpInterface\", \"TilingBuilderOpInterface\",")
    out.append("              \"VerticalFusionOpInterface\"]")
    out.append("        );")
    out.append("        // the dotted NCE IR names")
    out.append("        assert!(all().iter().any(|d| d.op.name.op == \"NCE.Convolution\"));")
    out.append("        assert!(all().iter().any(|d| d.op.name.op == \"DPU.Workload\"));")
    out.append("        // view-like ops carry ViewLikeOpInterface")
    out.append("        let sc = all().into_iter().find(|d| d.op.name.op == \"ShapeCast\").unwrap();")
    out.append("        assert!(sc.traits.contains(&\"ViewLikeOpInterface\"), \"{:?}\", sc.traits);")
    out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


def emit_interfaces(rows):
    out = [HEADER.format(n=len(rows)), ""]
    out.append("/// The VPU dialect's OpInterfaces (ops_interfaces.td) — the")
    out.append("/// DISPATCH SURFACE the pass families key on. Each entry cites")
    out.append("/// the .td def and carries the interface's method names; the")
    out.append("/// semantic implementations live in dialect/VPU/IR/")
    out.append("/// ops_interfaces.cpp. Behavior is a separate, recorded")
    out.append("/// deliverable: this is the vocabulary + the inventory.")
    out.append("///")
    out.append("/// NCEOpInterface attachment is NOT tablegen: the NCE.* ops pick")
    out.append("/// it up at RUNTIME from arch-specific external models")
    out.append("/// (NPU37XX/dialect/VPU/impl/nce_op_interfaces.cpp:101-116 — the")
    out.append("/// NCE40XX initializer reuses it through StrategiesInitializer;")
    out.append("/// the .td trait lists carry Sparse/Clustered/Tiling/VF instead).")
    out.append("pub struct VpuOpInterface {")
    out.append("    pub name: &'static str,")
    out.append("    pub td: &'static str,")
    out.append("    pub cpp: &'static str,")
    out.append("    pub description: &'static str,")
    out.append("    pub methods: &'static [&'static str],")
    out.append("}")
    out.append("")
    out.append("/// The greppable registration form (census modeled-op scanner).")
    out.append("macro_rules! vpu_op_interface {")
    out.append("    ($dialect:literal, $name:literal, $td:literal, $cpp:literal,")
    out.append("     $description:literal, $methods:expr) => {")
    out.append("        VpuOpInterface {")
    out.append("            name: $name, td: $td, cpp: $cpp,")
    out.append("            description: $description, methods: $methods,")
    out.append("        }")
    out.append("    };")
    out.append("}")
    out.append("")
    out.append("/// The FULL VPU OpInterface inventory (ops_interfaces.td) in file order.")
    out.append("pub fn vpu_op_interfaces() -> Vec<VpuOpInterface> {")
    out.append("    vec![")
    for r in rows:
        methods = ", ".join(rust_str(m) for m in r["methods"])
        out.append(
            "        vpu_op_interface!(\"VPU\", {}, {}, {},\n"
            "            {},\n            &[{}]),".format(
                rust_str(r["mnem"]), rust_str(r["td"]), rust_str(r["cpp"]),
                rust_str(r["description"]), methods,
            )
        )
    out.append("    ]")
    out.append("}")
    out.append("")
    out.append("#[cfg(test)]")
    out.append("mod tests {")
    out.append("    use super::*;")
    out.append("")
    out.append("    #[test]")
    out.append("    fn vpu_interface_count_matches_census_supply() {")
    out.append("        // the committed supply census: 20 VPU rows from")
    out.append("        // ops_interfaces.td")
    out.append("        assert_eq!(vpu_op_interfaces().len(), 20);")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn the_dispatch_surface_families() {")
    out.append("        let names: Vec<&str> = vpu_op_interfaces()")
    out.append("            .into_iter().map(|i| i.name).collect();")
    out.append("        // the pass-family keys: NCE, sparsity, view-like, eltwise,")
    out.append("        // VerticalFusion, tiling, clustering")
    out.append("        for expected in [\"NCEOpInterface\", \"SparseOpInterface\",")
    out.append("                \"ViewLikeOpInterface\", \"EltwiseOp\",")
    out.append("                \"VerticalFusionOpInterface\", \"TilingBuilderOpInterface\",")
    out.append("                \"ClusteredOpInterface\", \"SWOpInterface\",")
    out.append("                \"LayerOpInterface\", \"DDRAccessOpInterface\"] {")
    out.append("            assert!(names.contains(&expected), \"missing {expected}\");")
    out.append("        }")
    out.append("    }")
    out.append("")
    out.append("    #[test]")
    out.append("    fn nce_interface_methods() {")
    out.append("        // ops_interfaces.td:276 VPU_NCEOpInterface — the kernel/")
    out.append("        // stride/pad/PPE accessors the NCE passes dispatch on")
    out.append("        let nce = vpu_op_interfaces().into_iter()")
    out.append("            .find(|i| i.name == \"NCEOpInterface\").unwrap();")
    out.append("        for m in [\"getKernelSizeVal\", \"getStridesVal\", \"getPad\", \"getPPE\"] {")
    out.append("            assert!(nce.methods.contains(&m), \"missing {m}\");")
    out.append("        }")
    out.append("        assert!(nce.td.contains(\"ops_interfaces.td:276\"));")
    out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify committed files match regeneration")
    args = ap.parse_args()

    if not os.path.isdir(REF):
        sys.exit(f"reference checkout not found: {REF}")

    ops = gen_ops()
    ifaces = gen_interfaces()
    total = len(ops) + len(ifaces)
    print(f"VPU ops: {len(ops)} (ops/*.td), interfaces: {len(ifaces)} "
          f"(ops_interfaces.td), total {total} (census: 262)")

    files = {
        os.path.join(REPO, "src/vpux/dialect/vpu/op_defs.rs"):
            emit_op_defs(ops),
        os.path.join(REPO, "src/vpux/dialect/vpu/interfaces.rs"):
            emit_interfaces(ifaces),
    }
    # the emitted code must be rustfmt-clean: the generator pipes its
    # own output through rustfmt (plain rustfmt, not cargo — no build
    # semaphore needed) so regeneration never fights `cargo fmt`
    for path, content in files.items():
        import subprocess as sp
        p = sp.run(
            ["rustfmt", "--edition", "2021", "--emit", "stdout"],
            input=content, capture_output=True, text=True,
        )
        if p.returncode != 0:
            sys.exit(f"rustfmt failed on {path}:\n{p.stderr}")
        files[path] = p.stdout
    drift = []
    for path, content in files.items():
        if args.check:
            old = open(path).read() if os.path.exists(path) else ""
            if old != content:
                drift.append(path)
        else:
            with open(path, "w") as f:
                f.write(content)
            print(f"wrote {path} ({len(content.splitlines())} lines)")
    if args.check:
        if drift:
            for p in drift:
                print(f"DRIFT: {p}", file=sys.stderr)
            sys.exit(1)
        print("no drift — committed files match the pinned .td tree")


if __name__ == "__main__":
    main()
