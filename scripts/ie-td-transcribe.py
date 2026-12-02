#!/usr/bin/env python3
"""The IE-dialect .td transcriber (stage39-opsie, the 100%-coverage
program's first batch).

Machine-transcribes the IE dialect op/interface definitions from the
pinned reference checkout (~/Code/github.com/openvinotoolkit/npu_compiler
@ 0ce4ad625) into Rust registry-entry skeletons
(src/vpux/ir/ie_ops_generated.rs) + the behavioral-follow-up ledger
(docs/data/census/ie-behavioral-followups.tsv).

What it parses (the tablegen Op-definition grammar, per the reference's
own mlir-tblgen):
  - `def IE_<X>Op : <Base><"Mnemonic", [traits...]>` headers — the
    mnemonic, the base class, and the trait list (bracket entries +
    additional base classes; DeclareOpInterfaceMethods<I, ["m"]> is
    normalized to I(m)).
  - `let arguments = (ins ...)` / `let results = (outs ...)` /
    `let regions = (region ...)` bodies, whitespace-normalized, split
    into OPERANDS vs ATTRIBUTES by the tablegen convention that an
    entry whose TYPE names an Attr (…Attr, OptionalAttr<…>) is an
    attribute — a stated heuristic, noted per-entry.
  - `OpInterface<...>` / `NativeOpTrait<...>` defs are INTERFACES /
    TRAITS, not ops (the supply census's mnemonic regex counts them
    because their names contain "Op" — 16 of IE's 237 supply rows);
    they are registered as kind=Interface/Trait so the census's
    op-coverage denominator is preserved EXACTLY as committed.

Self-verification: the emitted set (def name, mnemonic, file, line) is
diffed against docs/data/census/supply-ops.tsv — the tool FAILS LOUDLY
on any mismatch, so the transcription can never silently drift from
the census supply side.

The semantic-.cpp resolution per op (the `cpp` citation):
  1. the per-op file IE/IR/ops/<snake_case>.cpp (210/237 direct),
  2. else the first IE/IR tree file whose text defines methods of
     `IE_<X>Op::` (e.g. LeakyReluOp lives in prelu.cpp,
     GroupConvolutionOp in convolution.cpp, CGCYieldOp/StubOp in
     codegen_capsule.cpp),
  3. else the shared IE/IR/ops.cpp (the eltwise/activation verifiers).

Ops are DEFINITIONS here — name, traits, operand/result structure,
attributes. The pass-level BEHAVIOR (inferReturnTypes, verifiers,
canonicalizers) is separate work: the ledger records, per op, which
semantic behaviors its .cpp defines (machine-derived flags), never
faked on the Rust side.

Usage: ie-td-transcribe.py [--ref DIR] [--check]
       --check verifies only (no files written).
"""

import argparse
import json
import os
import re
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_REF = os.path.expanduser(
    "~/Code/github.com/openvinotoolkit/npu_compiler"
)

TBLGEN_IE = "src/vpux_compiler/tblgen/vpux/compiler/dialect/IE"
SEMANTIC_IE = "src/vpux_compiler/src/dialect/IE/IR"
SUPPLY_TSV = os.path.join(ROOT, "docs/data/census/supply-ops.tsv")
OUT_RS = os.path.join(ROOT, "src/vpux/ir/ie_ops_generated.rs")
OUT_LEDGER = os.path.join(ROOT, "docs/data/census/ie-behavioral-followups.tsv")

# the base classes that mark a def as an interface/trait, not an op
INTERFACE_BASES = ("OpInterface",)
TRAIT_BASES = ("NativeOpTrait",)


def read(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def split_top(s, sep=","):
    """Split on sep at angle/bracket/paren depth 0."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [e.strip() for e in out if e.strip()]


# ---------------------------------------------------------------------------
# .td parsing
# ---------------------------------------------------------------------------

def parse_td_defs(path):
    """Yield (def_name, line_no, header, body) for every `def` in a .td
    file. A def's header runs to the line ending the base list with `{`;
    the body ends at the col-0 `}` (the convention every IE .td file
    follows — verified: defs == col-0 closes in all 19 files)."""
    lines = read(path).splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^def\s+(\w+)\s*:", lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        start = i
        # accumulate header lines until the base list closes with `{`
        # — or ends with `>;` (a bodyless def: rewrite Pats, bodyless
        # interface decls; no op structure to transcribe)
        header = [lines[i]]
        j = i
        bodyless = False
        while j < len(lines):
            if lines[j].rstrip().endswith("{"):
                break
            if lines[j].rstrip().endswith(">;"):
                bodyless = True
                break
            j += 1
            if j < len(lines):
                header.append(lines[j])
        if bodyless:
            i = j + 1
            continue
        if j >= len(lines):
            sys.exit(f"{path}:{start + 1}: def {name} header never opens {{")
        # body until the col-0 close
        k = j + 1
        while k < len(lines) and lines[k] != "}":
            k += 1
        if k >= len(lines):
            sys.exit(f"{path}:{start + 1}: def {name} body never closes")
        yield (name, start + 1, "\n".join(header), "\n".join(lines[j + 1:k]))
        i = k + 1


def find_bracket_group(s):
    """Contents of the first top-level [...] group in s, nesting-aware
    (DeclareOpInterfaceMethods<X, ["m"]> nests brackets). None if absent."""
    start = s.find("[")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                return s[start + 1:i]
    return None


def normalize_trait(entry):
    """`DeclareOpInterfaceMethods<I, ["m1", "m2"]>` -> `I(m1,m2)`;
    anything else passes through whitespace-normalized."""
    m = re.match(
        r"DeclareOpInterfaceMethods<\s*([\w:]+)\s*(?:,\s*\[([^\]]*)\])?\s*>",
        entry,
    )
    if m:
        methods = ""
        if m.group(2):
            methods = ",".join(
                x.strip().strip('"')
                for x in m.group(2).split(",")
                if x.strip()
            )
        return f"{m.group(1)}({methods})" if methods else m.group(1)
    return norm_ws(entry)


def parse_def(name, line, header, body, relpath):
    """One supply-side def record, or None if it carries no mnemonic
    (attr/struct defs — the supply census skips those too)."""
    after_colon = header.split(":", 1)[1]
    # strip the trailing `{`
    after_colon = after_colon.rsplit("{", 1)[0]
    elements = split_top(after_colon)
    if not elements:
        return None
    # the mnemonic: first quoted string inside the FIRST base's <...>
    first = elements[0]
    mm = re.search(r"<\s*\"([^\"]+)\"", first)
    if not mm:
        return None
    mnemonic = mm.group(1)
    # the supply census only counts defs whose base name contains "Op"
    # (TD_OP_MNEMONIC_RE) — reproduce that rule exactly so the emitted
    # set equals supply-ops.tsv row for row
    base_m = re.match(r"([\w:]+)\s*<", first)
    base_name = base_m.group(1) if base_m else first.split("<")[0]
    if "Op" not in base_name:
        return None

    # kind: interface / trait / op
    kind = "Op"
    if any(base_name == b or base_name.endswith("::" + b) for b in INTERFACE_BASES):
        kind = "Interface"
    elif any(base_name == b or base_name.endswith("::" + b) for b in TRAIT_BASES):
        kind = "Trait"

    # traits: the bracket list inside the first base (if any) + the
    # remaining base-list elements
    traits = []
    bracket = find_bracket_group(first)
    if bracket is not None:
        traits += [normalize_trait(e) for e in split_top(bracket)]
    for e in elements[1:]:
        traits.append(normalize_trait(e))

    # summary
    sm = re.search(r'let\s+summary\s*=\s*"((?:[^"\\]|\\.)*)"', body)
    summary = sm.group(1) if sm else ""

    # arguments / results / regions (first `);` after the opener closes
    # the tuple — the arguments/results tuples precede any [{ }] code
    # block in every IE def; each extraction is checked to contain a
    # `$`-named entry or be empty, else the tool fails loudly)
    def extract(kw):
        m = re.search(r"let\s+" + kw + r"\s*=\s*\((ins|outs|region)\b(.*?)\);",
                      body, re.S)
        if not m:
            return ""
        return norm_ws(m.group(2))

    arguments = extract("arguments")
    results = extract("results")
    regions = extract("regions")
    if arguments and ":$" not in arguments:
        sys.exit(f"{relpath}:{line}: {name} arguments lack $names: {arguments[:120]}")
    if results and ":$" not in results:
        sys.exit(f"{relpath}:{line}: {name} results lack $names: {results[:120]}")

    # operands vs attributes: a tablegen ARGUMENT whose type names an
    # Attr (…Attr / OptionalAttr<…> / …Attr<…>) is an attribute —
    # stated heuristic, uniform across the batch. Results get the same
    # name:type normalization.
    operands, attributes = [], []

    def named(entries):
        out = []
        for e in entries:
            if ":$" in e:
                typ, _, nm = e.rpartition(":$")
                out.append(f"{nm}:{typ}")
            else:
                out.append(e)
        return out

    if arguments:
        for e in split_top(arguments):
            if ":$" in e:
                typ, _, nm = e.rpartition(":$")
                (attributes if "Attr" in typ else operands).append(f"{nm}:{typ}")
            else:
                operands.append(e)
    if results:
        results = ", ".join(named(split_top(results)))

    return {
        "def": name,
        "mnemonic": mnemonic,
        "kind": kind,
        "base": base_name,
        "traits": traits,
        "operands": ", ".join(operands),
        "attributes": ", ".join(attributes),
        "results": results,
        "regions": regions,
        "summary": summary,
        "td_rel": relpath,
        "td_line": line,
    }


# ---------------------------------------------------------------------------
# semantic .cpp resolution
# ---------------------------------------------------------------------------

def snake_case(n):
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", n)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", s)
    return s.lower()


def resolve_cpp(defrec, ops_dir, ir_index):
    """(cpp citation relative to src/vpux_compiler/src/dialect/IE, how)."""
    base = defrec["def"][3:-2]  # strip IE_ prefix and Op suffix
    for cand in {snake_case(base), snake_case(defrec["mnemonic"]),
                 base.lower(), defrec["mnemonic"].lower()}:
        if os.path.exists(os.path.join(ops_dir, cand + ".cpp")):
            return f"IE/IR/ops/{cand}.cpp", "per-op file"
    # the def-name method index (e.g. LeakyReluOp:: lives in prelu.cpp)
    hits = ir_index.get(defrec["def"], [])
    if hits:
        return f"IE/IR/{hits[0]}", "def-name method index"
    if defrec["kind"] == "Interface":
        return "IE/IR/ops_interfaces.cpp", "interface file"
    return "IE/IR/ops.cpp", "shared fallback"


def build_ir_index(ir_root):
    """def-name (IE_XOp) -> sorted files under IE/IR whose text mentions
    `IE_XOp::` (method definitions of the generated class)."""
    index = {}
    for dirpath, _dirs, files in os.walk(ir_root):
        for fn in sorted(files):
            if not fn.endswith(".cpp"):
                continue
            path = os.path.join(dirpath, fn)
            text = read(path)
            for m in re.finditer(r"\b(IE_\w+Op)::", text):
                relp = os.path.relpath(path, ir_root)
                lst = index.setdefault(m.group(1), [])
                if relp not in lst:
                    lst.append(relp)
    for lst in index.values():
        lst.sort()
    return index


# ---------------------------------------------------------------------------
# verification against the committed supply census
# ---------------------------------------------------------------------------

def load_supply():
    rows = []
    with open(SUPPLY_TSV) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.strip():
                rows.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    return rows


def verify_against_supply(defs, supply):
    ie = [r for r in supply if r["dialect"] == "IE"]
    sup = {(r["def"], r["mnemonic"], r["td_file"], int(r["line"])) for r in ie}
    ours = {(d["def"], d["mnemonic"],
             "dialect/IE/" + d["td_rel"], d["td_line"]) for d in defs}
    only_sup, only_ours = sup - ours, ours - sup
    if only_sup or only_ours:
        print("SUPPLY MISMATCH — transcription drifted from the census:",
              file=sys.stderr)
        for x in sorted(only_sup):
            print("  supply-only:", x, file=sys.stderr)
        for x in sorted(only_ours):
            print("  ours-only:  ", x, file=sys.stderr)
        sys.exit(1)
    return len(ie)


# ---------------------------------------------------------------------------
# emission
# ---------------------------------------------------------------------------

def rs_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_rust(defs):
    ops = [d for d in defs if d["kind"] == "Op"]
    ifaces = [d for d in defs if d["kind"] != "Op"]
    out = []
    w = out.append
    w("//! GENERATED by scripts/ie-td-transcribe.py — DO NOT EDIT BY HAND.")
    w("//!")
    w("//! The FULL IE dialect def surface (stage39-opsie, the")
    w("//! 100%-coverage program batch 1), machine-transcribed from the")
    w("//! pinned reference tablegen tree (npu_compiler @ 0ce4ad625,")
    w("//! tblgen/vpux/compiler/dialect/IE/**.td). Every entry cites its")
    w("//! .td def (file:line + def name) and the semantic .cpp the")
    w("//! reference implements the op in. Verified 1:1 against")
    w("//! docs/data/census/supply-ops.tsv (the tool fails loudly on any")
    w("//! drift). The pass-level behavior (inferReturnTypes, verifiers,")
    w("//! canonicalizers — the flags in")
    w("//! docs/data/census/ie-behavioral-followups.tsv) is separate")
    w("//! follow-up work; these are DEFINITIONS: the vocabulary.")
    w("//!")
    w(f"//! {len(ops)} ops + {len(ifaces)} interface/trait defs = {len(defs)}")
    w("//! supply rows. Regenerate: python3 scripts/ie-td-transcribe.py")
    w("")
    w("use super::registry::{OpDefinition, OpKind};")
    w("")
    w("/// The IE supply count (the census denominator): every row of")
    w("/// supply-ops.tsv with dialect=IE.")
    w(f"pub const IE_SUPPLY_COUNT: usize = {len(defs)};")
    w("")
    w("/// All IE dialect definitions, supply order (the .td file walk).")
    w("pub fn ie_full_defs() -> Vec<OpDefinition> {")
    w("    let mut defs = Vec::new();")
    for d in defs:
        td_cite = f"IE/{d['td_rel']}:{d['td_line']} def {d['def']}"
        w(f"    defs.push(ie_def(")
        w(f"        \"IE\",")
        w(f"        {rs_str(d['mnemonic'])},")
        w(f"        {rs_str(td_cite)},")
        w(f"        {rs_str(d['cpp'])},")
        w(f"        {rs_str(d['summary'])},")
        if d["traits"]:
            w("        &[")
            for t in d["traits"]:
                w(f"            {rs_str(t)},")
            w("        ],")
        else:
            w("        &[],")
        w(f"        {rs_str(d['operands'])},")
        w(f"        {rs_str(d['attributes'])},")
        w(f"        {rs_str(d['results'])},")
        w(f"        {rs_str(d['regions'])},")
        w(f"        OpKind::{d['kind']},")
        w("    ));")
    w("    defs")
    w("}")
    w("")
    w("fn ie_def(")
    w("    dialect: &str,")
    w("    name: &str,")
    w("    td: &'static str,")
    w("    cpp: &'static str,")
    w("    summary: &'static str,")
    w("    traits: &'static [&'static str],")
    w("    operands: &'static str,")
    w("    attributes: &'static str,")
    w("    results: &'static str,")
    w("    regions: &'static str,")
    w("    kind: OpKind,")
    w(") -> OpDefinition {")
    w("    OpDefinition::transcribed(")
    w("        dialect, name, td, cpp, summary, traits, operands, attributes, results, regions, kind,")
    w("    )")
    w("}")
    n_op = sum(1 for d in defs if d["kind"] == "Op")
    n_iface = sum(1 for d in defs if d["kind"] == "Interface")
    n_trait = sum(1 for d in defs if d["kind"] == "Trait")
    w("")
    w("#[cfg(test)]")
    w("mod tests {")
    w("    use super::*;")
    w("    use crate::vpux::ir::registry::wave3_registry;")
    w("")
    w("    #[test]")
    w("    fn ie_defs_match_supply_count() {")
    w("        // ops + interface/trait defs = the census IE supply rows")
    w("        let defs = ie_full_defs();")
    w("        assert_eq!(defs.len(), IE_SUPPLY_COUNT);")
    w(f"        assert_eq!(IE_SUPPLY_COUNT, {len(defs)});")
    w("        let mut names: Vec<&str> = defs.iter().map(|d| d.name.op.as_str()).collect();")
    w("        let n = names.len();")
    w("        names.sort_unstable();")
    w("        names.dedup();")
    w("        assert_eq!(names.len(), n, \"duplicate IE mnemonics\");")
    w("        let ops = defs.iter().filter(|d| d.kind == OpKind::Op).count();")
    w("        let ifaces = defs.iter().filter(|d| d.kind == OpKind::Interface).count();")
    w("        let traits = defs.iter().filter(|d| d.kind == OpKind::Trait).count();")
    w(f"        assert_eq!((ops, ifaces, traits), ({n_op}, {n_iface}, {n_trait}));")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn every_def_carries_citations() {")
    w("        for d in ie_full_defs() {")
    w("            assert!(d.td.starts_with(\"IE/\"), \"{} td: {}\", d.name, d.td);")
    w("            assert!(d.td.contains(\" def IE_\"), \"{} td: {}\", d.name, d.td);")
    w("            assert!(!d.cpp.is_empty(), \"{} lacks cpp citation\", d.name);")
    w("        }")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn registry_resolves_every_ie_def() {")
    w("        let reg = wave3_registry();")
    w("        for d in ie_full_defs() {")
    w("            let got = reg")
    w("                .lookup(&d.name)")
    w("                .unwrap_or_else(|| panic!(\"{} not registered\", d.name));")
    w("            assert_eq!(got.kind, d.kind, \"{}\", d.name);")
    w("            // the transcribed structure survived the curated merge")
    w("            assert_eq!(got.traits, d.traits, \"{}\", d.name);")
    w("            assert_eq!(got.operands, d.operands, \"{}\", d.name);")
    w("        }")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn trait_dispatch_surface() {")
    w("        let reg = wave3_registry();")
    w("        // the pass-consumer dispatch forms (the reference's C++")
    w("        // isa<X>/isa_and_nonnull<X> checks, spelled as has_trait):")
    w("        let add = reg.lookup_dialect(\"IE\", \"Add\").unwrap();")
    w("        assert!(add.has_trait(\"Commutative\"));")
    w("        assert!(add.has_trait(\"IE_EltwiseOp\"));")
    w("        assert!(add.has_trait(\"IE_ShaveCodeGenSupportedOpInterface\"));")
    w("        // DeclareOpInterfaceMethods normalization keeps the methods")
    w("        let gelu = reg.lookup_dialect(\"IE\", \"Gelu\").unwrap();")
    w("        assert!(gelu.has_trait(\"ReifyRankedShapedTypeOpInterface\"));")
    w("        // the interface/trait defs are first-class registry rows")
    w("        let iface = reg")
    w("            .lookup_dialect(\"IE\", \"LayerWithPostOpInterface\")")
    w("            .unwrap();")
    w("        assert_eq!(iface.kind, OpKind::Interface);")
    w("        assert_eq!(")
    w("            reg.lookup_dialect(\"IE\", \"EltwiseOp\").unwrap().kind,")
    w("            OpKind::Trait")
    w("        );")
    w("        // view-like dispatch (ops_interfaces.cpp:355)")
    w("        assert!(reg")
    w("            .lookup_dialect(\"IE\", \"QuantizeCast\")")
    w("            .unwrap()")
    w("            .is_view_like());")
    w("        assert!(!add.is_view_like());")
    w("        // region-bearing control flow carries its region list")
    w("        let if_op = reg.lookup_dialect(\"IE\", \"If\").unwrap();")
    w("        assert!(if_op.regions.contains(\"then_branch\"));")
    w("        assert!(if_op.regions.contains(\"else_branch\"));")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn curated_entries_gained_structure() {")
    w("        let reg = wave3_registry();")
    w("        let add = reg.lookup_dialect(\"IE\", \"Add\").unwrap();")
    w("        // the wave-3 curated citation survives the merge...")
    w("        assert_eq!(add.td, \"IE/ops/eltwise.td def IE_AddOp\");")
    w("        // ...and the transcribed structure filled in")
    w("        assert!(!add.traits.is_empty());")
    w("        assert!(add.operands.contains(\"input1:\"));")
    w("        assert!(add.attributes.contains(\"auto_broadcast:\"));")
    w("    }")
    w("}")
    return "\n".join(out) + "\n"


def emit_ledger(defs):
    """The behavioral-follow-up ledger: per op, the machine-detected
    semantic surface of its .cpp (what a pass-level translation owes)."""
    rows = []
    for d in defs:
        # the citation is relative to src/vpux_compiler/src/dialect
        cpp_path = os.path.join(
            os.path.expanduser(DEFAULT_REF),
            "src/vpux_compiler/src/dialect",
            d["cpp"],
        )
        text = read(cpp_path) if os.path.exists(cpp_path) else ""
        flags = {
            "infer_return_types": bool(
                re.search(r"inferReturnTypeComponents|inferReturnTypes", text)
            ),
            "verifier": bool(re.search(r"::verify|verifyOp\(", text)),
            "custom_builders": "let builders" not in text
            and bool(re.search(r"::build\(", text)),
            "regions": bool(d["regions"]),
            "canonicalizer": bool(re.search(r"::canonicalize|getCanonicalization", text)),
            "fold": bool(re.search(r"::fold\(", text)),
        }
        rows.append((d, flags))
    lines = [
        "# GENERATED by scripts/ie-td-transcribe.py — the behavioral debt",
        "# ledger of the IE batch: per def, the semantic surface its",
        "# reference .cpp carries that a pass-level translation still owes.",
        "# (registry DEFINITIONS are landed; these flags are the follow-up.)",
        "def\tmnemonic\tkind\tcpp\tcpp_resolution\tinfer_return_types\tverifier\tcustom_builders\tregions\tcanonicalizer\tfold\ttraits\tsummary",
    ]
    for d, fl in rows:
        lines.append("\t".join([
            d["def"], d["mnemonic"], d["kind"], d["cpp"], d["cpp_how"],
            *(("yes" if fl[k] else "no") for k in (
                "infer_return_types", "verifier", "custom_builders",
                "regions", "canonicalizer", "fold")),
            ";".join(d["traits"]), d["summary"].replace("\t", " "),
        ]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--check", action="store_true",
                    help="verify only; write nothing")
    args = ap.parse_args()

    td_root = os.path.join(args.ref, TBLGEN_IE)
    ir_root = os.path.join(args.ref, SEMANTIC_IE)
    ops_dir = os.path.join(ir_root, "ops")
    ir_index = build_ir_index(ir_root)

    defs = []
    for dirpath, _dirs, files in os.walk(td_root):
        for fn in sorted(files):
            if not fn.endswith(".td"):
                continue
            path = os.path.join(dirpath, fn)
            relp = os.path.relpath(path, td_root)
            for name, line, header, body in parse_td_defs(path):
                rec = parse_def(name, line, header, body, relp)
                if rec is not None:
                    defs.append(rec)
    # supply order: the census walks files sorted, os.walk order — sort
    # by (td_rel, line) to match supply-ops.tsv row order
    defs.sort(key=lambda d: (d["td_rel"], d["td_line"]))

    for d in defs:
        d["cpp"], d["cpp_how"] = resolve_cpp(d, ops_dir, ir_index)

    n = verify_against_supply(defs, load_supply())
    kinds = {}
    for d in defs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    how = {}
    for d in defs:
        how[d["cpp_how"]] = how.get(d["cpp_how"], 0) + 1
    stats = {
        "supply_ie_rows": n,
        "transcribed": len(defs),
        "kinds": kinds,
        "cpp_resolution": how,
        "with_traits": sum(1 for d in defs if d["traits"]),
        "with_regions": sum(1 for d in defs if d["regions"]),
        "with_attributes": sum(1 for d in defs if d["attributes"]),
    }
    print(json.dumps(stats, indent=1, sort_keys=True))

    if not args.check:
        rs = emit_rust(defs)
        with open(OUT_RS, "w") as f:
            f.write(rs)
        with open(OUT_LEDGER, "w") as f:
            f.write(emit_ledger(defs))
        print(f"wrote {os.path.relpath(OUT_RS, ROOT)}")
        print(f"wrote {os.path.relpath(OUT_LEDGER, ROOT)}")


if __name__ == "__main__":
    main()
