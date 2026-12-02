#!/usr/bin/env python3
"""The SUPPLY-side census of the reference npu_compiler (stage38-gapcensus).

Machine-enumerates, from the pinned reference checkout
(~/Code/github.com/openvinotoolkit/npu_compiler @ 0ce4ad625):

  1. ops        — every dialect op def in the tablegen trees
                  (def <Dialect>_<Name>Op : ... <"Mnemonic">), per dialect,
                  with file:line. All dialects, not just IE/VPU/VPUIP/VPURT.
  2. passes     — every pass reachable from the NPU40XX DefaultHW pipeline:
                  a TEXTUAL call-graph walk from the seven
                  DialectPipelineStrategy40XX<DefaultHWSetup40XX> roots
                  (NPU40XX/dialect_pipeline_strategy.cpp:152-176) through
                  every build*Pipeline body, resolving each create*Pass
                  mention through the passes.td constructor map. Option-
                  gated members are INCLUDED (a mention under an if/else
                  branch is marked gated=yes) — the census measures the
                  surface, not the golden-config resolution.
  3. patterns   — the conversion/ rewrite-pattern classes (IE2VPU,
                  VPU2VPUIP/VPUIPDPU/VPUMI40XX/VPURT) + their
                  patterns.add<> registration sites.
  4. elf-forms  — the serializer surface: every R_VPU_* relocation kind
                  and SHT_VPU_* section type in the pinned
                  npu_compiler_elf headers (the writer side we translate
                  1:1 in src/elf/).

Outputs TSV files under docs/data/census/ + supply-summary.json.
Every number in docs/vpux-coverage-census.md derives from these files;
nothing is hand-counted.

Usage: vpux-census-supply.py [--ref DIR] [--out DIR]
       (defaults: the pinned checkout, docs/data/census)
"""

import argparse
import json
import os
import re
import sys
from collections import OrderedDict

DEFAULT_REF = os.path.expanduser(
    "~/Code/github.com/openvinotoolkit/npu_compiler"
)
DEFAULT_ELF = os.path.expanduser(
    "~/Code/github.com/openvinotoolkit/npu_compiler_elf"
)

# The seven roots of the NPU40XX default-hw-mode pipeline: the
# DialectPipelineStrategy40XX<DefaultHWSetup40XX> method bodies
# (NPU40XX/dialect_pipeline_strategy.cpp:152-176, the DefaultHW
# instantiation selected by createDialectPipelineStrategy40XX).
ROOTS = [
    "VPU::buildInitCompilerPipeline",
    "IE::buildDebatcherPipeline",
    "IE::arch40xx::buildDefaultHWPipeline",
    "buildLowerIE2VPUPipeline",
    "VPU::arch40xx::buildDefaultHWPipeline",
    "buildLowerVPU2VPUIPPipeline",
    "VPUIP::arch40xx::buildDefaultHWPipeline",
    # the ELF/backend tail: the compiler driver runs the dialect
    # pipeline, then BackendPipelineStrategy40XX::buildELFPipeline
    # (NPU40XX/backend_pipeline_strategy.cpp:22-58) — the DefaultHW arm
    # is the eighth root of the default-hw-mode compile
    "BackendPipelineStrategy40XX::buildELFPipeline",
]

# Stock MLIR pass factories referenced by the reference pipelines
# (resolved by hand against llvm-project's Passes.h once; the script
# FAILS LOUDLY on any create*Pass symbol it cannot resolve, so a new
# stock pass shows up as an unresolved-name error, not silent absence).
MLIR_STOCK = {
    "createCanonicalizerPass": "mlir.canonicalize",
    "createCSEPass": "mlir.cse",
    "createSCCPPass": "mlir.sccp",
    "createStripDebugInfoPass": "mlir.strip-debuginfo",
    "createSymbolDCEPass": "mlir.symbol-dce",
    "createLoopInvariantCodeMotionPass": "mlir.licm",
    "createRemoveDeadValuesPass": "mlir.remove-dead-values",
    "createInlinerPass": "mlir.inline",
    "createCanonicalizer": "mlir.canonicalize",
    "createMemRefFunctionConvert": "memref.func-convert",
    "mlir::memref::createResolveShapedTypeResultDimsPass": "memref.resolve-shaped-type-result-dims",
    "mlir::createConvertLinalgToAffineLoopsPass": "mlir.convert-linalg-to-affine-loops",
    "mlir::createLinalgElementwiseOpFusionPass": "mlir.linalg-elementwise-op-fusion",
    "mlir::createLinalgGeneralizeNamedOpsPass": "mlir.linalg-generalize-named-ops",
    "mlir::createSCFToControlFlowPass": "mlir.convert-scf-to-cf",
    "mlir::memref::createExpandStridedMetadataPass": "memref.expand-strided-metadata",
}

# Hand-written pass factories NOT going through a passes.td constructor
# (each name pinned to its getArgument/def site in the pinned checkout).
EXTRA_PASS_NAMES = {
    # locverif/setup_location_verifier.cpp:61-63 getArgument (the start/
    # stop forms are the same pass's modes — named as our registry pins
    # them from the reference's own dumps)
    "locverif::createStartLocationVerifierPass": "locverif.start-location-verifier",
    "locverif::createStopLocationVerifierPass": "locverif.stop-location-verifier",
    # override_tile_executor_num.cpp:167-179 — a wrapper alias of the
    # OverrideTileExecutorNum pass with overideToTilesPerBatchMode="revert"
    "IE::createRevertTileExecutorNumPass": "IE.override-tile-executor-num",
}

# a pipeline-builder-ish name: buildX / initializeX / xPipelineX (the
# elfSubsetPipelineVPUMI-style file-local helpers end in Pipeline too)
BUILDER_NAME = r"(?:\w*[Pp]ipeline\w*|build\w+|initialize\w+)"
FUNC_DEF_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?void\s+"
    r"((?:vpux::)?(?:[\w]+(?:::[\w]+)*))\s*"
    r"::\s*(" + BUILDER_NAME + r")\s*\("
)
NESTED_FUNC_DEF_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?void\s+(" + BUILDER_NAME + r")\s*\("
)
CREATE_RE = re.compile(r"\b((?:\w+::)*)(create\w*Pass)\s*\(")
CALL_RE = re.compile(r"\b((?:\w+::)*)(\w*[Pp]ipeline\w*)\s*\(")
TD_PASS_DEF_RE = re.compile(r"def\s+(\w+)\s*:\s*PassBase<\"([^\"]+)\"")
TD_CTOR_STR_RE = re.compile(r"constructor\s*=\s*\"([^\"]+)\"")
TD_CTOR_BLOCK_RE = re.compile(r"constructor\s*=\s*\[\{\s*\n\s*((?:\w+::)*create\w+Pass[^\n]*)")
TD_OP_DEF_RE = re.compile(r"def\s+(\w+)\s*:\s*")
TD_OP_MNEMONIC_RE = re.compile(r":\s*(\w*Op\w*)\s*<\s*\"([^\"]+)\"")
# stage39-opsrest: the def AFTER this one in the same file — the
# mnemonic head window must STOP here (the pre-opsrest 400-char window
# crossed def boundaries and manufactured phantom ops: def
# IsNotSymElementsAttr (an AttrConstraint) picked up the NEXT def's
# "Rodata"; def VPUMI37XX_PPETaskOp picked up the next DPUInvariantOp's
# mnemonic — both pinned in docs/vpux-opsrest-report.md)
TD_NEXT_DEF_RE = re.compile(r"\ndef\s+\w+\s*:")
TD_FIRST_BASE_RE = re.compile(r"def\s+\w+\s*:\s*([\w:]+)\s*<")

# td dir name -> census dialect name (for defs whose names carry no
# <Dialect>_ prefix — the ELF/const/core trees spell the def names
# bare: `def DataSectionOp : ELF_Op<"CreateSection">` in
# dialect/ELF/ops.td. Evidence: the td file's own dialect directory)
TD_DIR_TO_DIALECT = {
    "core": "Core", "const": "Const", "net": "Net", "config": "Config",
}


def dialect_from_td_path(rel_path):
    parts = rel_path.replace(os.sep, "/").split("/")
    if "dialect" in parts:
        i = parts.index("dialect")
        if i + 1 < len(parts):
            d = parts[i + 1]
            return TD_DIR_TO_DIALECT.get(d, d)
    return "?"


def first_base_angle_group(span):
    """The <...> template argument group of the def's first base class,
    quote-aware (CPred<"..."> strings may contain angle brackets)."""
    m = TD_FIRST_BASE_RE.match(span)
    if not m:
        return None
    i = m.end() - 1  # at the '<'
    depth = 0
    while i < len(span):
        ch = span[i]
        if ch == '"':
            j = i + 1
            while j < len(span):
                if span[j] == "\\":
                    j += 2
                    continue
                if span[j] == '"':
                    break
                j += 1
            i = j + 1
            continue
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return span[m.end():i]
        i += 1
    return None


def read(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def iter_files(root, suffix):
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if fn.endswith(suffix):
                yield os.path.join(dirpath, fn)


def rel(path, root):
    return os.path.relpath(path, root)


# ---------------------------------------------------------------------------
# 1. ops
# ---------------------------------------------------------------------------

def census_ops(ref):
    tblgen_root = os.path.join(ref, "src/vpux_compiler/tblgen/vpux/compiler")
    rows = []
    for path in iter_files(tblgen_root, ".td"):
        text = read(path)
        # an OP def is `def <Dialect>_<Name>Op :` whose base list contains
        # a `<...>Op<  "Mnemonic"` form (tablegen ops take their mnemonic
        # as an argument of an Op base class). stage39-opsrest: the search
        # span is bounded at the NEXT def (see TD_NEXT_DEF_RE) and a
        # fallback reads the first quoted argument of an Op-ish base —
        # VPUIP_TaskOp<1, "NNDMA", ...> spellings put the mnemonic as the
        # 2nd template arg and the old 400-char window missed 21 real ops
        # (the whole VPUIP TaskOp family) or matched a NEIGHBORING def's
        # mnemonic instead.
        rel_path = rel(path, tblgen_root)
        for m in TD_OP_DEF_RE.finditer(text):
            name = m.group(1)
            nxt = TD_NEXT_DEF_RE.search(text, m.start() + 1)
            span = text[m.start(): nxt.start() if nxt else len(text)]
            mm = TD_OP_MNEMONIC_RE.search(span)
            if mm:
                mnemonic = mm.group(2)
            else:
                bm = TD_FIRST_BASE_RE.match(span)
                if not bm or "Op" not in bm.group(1):
                    continue  # not an op def (attr/struct/bitfield def)
                args = first_base_angle_group(span) or ""
                qs = re.findall(r'"((?:[^"\\]|\\.)*)"', args)
                if not qs:
                    continue
                mnemonic = qs[0]
            if "_" in name:
                dialect = name.split("_", 1)[0]
            else:
                # unprefixed def name (ELF/const/core trees): the dialect
                # is the td file's own dialect directory
                dialect = dialect_from_td_path(rel_path)
            rows.append(
                (dialect, name, mnemonic, rel_path,
                 text.count("\n", 0, m.start()) + 1)
            )
    return rows


# ---------------------------------------------------------------------------
# 2. passes (the pipeline call-graph walk)
# ---------------------------------------------------------------------------

def census_pass_defs(ref):
    """constructor symbol -> (pass-arg, td-file, td-line)"""
    tblgen_root = os.path.join(ref, "src/vpux_compiler/tblgen/vpux/compiler")
    out = {}
    for path in iter_files(tblgen_root, ".td"):
        text = read(path)
        # a def SPAN runs from one PassBase def to the next (or EOF);
        # the constructor may be a string OR a [{ code }] block
        defs = [(m.start(), m.group(2))
                for m in TD_PASS_DEF_RE.finditer(text)]
        for idx, (pos, arg) in enumerate(defs):
            end = defs[idx + 1][0] if idx + 1 < len(defs) else len(text)
            span = text[pos:end]
            c = TD_CTOR_STR_RE.search(span) or TD_CTOR_BLOCK_RE.search(span)
            if not c:
                continue
            ctor = c.group(1) or c.group(2)
            # "vpux::IE::createXPass()" or "vpux::IE::createXPass(Logger log)"
            sym = ctor.split("(", 1)[0].strip()
            # "vpux::IE::createSwishFusionPass()" -> ns IE, bare create...
            ns = ""
            if "::" in sym:
                ns = sym[: sym.rindex("::")]
                ns = ns.removeprefix("vpux::")
            full = f"{ns}.{arg}" if ns else arg
            out[sym.removeprefix("vpux::")] = {
                "arg": arg,
                "full": full,
                "td": rel(path, tblgen_root),
                "line": text.count("\n", 0, pos) + 1,
            }
    return out


def index_builders(ref):
    """(ns, name) -> body text + file + line, for every function whose
    name looks like a pipeline builder or pipeline phase initializer."""
    src_root = os.path.join(ref, "src/vpux_compiler/src")
    index = {}
    for path in iter_files(src_root, ".cpp"):
        text = read(path)
        lines = text.splitlines(keepends=True)
        offsets = [0]
        for ln in lines:
            offsets.append(offsets[-1] + len(ln))
        for i, line in enumerate(lines):
            m = FUNC_DEF_RE.match(line)
            nested = None
            if not m:
                nm = NESTED_FUNC_DEF_RE.match(line)
                if nm:
                    nested = nm
            # find the body: first '{' after the signature closes
            sig_end = None
            if m or nested:
                depth = 0
                k = i
                while k < len(lines) and k < i + 12:
                    for ch in lines[k]:
                        if ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                sig_end = k
                                break
                    if sig_end is not None:
                        break
                    k += 1
            if sig_end is None:
                continue
            # find the opening brace after the signature
            pos = offsets[sig_end]
            depth = 0
            seen_open = False
            body_start = None
            p = pos
            while p < len(text) and p - pos < 400:
                if text[p] == "{":
                    depth = 1
                    seen_open = True
                    body_start = p
                    break
                if text[p] == ";":
                    break  # declaration only
                p += 1
            if not seen_open:
                continue
            # brace-match (q starts PAST the opening brace, depth already 1)
            q = body_start + 1
            in_str = None
            in_comment = None
            while q < len(text):
                ch = text[q]
                two = text[q : q + 2]
                if in_comment:
                    if two == "*/":
                        in_comment = False
                        q += 2
                        continue
                    q += 1
                    continue
                if in_str:
                    if ch == "\\":
                        q += 2
                        continue
                    if ch == in_str:
                        in_str = None
                    q += 1
                    continue
                if two == "//":
                    nl = text.find("\n", q)
                    q = nl if nl != -1 else len(text)
                    continue
                if two == "/*":
                    in_comment = True
                    q += 2
                    continue
                if ch == '"':
                    in_str = ch
                    q += 1
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        body = text[body_start : q + 1]
                        line_no = text.count("\n", 0, body_start) + 1
                        if m:
                            ns = m.group(1).removeprefix("vpux::")
                            name = m.group(2)
                        else:
                            ns = ""
                            name = nested.group(1)
                        key = f"{ns}::{name}" if ns else name
                        # first definition wins (headers/declarations
                        # are not matched by FUNC_DEF_RE's `void ... (`)
                        index.setdefault(key, {
                            "file": rel(path, src_root),
                            "line": line_no,
                            "body": body,
                        })
                        break
                q += 1
    return index


def resolve_callee(callee, index, exclude=()):
    """Map a call-site name to a builder key."""
    if callee in index and callee not in exclude:
        return callee
    bare = callee.split("::")[-1]
    cands = [k for k in index if k.split("::")[-1] == bare and k not in exclude]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    # prefer same-namespace suffix, then non-other-arch files
    cns = callee.split("::")[0] if "::" in callee else ""
    if cns:
        same_ns = [k for k in cands if k.split("::")[0] == cns]
        if len(same_ns) == 1:
            return same_ns[0]
    non_arch = [k for k in cands if "arch37" not in k and "arch50" not in k and "arch60" not in k]
    if len(non_arch) == 1:
        return non_arch[0]
    return cands[0]


def gated_context(body_lines, line_idx):
    """Heuristic: is line line_idx inside an if/else branch of the function?"""
    depth = 0
    controls = []
    for i, ln in enumerate(body_lines):
        opens = ln.count("{") - ln.count("}")
        if i == line_idx:
            return any(c.startswith(("if", "else", "?")) for c in controls)
        if opens > 0:
            stripped = ln.strip()
            if stripped.startswith(("if", "else", "} else")) or " ? " in ln:
                controls.append("if")
            else:
                controls.append("seq")
        elif opens < 0:
            for _ in range(-opens):
                if controls:
                    controls.pop()
    return False


def census_passes(ref):
    defs = census_pass_defs(ref)
    index = index_builders(ref)
    unresolved = []
    rows = []  # (pass_name, ctor_symbol, builder_key, file, line, gated)
    seen_builders = OrderedDict()

    def walk(key, stack):
        if key in seen_builders or key in stack:
            return
        info = index.get(key)
        if info is None:
            unresolved.append(("BUILDER", key))
            return
        seen_builders[key] = info
        body = info["body"]
        body_lines = body.splitlines()
        # passes
        for m in CREATE_RE.finditer(body):
            sym = (m.group(1) + m.group(2)).removeprefix("vpux::")
            line_no = body[: m.start()].count("\n") + info["line"]
            gated = gated_context(body_lines, body[: m.start()].count("\n"))
            if sym in defs:
                rows.append((defs[sym]["full"], sym, key, info["file"], line_no, gated))
            elif sym in EXTRA_PASS_NAMES:
                rows.append((EXTRA_PASS_NAMES[sym], sym, key, info["file"], line_no, gated))
            else:
                bare = m.group(2)
                if sym in MLIR_STOCK:
                    rows.append((MLIR_STOCK[sym], sym, key, info["file"], line_no, gated))
                elif bare in MLIR_STOCK:
                    rows.append((MLIR_STOCK[bare], sym, key, info["file"], line_no, gated))
                else:
                    unresolved.append(("PASS", sym))
        # callees
        for m in CALL_RE.finditer(body):
            callee = (m.group(1) + m.group(2)).removeprefix("vpux::")
            if "register" in callee.lower():
                continue
            # pass FACTORIES whose names contain "Pipeline" are passes,
            # not builders (handled by CREATE_RE); accessor calls are
            # not pipelines either
            if m.group(2).startswith("create") or m.group(2).startswith("get"):
                continue
            target = resolve_callee(callee, index, exclude=set(stack + [key]))
            if target is None:
                unresolved.append(("CALLEE", callee))
                continue
            walk(target, stack + [key])

    for root in ROOTS:
        walk(root, [])
    return defs, index, rows, unresolved, list(seen_builders.keys())


# ---------------------------------------------------------------------------
# 3. conversion patterns
# ---------------------------------------------------------------------------

PATTERN_CLASS_RE = re.compile(
    r"class\s+(\w+)\s+(?:final\s+)?(?::\s*public\s+)?\s*"
    r"(?:mlir::)?(OpConversionPattern|OpRewritePattern|OpInterfaceConversionPattern|ConversionPattern)\b"
)
PATTERN_ADD_RE = re.compile(r"patterns\.add(?:WithBenefit)?<\s*([\w:,<>\s]+?)\s*>\s*\(")


def census_patterns(ref):
    roots = [
        ("src", os.path.join(ref, "src/vpux_compiler/src/conversion")),
        ("include", os.path.join(ref, "src/vpux_compiler/include/vpux/compiler/conversion")),
    ]
    classes = []
    adds = []
    for tag, conv_root in roots:
        if not os.path.isdir(conv_root):
            continue
        for path in iter_files(conv_root, ".cpp") if tag == "src" else iter_files(conv_root, ".hpp"):
            text = read(path)
            lines = text.splitlines()
            for mm in PATTERN_CLASS_RE.finditer(text):
                line = text.count("\n", 0, mm.start()) + 1
                classes.append((mm.group(1), mm.group(2), tag + ":" + rel(path, conv_root), line))
            for i, line in enumerate(lines):
                for mm in PATTERN_ADD_RE.finditer(line):
                    for cname in re.split(r"[,\s]+", mm.group(1).strip()):
                        if cname:
                            adds.append((cname, tag + ":" + rel(path, conv_root), i + 1))
    return classes, adds


# ---------------------------------------------------------------------------
# 4. elf serializer forms
# ---------------------------------------------------------------------------

def census_elf(elf_root):
    relocs = []
    sections = []
    inc = os.path.join(elf_root, "core/include")
    for path in iter_files(inc, ".hpp"):
        for i, line in enumerate(read(path).splitlines()):
            for m in re.finditer(r"\b(R_VPU_\w+)\b\s*=\s*(\d+)", line):
                if m.group(1) != "R_VPU_":
                    relocs.append((m.group(1), m.group(2), rel(path, inc), i + 1))
            for m in re.finditer(r"\b(VPU_SHT_\w+)\s*=\s*(0x[0-9a-fA-F]+|\d+)", line):
                sections.append((m.group(1), m.group(2), rel(path, inc), i + 1))
    return relocs, sections


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--elf", default=DEFAULT_ELF)
    ap.add_argument("--out", default="docs/data/census")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ops = census_ops(args.ref)
    with open(os.path.join(args.out, "supply-ops.tsv"), "w") as f:
        f.write("dialect\tdef\tmnemonic\ttd_file\tline\n")
        for r in ops:
            f.write("\t".join(map(str, r)) + "\n")

    defs, index, passes, unresolved, builders = census_passes(args.ref)
    with open(os.path.join(args.out, "supply-passes.tsv"), "w") as f:
        f.write("pass_name\tctor_symbol\tbuilder\tfile\tline\tgated\n")
        for r in sorted(passes):
            f.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(args.out, "supply-builders.txt"), "w") as f:
        f.write("\n".join(builders) + "\n")

    classes, adds = census_patterns(args.ref)
    with open(os.path.join(args.out, "supply-patterns.tsv"), "w") as f:
        f.write("kind\tname\tfile\tline\n")
        f.write("# pattern classes\n")
        for r in classes:
            f.write("class\t" + "\t".join(map(str, r)) + "\n")
        f.write("# patterns.add registrations\n")
        for r in adds:
            f.write("add\t" + "\t".join(map(str, r)) + "\n")

    relocs, sections = census_elf(args.elf)
    with open(os.path.join(args.out, "supply-elf-forms.tsv"), "w") as f:
        f.write("kind\tname\tvalue\tfile\tline\n")
        for r in relocs:
            f.write("reloc\t" + "\t".join(map(str, r)) + "\n")
        for r in sections:
            f.write("section\t" + "\t".join(map(str, r)) + "\n")

    per_dialect = {}
    for d, *_ in ops:
        per_dialect[d] = per_dialect.get(d, 0) + 1
    summary = {
        "ops_total": len(ops),
        "ops_per_dialect": dict(sorted(per_dialect.items(), key=lambda kv: -kv[1])),
        "pass_defs_total": len(defs),
        "passes_reachable_unique": len(set(r[0] for r in passes)),
        "pass_mentions": len(passes),
        "gated_mentions": sum(1 for r in passes if r[5]),
        "builders_walked": len(builders),
        "unresolved_symbols": unresolved,
        "pattern_classes": len(classes),
        "pattern_adds": len(set(a[0] for a in adds)),
        "elf_reloc_forms": len(set(r[0] for r in relocs)),
        "elf_section_forms": len(set(r[0] for r in sections)),
    }
    with open(os.path.join(args.out, "supply-summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))
    if unresolved:
        print(f"\nUNRESOLVED SYMBOLS ({len(unresolved)}) — extend MLIR_STOCK or fix the walk:",
            file=sys.stderr)
        for kind, sym in sorted(set(unresolved)):
            print(f"  [{kind}] {sym}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
