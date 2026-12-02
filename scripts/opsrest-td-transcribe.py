#!/usr/bin/env python3
"""The remaining-dialects .td transcriber (stage39-opsrest, the FINAL ops
batch of the 100%-coverage program's vocabulary phase).

Generalizes scripts/ie-td-transcribe.py (the IE batch's self-verifying
transcriber) from one dialect to EVERY remaining dialect tree in the
pinned reference checkout (~/Code/github.com/openvinotoolkit/npu_compiler
@ 0ce4ad625): VPUIP, VPUIPDPU, VPURT, Const, Shave, VPURegMapped,
bytecode, ELF, ELFNPU37XX, VPUMI37XX, VPUMI40XX, VPUASM, Core, Config,
Net, HostExec, NPUReg40XX, NPUReg50XX, NPUReg60XX — plus the
arch-specific VPUIPDPU trees under NPU37XX/NPU40XX/NPU50XX/NPU60XX.

IE and VPU are EXCLUDED: their batches already transcribed them
(src/vpux/ir/ie_ops_generated.rs, src/vpux/dialect/vpu/{op_defs,
interfaces}.rs). Together the three batches cover the FULL 972-row
supply census.

Outputs (both GENERATED, do not hand-edit):
  src/vpux/ir/opsrest_generated.rs           — the registry vocabulary
  docs/data/census/opsrest-behavioral-followups.tsv — the behavioral
                                               debt ledger, per def

The def/mnemonic discovery replicates scripts/vpux-census-supply.py's
census_ops() EXACTLY (the stage39-opsrest corrected form: span bounded
at the next def, 2nd-arg mnemonic fallback, path-derived dialect for
unprefixed def names) and the emitted set is diffed row-for-row against
docs/data/census/supply-ops.tsv — the tool FAILS LOUDLY on any drift.

What it parses (the tablegen Op-definition grammar, generalizing the IE
transcriber's):
  - `def <D>_<X>Op : <Base><args, [traits...]> # <Concat>.traits { ... }`
    headers — the mnemonic (first quoted string of the first base's
    template arguments, whichever position it occupies), the base
    class, the trait list (bracket entries + additional base-list
    elements + `#`-concatenated trait expressions), with
    `DeclareOpInterfaceMethods<I, ["m"]>` normalized to I(m).
  - `let arguments = (ins ...)` / `let results = (outs ...)` /
    `let regions = (region ...)` bodies — paren-matched extraction,
    split into OPERANDS vs ATTRIBUTES by the tablegen convention that
    an entry whose TYPE names an Attr is an attribute (the IE batch's
    stated heuristic, kept uniform).
  - `OpInterface<...>` / `NativeOpTrait<...>` defs are INTERFACES /
    TRAITS, not ops (kind classification preserves the census's op-
    coverage denominator row for row).

The semantic-.cpp resolution per def (the `cpp` citation):
  1. the per-op file <IR root>/ops/<snake_case>.cpp,
  2. the first .cpp under the dialect's src tree whose text defines
     methods of the def's class (`<X>Op::`),
  3. the shared <IR root>/ops.cpp,
  4. the dialect.cpp / ops_interfaces.cpp fallbacks.

Defs are DEFINITIONS here — name, traits, operand/result structure,
citations. The pass-level BEHAVIOR (inferReturnTypes, verifiers,
canonicalizers) is separate work: the ledger records, per def, which
semantic behaviors its .cpp defines (machine-derived flags), never
faked on the Rust side.

Usage: opsrest-td-transcribe.py [--ref DIR] [--check] [--stats]
  --check   verify only (no files written)
  --stats   print the parse/anomaly report and exit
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

TBLGEN_ROOT = "src/vpux_compiler/tblgen/vpux/compiler"
SRC_ROOT = "src/vpux_compiler/src"
SUPPLY_TSV = os.path.join(ROOT, "docs/data/census/supply-ops.tsv")
OUT_RS = os.path.join(ROOT, "src/vpux/ir/opsrest_generated.rs")
OUT_LEDGER = os.path.join(ROOT, "docs/data/census/opsrest-behavioral-followups.tsv")

# the dialects whose batches already transcribed them (excluded here)
ALREADY_DONE = {"IE", "VPU"}

INTERFACE_BASES = ("OpInterface",)
TRAIT_BASES = ("NativeOpTrait", "PredOpTrait", "AttrConstraint")

# --- the supply-census regexes, verbatim (scripts/vpux-census-supply.py,
# the stage39-opsrest corrected form) ---
TD_OP_DEF_RE = re.compile(r"def\s+(\w+)\s*:\s*")
TD_OP_MNEMONIC_RE = re.compile(r":\s*(\w*Op\w*)\s*<\s*\"([^\"]+)\"")
TD_NEXT_DEF_RE = re.compile(r"\ndef\s+\w+\s*:")
TD_FIRST_BASE_RE = re.compile(r"def\s+\w+\s*:\s*([\w:]+)\s*<")
TD_DIR_TO_DIALECT = {
    "core": "Core", "const": "Const", "net": "Net", "config": "Config",
}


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


def skip_string(s, i):
    """i is at the opening quote; return index past the closing quote."""
    j = i + 1
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == '"':
            return j + 1
        j += 1
    return len(s)


def skip_comment(s, i):
    """i is at the first of // or /*; return index past the comment end."""
    if s[i:i + 2] == "//":
        nl = s.find("\n", i)
        return len(s) if nl == -1 else nl
    end = s.find("*/", i + 2)
    return len(s) if end == -1 else end + 2


def find_unbalanced(s, want, i=0):
    """Index of the first `want` char ('{' or '}') at quote/comment depth
    zero, scanning with string/comment awareness; -1 if absent."""
    depth = 0
    while i < len(s):
        ch = s[i]
        two = s[i:i + 2]
        if two in ("//", "/*"):
            i = skip_comment(s, i)
            continue
        if ch == '"':
            i = skip_string(s, i)
            continue
        if ch == "<":
            # a tablegen header angle group may contain braces in code
            # strings — but those are already string-skipped; bare '<'
            # does not nest braces, ignore
            i += 1
            continue
        if ch == "{":
            if want == "{":
                return i
            depth += 1
        elif ch == "}":
            if want == "}" and depth == 0:
                return i
            depth -= 1
        i += 1
    return -1


def dialect_from_td_path(rel_path):
    parts = rel_path.replace(os.sep, "/").split("/")
    if "dialect" in parts:
        i = parts.index("dialect")
        if i + 1 < len(parts):
            d = parts[i + 1]
            return TD_DIR_TO_DIALECT.get(d, d)
    return "?"


# ---------------------------------------------------------------------------
# .td parsing
# ---------------------------------------------------------------------------

def parse_all_defs(ref):
    """Every supply-counted def across the whole tblgen tree, with its
    span/header/body — the corrected census_ops discovery, plus the
    structure the transcriber extracts."""
    tblgen = os.path.join(ref, TBLGEN_ROOT)
    defs = []
    for dirpath, _dirs, files in os.walk(tblgen):
        for fn in sorted(files):
            if not fn.endswith(".td"):
                continue
            path = os.path.join(dirpath, fn)
            relp = os.path.relpath(path, tblgen)
            text = read(path)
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
                        continue
                    args = first_base_angle_group(span) or ""
                    qs = re.findall(r'"((?:[^"\\]|\\.)*)"', args)
                    if not qs:
                        continue
                    mnemonic = qs[0]
                if "_" in name:
                    dialect = name.split("_", 1)[0]
                else:
                    dialect = dialect_from_td_path(relp)
                line = text.count("\n", 0, m.start()) + 1
                defs.append({
                    "def": name,
                    "mnemonic": mnemonic,
                    "dialect": dialect,
                    "td_rel": relp,
                    "td_line": line,
                    "span": span,
                })
    defs.sort(key=lambda d: (d["td_rel"], d["td_line"]))
    return defs


def first_base_angle_group(span):
    """The <...> template argument group of the def's first base class,
    quote-aware (CPred<"..."> strings may contain angle brackets).
    Mirrors vpux-census-supply.py's helper verbatim."""
    m = TD_FIRST_BASE_RE.match(span)
    if not m:
        return None
    i = m.end() - 1  # at the '<'
    depth = 0
    while i < len(span):
        ch = span[i]
        if ch == '"':
            i = skip_string(span, i)
            continue
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return span[m.end():i]
        i += 1
    return None


def split_header_body(span):
    """(header, body, bodyless): the header runs to the first quote/
    comment-aware `{`; the body is the brace-matched remainder. A header
    that closes with `>;` before any `{` is a bodyless def."""
    brace = find_unbalanced(span, "{")
    if brace == -1:
        return span.rstrip(), "", True
    header = span[:brace]
    # match the closing brace
    depth = 0
    i = brace
    while i < len(span):
        ch = span[i]
        two = span[i:i + 2]
        if two in ("//", "/*"):
            i = skip_comment(span, i)
            continue
        if ch == '"':
            i = skip_string(span, i)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return header, span[brace + 1:i], False
        i += 1
    return header, span[brace + 1:], False


def find_bracket_group(s):
    """Contents of the first top-level [...] group in s, nesting-aware."""
    start = s.find("[")
    if start == -1:
        return None
    depth = 0
    i = start
    while i < len(s):
        if s[i] == '"':
            i = skip_string(s, i)
            continue
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                return s[start + 1:i]
        i += 1
    return None


def strip_line_comments(s):
    """Remove // comments (quote-aware — trait lists may carry quoted
    C++ names like HasParent<\"vpux::...\">, which must survive)."""
    out = []
    i = 0
    while i < len(s):
        if s[i] == '"':
            j = skip_string(s, i)
            out.append(s[i:j])
            i = j
            continue
        if s[i:i + 2] == "//":
            nl = s.find("\n", i)
            i = len(s) if nl == -1 else nl
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def normalize_trait(entry):
    """`DeclareOpInterfaceMethods<I, ["m1", "m2"]>` -> `I(m1,m2)`."""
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
    # `# X.traits` concatenation pieces keep their identifier
    e = entry.strip()
    if e.startswith("#"):
        e = e[1:].strip()
    if e.endswith(".traits"):
        e = e[:-len(".traits")]
    return norm_ws(e)


def parse_def(rec):
    """Fill traits/operands/attributes/results/regions/summary/kind into
    the def record (in place). Returns a list of anomaly strings."""
    anomalies = []
    span = rec["span"]
    header, body, bodyless = split_header_body(span)
    after_colon = header.split(":", 1)[1] if ":" in header else ""
    elements = split_top(after_colon)
    if not elements:
        return ["no base list"]
    first = elements[0]
    base_m = re.match(r"([\w:]+)\s*<", first)
    base_name = base_m.group(1) if base_m else first.split("<")[0].strip()

    kind = "Op"
    if any(base_name == b for b in INTERFACE_BASES):
        kind = "Interface"
    elif any(base_name == b for b in TRAIT_BASES):
        kind = "Trait"

    traits = []
    bracket = find_bracket_group(first)
    if bracket is not None:
        traits += [normalize_trait(e)
                   for e in split_top(strip_line_comments(bracket))]
    for e in elements[1:]:
        traits.append(normalize_trait(e))
    # `# GraphRegionNoTerminator.traits` concatenations after the base
    for hm in re.finditer(r"#\s*([\w:]+)\s*\.\s*traits", header):
        t = normalize_trait(hm.group(0))
        if t and t not in traits:
            traits.append(t)
    traits = [t for t in traits if t]

    sm = re.search(r'let\s+summary\s*=\s*"((?:[^"\\]|\\.)*)"', body)
    summary = sm.group(1) if sm else ""
    # multi-line [{ ... }] summaries
    if not sm:
        sm2 = re.search(r"let\s+summary\s*=\s*\[\{(.*?)\}\]", body, re.S)
        if sm2:
            summary = norm_ws(sm2.group(1))

    def extract(kw):
        m = re.search(r"let\s+" + kw + r"\s*=\s*\(", body)
        if not m:
            return ""
        # paren-match the tuple (quote-aware), starting AT the '('
        depth = 0
        i = m.end() - 1
        start = i
        while i < len(body):
            ch = body[i]
            if ch == '"':
                i = skip_string(body, i)
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    # drop the leading ins/outs/region keyword; tighten
                    # ` : $` spacing so the :$ split below is uniform
                    # (the reference writes both `Type:$name` and
                    # `Type : $name` — e.g. VPURT ops.td:48)
                    s = re.sub(r"^(ins|outs|region)\b\s*", "",
                               body[start + 1:i])
                    s = re.sub(r"\s*:\s*\$\s*", ":$", s)
                    return norm_ws(s)
            i += 1
        anomalies.append(f"{kw} tuple never closes")
        return ""

    arguments = extract("arguments")
    results = extract("results")
    regions = extract("regions")

    operands, attributes = [], []
    if arguments:
        for e in split_top(arguments):
            if ":$" in e:
                typ, _, nm = e.rpartition(":$")
                # the IE batch's stated heuristic (an entry whose TYPE
                # names an Attr is an attribute), extended to the
                # NPUReg40XX-class PROPERTY spellings (UnitProp,
                # DmaDescriptorProp — `prop-dict` ops)
                is_attr = "Attr" in typ or "Prop" in typ
                (attributes if is_attr else operands).append(f"{nm}:{typ}")
            else:
                operands.append(e)

    def named(entries):
        out = []
        for e in entries:
            if ":$" in e:
                typ, _, nm = e.rpartition(":$")
                out.append(f"{nm}:{typ}")
            else:
                out.append(e)
        return out

    if results:
        results = ", ".join(named(split_top(results)))

    rec.update({
        "kind": kind,
        "base": base_name,
        "traits": traits,
        "operands": ", ".join(operands),
        "attributes": ", ".join(attributes),
        "results": results,
        "regions": regions,
        "summary": summary,
        "bodyless": bodyless,
    })
    if bodyless:
        anomalies.append("bodyless def")
    return anomalies


# ---------------------------------------------------------------------------
# semantic .cpp resolution
# ---------------------------------------------------------------------------

def snake_case(n):
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", n)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", s)
    return s.lower()


def cpp_roots_for(rec, ref):
    """The candidate src roots for a def's dialect, in priority order —
    the td file's own tree first (arch-specific defs resolve in their
    arch tree), then the shared dialect/ tree."""
    parts = rec["td_rel"].replace(os.sep, "/").split("/")
    roots = []
    if parts and parts[0].startswith("NPU") and "dialect" in parts:
        arch = parts[0]
        d = parts[parts.index("dialect") + 1]
        roots.append(f"{SRC_ROOT}/{arch}/dialect/{d}")
        roots.append(f"{SRC_ROOT}/dialect/{d}")
    else:
        # "dialect/<dir>/..." — the dialect dir is the SECOND component
        d = parts[1] if len(parts) > 1 else "?"
        roots.append(f"{SRC_ROOT}/dialect/{d}")
        # arch-shared fallbacks, if the dialect has an arch tree
        for arch in ("NPU40XX", "NPU37XX"):
            p = os.path.join(ref, SRC_ROOT, arch, "dialect", d)
            if os.path.isdir(p):
                roots.append(f"{SRC_ROOT}/{arch}/dialect/{d}")
    return [r for r in roots if os.path.isdir(os.path.join(ref, r))]


def build_class_index(root, ref):
    """class name (`NNDMAOp`) -> sorted relative .cpp paths under root
    whose text defines methods of the class (`NNDMAOp::`)."""
    index = {}
    base = os.path.join(ref, root)
    if not os.path.isdir(base):
        return index
    for dirpath, _dirs, files in os.walk(base):
        for fn in sorted(files):
            if not fn.endswith(".cpp"):
                continue
            path = os.path.join(dirpath, fn)
            text = read(path)
            relp = os.path.relpath(path, base)
            for m in re.finditer(r"\b(\w+Op|\w+Interface)::", text):
                lst = index.setdefault(m.group(1), [])
                if relp not in lst:
                    lst.append(relp)
    for lst in index.values():
        lst.sort()
    return index


def resolve_cpp(rec, ref, caches):
    """(cpp citation relative to src/vpux_compiler/src, how). Chain:
    per-op file (ops/ or IR/ops/) -> def-name method index -> file
    MENTIONING the class -> interface file -> shared ops.cpp ->
    dialect.cpp/serialize.cpp fallbacks."""
    def_name = rec["def"]
    # the C++ class name: the dialect prefix stripped when present
    cls = def_name
    pre = rec["dialect"] + "_"
    if def_name.startswith(pre):
        cls = def_name[len(pre):]
    if cls.endswith("Op"):
        stem = cls[:-2]
    elif cls.endswith("OpInterface"):
        stem = cls[:-len("OpInterface")]
    else:
        stem = cls
    roots = cpp_roots_for(rec, ref)

    def files_under(root):
        if root not in caches:
            base = os.path.join(ref, root)
            lst = []
            for dirpath, _dirs, fns in os.walk(base):
                for fn in sorted(fns):
                    if fn.endswith(".cpp"):
                        lst.append(
                            os.path.relpath(os.path.join(dirpath, fn), base)
                        )
            caches[root] = sorted(lst)
        return caches[root]

    for root in roots:
        rel_root = root.replace(SRC_ROOT + "/", "")
        # 1. the per-op file, in either ops/ or IR/ops/ layout
        for cand in {snake_case(stem), snake_case(rec["mnemonic"]),
                     stem.lower(), rec["mnemonic"].lower()}:
            for pref in ("ops/", "IR/ops/"):
                relp = f"{pref}{cand}.cpp"
                if relp in files_under(root):
                    return f"{rel_root}/{relp}", "per-op file"
        # 2. the def-name method index (`<X>Op::` definitions);
        #    transforms/passes files are PASS implementations, not op
        #    semantics — consulted only when nothing else defines the
        #    class
        def is_sem(f):
            return "/transforms/" not in f and not f.startswith("transforms/")
        sem = [f for f in files_under(root) if is_sem(f)]
        tra = [f for f in files_under(root) if not is_sem(f)]
        for relp in sem + tra:
            text = read(os.path.join(ref, root, relp))
            if re.search(rf"\b{re.escape(cls)}::", text):
                how = "def-name method index"
                if not is_sem(relp):
                    how += " (transforms)"
                return f"{rel_root}/{relp}", how
        # interfaces/traits prefer their ops_interfaces.cpp over any
        # mention (a transforms pass consuming the interface is not its
        # definition site)
        if rec["kind"] in ("Interface", "Trait"):
            for relp in ("ops_interfaces.cpp", "IR/ops_interfaces.cpp"):
                if relp in files_under(root):
                    return f"{rel_root}/{relp}", "interface file"
        # 3. a file MENTIONING the class (generated ops with no
        #    per-class methods — e.g. the bytecode VM instructions
        #    whose serialize is defined via the shared table); semantic
        #    trees first — a transforms pass that CONSUMES the op is
        #    not its semantic implementation
        mentions = [f for f in files_under(root)
                    if read(os.path.join(ref, root, f)).find(cls) >= 0]
        if mentions:
            non_tr = [f for f in mentions if is_sem(f)]
            prefers = [f for f in non_tr
                       if "/ops/" in f or f.startswith("ops")]
            pick = (prefers or non_tr or mentions)[0]
            how = "class mention" if is_sem(pick) else "class mention (transforms)"
            return f"{rel_root}/{pick}", how
        # 5. the shared ops.cpp / dialect.cpp / serialize.cpp
        for relp in ("ops.cpp", "IR/ops.cpp", "dialect.cpp", "IR/dialect.cpp",
                     "serialize.cpp", "IR/serialize.cpp"):
            if relp in files_under(root):
                return f"{rel_root}/{relp}", f"shared {relp.split('/')[-1]}"
    # last resort: the tblgen def itself (no src-side implementation
    # exists — recorded honestly, e.g. the pure-trait Declares)
    return f"tblgen {rec['td_rel']} (no src IR tree)", "no src tree"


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
    todo = {d for d in {r["dialect"] for r in supply} if d not in ALREADY_DONE}
    sup = {(r["def"], r["mnemonic"], r["td_file"], int(r["line"]))
           for r in supply if r["dialect"] in todo}
    ours = {(d["def"], d["mnemonic"], d["td_rel"], d["td_line"]) for d in defs}
    only_sup, only_ours = sup - ours, ours - sup
    if only_sup or only_ours:
        print("SUPPLY MISMATCH — transcription drifted from the census:",
              file=sys.stderr)
        for x in sorted(only_sup):
            print("  supply-only:", x, file=sys.stderr)
        for x in sorted(only_ours):
            print("  ours-only:  ", x, file=sys.stderr)
        sys.exit(1)
    return len(sup)


# ---------------------------------------------------------------------------
# emission
# ---------------------------------------------------------------------------

def rs_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_rust(defs, per_dialect):
    out = []
    w = out.append
    n_op = sum(1 for d in defs if d["kind"] == "Op")
    n_iface = sum(1 for d in defs if d["kind"] == "Interface")
    n_trait = sum(1 for d in defs if d["kind"] == "Trait")
    w("//! GENERATED by scripts/opsrest-td-transcribe.py — DO NOT EDIT BY HAND.")
    w("//!")
    w("//! The remaining-dialect def surface (stage39-opsrest, the FINAL")
    w("//! vocabulary batch of the 100%-coverage program): every supply-")
    w("//! census def of every dialect the IE (stage39-opsie) and VPU")
    w("//! (stage39-opsvpu) batches did not already transcribe — VPUIP,")
    w("//! VPUIPDPU, VPURT, Const, Shave, VPURegMapped, bytecode, ELF,")
    w("//! ELFNPU37XX, VPUMI37XX, VPUMI40XX, VPUASM, Core, Config, Net,")
    w("//! HostExec, NPUReg40XX, NPUReg50XX, NPUReg60XX (incl. the arch-")
    w("//! specific VPUIPDPU trees). Machine-transcribed from the pinned")
    w("//! reference tablegen tree (npu_compiler @ 0ce4ad625). Every entry")
    w("//! cites its .td def (file:line + def name) and the semantic .cpp")
    w("//! the reference implements the def in. Verified 1:1 against")
    w("//! docs/data/census/supply-ops.tsv (the tool fails loudly on any")
    w("//! drift). The pass-level behavior (inferReturnTypes, verifiers,")
    w("//! canonicalizers — the flags in")
    w("//! docs/data/census/opsrest-behavioral-followups.tsv) is separate")
    w("//! follow-up work; these are DEFINITIONS: the vocabulary.")
    w("//!")
    w(f"//! {n_op} ops + {n_iface} interface + {n_trait} trait defs =")
    w(f"//! {len(defs)} supply rows across {len(per_dialect)} dialects.")
    w("//! Regenerate: python3 scripts/opsrest-td-transcribe.py")
    w("")
    w("use super::registry::{OpDefinition, OpKind};")
    w("")
    w("/// The remaining-dialects supply count (the census denominator):")
    w("/// every row of supply-ops.tsv whose dialect is not IE/VPU.")
    w(f"pub const OPSREST_SUPPLY_COUNT: usize = {len(defs)};")
    w("")
    w("/// Per-dialect supply counts (the census table, machine-derived).")
    w("pub const OPSREST_PER_DIALECT: &[(&str, usize)] = &[")
    for d in sorted(per_dialect):
        w(f"    ({rs_str(d)}, {per_dialect[d]}),")
    w("];")
    w("")
    w("/// All remaining-dialect definitions, supply order (the .td walk).")
    w("pub fn opsrest_full_defs() -> Vec<OpDefinition> {")
    w("    let mut defs = Vec::new();")
    for d in defs:
        td_cite = f"{d['td_rel']}:{d['td_line']} def {d['def']}"
        w("    defs.push(opsrest_def(")
        w(f"        {rs_str(d['dialect'])},")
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
    w("fn opsrest_def(")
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
    w("")
    w("#[cfg(test)]")
    w("mod tests {")
    w("    use super::*;")
    w("    use crate::vpux::ir::registry::wave3_registry;")
    w("")
    w("    #[test]")
    w("    fn opsrest_defs_match_supply_count() {")
    w("        // ops + interface/trait defs = the census supply rows of")
    w("        // every dialect outside IE/VPU")
    w("        let defs = opsrest_full_defs();")
    w("        assert_eq!(defs.len(), OPSREST_SUPPLY_COUNT);")
    w("        let mut names: Vec<(String, String)> = defs")
    w("            .iter()")
    w("            .map(|d| (d.name.dialect.clone(), d.name.op.clone()))")
    w("            .collect();")
    w("        let n = names.len();")
    w("        names.sort_unstable();")
    w("        names.dedup();")
    w("        assert_eq!(names.len(), n, \"duplicate (dialect, mnemonic)\");")
    w("        // the per-dialect census table, row for row")
    w("        let mut per: std::collections::BTreeMap<String, usize> =")
    w("            Default::default();")
    w("        for d in &defs {")
    w("            *per.entry(d.name.dialect.clone()).or_insert(0) += 1;")
    w("        }")
    w("        for (dialect, count) in OPSREST_PER_DIALECT {")
    w("            assert_eq!(")
    w("                per.get(*dialect).copied().unwrap_or(0),")
    w("                *count,")
    w("                \"dialect {dialect} supply mismatch\"")
    w("            );")
    w("        }")
    w("        assert_eq!(per.len(), OPSREST_PER_DIALECT.len());")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn every_def_carries_citations() {")
    w("        for d in opsrest_full_defs() {")
    w("            assert!(")
    w("                d.td.contains(\" def \"),")
    w("                \"{} td citation malformed: {}\",")
    w("                d.name, d.td")
    w("            );")
    w("            // file:line + def name — the 1:1 citation form; the")
    w("            // def name is the tablegen class (…Op/…Interface),")
    w("            // distinct from the IR mnemonic")
    w("            let mut parts = d.td.split(' ');")
    w("            let loc = parts.next().unwrap();")
    w("            let def = parts.next_back().unwrap();")
    w("            assert!(loc.contains(':'), \"{}\", d.td);")
    w("            assert!(")
    w("                !def.is_empty() && !def.contains(' '),")
    w("                \"{} def name malformed: {}\",")
    w("                d.name, def")
    w("            );")
    w("            assert!(!d.cpp.is_empty(), \"{} lacks cpp citation\", d.name);")
    w("        }")
    w("    }")
    w("")
    w("    #[test]")
    w("    fn registry_resolves_every_opsrest_def() {")
    w("        let reg = wave3_registry();")
    w("        for d in opsrest_full_defs() {")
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
    w("    fn spot_checks_against_the_td() {")
    w("        let reg = wave3_registry();")
    w("        // VPURT ops.td: SWRunTime carries SW.Runtime — the dotted")
    w("        // IR name preserved verbatim")
    w("        let swrt = reg.lookup_dialect(\"VPURT\", \"SW.Runtime\").unwrap();")
    w("        assert!(swrt")
    w("            .attributes")
    w("            .contains(\"entryPoint:SymbolRefAttr\"));")
    w("        // the VPUIP TaskOp family the corrected census recovered")
    w("        // (ops.td:67, mnemonic is the 2nd template arg)")
    w("        let nndma = reg.lookup_dialect(\"VPUIP\", \"NNDMA\").unwrap();")
    w("        assert!(nndma.traits.contains(&\"ViewLikeOpInterface\"));")
    w("        assert!(reg.lookup_dialect(\"VPUIP\", \"SW.Kernel\").is_some());")
    w("        // VPUIPDPU (NPU37XX tree): descriptor-level DPU config ops")
    w("        let idu = reg")
    w("            .lookup_dialect(\"VPUIPDPU\", \"IDUInActivations\")")
    w("            .unwrap();")
    w("        assert!(idu.operands.contains(\"in_activations:AnyMemRef\"));")
    w("        assert!(idu")
    w("            .traits")
    w("            .iter()")
    w("            .any(|t| t.starts_with(\"HasParent\")));")
    w("        // bytecode: the VM instruction surface (dotted mnemonics)")
    w("        let add = reg.lookup_dialect(\"Bytecode\", \"add.i64\").unwrap();")
    w("        assert!(!add.summary.is_empty());")
    w("        // ELF: the unprefixed-def trees (dialect from the td path)")
    w("        let sec = reg.lookup_dialect(\"ELF\", \"CreateSection\").unwrap();")
    w("        assert!(sec.regions.contains(\"content\"));")
    w("        assert!(sec.traits.contains(&\"Symbol\"));")
    w("        // Const: Declare carries the ELFNPU37XX binary interface")
    w("        let decl = reg.lookup_dialect(\"Const\", \"Declare\").unwrap();")
    w("        assert!(decl")
    w("            .traits")
    w("            .iter()")
    w("            .any(|t| t.starts_with(\"ELFNPU37XX_BinaryOpInterface\")));")
    w("        // NPUReg40XX: the register-mapped DMA task")
    w("        let dma = reg.lookup_dialect(\"NPUReg40XX\", \"NNDMA\").unwrap();")
    w("        assert!(dma.attributes.contains(\"descriptor:\"));")
    w("        // Shave meta-ops; VPUMI40XX DPUInvariant; VPURegMapped")
    w("        assert!(reg")
    w("            .lookup_dialect(\"Shave\", \"KernelRegion\")")
    w("            .is_some());")
    w("        assert!(reg")
    w("            .lookup_dialect(\"VPUMI40XX\", \"DPUInvariant\")")
    w("            .is_some());")
    w("        assert!(reg")
    w("            .lookup_dialect(\"VPUMI40XX\", \"PPETask\")")
    w("            .is_some());")
    w("        assert!(reg")
    w("            .lookup_dialect(\"VPURegMapped\", \"ExecutionGroup\")")
    w("            .is_some());")
    w("        // core interfaces are first-class rows")
    w("        assert_eq!(")
    w("            reg.lookup_dialect(\"Core\", \"MultiViewOpInterface\")")
    w("                .unwrap()")
    w("                .kind,")
    w("            OpKind::Interface")
    w("        );")
    w("    }")
    w("}")
    return "\n".join(out) + "\n"


def emit_ledger(defs):
    """The behavioral-follow-up ledger: per def, the machine-detected
    semantic surface of its .cpp (what a pass-level translation owes)."""
    lines = [
        "# GENERATED by scripts/opsrest-td-transcribe.py — the behavioral",
        "# debt ledger of the remaining-dialects batch: per def, the",
        "# semantic surface its reference .cpp carries that a pass-level",
        "# translation still owes. (registry DEFINITIONS are landed;",
        "# these flags are the follow-up.)",
        "dialect\tdef\tmnemonic\tkind\tcpp\tcpp_resolution\tinfer_return_types\tverifier\tcustom_builders\tregions\tcanonicalizer\tfold\ttraits\tsummary",
    ]
    for d in defs:
        fl = d["flags"]
        lines.append("\t".join([
            d["dialect"], d["def"], d["mnemonic"], d["kind"], d["cpp"],
            d["cpp_how"],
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
    ap.add_argument("--stats", action="store_true",
                    help="print the parse/anomaly report and exit")
    args = ap.parse_args()

    defs = [d for d in parse_all_defs(args.ref)
            if d["dialect"] not in ALREADY_DONE]
    n = verify_against_supply(defs, load_supply())

    anomalies = []
    for d in defs:
        anomalies += [(d["def"], a) for a in parse_def(d)]

    per_dialect = OrderedDict()
    for d in defs:
        per_dialect[d["dialect"]] = per_dialect.get(d["dialect"], 0) + 1

    if args.stats:
        for name, a in anomalies:
            print(f"ANOMALY {name}: {a}")
        print(f"\nsupply rows (non-IE/VPU): {n}, transcribed: {len(defs)}")
        for k in sorted(per_dialect):
            print(f"  {k}: {per_dialect[k]}")
        return

    caches = {}
    for d in defs:
        d["cpp"], d["cpp_how"] = resolve_cpp(d, args.ref, caches)
        cpp_path = os.path.join(args.ref, SRC_ROOT, d["cpp"]) \
            if not d["cpp"].startswith("tblgen") else None
        text = read(cpp_path) if cpp_path and os.path.exists(cpp_path) else ""
        d["flags"] = {
            "infer_return_types": bool(
                re.search(r"inferReturnTypeComponents|inferReturnTypes", text)
            ),
            "verifier": bool(re.search(r"::verify|verifyOp\(", text)),
            "custom_builders": "let builders" not in text
            and bool(re.search(r"::build\(", text)),
            "regions": bool(d["regions"]),
            "canonicalizer": bool(
                re.search(r"::canonicalize|getCanonicalization", text)
            ),
            "fold": bool(re.search(r"::fold\(", text)),
        }

    kinds = {}
    for d in defs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    how = {}
    for d in defs:
        how[d["cpp_how"]] = how.get(d["cpp_how"], 0) + 1
    stats = {
        "supply_rows_non_ie_vpu": n,
        "transcribed": len(defs),
        "kinds": kinds,
        "cpp_resolution": how,
        "parse_anomalies": len(anomalies),
        "with_traits": sum(1 for d in defs if d["traits"]),
        "with_regions": sum(1 for d in defs if d["regions"]),
        "with_attributes": sum(1 for d in defs if d["attributes"]),
        "per_dialect": dict(per_dialect),
    }
    print(json.dumps(stats, indent=1, sort_keys=True))

    if not args.check:
        rs = emit_rust(defs, per_dialect)
        import subprocess as sp
        p = sp.run(
            ["rustfmt", "--edition", "2021", "--emit", "stdout"],
            input=rs, capture_output=True, text=True,
        )
        if p.returncode != 0:
            sys.exit(f"rustfmt failed:\n{p.stderr}")
        with open(OUT_RS, "w") as f:
            f.write(p.stdout)
        with open(OUT_LEDGER, "w") as f:
            f.write(emit_ledger(defs))
        print(f"wrote {os.path.relpath(OUT_RS, ROOT)}")
        print(f"wrote {os.path.relpath(OUT_LEDGER, ROOT)}")


if __name__ == "__main__":
    main()
