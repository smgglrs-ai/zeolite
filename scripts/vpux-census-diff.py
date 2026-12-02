#!/usr/bin/env python3
"""The coverage DIFF (stage38-gapcensus): supply census vs demand census.

Inputs (all committed / regenerable):
  docs/data/census/supply-passes.tsv   (scripts/vpux-census-supply.py)
  docs/data/census/supply-ops.tsv      (scripts/vpux-census-supply.py)
  docs/data/census/demand-passes.tsv   (zeolite vpux-census)
  src/vpux/**.rs                       (the modeled-op + frontend sets)
  ~/.cache/zeolite/deepseek-r1-1.5b-genai/openvino_model.xml (READ-ONLY
      — the DeepSeek genai corpus entry; the LLM demand side)

Outputs (committed):
  docs/data/census/coverage-passes.tsv — every supply pipeline member
      classified: translated / noop-* / gap (loud) / ABSENT (silent)
  docs/data/census/coverage-ops.tsv    — per-dialect op coverage:
      modeled (referenced by our IR/pass code) vs not
  docs/data/census/llm-gap.tsv         — the DeepSeek genai layer types,
      counts, and our import status — the ranked LLM demand gap
  docs/data/census/coverage-summary.json

Every classification is mechanical name matching after a stated
normalization; the script prints the match statistics so a naming drift
shows up as mass-ABSENT rather than hiding.
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CENSUS = os.path.join(ROOT, "docs/data/census")
SRC_VPUX = os.path.join(ROOT, "src/vpux")
GENAI_XML = os.path.expanduser(
    "~/.cache/zeolite/deepseek-r1-1.5b-genai/openvino_model.xml"
)

# OV-IR layer type -> IE dialect mnemonic (identity except where the
# reference renamed the op; pinned against supply-ops.tsv)
OV_TO_IE = {
    "ScaledDotProductAttention": "SDPA",
}


def norm_pass(name):
    """Normalize a pass name for matching: lowercase, strip a dialect
    prefix, CamelCase -> kebab, drop '#N' repeat markers, then remove
    all separators (the reference and our registry hyphenate compound
    names differently: fuse-rmsnorm vs fuse-rms-norm)."""
    n = name.strip()
    n = re.sub(r"#\d+$", "", n)
    if "." in n:
        n = n.split(".", 1)[1]
    # our registry writes "ConvertVPUIP2VPUMI40XX" where the reference
    # arg is "convert-VPUIP-to-VPUMI40XX" — normalize X2Y to XtoY
    n = re.sub(r"(?<=[A-Za-z])2(?=[A-Za-z])", "to", n)
    n = re.sub(r"(?<!^)(?=[A-Z])", "-", n)
    n = n.lower()
    return re.sub(r"[-_]", "", n)


# known spellings that differ beyond separator normalization.
# Left = the reference's td arg (normalized key), right = OUR registry's
# spelling (normalized key) — each pinned by grepping both sides.
PASS_ALIASES = {
    # MLIR's arg is "canonicalize"; our registry pins "canonicalizer"
    "canonicalize": "canonicalizer",
    # reference "create-elf-X" vs our "AddX" (ELF tail)
    "createelfrelocations": "addelfrelocations",
    "createelfsymboltable": "addelfsymboltable",
    "setelfentrypoint": "setentrypoint",
    "setelfopoffsets": "setopoffsets",
    # reference "convert-A-to-B" vs our "ConvertA2B" (the digit form —
    # handled generically below for X2Y, kept here as documentation)
    "convertvpuiptovpumi40xx": "convertvpuiptovpumi40xx",
    "convertvpumi40xxtovpuasm": "convertvpumi40xxtovpuasm",
    "convertvpuasmitonpureg40xx": "convertvpuasm2npureg40xx",
}

REGISTRY_FILES = {
    "pipelines.rs", "mod.rs", "census.rs", "tail.rs", "drivers.rs",
    # the phase registries themselves (their gap() citations would
    # poison the index — every gap cites the .cpp it defers)
    "ie.rs",
    # the GENERATED registry vocabulary tables (stage39-opsie/-opsvpu/
    # -opsrest): their per-def .cpp citations are def citations, not
    # emitter implementations — e.g. opsrest_generated.rs cites
    # convert_allocations_to_declarations.cpp for VPUIP.StaticAlloc's
    # only mention site, which must not flip the pass census
    "ie_ops_generated.rs", "op_defs.rs", "interfaces.rs",
    "opsrest_generated.rs",
}


def emitter_impl_index():
    """Reference-.cpp-basename -> Rust files citing it OUTSIDE the
    pipeline registries. The ELF-tail members (LowerVPUIP2ELF and parts
    of the VPUIP phase) are translated as EMITTERS (src/vpux/elf_out/**,
    the byte-gated section writers) rather than as pipeline Pass
    entries — the registry marks them 'gap' even though the logic
    exists (1:1 line citations to the reference .cpp) and the 5/5
    corpus byte gates prove its behavior. Matching on the reference
    FILE name (not the pass name) keeps this precise: an implementing
    module cites the .cpp it translates."""
    idx = {}
    for dirpath, _dirs, files in os.walk(SRC_VPUX):
        for fn in files:
            if not fn.endswith(".rs") or fn in REGISTRY_FILES:
                continue
            path = os.path.join(dirpath, fn)
            relp = os.path.relpath(path, ROOT)
            text = open(path, errors="replace").read()
            for m in re.finditer(r"([\w./-]+\.cpp)", text):
                base = m.group(1).split("/")[-1]
                # normalize: our citations spell the reference file
                # slightly differently at times (case, plural, path)
                key = re.sub(r"[^a-z0-9]", "", base.lower().replace(".cpp", ""))
                idx.setdefault(key, set()).add(relp)
    return idx


def camel_key(name):
    """'VPUMI40XX.ResolveWLMTaskLocation' / '...resolve-wlm-task-location'
    -> a normalized lookup key for emitter_impl_index."""
    n = name.split(".", 1)[1] if "." in name else name
    return re.sub(r"[-_]", "", n).lower()


def load_tsv(path):
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"))) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# passes
# ---------------------------------------------------------------------------

def classify_passes():
    supply = load_tsv(os.path.join(CENSUS, "supply-passes.tsv"))
    demand = load_tsv(os.path.join(CENSUS, "demand-passes.tsv"))

    # demand lookup by normalized name -> best status
    # (translated > translated-emitter > noop-* > gap: a member both
    # translated and gapped under two spellings counts as translated)
    rank = {"translated": 0, "translated-emitter": 1, "noop-proven": 2, "noop-analysis": 2,
            "noop-option-off": 2, "noop-root-absent": 2, "gap": 3}
    dmap = {}
    for r in demand:
        k = PASS_ALIASES.get(norm_pass(r["name"]), norm_pass(r["name"]))
        if k not in dmap or rank[r["status"]] < rank[dmap[k][0]]:
            dmap[k] = (r["status"], r["reference"])
    dkeys = list(dmap)
    emitters = emitter_impl_index()

    def lookup(k):
        """exact, then alias, then longest-prefix (our registry sometimes
        abbreviates a reference pass id — 'convert-gather-elements' for
        'convert-gather-elements-to-gather'; a >=10-char one-sided
        prefix match is treated as the same member, counted below)."""
        if k in dmap:
            return dmap[k][0], "exact", dmap[k][1]
        a = PASS_ALIASES.get(k, k)
        if a in dmap:
            return dmap[a][0], "alias", dmap[a][1]
        for dk in dkeys:
            if len(dk) >= 10 and (k.startswith(dk) or dk.startswith(k)):
                return dmap[dk][0], "prefix", dmap[dk][1]
        return None, "none", None

    rows = []
    counts = Counter()
    match_kinds = Counter()
    # dedupe by pass name (a pass appears once per pipeline mention):
    # keep the BEST status across its mentions (translated > noop > gap)
    best = {}
    rank = {"translated": 0, "translated-emitter": 1, "implemented-unregistered": 2, "noop-proven": 3, "noop-analysis": 3,
            "noop-option-off": 3, "noop-root-absent": 3, "gap": 4, "ABSENT": 5}
    for s in supply:
        name = s["pass_name"]
        status, kind, ref = lookup(norm_pass(name))
        if status is None:
            status = "ABSENT"
        # a LOUD gap whose logic is implemented outside the pass
        # registries (the ELF-tail emitter class): the matched demand
        # row's citation names a reference .cpp that a non-registry
        # Rust module cites line-by-line — counted separately, never as
        # translated-by-pipeline
        if status == "gap" and ref:
            m2 = re.search(r"([\w-]+\.cpp)", ref)
            if m2:
                ekey = re.sub(r"[^a-z0-9]", "", m2.group(1).lower().replace(".cpp", "").replace(".cpp", ""))
                if ekey in emitters:
                    status = "implemented-unregistered"
                    kind = "implemented-unregistered"
        match_kinds[kind] += 1
        if name not in best or rank[status] < rank[best[name]["status"]]:
            best[name] = {
                "pass_name": name,
                "status": status,
                "gated": s["gated"],
                "builder": s["builder"],
                "file": s["file"],
                "line": s["line"],
            }
    for name in sorted(best):
        r = best[name]
        counts[r["status"]] += 1
        rows.append(r)
    with open(os.path.join(CENSUS, "coverage-passes.tsv"), "w") as f:
        f.write("pass_name\tstatus\tgated\tbuilder\tfile\tline\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in
                    ("pass_name", "status", "gated", "builder", "file", "line")) + "\n")
    # how many demand names matched nothing (naming-drift detector —
    # should be ~0; anything else shows up as mass-ABSENT)
    supply_keys = {norm_pass(s["pass_name"]) for s in supply} | set(PASS_ALIASES.values())
    unmatched = [r["name"] for r in demand
                 if PASS_ALIASES.get(norm_pass(r["name"]), norm_pass(r["name"])) not in supply_keys]
    return counts, rows, unmatched, match_kinds


# ---------------------------------------------------------------------------
# ops
# ---------------------------------------------------------------------------

def our_modeled_ops():
    """Op names our code references, per dialect: every
    OpName::new("Dialect", "Name") (and the const-fn spellings) in
    src/vpux. This is the MODELED set — an op referenced anywhere in
    the translation (matched, created, or imported).

    stage39-opsrest semantics unification (OPSIE/OPSVPU RECONCILE):
    the generated dialect tables' registration forms are REGISTRY
    VOCABULARY, counted in REGISTERED below, not here — 'modeled'
    reverts to its stage38 meaning (referenced by IR/pass code), so
    the two columns no longer double-count the same tables."""
    modeled = {}
    pat = re.compile(r'OpName::new\("(\w+)",\s*"(\w+)"\)')
    for dirpath, _dirs, files in os.walk(SRC_VPUX):
        for fn in files:
            if not fn.endswith(".rs"):
                continue
            text = open(os.path.join(dirpath, fn), errors="replace").read()
            for m in pat.finditer(text):
                # dialect spelling is normalized to the tablegen prefix
                # (we write "const", the .td defs are Const_*)
                modeled.setdefault(m.group(1).lower(), set()).add(m.group(2))
    return modeled


# stage39-opsie: the REGISTRY-registered set — op/interface DEFINITIONS
# in the DialectRegistry. A registered op is VOCABULARY (name, traits,
# operand/result structure, citations) — distinct from MODELED
# (referenced by IR/pass code): an op with no behavioral consumer yet
# is still a valid registry entry.
# stage39-opsrest: EVERY registration form counts — the curated
# D::new/OpDefinition::new spellings, the IE table's ie_def(, the VPU
# tables' vpux_op_def!/vpu_op_interface! macros (previously only
# counted as MODELED — the opsvpu round's 262/262 was the modeled
# column), and the remaining-dialects table's opsrest_def(. The
# generated-table forms are excluded from MODELED above so the two
# columns stay disjoint in what they measure.
# LIT/DSIMPORT RECONCILE: additive arms; the census data regenerates
# atomically.
REGISTERED_FORMS = [
    re.compile(r'\b(?:D|OpDefinition)::new\(\s*"(\w+)",\s*"([^"]+)"'),
    re.compile(r'\bie_def\(\s*"(\w+)",\s*"([^"]+)"'),
    re.compile(r'\bopsrest_def\(\s*"(\w+)",\s*"([^"]+)"'),
    re.compile(r'\b(?:vpux_op_def|vpu_op_interface)!\(\s*"(\w+)",\s*"([\w.]+)"'),
]


def registry_registered_ops():
    registered = {}
    for dirpath, _dirs, files in os.walk(SRC_VPUX):
        for fn in files:
            if not fn.endswith(".rs"):
                continue
            text = open(os.path.join(dirpath, fn), errors="replace").read()
            for pat in REGISTERED_FORMS:
                for m in pat.finditer(text):
                    registered.setdefault(m.group(1).lower(), set()).add(m.group(2))
    return registered


def frontend_importable():
    """The layer types our wave-2 frontend can import: the string
    literals of parse_node's match arms (src/vpux/frontend/ie.rs — the
    IE.cpp getParser dispatch restricted to the corpus opset)."""
    text = open(os.path.join(SRC_VPUX, "frontend/ie.rs"), errors="replace").read()
    m = re.search(r"fn parse_node.*?\n    fn ", text, re.S)
    if not m:
        sys.exit("parse_node not found in frontend/ie.rs")
    arms = re.findall(r'"([A-Za-z0-9_]+)"', m.group(0))
    return set(a for a in arms if a not in ("floor", "nearest"))


def classify_ops():
    supply = load_tsv(os.path.join(CENSUS, "supply-ops.tsv"))
    modeled = our_modeled_ops()
    registered = registry_registered_ops()
    per_dialect = OrderedDict()
    with open(os.path.join(CENSUS, "coverage-ops.tsv"), "w") as f:
        f.write("dialect\tsupply_ops\tmodeled\tmodeled_list\tregistered\tregistered_list\n")
        for d in sorted({r["dialect"] for r in supply}):
            mnems = {r["mnemonic"] for r in supply if r["dialect"] == d}
            ours = modeled.get(d.lower(), set())
            reg = registered.get(d.lower(), set())
            inter = sorted(mnems & ours)
            rinter = sorted(mnems & reg)
            per_dialect[d] = (len(mnems), len(inter), len(rinter))
            f.write(f"{d}\t{len(mnems)}\t{len(inter)}\t{','.join(inter)}"
                    f"\t{len(rinter)}\t{','.join(rinter)}\n")
    return per_dialect


# ---------------------------------------------------------------------------
# the LLM demand (DeepSeek genai)
# ---------------------------------------------------------------------------

def llm_gap():
    if not os.path.exists(GENAI_XML):
        return None, []
    text = open(GENAI_XML, errors="replace").read()
    types = Counter(
        m.group(1) for m in re.finditer(r'<layer [^>]*type="([A-Za-z0-9_]+)"', text)
    )
    importable = frontend_importable()
    supply_ie = {
        r["mnemonic"] for r in load_tsv(os.path.join(CENSUS, "supply-ops.tsv"))
        if r["dialect"] == "IE"
    }
    rows = []
    for t, n in types.most_common():
        ie = OV_TO_IE.get(t, t)
        rows.append({
            "ov_type": t,
            "count": n,
            "ie_mnemonic": ie,
            "in_reference_ie_opset": ie in supply_ie,
            "frontend_importable": t in importable,
        })
    with open(os.path.join(CENSUS, "llm-gap.tsv"), "w") as f:
        f.write("ov_type\tcount\tie_mnemonic\tin_reference_ie_opset\tfrontend_importable\n")
        for r in rows:
            f.write("\t".join(str(r[c]).lower() if isinstance(r[c], bool) else str(r[c])
                              for c in ("ov_type", "count", "ie_mnemonic",
                                        "in_reference_ie_opset", "frontend_importable")) + "\n")
    return types, rows


# ---------------------------------------------------------------------------

def main():
    counts, pass_rows, unmatched, match_kinds = classify_passes()
    per_dialect = classify_ops()
    types, llm_rows = llm_gap()

    supply_total = sum(counts.values())
    gated = Counter()
    for r in pass_rows:
        if r["gated"] == "True":
            gated[r["status"]] += 1
    summary = {
        "supply_pipeline_members_unique": supply_total,
        "pass_status_counts": dict(counts),
        "pass_status_counts_gated_mentions": dict(gated),
        "translated_pct": round(100 * counts["translated"] / supply_total, 1),
        "translated_emitter_pct": round(100 * counts.get("translated-emitter", 0) / supply_total, 1),
        "covered_any_form_pct": round(
            100 * (counts["translated"] + counts.get("translated-emitter", 0)
                   + counts.get("implemented-unregistered", 0)
                   + counts["noop-proven"] + counts["noop-analysis"]
                   + counts["noop-option-off"] + counts["noop-root-absent"]) / supply_total, 1),
        "loud_gap_pct": round(100 * counts["gap"] / supply_total, 1),
        "silently_absent_pct": round(100 * counts["ABSENT"] / supply_total, 1),
        "demand_names_not_in_supply": unmatched,
        "supply_mention_match_kinds": dict(match_kinds),
        "ops_supply_total": sum(v[0] for v in per_dialect.values()),
        "ops_modeled_total": sum(v[1] for v in per_dialect.values()),
        "ops_registered_total": sum(v[2] for v in per_dialect.values()),
        "ops_per_dialect": {k: {"supply": v[0], "modeled": v[1], "registered": v[2]}
                            for k, v in per_dialect.items()},
    }
    if llm_rows is not None:
        layers = sum(r["count"] for r in llm_rows)
        unimp = [r for r in llm_rows if not r["frontend_importable"] and r["ov_type"] not in ("Parameter", "Result", "Const")]
        summary["llm_demand"] = {
            "layers_total": layers,
            "distinct_types": len(llm_rows),
            "types_not_importable": len(unimp),
            "layers_not_importable": sum(r["count"] for r in unimp),
            "ranked": [
                {"type": r["ov_type"], "count": r["count"],
                 "in_reference_ie_opset": r["in_reference_ie_opset"]}
                for r in unimp
            ],
        }
    with open(os.path.join(CENSUS, "coverage-summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
