#!/usr/bin/env python3
# scripts/ds44-rotation-bisect.py — MILE-44 instrument: the SDPA-q-prep
# exec-order rotation bisect over the reference's own file-tree IR dump
# (scripts/ds37-tree-probe.sh). For every pass-boundary file, extract
# the layer-1 op order around the q-rope Add / the SDPA-derived ops /
# k_proj — the flip boundary names the pass that hoists the SDPA q-prep
# block before the k_proj chain (the 237 kind-sequence mismatches'
# root; ours keeps the XML order: SDPA wholly after v_proj).
#
# Usage: ds44-rotation-bisect.py <tree-dir>
import os, re, sys

# the result-SSA anchor: the op's own name at line start (an operand
# reference mid-line must NOT match)
RESULT_SSA = re.compile(r"^\s*%(__module\S+|past_key_values\S+) = [\w.]+")
# view/cast ops are excluded from the anchors: the k_proj Slice of the
# fused QKV output precedes the q-rope chain and would mask the real
# compute-op order (the rotation's subject)
VIEWS = (
    "Slice",
    "ShapeCast",
    "PermuteCast",
    "LayoutCast",
    "AffineReshape",
    "Reshape",
    "Convert",
    "Concat",
    "Transpose",
    "MemPermute",
)

def is_compute(line):
    m = re.search(r"= ([\w.]+)", line)
    if not m:
        return False
    op = m.group(1).split(".")[-1]
    return op not in VIEWS

tree = sys.argv[1]
mod = os.path.join(tree, "builtin_module_Model0")
files = sorted(
    (f for f in os.listdir(mod) if f.endswith(".mlir")),
    key=lambda f: (int(f.split("_")[0]), f),
)
# the func-level files: M<number>_<pass>.mlir live under subdirs? The
# ds37 protocol: module-level counters print into builtin_module_Model0/
# directly; func-level files under the func dirs. Walk everything.
all_files = []
for root, _, fs in os.walk(tree):
    for f in fs:
        if f.endswith(".mlir"):
            p = os.path.join(root, f)
            all_files.append((os.path.getmtime(p), p))
all_files.sort()


def probe(path):
    """Return (sdpa_pos, kproj_pos, add_pos) — the first line offsets of
    the layer-1 SDPA-derived / k_proj / q-rope-Add ops, or None. Only
    RESULT-SSA matches (anchored at line start): operand references
    inside op lines would pollute the position (the first bisect's
    false negatives)."""
    sdpa = kp = add = None
    with open(path, errors="replace") as fh:
        for i, l in enumerate(fh):
            m = RESULT_SSA.search(l)
            if not m:
                continue
            if "const.Declare" in l or "= const." in l:
                continue
            if not is_compute(l):
                continue
            name = re.sub(r"_\d+$", "", m.group(1))
            if "layers.1.self_attn2Faten3A3Ascaled_dot_product" in name:
                if sdpa is None:
                    sdpa = i
            elif "layers.1.self_attn.k_proj2Fov" in name:
                if kp is None:
                    kp = i
            elif "layers.1.self_attn2Faten3A3Aadd2FAdd" in name:
                if add is None:
                    add = i
            if sdpa is not None and kp is not None and add is not None:
                break
    return sdpa, kp, add


print(f"{'file':<60} {'sdpa':>9} {'k_proj':>9} {'verdict'}")
prev = None
for _, p in all_files:
    sdpa, kp, add = probe(p)
    if sdpa is None or kp is None:
        continue
    verdict = "SDPA<k_proj" if sdpa < kp else "SDPA>k_proj"
    mark = ""
    if prev is not None and prev != verdict:
        mark = "   <<< FLIP"
    prev = verdict
    rel = os.path.relpath(p, tree)
    print(f"{rel:<60} {sdpa:>9} {kp:>9} {verdict}{mark}")
