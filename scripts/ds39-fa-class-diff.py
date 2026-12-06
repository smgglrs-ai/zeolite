#!/usr/bin/env python3
# ds39-fa-class-diff.py — the (kind, primary-loc) class diff between OUR
# FA-entry exec table (the ZEOLITE_DSIE_BACKEND_DUMP_BT=41 tsv) and the
# reference's own FA-entry table (scripts/ds38-ref-fa-table.py output).
#
# THE DS39 LOC MODEL (the mile-39 decomposition): the reference's op locs
# are MLIR FusedLocs and every name-deriving surface (the debug IR
# printer's mangled SSA names, the profiling task names) projects to the
# PRIMARY part — the origin friendly name from the IR XML — so the
# reference's table carries bare model names only. OUR substrate models
# locs as flat strings with the pass suffixes appended, so our tsv prints
# the full suffix chains. To compare CONTENT, this script projects our
# locs to their primary by longest-prefix match against the reference's
# own name set (the friendly names the import stamped), then diffs the
# (kind, primary-loc) multisets.
#
# usage: ds39-fa-class-diff.py OURS.tsv REF.tsv [out.txt]
import sys
from collections import Counter

ours_path, ref_path = sys.argv[1], sys.argv[2]
out_path = sys.argv[3] if len(sys.argv) > 3 else None


def read_tsv(path, ours):
    rows = []
    with open(path) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if ours:
                # idx, kind, "-", loc, VPUIP.op
                idx, kind, _dash, loc = cols[0], cols[1], cols[2], cols[3]
            else:
                # idx, kind, VPUIP.op, loc
                idx, kind, loc = cols[0], cols[1], cols[3]
            rows.append((int(idx), kind, loc))
    return rows


ours = read_tsv(ours_path, ours=True)
ref = read_tsv(ref_path, ours=False)

# the reference's name set = the primary vocabulary
ref_names = sorted({loc for _, _, loc in ref if loc}, key=len, reverse=True)


def primary(loc):
    if not loc:
        return loc
    if loc in ref_names:
        return loc
    for n in ref_names:
        if loc.startswith(n + ".") or loc.startswith(n):
            return n
    return loc


ours_c = Counter((k, primary(l)) for _, k, l in ours)
ref_c = Counter((k, l) for _, k, l in ref)

diff = {}
for k in set(ours_c) | set(ref_c):
    d = ours_c.get(k, 0) - ref_c.get(k, 0)
    if d:
        diff[k] = d

lines = []
lines.append(
    f"# ds39 FA-entry (kind,primary-loc) class diff — ours {len(ours)} execs vs ref {len(ref)}"
)
lines.append(
    f"# ours multiset {dict(Counter(k for _, k, _ in ours))} vs "
    f"ref {dict(Counter(k for _, k, _ in ref))}"
)
lines.append(f"# {len(diff)} differing classes; the top 60 by |delta|:")
for (k, l), d in sorted(diff.items(), key=lambda kv: -abs(kv[1]))[:60]:
    sign = "+" if d > 0 else "-"
    lines.append(f" {sign}{abs(d)}  ref={ref_c.get((k, l), 0):6d} ours={ours_c.get((k, l), 0):6d}  {k:10s} {l}")

text = "\n".join(lines) + "\n"
if out_path:
    open(out_path, "w").write(text)
else:
    sys.stdout.write(text)
