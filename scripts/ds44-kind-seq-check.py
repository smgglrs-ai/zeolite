#!/usr/bin/env python3
# scripts/ds44-kind-seq-check.py — MILE-44 instrument: our FA-entry exec
# kind sequence (the BT41 dump, ZEOLITE_DSIE_BACKEND_DUMP_BT=41) vs the
# pinned reference cost vector's kind column (ds36-cycle-costs.tsv),
# position-for-position. The apply-guard surface for the 16,729-row
# VPUNN cost vector (the 237 positional mismatches of mile-42 — the
# rotary exec-order rotation, root-fixed in mile-38).
#
# Usage: ds44-kind-seq-check.py <ours-fa-entry.tsv> [costs.tsv]
import sys

ours_path = sys.argv[1]
tsv_path = sys.argv[2] if len(sys.argv) > 2 else "docs/data/census/ds36-cycle-costs.tsv"

ours = []
with open(ours_path) as f:
    for line in f:
        line = line.rstrip("\n")
        if not line:
            continue
        # the walk dump: "<idx>\t<kind>\t<cycleCost>\t<loc>"
        cols = line.split("\t")
        ours.append(cols[1] if len(cols) > 1 else "?")

ref = []
with open(tsv_path) as f:
    for line in f:
        line = line.rstrip("\n")
        if not line:
            continue
        cols = line.split("\t")
        ref.append(cols[1])

print(f"ours {len(ours)} execs, ref {len(ref)} rows")
n = min(len(ours), len(ref))
mism = [i for i in range(n) if ours[i] != ref[i]]
print(f"kind-sequence mismatches: {len(mism)} of {n}")
if mism:
    # compress into runs
    runs = []
    start = prev = mism[0]
    for i in mism[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        runs.append((start, prev))
        if i is not None:
            start = prev = i
    print(f"mismatch runs: {len(runs)}")
    for s, e in runs[:40]:
        print(f"  [{s}..{e}] ours={ours[s:e+1][:8]} ref={ref[s:e+1][:8]}")
