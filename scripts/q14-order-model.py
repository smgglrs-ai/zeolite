#!/usr/bin/env python3
"""q14-order-model.py — reconstruct the GOLDEN's const placement ORDER from
the r13 family stream (ours idx/size/gold_off/loc), and diff it against
ours' emit order: print the golden's ordered loc sequence at boundaries
(the band structure) + the inversions vs ours.

usage: q14-order-model.py <q13families-stream>
"""
import sys

rows = []
for line in open(sys.argv[1]):
    i, off, size, g, attrs, loc = (line.rstrip("\n").split("\t") + ["", ""])[:6]
    rows.append((int(i), int(off, 16), int(size), None if g == "X" else int(g, 16), loc))

ok = [r for r in rows if r[3] is not None]
gs = sorted(ok, key=lambda r: r[3])
print(f"located {len(gs)}")

# golden order vs ours order: list runs of the golden order as
# [gold_idx_range] ours-idx runs, compressing contiguous ours-idx runs
runs = []
prev_ours = None
for gj, r in enumerate(gs):
    if prev_ours is None or r[0] != prev_ours + 1:
        runs.append([gj, gj, r[0], r[0], r])
    else:
        runs[-1][1] = gj
        runs[-1][3] = r[0]
    prev_ours = r[0]
print(f"{len(runs)} ours-contiguous runs in the golden order")
for a, b, i0, i1, r in runs:
    print(f"  gold[{a:5d}..{b:5d}] = ours[{i0:5d}..{i1:5d}]  first: {r[4][:100]}")

# compress: show only runs >= 8 members
big = [r for r in runs if r[1] - r[0] >= 7]
print(f"\n{len(big)} runs >= 8 members:")
for a, b, i0, i1, r in big:
    print(f"  gold[{a:5d}..{b:5d}] ({b-a+1:4d}) = ours[{i0:5d}..{i1:5d}]  first: {r[4][:100]}")
