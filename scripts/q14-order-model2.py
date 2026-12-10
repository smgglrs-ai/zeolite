#!/usr/bin/env python3
"""q14-order-model2.py — from the r13 family stream: per ours-index delta
trace (compressed), the ours-index census of NOT-FOUND members, and the
ours per-layer band layout (which loc classes sit in which ours ranges).

usage: q14-order-model2.py <q13families-stream>"""
import sys
from collections import Counter

rows = []
for line in open(sys.argv[1]):
    i, off, size, g, attrs, loc = (line.rstrip("\n").split("\t") + ["", ""])[:6]
    rows.append((int(i), int(off, 16), int(size), None if g == "X" else int(g, 16), loc))

def cls(loc):
    if "concat_matmul" in loc: return "concat_mm"
    if "MatMulmatmul_" in loc or "/MatMul.matmul_" in loc: return "matmul_decl"
    if "as_convolution_fused_constant" in loc: return "fused_const"
    return "other"

# delta trace compressed
prev = None
runs = []
for r in rows:
    d = "X" if r[3] is None else r[3] - r[1]
    if prev == d:
        runs[-1][1] = r[0]
        runs[-1][2] += 1
    else:
        runs.append([r[0], r[0], 1, d])
    prev = d
print("delta runs (first 60):")
for a, b, c, d in runs[:60]:
    print(f"  ours[{a:5d}..{b:5d}] x{c:4d} {d if d=='X' else hex(d)}")

# not-found census by loc class + index ranges
nf = [r for r in rows if r[3] is None]
print(f"\nnot-found {len(nf)}; class census: {Counter(cls(r[4]) for r in nf)}")
# locs of not-found, index ranges
nfruns = []
for r in nf:
    if nfruns and r[0] == nfruns[-1][1] + 1:
        nfruns[-1][1] = r[0]
        nfruns[-1][2] += 1
    else:
        nfruns.append([r[0], r[0], 1, r[4]])
print("not-found contiguous index runs (first 40):")
for a, b, c, l in nfruns[:40]:
    print(f"  ours[{a:5d}..{b:5d}] x{c:3d} {l[:90]}")

# ours band layout: per ours-index, the class + delta overview at run granularity
print("\nours stream layout (class runs >= 4):")
prev=None; cruns=[]
for r in rows:
    c = cls(r[4])
    if cruns and c == prev:
        cruns[-1][1] = r[0]; cruns[-1][2] += 1
    else:
        cruns.append([r[0], r[0], 1, c])
    prev = c
shown = 0
for a, b, c, cl in cruns:
    if c >= 4 and shown < 60:
        print(f"  ours[{a:5d}..{b:5d}] x{c:4d} {cl}  first: {rows[a][4][:80]}")
        shown += 1
