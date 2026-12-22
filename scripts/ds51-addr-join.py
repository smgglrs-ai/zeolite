#!/usr/bin/env python3
"""scripts/ds51-addr-join.py — join OUR final scan ranges (ZEOLITE_DS50_CE_TRACE
ce-res lines) with the REFERENCE's own DeclareBuffer offsets (ds50-catb-BEFORE.ir)
by (mangled-loc name, size). Prints the layer-0 divergence table: buffers where
addr differs, in allocation-relevant order."""
import re
import sys
import os
from collections import defaultdict

OURS = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds51-run1.err")
REF = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir")


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_elems(memref):
    # memref<1x1x1x1152xi8 ...> -> byte size
    m = re.match(r"(\d+(?:x\d+)*)x([ifu]\d+|f16|bf16)", memref)
    if not m:
        return None
    dims = [int(d) for d in m.group(1).split("x")]
    et = m.group(2)
    bc = {"f16": 2, "bf16": 2, "f32": 4, "i64": 8, "i32": 4, "si32": 4}.get(et)
    if bc is None:
        m2 = re.match(r"([ifu])(\d+)", et)
        if not m2:
            return None
        bc = int(m2.group(2)) // 8
    n = 1
    for d in dims:
        n *= d
    return n * bc


# ref table: name -> set of (addr, size)
ref = defaultdict(set)
for line in open(REF, errors="replace"):
    m = re.search(r"%(\S+) = VPURT\.DeclareBuffer <CMX_NN> \[0\] <(\d+)>.*?memref<([^,>]+)", line)
    if not m:
        continue
    name = demangle(m.group(1))
    addr = int(m.group(2))
    sz = parse_elems(m.group(3).strip())
    if sz is None:
        continue
    ref[name].add((addr, sz))

# our table: (op, loc) PROD ranges — name -> set of (addr,size)
ours = defaultdict(set)
for line in open(OURS, errors="replace"):
    m = re.match(r"ce-res op=(\d+) (.+?) \[(\d+),(\d+)\] PROD", line)
    if not m:
        continue
    op = int(m.group(1))
    loc = m.group(2)
    a, b = int(m.group(3)), int(m.group(4))
    if b < a:
        continue
    ours[loc].add((a, b - a + 1))  # address_end is INCLUSIVE

rows = []
for loc, ranges in ours.items():
    if loc not in ref:
        continue
    o = sorted(ranges)
    r = sorted(ref[loc])
    if o == r:
        continue
    rows.append((loc, o, r))

rows.sort()
print(f"joined buffers with DIFFERING final ranges: {len(rows)}")
print(f"({'ours'[:0]}name | ours (addr,size) | ref (addr,size))")
for loc, o, r in rows[:80]:
    print(f"{loc}")
    print(f"   ours: {o}")
    print(f"   ref : {r}")
