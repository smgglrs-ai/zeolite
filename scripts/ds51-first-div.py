#!/usr/bin/env python3
"""scripts/ds51-first-div.py — walk OUR ce-res PROD entries in scheduled-op
order; the FIRST buffer whose final address differs from the reference's own
DeclareBuffer offset is the scan's divergence point."""
import re
import os
from collections import defaultdict

OURS = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds51-run1.err")
REF = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir")


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_elems(memref):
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


# ref: (name, size) -> set of addrs
ref = defaultdict(set)
for line in open(REF, errors="replace"):
    m = re.search(r"%(\S+) = VPURT\.DeclareBuffer <CMX_NN> \[0\] <(\d+)>.*?memref<([^,>]+)", line)
    if not m:
        continue
    sz = parse_elems(m.group(3).strip())
    if sz is None:
        continue
    ref[(demangle(m.group(1)), sz)].add(int(m.group(2)))

# ours: PROD in op order
seen = {}
firsts = []
for line in open(OURS, errors="replace"):
    m = re.match(r"ce-res op=(\d+) (.+?) \[(\d+),(\d+)\] PROD", line)
    if not m:
        continue
    op = int(m.group(1))
    loc = m.group(2)
    a, b = int(m.group(3)), int(m.group(4))
    sz = b - a + 1
    key = (loc, sz)
    if key in seen:
        continue  # keep the FIRST op that produces it
    seen[key] = (op, a)
    firsts.append((op, loc, sz, a, sorted(ref.get(key, []))))

print(f"{'op':>6}  {'addr':>8}  size     loc  [ref addrs]")
shown = 0
for op, loc, sz, a, r in firsts:
    if not r:
        continue
    tag = "SAME" if a in r else "DIFF"
    if tag == "DIFF" and shown < 40:
        print(f"{op:>6}  {a:>8}  {sz:<8} {tag} {loc} ref={r}")
        shown += 1
    elif tag == "SAME" and shown and shown < 45:
        print(f"{op:>6}  {a:>8}  {sz:<8} {tag} {loc}")
print(f"total joined {len(firsts)}, DIFF shown {shown}")
