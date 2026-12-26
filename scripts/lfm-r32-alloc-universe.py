#!/usr/bin/env python3
"""LFM round-32 — THE FA-INPUT ALLOC-UNIVERSE DIFF.

Both grammars at the FeasibleAllocation ENTRY (the reference's
Before-FeasibleAllocation section vs our BT41 dump): the memref.alloc
census by (shape, elem, mem-kind). The alloc universe is the FA linear
scan's buffer world — every extra/missing alloc changes the pressure and
the spill decisions.

usage: lfm-r32-alloc-universe.py <ref-before-fa.ir> <ours-bt41.ir>
"""
import re
import sys
from collections import Counter

REF = sys.argv[1]
OURS = sys.argv[2]

REF_ALLOC = re.compile(r"=\s*memref\.alloc\(\)\s*:\s*memref<([^,{>]+)")
OURS_ALLOC = re.compile(r"^memref\.alloc loc=\[.*?\] res=\[(.*)\]$")


def norm_shape(s):
    s = s.replace(" ", "")
    if "," in s:
        s = s.replace(",", "x")
    return s.rstrip("x").strip("[]")


def split_elem(s):
    for e in ("xf16", "xui8", "xsi32", "xf32", "xi8", "xi64", "xi32", "xbf16"):
        if s.endswith(e):
            return s[: -len(e)], e[1:]
    return s, ""


ELEM_MAP = {"f16": "f16", "u8": "ui8", "i32": "si32", "i64": "si64",
            "f32": "f32", "i8": "i8", "f64": "f64", "u4": "u4", "i4": "i4"}


def parse_ref(path):
    out = Counter()
    for line in open(path, errors="replace"):
        m = REF_ALLOC.search(line)
        if not m:
            continue
        shape, elem = split_elem(norm_shape(m.group(1)))
        kind = "CMX" if "@CMX_NN" in line else "DDR"
        out[(shape, elem, kind)] += 1
    return out


def parse_ours(path):
    out = Counter()
    for line in open(path, errors="replace"):
        m = OURS_ALLOC.match(line.rstrip("\n"))
        if not m:
            continue
        fields = m.group(1).split("|")
        shape = norm_shape(fields[0]) if fields else "?"
        elem = (fields[2] or "").lower() if len(fields) > 2 else ""
        elem = ELEM_MAP.get(elem, elem)
        kind = fields[3] if len(fields) > 3 else "DDR"
        kind = "CMX" if "CMX" in kind else "DDR"
        out[(shape, elem, kind)] += 1
    return out


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"REF  allocs: {sum(ref.values())}")
    print(f"OURS allocs: {sum(ours.values())}")
    deltas = []
    for key in set(ref) | set(ours):
        r, o = ref.get(key, 0), ours.get(key, 0)
        if r != o:
            deltas.append((r - o, r, o, key))
    deltas.sort(key=lambda d: d[0])
    print(f"delta rows: {len(deltas)}  (sum {sum(d[0] for d in deltas):+d})")
    for d, r, o, key in deltas:
        print(f"  {d:+d}  ref={r} ours={o}  {key[2]} {key[0]} {key[1]}")


if __name__ == "__main__":
    main()
