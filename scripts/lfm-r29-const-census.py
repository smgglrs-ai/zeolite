#!/usr/bin/env python3
"""LFM round 29 — THE const.Declare CENSUS of a final-state IR dump (both
grammars): the reference's pretty form (`%name = const.Declare memref<..> =
.. : tensor<..>, [#const.FuseWeights<..>]`) and our compact form
(`const.Declare loc=[..] res=[[dims]|..|ELEM|MEM|-]`) — the per-size-class
population with the members' locs, the golden-side companion to the rela
decode (the manifest-less side).

usage: lfm-r29-const-census.py <ir> [size ...]   (no sizes: the histogram)
"""
import math
import re
import sys
from collections import defaultdict

ELEM_BYTES = {
    "i1": 0.125, "ui1": 0.125, "i4": 0.5, "ui4": 0.5,
    "i8": 1, "ui8": 1, "u8": 1, "s8": 1,
    "i16": 2, "ui16": 2, "f16": 2, "bf16": 2,
    "i32": 4, "ui32": 4, "f32": 4, "s32": 4, "u32": 4, "si32": 4,
    "i64": 8, "ui64": 8, "f64": 8, "si64": 8,
}
REF_RE = re.compile(r"^  %(\S+) = const\.Declare memref<([0-9x]*)x([a-z0-9]+)>")
OUR_RE = re.compile(r"const\.Declare loc=\[(.*?)\] res=\[\[([0-9, ]*)\]\|[^|]*\|([A-Z0-9]+)\|")


def parse(path):
    out = []
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            if "const.Declare" not in line:
                continue
            m = REF_RE.search(line)
            if m:
                name, dims_s, elem = m.group(1), m.group(2), m.group(3)
                dims = [int(d) for d in dims_s.split("x")] if dims_s else []
                loc = name
            else:
                m = OUR_RE.search(line)
                if not m:
                    continue
                loc, dims_s, elem = m.group(1), m.group(2), m.group(3)
                dims = [int(d) for d in dims_s.replace(",", " ").split()]
            size = int(math.prod(dims) * ELEM_BYTES[elem.lower()]) if dims else int(ELEM_BYTES[elem.lower()])
            out.append((i, loc, size, dims, elem))
    return out


def main():
    decls = parse(sys.argv[1])
    wanted = {int(a) for a in sys.argv[2:] if a.isdigit()}
    per_size = defaultdict(list)
    for i, loc, size, dims, elem in decls:
        per_size[size].append((i, loc, dims, elem))
    if not wanted:
        print(f"total const.Declare: {len(decls)}  unique sizes: {len(per_size)}")
        for s in sorted(per_size, key=lambda s: -len(per_size[s])):
            v = per_size[s]
            print(f"  {s:>10,} B x{len(v):>4}  (e.g. {v[0][2]} {v[0][3]})")
        return
    for s in sorted(wanted):
        v = per_size.get(s, [])
        print(f"== {s:,} B x{len(v)} ==")
        for i, loc, dims, elem in v[:48]:
            print(f"  line {i:>9,}: {loc[:150]}   {dims} {elem}")


if __name__ == "__main__":
    main()
