#!/usr/bin/env python3
"""q16-tree-map.py <dir> — stream every boundary file in an r3-style
IR tree dir and emit, per file IN NUMBER ORDER: the layer-0 down_proj
slice-band order (first/last offsets, ASC/DESC), plus a marker census
that maps the file to its pipeline position (IE.MemPermute lives only
between members 216..249; IE.PermuteCast after 203; VPU.* ops after
the c2v NCE boundary; IE.Reorder lives 197..211).

O(1) memory, one line per file.
"""
import glob
import os
import re
import sys

d = sys.argv[1]
pat_offset = re.compile(r"(?:VPU|IE)\.Slice %\S+ \[(\d+), (\d+)")
NEEDLE = "layers.0.mlp.down_proj"
band = []
markers = {}
mnames = ["IE.MemPermute", "IE.PermuteCast", "IE.Reorder", "IE.Slice",
          "VPU.", "IE.Convolution", "IE.Concat", "IE.AffineReshape"]


def key(p):
    b = os.path.basename(p)
    return int(b.split("_")[0])


files = sorted(glob.glob(os.path.join(d, "**", "*.mlir"), recursive=True), key=key)
print(f"# {len(files)} files under {d}")
for path in files:
    band = []
    m = {n: 0 for n in mnames}
    with open(path, "r", errors="replace") as f:
        for line in f:
            for n in mnames:
                if n in line:
                    m[n] += 1
                    break
            if NEEDLE in line and ("Slice" in line):
                o = pat_offset.search(line)
                if o and int(o.group(1)) == 0:
                    off = int(o.group(2))
                    if off % 128 == 0 and off <= 8832:
                        band.append(off)
    desc = ""
    if len(band) >= 10:
        asc = all(b >= a for a, b in zip(band, band[1:]))
        de = all(b <= a for a, b in zip(band, band[1:]))
        desc = f"{len(band)}: {band[0]}..{band[-1]} {'ASC' if asc else ('DESC' if de else 'MIX')}"
    else:
        desc = "no-band"
    print(f"{os.path.basename(path):32} {desc:>22}  MP={m['IE.MemPermute']} PC={m['IE.PermuteCast']} "
          f"RO={m['IE.Reorder']} VPU={m['VPU.']} conv={m['IE.Convolution']}")
