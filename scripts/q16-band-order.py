#!/usr/bin/env python3
"""q16-band-order.py <dump.ir> [needle]

ROUND-16 instrument: stream a dump (IE- or VPU-level .ir) and print the
first occurrence ORDER of the layer-0 down_proj slice/matmul/conv band
members (the unroll product: `{base}slice_{i}` / `{base}matmul_{i}` locs
in the IE dump; the VPU dump prints Slice offsets). Answers ASC/DESC at
this boundary in O(1) memory (per-line regex, no file slurp).

Needle default: `layers.0.mlp.down_proj` (the 70-member band the concat
arm consumes).
"""
import re
import sys

path = sys.argv[1]
needle = sys.argv[2] if len(sys.argv) > 2 else "layers.0.mlp.down_proj"

# two forms:
#   IE dump:  %name = "IE.Slice"(...) {loc = "...slice_3"...}  — or names
#             carry the slice suffix directly from the loc (substrate names)
#   VPU dump: %name = VPU.Slice %src [0, N, 0, 0] [1, 128, 1, 1] ...
pat_slice_idx = re.compile(r"slice_(\d+)")
pat_matmul_idx = re.compile(r"matmul_(\d+)")
pat_conv_idx = re.compile(r"(?:matmul|convert_fc|conv)_(\d+)")
pat_offset = re.compile(r"VPU\.Slice %\S+ \[(\d+), (\d+)")

seen = []
with open(path, "r", errors="replace") as f:
    for line in f:
        if needle not in line:
            continue
        if "Slice" in line or "slice_" in line:
            m = pat_slice_idx.search(line)
            o = re.search(r"(?:VPU|IE)\.Slice %\S+ \[(\d+), (\d+)", line)
            if o and ("VPU.Slice" in line or "IE.Slice" in line):
                if int(o.group(1)) == 0:
                    seen.append(("slice_off", int(o.group(2))))
            elif m:
                seen.append(("slice", int(m.group(1))))
        elif "MatMul" in line or "matmul_" in line or "Conv" in line:
            m = pat_matmul_idx.search(line)
            if m:
                seen.append(("mm", int(m.group(1))))

# compress: report the first 80 band members in encounter order
print(f"needle={needle} first {min(len(seen), 80)} band members in file order:")
line = []
for kind, idx in seen[:80]:
    line.append(f"{kind}{idx}")
print(" ".join(line))
print(f"total band members seen: {len(seen)}")
if len(seen) >= 2:
    idxs = [i for _, i in seen]
    print(f"first five: {idxs[:5]}  last five: {idxs[-5:]}")
    asc = all(b >= a for a, b in zip(idxs, idxs[1:]))
    desc = all(b <= a for a, b in zip(idxs, idxs[1:]))
    print(f"monotone ASC: {asc}  monotone DESC: {desc}")
