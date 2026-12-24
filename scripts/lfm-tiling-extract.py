#!/usr/bin/env python3
"""scripts/lfm-tiling-extract.py — the LFM tiling-pin extraction (round 13,
the ds25 method): parse a reference TSA AFTER dump and aggregate every
op carrying a `tilingStrategy` into signature classes — (op type,
strategy, rawFilterShape, filter elem, input sig, output sig) — with
counts and the distinct module-path stems. The classes are the pin
table's source of truth (the zdec13 closed-library treatment: the
values come from the reference's own dump; the search algorithms are
not translated).

usage: scripts/lfm-tiling-extract.py <dump.ir> [after-line]
  <after-line>  the 1-based line of the AFTER section header
                (default: autodetect 'IR Dump After')
"""
import re
import sys
from collections import Counter, defaultdict

path = sys.argv[1]
after_line = None
if len(sys.argv) > 2:
    after_line = int(sys.argv[2])

# locate the AFTER section if not given
if after_line is None:
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if "IR Dump After" in line and "TilingStrategyAssignment" in line:
                after_line = i
                break
    if after_line is None:
        # single-section dump (the trace probe's AFTER form): whole file
        after_line = 1

# the op-head regex: %ssa = VPU.<Name>(...)  — MLIR ops print one
# op per line in these dumps (huge lines, so we stream)
head_re = re.compile(r"%(\S+) = (VPU\.[A-Za-z.]+)\(")
strat_re = re.compile(r"tilingStrategy = \[([0-9, ]+)\]")
rawfilter_re = re.compile(r"rawFilterShape ?=? ?\[([0-9, ]+)\]")
# the tensor types, in operand order then results: keep the elem-type
# head + the shape; the quant forms are long, so capture just the
# leading shape and the storage-elem token (quantile<ui4:f16 vs i8:f16)
tensor_re = re.compile(
    r"tensor<([0-9x]+)x(f16|f32|si8|ui8|si4|ui4|i4|u4|f64|si32|ui32|si64|ui64|bf16|"
    r"f8e4m3|f8e5m2|!quant\.[A-Za-z]+<(?:!quant\.quantile<)?(u?i[48]|f16|f32|bf16))"
)

classes = defaultdict(lambda: {"n": 0, "names": Counter()})
total = 0

with open(path, "r", errors="replace") as f:
    for i, line in enumerate(f, 1):
        if i < after_line:
            continue
        if "tilingStrategy" not in line:
            continue
        m = head_re.search(line)
        s = strat_re.search(line)
        if not m or not s:
            continue
        ssa, opname = m.group(1), m.group(2)
        strat = tuple(int(x) for x in s.group(1).split(","))
        rf = rawfilter_re.search(line)
        rawfilter = tuple(int(x) for x in rf.group(1).split(",")) if rf else None
        tys = tensor_re.findall(line)
        # the elem token of the filter (2nd tensor for the NCE conv
        # family; 1st for the unary ops): the storage elem inside the
        # quant form (ui4/i8/...), or the plain elem
        def elem_of(t):
            return t[2] if t[2] else t[1]

        elem = elem_of(tys[1]) if len(tys) > 1 else (
            elem_of(tys[0]) if tys else "?"
        )
        in_shape = tys[0][0] if tys else "?"
        out_shape = tys[-1][0] if tys else "?"
        # the module-path stem from the SSA name (strip the numeric
        # suffix): __module.model.model.layers.0.conv.in_proj2Fov...
        stem = re.sub(r"(_[0-9]+)+$", "", ssa)
        stem = stem.replace("2E", ".").replace("2F", "/").replace("3A", ":").replace(
            "5F", "_"
        )
        key = (opname, strat, rawfilter, elem, in_shape, out_shape)
        classes[key]["n"] += 1
        classes[key]["names"][stem] += 1
        total += 1

print(f"# {total} strategy-carrying ops, {len(classes)} signature classes")
print("# op | strategy | rawFilterShape | filter-elem | in | out | count | stems")
for key in sorted(classes, key=lambda k: (k[0], -classes[k]["n"])):
    opname, strat, rawfilter, elem, in_shape, out_shape = key
    c = classes[key]
    stems = ";".join(f"{s}x{n}" if n > 1 else s for s, n in c["names"].most_common(3))
    print(
        f"{opname}\t{list(strat)}\t{list(rawfilter) if rawfilter else '-'}\t{elem}\t"
        f"{in_shape}\t{out_shape}\t{c['n']}\t{stems}"
    )
