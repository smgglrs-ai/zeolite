#!/usr/bin/env python3
# ds38-ref-fa-table.py — extract the reference's FA-entry exec table from
# ds36-fa-before.ir (the ORDER=BEFORE FeasibleAllocation probe): one row
# per exec-class op in file order — (index, kind, loc). Kinds:
# VPUIP.NCEClusterTask -> DPU, VPUIP.NNDMA -> DMA_NN, VPUIP.SWKernel /
# VPUIP.SW -> SHAVE_ACT, VPUIP.ConcatView -> ConcatView. This is the
# mission-2 oracle for the ConcatView-vs-DPU content class.
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else (
    __import__("os").path.expanduser(
        "~/.cache/zeolite/refdump/ds-ie/ds36-fa-before.ir"))

# The dump's ops carry one op per line (mlir pretty form, ops at 2-space
# indent); large constants are elided. Match the op head and its loc via
# the value name (the mangled loc prefix).
head = re.compile(r"^\s+%([^ ]+) = (VPUIP\.[A-Za-z]+|memref\.[a-z]+|const\.Declare)")
loc_unescape = re.compile(r"2F|3A3A")

kinds = {
    "VPUIP.NCEClusterTask": "DPU",
    "VPUIP.NNDMA": "DMA_NN",
    "VPUIP.SWKernel": "SHAVE_ACT",
    "VPUIP.SW": "SHAVE_ACT",
    "VPUIP.ConcatView": "ConcatView",
    "VPUIP.ConvertDMA": "DMA_NN",
    "VPUIP.GatherDMA": "DMA_NN",
    "VPUIP.PerAxisTile": "ConcatView",
    "VPUIP.ExpandDMA": "DMA_NN",
}

idx = 0
with open(path, "r", errors="replace") as f:
    for line in f:
        m = head.match(line)
        if not m:
            continue
        name, op = m.group(1), m.group(2)
        kind = kinds.get(op)
        if kind is None:
            continue
        # the SSA name is the mangled loc (2F=/, 3A3A=::); unmangle and
        # drop the uniquing suffix (_NNNN)
        loc = name.replace("2F", "/").replace("3A3A", "::")
        loc = re.sub(r"_\d+$", "", loc)
        print(f"{idx}\t{kind}\t{op}\t{loc}")
        idx += 1
