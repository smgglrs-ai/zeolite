#!/usr/bin/env python3
"""vpux-refdump-diff.py — parse a reference-side IR dump (the output of
scripts/vpux-refdump.sh, IE_NPU_IR_PRINTING at the pre-ConvertIEToVPUNCE
position) into per-op-class inventories in the SAME format as the
substrate's wave-6 oracle lines (tests/data/vpux-wave6-oracle.txt), and
diff the two — the stage-2a work list, derived from evidence.

usage: scripts/vpux-refdump-diff.py mnist-12 [zdec2 ...]
  reads  ~/.cache/zeolite/refdump/<entry>.BEFORE.ir   (the reference)
          tests/data/vpux-wave6-oracle.txt             (the substrate)
"""
import re
import sys
from pathlib import Path

REF = Path.home() / ".cache/zeolite/refdump"
ORACLE = Path(__file__).resolve().parent.parent / "tests/data/vpux-wave6-oracle.txt"

# op-name occurrences: %x = IE.Add(...) / VPU.NCEConvolution(...) /
# const.Declare — the leading `=` form covers result-producing ops; the
# terminator/bare forms (func.return) are irrelevant for the inventory.
OP_RE = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")

# the mlir type form: tensor<1x8x4x4xf16, ...> — logical shape + elem
TYPE_RE = re.compile(r"tensor<([\dx]+)x([fi]\d+)")


def inventory(ir_text: str):
    counts = {}
    shapes = {}  # op class -> [shape strings] (the first 3 occurrences)
    for line in ir_text.splitlines():
        if line.startswith("//") or line.startswith("loc("):
            continue
        for m in OP_RE.finditer(line):
            name = m.group(1)
            # strip the function-level wrappers the dump adds
            if name.startswith("func."):
                continue
            counts[name] = counts.get(name, 0) + 1
            ty = TYPE_RE.search(line[m.end():])
            if ty and len(shapes.setdefault(name, [])) < 3:
                shapes[name].append(f"{ty.group(1)}x{ty.group(2)}")
    return counts, shapes


def oracle_inventory(entry: str, stage: str):
    """The substrate's pinned inventory for (entry, stage) — the same
    `IE.Add=3 IE.Convolution=2 ...` line format the oracle writes."""
    in_entry = False
    for line in ORACLE.read_text().splitlines():
        if line.startswith("== "):
            in_entry = line[3:].strip() == entry
            continue
        if in_entry and line.startswith(f"{stage}:"):
            body = line.split(":", 1)[1]
            counts = {}
            for tok in body.split():
                k, _, v = tok.partition("=")
                counts[k] = int(v)
            return counts
    return None


def main():
    entries = sys.argv[1:] or ["mnist-12", "zdec2"]
    for entry in entries:
        ir = REF / f"{entry}.BEFORE.ir"
        if not ir.exists():
            print(f"{entry}: no reference dump at {ir} — run scripts/vpux-refdump.sh {entry}")
            continue
        # the dump may contain several IR fragments (module prints); take
        # the LAST full function body (the pre-conversion state)
        text = ir.read_text()
        ref_counts, ref_shapes = inventory(text)
        ours = oracle_inventory(entry, "24-convert-ie-to-vpu-nce")
        print(f"== {entry}: reference pre-ConvertIEToVPUNCE vs substrate stage 24 ==")
        print(f"  {'op':30s} {'ref':>5s} {'ours':>5s}")
        all_keys = sorted(set(ref_counts) | set(ours or {}))
        for k in all_keys:
            r = ref_counts.get(k, 0)
            o = (ours or {}).get(k, 0)
            mark = "" if r == o else "   <-- DIFF"
            if r or o:
                print(f"  {k:30s} {r:5d} {o:5d}{mark}")
        print("  reference shapes (first 3 per class):")
        for k in sorted(ref_shapes):
            if ref_shapes[k]:
                print(f"    {k:30s} {ref_shapes[k]}")


if __name__ == "__main__":
    main()
