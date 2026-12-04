#!/usr/bin/env python3
"""ds-ie-census.py — the IE-EXIT CENSUS of the DeepSeek genai LLM graph,
machine-derived from the reference dump.

Streams ~/.cache/zeolite/refdump/ds-ie/
deepseek-genai.ConvertIEToVPUNCE.BEFORE.ir (692 MB — the IR ENTERING
ConvertIEToVPUNCE, captured by IE_NPU_IR_PRINTING_FILTER with the
developer-build reference compiler) line-by-line and prints the op-name
inventory as `name<TAB>count` lines, count-descending. This is THE
MILE-3 GATE TARGET: our IE-pipeline walk's exit census must match it
op-for-op. The mile-20 NCE-exit target (the ConvertIEToVPUNCE.AFTER
dump, ds20-nce-after.ir) is censused by the SAME script — the boundary
differs, the op-name inventory grammar does not.

The op-name regex is the one scripts/vpux-refdump-diff.py pinned against
the substrate's wave-6 oracle lines. Run via scripts/ds-ie-census.sh
(the mem-gate wrapper — a 692 MB parse is a gated process).
"""
import re
import sys
from collections import Counter

OP_RE = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")


def main(path: str) -> None:
    counts: Counter = Counter()
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("//") or line.startswith("loc("):
                continue
            for m in OP_RE.finditer(line):
                name = m.group(1)
                if name.startswith("func."):
                    continue
                counts[name] += 1
    for name, n in counts.most_common():
        print(f"{name}\t{n}")
    print(f"TOTAL\t{sum(counts.values())}")


if __name__ == "__main__":
    main(sys.argv[1])
