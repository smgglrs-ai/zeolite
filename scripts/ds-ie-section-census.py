#!/usr/bin/env python3
"""ds-ie-section-census.py — per-section op census of a multi-section
reference IR dump (the mile-14 band method tool).

A probe dump carries one `// -----// IR Dump Before <Pass> (<id>) //-----`
section per matching pass invocation, in pipeline order. This streams the
file once and prints, per section, the op-name census (the same OP_RE as
scripts/ds-ie-census.py, pinned against the wave-6 oracle lines) as
indented `name<TAB>count` lines plus a TOTAL — the per-member reference
state for the walk diff.

Run via mem-gate (the files are 0.2-2 GB):
  bash scripts/mem-gate.sh python3 scripts/ds-ie-section-census.py <dump.ir>
"""
import re
import sys
from collections import Counter

OP_RE = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")
# MILE-26: ORDER=AFTER dumps carry "IR Dump After <Pass>" headers —
# both orders parse (the section name carries the side)
HDR_RE = re.compile(r"^// -----// IR Dump (Before|After) (.+?) //-----")


def main(path: str) -> None:
    sec = None
    counts: Counter = Counter()
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("//"):
                m = HDR_RE.match(line)
                if m:
                    if sec is not None:
                        emit(sec, counts)
                    sec = f"{m.group(2)} [{m.group(1)}]"
                    counts = Counter()
                continue
            if line.startswith("loc("):
                continue
            for m in OP_RE.finditer(line):
                name = m.group(1)
                if name.startswith("func."):
                    continue
                counts[name] += 1
    if sec is not None:
        emit(sec, counts)


def emit(sec: str, counts: Counter) -> None:
    print(f"=== {sec} — TOTAL {sum(counts.values())}")
    for name, n in counts.most_common():
        if n >= 1:
            print(f"    {name}\t{n}")


if __name__ == "__main__":
    main(sys.argv[1])
