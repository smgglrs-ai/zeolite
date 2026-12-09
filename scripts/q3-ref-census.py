#!/usr/bin/env python3
"""q3-ref-census.py — the reference-dump census for the QWEN round-3
boundary stubs, print-form aware.

The DS instrument (scripts/ds-ie-census.py) counts op names via
`= dialect.Op (` — result-bearing ops only. The qwen reference dumps
print three census-relevant forms WITHOUT that prefix (nested region
ops and renamed pretty forms):

  - bare `DPUTask {` inside NCEClusterTask regions   -> VPUIP.DPUTask
  - `VPUIP.SW.Kernel.run(` inside SW.Kernel regions  -> VPUIP.SwKernelRun
  - `VPURT.SW.Runtime`                               -> VPURT.SWRunTime

This script applies the same OP_RE as the DS instrument plus those
three mappings (and counts the one top-level `builtin.module`), so the
stub it emits is in OUR walk's census vocabulary (the gate in
src/main.rs compares against exactly these names). Verified against
q3-bufferize-after.ir: DPUTask 5693 / SW.Kernel.run 351 /
VPURT.SW.Runtime 1 — each equal to our walk's corresponding census
row (2026-12-09, the round-3 session).

Run mem-gated (the dumps are up to ~750 MB).
"""
import re
import sys
from collections import Counter

OP_RE = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")

# printed form -> our census type name (the round-3 print-form table)
FORM_MAP = [
    (re.compile(r"^\s+DPUTask [\({]"), "VPUIP.DPUTask"),
    # 95+112+1 print as `VPUIP.SW.Kernel.run(...)` (prefixed), 143 as a
    # bare `SW.Kernel.run {args = ...}` region form — prefix-optional
    (re.compile(r"(?:VPUIP\.)?SW\.Kernel\.run[\s\({]"), "VPUIP.SwKernelRun"),
    (re.compile(r"VPURT\.SW\.Runtime[\s({]"), "VPURT.SWRunTime"),
]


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
            for rx, mapped in FORM_MAP:
                if rx.search(line):
                    counts[mapped] += 1
    if counts:
        counts["builtin.module"] += 1  # the one top-level module
    for name, n in counts.most_common():
        print(f"{name}\t{n}")
    print(f"TOTAL\t{sum(counts.values())}")


if __name__ == "__main__":
    main(sys.argv[1])
