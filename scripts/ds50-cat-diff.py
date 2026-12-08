#!/usr/bin/env python3
"""scripts/ds50-cat-diff.py — ref ConvertAsyncOpsToTasks-AFTER vs our BT51
task (kind, loc) sequences: where does the layer-0 mask-chain order first
diverge at the async-conversion boundary?"""
import os
import re
import sys
from collections import Counter

REF = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-cat-AFTER.ir")
OURS = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-bt51-bt51.ir")


def demangle(name):
    return name.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    tasks = []
    pending = False
    for line in open(path, errors="replace"):
        if line.lstrip().startswith("VPURT.Task"):
            pending = True
            continue
        if pending:
            s = line.strip()
            if s.startswith("}"):
                tasks.append(("<empty>", ""))
                pending = False
            elif s and not s.startswith("VPURT."):
                m = re.match(r"%([A-Za-z0-9_.]+?)_\d+ = VPUIP\.([A-Za-z.]+)", s)
                if m:
                    tasks.append((m.group(2), demangle(m.group(1))))
                else:
                    tasks.append((s.split(" ")[0].split("(")[0], ""))
                pending = False
    return tasks


def parse_ours(path):
    tasks = []
    pending = False
    for line in open(path, errors="replace"):
        if line.startswith("VPURT.Task"):
            pending = True
            continue
        if pending:
            m = re.match(r"  VPUIP\.([A-Za-z.]+) loc=\[(.*?)\]", line)
            if m:
                tasks.append((m.group(1), m.group(2)))
                pending = False
    return tasks


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 260
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"ref {len(ref)} tasks, ours {len(ours)} tasks")
    mm = [i for i, ((rk, _), (ok, _)) in enumerate(zip(ref, ours)) if rk != ok]
    print("kind mismatches:", len(mm), "first:", mm[:16])
    for j in range(lo, min(hi, len(ref), len(ours))):
        r, o = ref[j], ours[j]
        mark = " <<<" if j in mm else ""
        print(f"[{j:>4}] {r[0][:12]:<12}{r[1][:58]:<58} | {o[0][:12]:<12}{o[1][:52]}{mark}")


if __name__ == "__main__":
    main()
