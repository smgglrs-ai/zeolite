#!/usr/bin/env python3
"""r27 — the per-section op/shape histogram over a reference capture.

For every `IR Dump Before|After <pass>` section, histogram the op-name x
dst-shape pairs (the MLIR memref form), optionally filtered to a shape
set. The marshalling-class owner hunt: which section first carries the
cluster-split halves / the SDPA window form / the scaleshift staging.
"""
import re
import sys
from collections import Counter

sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")
mem_re = re.compile(r"memref<([0-9x]+)x(\w+)")

WANT_SHAPES = {
    "1x1x16x64": "q-half",
    "1x1x4x64": "k-half",
    "1x1x32x64": "q-whole",
    "1x1x8x64": "k-whole",
    "1x32x4x288": "sdpa-win-ref",
    "1x32x1x1152": "sdpa-flat-ours",
    "2048x16x1x1": "scaleshift-stage",
    "1x2048x3x1": "conv-state",
    "1x1x2048x3": "conv-state-t",
}


def main():
    path = sys.argv[1]
    only_want = len(sys.argv) > 2 and sys.argv[2] == "--want"
    want = False
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    hist = Counter()
    section = None
    with open(path, errors="replace") as f:
        for line in f:
            m = sec_re.match(line)
            if m:
                if section is not None:
                    report(section, hist, only_want)
                section = f"{m.group(1)} {m.group(2)}"
                hist = Counter()
                want, done = True, False  # all sections
                anchored = False
                body_re = None
                continue
            if not want or done or section is None:
                continue
            if not anchored:
                fm = func_re.match(line)
                if fm:
                    header_indent = len(fm.group(1))
                    body_re = re.compile(
                        "^ {" + str(header_indent + 2) + "}"
                        r"(?:%(\S+) = )?((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({<]"
                    )
                    anchored = True
                    continue
                continue
            stripped = line.rstrip("\n")
            ind = len(stripped) - len(stripped.lstrip())
            if stripped.strip() and ind <= header_indent:
                if func_re.match(stripped) or not body_re.match(stripped):
                    continue
            m = body_re.match(stripped)
            if m:
                opname = m.group(2)
                mems = mem_re.findall(stripped)
                if mems:
                    dst = mems[-1][0]
                    kind = WANT_SHAPES.get(dst)
                    if only_want:
                        if kind:
                            hist[(opname, dst)] += 1
                    else:
                        hist[(opname, dst)] += 1
        if section is not None:
            report(section, hist, only_want)


def report(section, hist, only_want):
    print(f"=== {section}")
    if only_want:
        for (op, shape), n in sorted(hist.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {op:<40} {shape} ({WANT_SHAPES.get(shape, '?')})")
        if not hist:
            print("  (no want-shape ops)")
    else:
        for (op, shape), n in sorted(hist.items(), key=lambda kv: -kv[1])[:25]:
            print(f"  {n:6d}  {op:<40} {shape}")
        print(f"  ... {sum(hist.values())} op-x-shape rows total, {len(hist)} distinct")


if __name__ == "__main__":
    main()
