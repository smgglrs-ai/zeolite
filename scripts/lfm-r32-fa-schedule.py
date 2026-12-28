#!/usr/bin/env python3
"""LFM round-32 — THE FA-SCHEDULE DIFF (the first divergence's namer).

Both grammars at the FeasibleAllocation EXIT: the per-exec schedule attrs
(async-deps-index, cycleBegin, cycleCost, cycleEnd) in program order. The
loc FORMS differ between the sides (the known marshalling-suffix class),
so the identity here is POSITION + THE SCHEDULE NUMBERS — loc-free.

The first position where (deps-index, begin, cost, end) diverges is the
FA's first decision divergence; the window around it names the class.

usage: lfm-r32-fa-schedule.py <ref-after-fa.ir> <ours-bt42.ir> [window]
"""
import re
import sys

REF = sys.argv[1]
OURS = sys.argv[2]
WINDOW = int(sys.argv[3]) if len(sys.argv) > 3 else 6

REF_EXEC = re.compile(r"=\s*async\.execute")
REF_IDX = re.compile(r'"async-deps-index"\s*=\s*(\d+)')
REF_BEGIN = re.compile(r"cycleBegin\s*=\s*(\d+)")
REF_COST = re.compile(r"cycleCost\s*=\s*(\d+)")
REF_END = re.compile(r"cycleEnd\s*=\s*(\d+)")

OURS_EXEC = re.compile(r"^async\.execute loc=\[(.*?)\]")
OURS_IDX = re.compile(r"^  async-deps-index=(\d+)")
OURS_BEGIN = re.compile(r"^  cycleBegin=(\d+)")
OURS_COST = re.compile(r"^  cycleCost=(\d+)")
OURS_END = re.compile(r"^  cycleEnd=(\d+)")
OURS_TOPLINE = re.compile(r"^\S")


def parse_ref(path):
    out = []
    for line in open(path, errors="replace"):
        if REF_EXEC.search(line):
            def g(pat):
                m = pat.search(line)
                return int(m.group(1)) if m else None
            out.append({"idx": g(REF_IDX), "begin": g(REF_BEGIN),
                        "cost": g(REF_COST), "end": g(REF_END)})
    return out


def parse_ours(path):
    out = []
    state = 0
    pending = None
    for line in open(path, errors="replace"):
        if state == 0:
            m = OURS_EXEC.match(line)
            if m:
                pending = {"loc": m.group(1), "idx": None, "begin": None,
                           "cost": None, "end": None}
                state = 1
            continue
        # state 1: inside the exec record's attr lines
        if OURS_TOPLINE.match(line) and not line.startswith(" "):
            out.append(pending)
            pending = None
            state = 0
            m = OURS_EXEC.match(line)
            if m:
                pending = {"loc": m.group(1), "idx": None, "begin": None,
                           "cost": None, "end": None}
                state = 1
            continue
        for key, pat in (("idx", OURS_IDX), ("begin", OURS_BEGIN),
                         ("cost", OURS_COST), ("end", OURS_END)):
            m = pat.match(line)
            if m and pending[key] is None:
                pending[key] = int(m.group(1))
    if pending is not None:
        out.append(pending)
    return out


def norm(e):
    # the unit-cost convention: an exec without cycleCost runs at cost 1
    # (feasible_memory_scheduler.cpp:454-464) — both grammars carry it
    cost = e["cost"] if e["cost"] is not None else 1
    return (e["idx"], e["begin"], cost, e["end"])


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"REF  execs: {len(ref)}   OURS: {len(ours)}")
    n = min(len(ref), len(ours))
    first = None
    mism = 0
    for i in range(n):
        if norm(ref[i]) != norm(ours[i]):
            mism += 1
            if first is None:
                first = i
    print(f"schedule mismatches over the first {n}: {mism}")
    if first is None:
        print("THE SCHEDULES MATCH position-for-position")
        return
    print(f"FIRST DIVERGENCE at exec[{first}]:")
    lo = max(0, first - WINDOW)
    hi = min(n, first + WINDOW + 1)
    for i in range(lo, hi):
        r, o = ref[i], ours[i]
        mark = ">>" if i == first else "  "
        print(f" {mark} [{i}] REF {norm(r)}   OURS {norm(o)}")
        print(f"        OURS loc={o['loc'][:130]}")


if __name__ == "__main__":
    main()
