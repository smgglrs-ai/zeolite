#!/usr/bin/env python3
"""scripts/ds50-sched-diff.py — MILE-50 instrument: the SCHEDULE diff at the
ConvertAsyncOpsToTasks entry. Ref = ds50-catb-BEFORE.ir (the reference's own
async.execute order + cycleBegin/End + token deps); ours = the BT49 dump
(after ConvertAllocationsToDeclarations — the CAT-entry state)."""
import os
import re
import sys

REF = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir")
OURS = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-bt49-bt49.ir")


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    """async.execute lines: name(s), executor, cycleBegin/End, bracket deps."""
    rows = []
    for line in open(path, errors="replace"):
        m = re.match(r"\s*%([A-Za-z0-9_.]+?)_\d+(?::\d+)?(?:, %([A-Za-z0-9_.]+?)_\d+(?::\d+)?)? = async\.execute", line)
        if not m:
            continue
        nm = demangle(m.group(1) or m.group(2) or "")
        deps = re.findall(r"\[%([A-Za-z0-9_.]+?)_\d+(?:, %([A-Za-z0-9_.]+?)_\d+)*\]", line)
        ex = re.search(r"executor = @([A-Z_]+)", line)
        cb = re.search(r"cycleBegin = (\d+)", line)
        ce = re.search(r"cycleEnd = (\d+)", line)
        # bracket deps: names inside [...] before (
        br = re.search(r"async\.execute \[([^\]]*)\]", line)
        depn = []
        if br:
            for d in re.findall(r"%([A-Za-z0-9_.]+?)_\d+", br.group(1)):
                depn.append(demangle(d))
        rows.append({
            "loc": nm, "exec": ex.group(1) if ex else "?",
            "cb": int(cb.group(1)) if cb else -1,
            "ce": int(ce.group(1)) if ce else -1,
            "deps": depn,
        })
    return rows


def parse_ours(path):
    """our dump: `async.execute loc=[..]` head; the opN: <- execute#.. lines
    before VPUIP.executor are the operands (tokens first)."""
    rows = []
    lines = open(path, errors="replace").readlines()
    i = 0
    while i < len(lines):
        m = re.match(r"async\.execute loc=\[(.*?)\]", lines[i])
        if not m:
            i += 1
            continue
        loc = m.group(1)
        deps = []
        exec_ = "?"
        cb = ce = -1
        j = i + 1
        while j < len(lines) and not lines[j].startswith("async.execute"):
            s = lines[j]
            dm = re.match(r"  op\d+: <- execute#(\d+)@(.*?) (\[.*?\]\|[^\s]+)\s*$", s)
            if dm and dm.group(3).startswith("[]"):
                deps.append((int(dm.group(1)), dm.group(2)))
            em = re.match(r'  VPUIP\.executor="([A-Z_]+)"', s)
            if em:
                exec_ = em.group(1)
            cm = re.match(r"  cycleBegin=(\d+)", s)
            if cm:
                cb = int(cm.group(1))
            cm = re.match(r"  cycleEnd=(\d+)", s)
            if cm:
                ce = int(cm.group(1))
            # the body ends at async.yield's block end; stop at the next head
            if s.startswith("async.yield"):
                # skip to the closing (next line after yield is part of body)
                j += 1
                continue
            j += 1
        rows.append({"loc": loc, "exec": exec_, "cb": cb, "ce": ce,
                     "deps": [d[1] for d in deps], "dep_ids": [d[0] for d in deps]})
        i = j
    return rows


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 175
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 215
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"ref execs {len(ref)}, our execs {len(ours)}")
    order_mm = [i for i, (r, o) in enumerate(zip(ref, ours)) if r["loc"] != o["loc"]]
    print(f"order (loc) mismatches: {len(order_mm)}, first: {order_mm[:12]}")
    for i in range(lo, min(hi, len(ref), len(ours))):
        r, o = ref[i], ours[i]
        mark = " <<<" if i in order_mm else ""
        print(f"[{i:>4}] cb={r['cb']:<8}{r['exec'][:8]:<8}{r['loc'][:52]:<52} | "
              f"cb={o['cb']:<8}{o['exec'][:8]:<8}{o['loc'][:44]}{mark}")
    if len(sys.argv) > 3 and sys.argv[3] == "deps":
        print("\n== deps in the band ==")
        for i in range(lo, min(hi, len(ref), len(ours))):
            print(f"[{i}] ref deps: {ref[i]['deps']}")
            print(f"     our deps: {ours[i]['deps']}")


if __name__ == "__main__":
    main()
