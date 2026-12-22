#!/usr/bin/env python3
"""scripts/ds52-sched-table-diff.py — the INDEX-KEYED schedule-table diff at
the ConvertAsyncOpsToTasks entry (the mile-52 upgrade of the mile-50
position-zip method): ref = ds50-catb-BEFORE.ir, ours = the BT49 dump
(scripts/ds45-ours-bt-ir.sh 49 ds50-bt49). Joins both sides on the
async-deps-index attr and compares (executor, cycleBegin, cycleEnd) for all
16,729 rows plus the token-dep counts.

The mile-50 position-zip form reported 16k+ loc mismatches — an artifact of
the loc-string FORM differences (our suffixed locs vs the ref's mangled
names); the index-keyed form separates the SCHEDULE (exact or not) from the
loc-naming skew. The dep comparison counts each side's TOKEN deps only
(0-dim async values; our dump's buffer operands are filtered by the
`[]|[Dim(0)]` type form).

usage: ds52-sched-table-diff.py [dump]"""
import os
import re
import sys

REF = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir")
OURS = os.path.expanduser("~/.cache/zeolite/refdump/ds-ie/ds50-bt49-bt49.ir")


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    name_to_idx = {}
    rows = {}
    for line in open(path, errors="replace"):
        m = re.match(r"\s*%(\S+?)(?:, %(\S+?))? = async\.execute", line)
        if not m:
            continue
        names = [g for g in m.groups() if g]
        idx = int(re.search(r'"async-deps-index" = (\d+)', line).group(1))
        for n in names:
            name_to_idx[n] = idx
        rows[idx] = {
            "loc": re.sub(r"_\d+$", "", demangle(names[0])),
            "exec": re.search(r"executor = @([A-Z_]+)", line).group(1),
            "cb": int(re.search(r"cycleBegin = (\d+)", line).group(1)),
            "ce": int(re.search(r"cycleEnd = (\d+)", line).group(1)),
            "deps": [],
        }
    for line in open(path, errors="replace"):
        m = re.match(r"\s*%(\S+?)(?:, %(\S+?))? = async\.execute \[([^\]]*)\]", line)
        if not m:
            continue
        idx = int(re.search(r'"async-deps-index" = (\d+)', line).group(1))
        rows[idx]["deps"] = sorted(name_to_idx[d] for d in re.findall(r"%([A-Za-z0-9_.]+)", m.group(3)))
    return rows


def parse_ours(path):
    rows = {}
    lines = open(path, errors="replace").readlines()
    i = 0
    while i < len(lines):
        m = re.match(r"async\.execute loc=\[(.*?)\]", lines[i])
        if not m:
            i += 1
            continue
        loc = m.group(1)
        j = i + 1
        exec_, cb, ce, idx, deps = "?", -1, -1, -1, []
        while j < len(lines) and not lines[j].startswith("async.execute loc=["):
            s = lines[j]
            em = re.match(r'  VPUIP\.executor="([A-Z_]+)"', s)
            if em:
                exec_ = em.group(1)
            cm = re.match(r"  cycleBegin=(\d+)", s)
            if cm:
                cb = int(cm.group(1))
            cm = re.match(r"  cycleEnd=(\d+)", s)
            if cm:
                ce = int(cm.group(1))
            cm = re.match(r"  async-deps-index=(\d+)", s)
            if cm:
                idx = int(cm.group(1))
            # token operands only: 0-dim async value results
            dm = re.match(r"  op\d+: <- \S+@(.*?) (\[\S*\]\|[^\s]+)\s*$", s)
            if dm and dm.group(2).startswith("[]"):
                deps.append(dm.group(1))
            j += 1
        rows[idx] = {"loc": loc, "exec": exec_, "cb": cb, "ce": ce, "deps": deps}
        i = j
    return rows


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"ref rows {len(ref)}, our rows {len(ours)}")
    print(f"index sets equal: {set(ref) == set(ours)}")
    tuple_mm = [i for i in sorted(ref) if i in ours and (
        ref[i]["exec"] != ours[i]["exec"] or ref[i]["cb"] != ours[i]["cb"]
        or ref[i]["ce"] != ours[i]["ce"])]
    print(f"(exec,cb,ce) mismatches: {len(tuple_mm)}, first: {tuple_mm[:20]}")
    dep_mm = [(i, len(ref[i]["deps"]), len(ours[i]["deps"]))
              for i in sorted(ref) if i in ours and len(ref[i]["deps"]) != len(ours[i]["deps"])]
    print(f"token-dep COUNT mismatches: {len(dep_mm)}, first: {dep_mm[:10]}")
    if len(sys.argv) > 1 and sys.argv[1] == "dump":
        lo, hi = int(sys.argv[2]), int(sys.argv[3])
        for i in range(lo, min(hi, max(ref) + 1)):
            r, o = ref[i], ours[i]
            print(f"[{i}] R {r['exec'][:9]:<9}cb={r['cb']:<9}{r['loc'][:56]}")
            print(f"     O {o['exec'][:9]:<9}cb={o['cb']:<9}{o['loc'][:56]}")


main()
