#!/usr/bin/env python3
"""scripts/ds46-task-order-diff.py — MILE-47 instrument (1): the pre-split
task-order diff. Ours = the ZEOLITE_DSIE_BACKEND_IR_BT=78 dump (the state
after tail member 78 — members 79-83 are skipped GAPs, so this IS the
BT84-entry / pre-SplitControlGraph order); the reference = its own
BEFORE-SplitControlGraph dump (ds46-ref-sc-BEFORE.ir — the VPURT.Task body
order is the reference's pre-split task order).

Both sequences are (inner-op kind, loc); the reference's SSA mangling
(2F='/', 3A=':') is undone to match our flat locs. The verdict decides the
j.50/j.51 fork: a pre-split divergence (fix the front-chain) vs a clean
pre-split match (the orderByConsumption=false reorder arm owns the 911).
"""
import os
import re
import sys
from collections import Counter

REF = os.path.expanduser(
    "~/.cache/zeolite/refdump/ds-ie/ds46-ref-sc-BEFORE.ir")
OURS = os.path.expanduser(
    "~/.cache/zeolite/refdump/ds-ie/ds47-bt78-bt78.ir")


def demangle(name):
    return name.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    tasks = []
    pending = False
    with open(path, errors="replace") as f:
        for line in f:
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
    """Our dump: `VPURT.Task loc=[..]` then attr lines then the inner
    `  VPUIP.<Kind> loc=[..]` line (two-space indent, directly under the
    task's attr block)."""
    tasks = []
    pending = False
    with open(path, errors="replace") as f:
        for line in f:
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
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"reference pre-split tasks: {len(ref)}")
    print(f"ours (BT84-entry):         {len(ours)}")
    print("ref kinds:", Counter(k for k, _ in ref).most_common())
    print("our kinds:", Counter(k for k, _ in ours).most_common())

    mm = [i for i, ((rk, _), (ok, _)) in enumerate(zip(ref, ours)) if rk != ok]
    print(f"\nkind mismatches over the zipped prefix: {len(mm)} of "
          f"{min(len(ref), len(ours))}")
    if mm:
        print(f"first: {mm[:12]}")
        i = mm[0]
        for j in range(max(0, i - 6), min(len(ref), len(ours), i + 12)):
            mark = " <<<" if j in mm else ""
            print(f"  [{j:>6}] ref={ref[j][0]:<15}{ref[j][1][:52]:<52} | "
                  f"our={ours[j][0]:<15}{ours[j][1][:44]}{mark}")
        h = Counter(i // 1000 for i in mm)
        print("mismatch distribution per 1000:", sorted(h.items()))

    # the loc-keyed multiset compare (order-free): do both sides carry
    # the same (kind, loc-base) population at the pre-split boundary?
    def base(loc):
        return re.sub(r"(\.chunked|\.input-0-CMX|\.target).*", "", loc)

    rc = Counter((k, base(l)) for k, l in ref)
    oc = Counter((k, base(l)) for k, l in ours)
    only_ref = rc - oc
    only_our = oc - rc
    print(f"\nloc-class multiset: only-ref {sum(only_ref.values())}, "
          f"only-ours {sum(only_our.values())}")
    for (k, l), n in list(only_ref.items())[:10]:
        print(f"  ONLY-REF  {n:+d} {k} {l[:70]}")
    for (k, l), n in list(only_our.items())[:10]:
        print(f"  ONLY-OURS {n:+d} {k} {l[:70]}")


if __name__ == "__main__":
    main()
