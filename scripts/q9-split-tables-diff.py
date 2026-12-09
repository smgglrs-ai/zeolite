#!/usr/bin/env python3
"""qwen round 9 — the split-pass page-table instrument.

Extracts the barrier->page and task->page assignment tables from the
reference's wlm-split-graph-to-pages LOG_TRACE (q9-ref-split.log) and
the matching ZEOLITE_DEBUG_WLML lines of our walk log, compares them
INDEX-KEYED (order-insensitive — the queue iteration orders differ by
construction), and reports the first value mismatches: a table mismatch
pins the split's own assignment inputs; matching tables pin the wait/
update topology upstream instead.

usage: q9-split-tables-diff.py <ref-split.log> <our-walk.log>
"""
import re
import sys

BAR_RE = re.compile(r"Barrier (\d+) assigned to page (\d+)")
TASK_RE = re.compile(r"Task (\d+): page (\d+)")


def side_rules(path, ref):
    if ref:
        bar_re = re.compile(
            r"\[TRACE\] \S+ \[wlm-split-graph-to-pages\]\s+Barrier (\d+) assigned to page (\d+)"
        )
        task_re = re.compile(
            r"\[TRACE\] \S+ \[wlm-split-graph-to-pages\]\s+Task (\d+): page (\d+)"
        )
    else:
        bar_re = re.compile(r"Barrier (\d+) assigned to page (\d+)")
        task_re = re.compile(r"Task (\d+): page (\d+)")
    bars, tasks = {}, {}
    with open(path, errors="replace") as f:
        for line in f:
            m = bar_re.search(line)
            if m:
                bars.setdefault(int(m.group(1)), int(m.group(2)))
                continue
            m = task_re.search(line)
            if m:
                tasks.setdefault(int(m.group(1)), int(m.group(2)))
    return bars, tasks


def main():
    rbar, rtask = side_rules(sys.argv[1], ref=True)
    obar, otask = side_rules(sys.argv[2], ref=False)
    print(f"ref barriers {len(rbar)} ours {len(obar)}; ref tasks {len(rtask)} ours {len(otask)}")
    for name, rmap, omap in (("barrier->page", rbar, obar), ("task->page", rtask, otask)):
        keys = sorted(set(rmap) | set(omap))
        bad = [(k, rmap.get(k), omap.get(k)) for k in keys if rmap.get(k) != omap.get(k)]
        print(f"{name}: {len(bad)} mismatches of {len(keys)}")
        for k, rv, ov in bad[:40]:
            print(f"  idx {k}: ref {rv} ours {ov}")


if __name__ == "__main__":
    main()
