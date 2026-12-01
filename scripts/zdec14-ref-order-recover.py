#!/usr/bin/env python3
"""zdec14: recover the REFERENCE's PrefetchDataOps new order (run-1
indices) from the run-2 scheduler traces, and diff it against ours.

THE METHOD (the session's proof instrument): our run-2 trace's op
indices map to run-1 indices via OUR new order (the ZDEC13 probe line
`prefetch new order (run-1 indices)` in ours_trace.log). Both run-2
traces schedule the same graph; ops are identified by their
(cycleBegin, cycleEnd, type) Scheduled-op lines. Align ref-run-2 ops
to our-run-2 ops by fingerprint, then compose with our mapping to get
ref-run2-idx -> run-1-idx = the ref's reorder order (AsyncDepsInfo
indexes exec ops by IR position). RESULT at the zdec14 fix: the two
orders are IDENTICAL position-for-position.

Usage: zdec14-ref-order-recover.py (paths fixed to the zdec13 probe
locations; regenerate ours_trace.log with
ZDEC13_SCHED_TRACE=/tmp/opencode/zdec13/ours_trace.log cargo test
--test zdec10_dbg zdec10_the_full_blob_diff)."""
import re
import sys
from collections import defaultdict

REF_LOG = "/tmp/opencode/zdec13/trace.log"
OURS_LOG = "/tmp/opencode/zdec13/ours_trace.log"
SCHED = re.compile(r"Scheduled op: '(\d+)' during cycles: (\d+) -> (\d+), of type: (\w+)")


def parse_run2(path):
    lines = open(path, errors="replace").read().splitlines()
    inits = [i for i, l in enumerate(lines) if "Feasible Memory Scheduler init()" in l]
    start = next(i for i, l in enumerate(lines) if "=== ZDEC13: run 2" in l) if "run 2" in path else inits[1]
    out = {}
    for l in lines[start:]:
        m = SCHED.search(l)
        if m:
            out[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), m.group(4))
    return out


def main():
    ours = parse_run2(OURS_LOG)
    ref = parse_run2(REF_LOG)
    m = re.search(
        r"=== ZDEC13: prefetch new order \(run-1 indices\): \[([0-9, ]+)\] ===",
        open(OURS_LOG, errors="replace").read(),
    )
    our_new_order = [int(x) for x in m.group(1).split(",")]
    ours_r2_to_r1 = {p: op for p, op in enumerate(our_new_order)}

    fp_map = defaultdict(list)
    for op, fp in ours.items():
        fp_map[fp].append(op)

    ref_r2_to_r1 = {}
    for op, fp in ref.items():
        cands = fp_map.get(fp, [])
        r1 = {ours_r2_to_r1.get(c) for c in cands}
        if len(r1) == 1 and None not in r1:
            ref_r2_to_r1[op] = r1.pop()
        else:
            print(f"AMBIGUOUS ref run2 op {op} fp={fp} cands={cands}")
    print(f"mapped {len(ref_r2_to_r1)}/{len(ref)} ref run-2 ops")
    ref_new_order = [ref_r2_to_r1.get(i) for i in range(len(our_new_order))]
    print("REF:", ref_new_order)
    print("OUR:", our_new_order)
    if ref_new_order == our_new_order:
        print("IDENTICAL: the PrefetchDataOps new order matches the reference position-for-position")
        return 0
    for i, (a, b) in enumerate(zip(ref_new_order, our_new_order)):
        if a != b:
            print(f"first divergence at position {i}: ref {a} vs ours {b}")
            break
    return 1


if __name__ == "__main__":
    sys.exit(main())
