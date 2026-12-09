#!/usr/bin/env python3
"""q8-enq-trace-diff.py — diff the reference's FindWlmEnqueueBarrier
LOG_TRACE (q8-ref-enq.log) against our ZEOLITE_DEBUG_ENQ probe
(the walk log) — per-task (page, enqueue barrier) plus the bootstrap set.

Streams line-wise (the 4G cap); prints:
  - counts of tasks differing in PAGE and in ENQUEUE BARRIER
  - the first N differing tasks with both sides' (page/bound/enq)
  - the per-queue/changing-class rollup of the enqueue deltas
"""
import re
import sys
from collections import Counter

ref_log, our_log = sys.argv[1], sys.argv[2]
nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 40

ref_page = {}
ref_enq = {}
set_re = re.compile(r"Set enqueue barrier (\d+) for task (\d+)")
boot_re = re.compile(r"Enqueue task (\d+) at bootstrap")
page_re = re.compile(r"Get enqueue barrier for task (\d+)\(page (\d+)\) on queue (\S+)")
# the per-task decision lines (the proposal/adjust/start/bootstrap
# spellings — each follows its task's "Get enqueue barrier" line)
cur_task = None
proposal_re = re.compile(r"Enqueue barrier proposal - (\d+)")
adjust_re = re.compile(r"Adjust enqueue barrier from (\d+) to previous (\d+)")
start_re = re.compile(r"task can be enqueued after start barrier (\d+)")
kdma_re = re.compile(r"can be enqueued at bootstrap")

with open(ref_log, errors="replace") as f:
    for line in f:
        m = set_re.search(line)
        if m:
            ref_enq[int(m.group(2))] = int(m.group(1))
            continue
        m = boot_re.search(line)
        if m:
            ref_enq[int(m.group(1))] = None
            continue
        m = page_re.search(line)
        if m:
            cur_task = int(m.group(1))
            ref_page[int(m.group(1))] = (int(m.group(2)), m.group(3))
            continue
        if cur_task is not None:
            m = adjust_re.search(line)
            if m:
                ref_enq[cur_task] = int(m.group(2))
                continue
            m = proposal_re.search(line)
            if m:
                ref_enq[cur_task] = int(m.group(1))
                continue
            m = start_re.search(line)
            if m:
                ref_enq[cur_task] = int(m.group(1))
                continue
            if kdma_re.search(line):
                ref_enq[cur_task] = None
                continue

our_page = {}
our_enq = {}
our_bnd = {}
our_q = {}
t_re = re.compile(
    r"ENQ-PROBE task (\d+)\(page (\d+)\) q (.+?) boundary (true|false) enq (?:Some\((\d+)\)|None)"
)
with open(our_log, errors="replace") as f:
    for line in f:
        m = t_re.search(line)
        if m:
            t = int(m.group(1))
            our_page[t] = (int(m.group(2)), m.group(3))
            our_bnd[t] = m.group(4) == "true"
            our_q[t] = m.group(3)
            our_enq[t] = int(m.group(5)) if m.group(5) else None

print(f"ref tasks: pages {len(ref_page)} enq {len(ref_enq)}; ours: pages {len(our_page)} enq {len(our_enq)}")

common = sorted(set(ref_enq) & set(our_enq))
page_diff = [t for t in common if ref_page.get(t, (None,))[0] != our_page[t][0]]
enq_diff = [t for t in common if ref_enq[t] != our_enq[t]]
print(f"tasks differing in PAGE: {len(page_diff)}")
print(f"tasks differing in ENQUEUE BARRIER: {len(enq_diff)}")

c = Counter()
for t in enq_diff:
    ro, oo = ref_enq[t], our_enq[t]
    cls = "BOOT->None" if oo is None else ("None->BOOT" if ro is None else "diff")
    c[(our_q[t].split(" {")[0], cls)] += 1
print("enqueue delta classes (queue, class):")
for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
    print(f"  {k}: {v}")

# boundary flag rollup on the differing set
bndc = Counter(our_bnd.get(t) for t in enq_diff)
print(f"our boundary flag on the differing set: {dict(bndc)}")

shown = 0
print("\nfirst differing tasks (task: ref(page,enq) vs ours(page,bound,enq)):")
for t in enq_diff:
    print(
        f"  task {t}: ref(page {ref_page.get(t, ('?',))[0]}, enq {ref_enq[t]}) "
        f"ours(page {our_page[t][0]}, q {our_q[t]}, bound {our_bnd.get(t)}, enq {our_enq[t]})"
    )
    shown += 1
    if shown >= nmax:
        break
