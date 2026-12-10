#!/usr/bin/env python3
"""q10-obsu-trace-diff.py — QWEN round 10: the OptimizeBarriersSlotsUsage
diff instrument.

Reference side: the reference compiler's own barrier-info LOG_TRACE
(q10-ref-obsu2.log, captured with OV_NPU_LOG_LEVEL=LOG_TRACE +
IE_NPU_LOG_FILTER='global|barrier-info' via scripts/q8-ref-enq-trace.sh):
the OBSU pass's getAnalysis<BarrierInfo> build (the INPUT state — the
'Add producer/consumer' lines) and the FindWlmEnqueueBarrierWithPages
pass's fresh build right after it (the OUTPUT state).

Our side: the ZEOLITE_DEBUG_OBSU probe (read-only, blob-pinned) — the
PRE/POST per-barrier producer+consumer dumps + the per-barrier
findRedundantDependencies scan evidence.

Output: input-state deltas, output-state deltas, the derived per-barrier
removal-set deltas (who removed what on each side), the count
summaries, and the FRD scan-order evidence summary (TaskSet iteration
order vs the reference's explicit llvm::sort).

Streaming, run under heavy-run 4G.
"""
import re
import sys
from collections import defaultdict

PASS_RE = re.compile(r"^\[TRACE\].*\[global\] Started (\S+) pass on ")
ADD_P = re.compile(r"^Add producer '(\d+)' for barrier '(\d+)'")
ADD_C = re.compile(r"^Add consumer '(\d+)' for barrier '(\d+)'")


def strip_prefix(line):
    # '[TRACE] 00:36:11.952 [barrier-info] message' -> 'message'
    m = re.match(r"^\[\w+\] \d\d:\d\d:\d\d\.\d+ \[[^\]]+\] ?(.*)$", line)
    return m.group(1) if m else None


def parse_ref(path):
    """Slice the OBSU INPUT build and the enqueue OUTPUT build."""
    input_state = {"p": defaultdict(set), "c": defaultdict(set)}
    output_state = {"p": defaultdict(set), "c": defaultdict(set)}
    cur = None
    collecting = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = PASS_RE.match(line)
            if m:
                name = m.group(1)
                if name == "OptimizeBarriersSlotsUsage":
                    cur = "INPUT"
                    collecting = "INPUT"
                elif name == "FindWlmEnqueueBarrierWithPages":
                    cur = "OUTPUT"
                    collecting = "OUTPUT"
                else:
                    cur = None
                    collecting = None
                continue
            if collecting is None:
                continue
            msg = strip_prefix(line)
            if msg is None:
                continue
            if msg.startswith("Collect initial producer maps"):
                state = input_state if collecting == "INPUT" else output_state
                continue
            m = ADD_P.match(msg)
            if m:
                if collecting == "INPUT":
                    input_state["p"][int(m.group(2))].add(int(m.group(1)))
                else:
                    output_state["p"][int(m.group(2))].add(int(m.group(1)))
                continue
            m = ADD_C.match(msg)
            if m:
                if collecting == "INPUT":
                    input_state["c"][int(m.group(2))].add(int(m.group(1)))
                else:
                    output_state["c"][int(m.group(2))].add(int(m.group(1)))
                continue
            # buildTaskControlMap creates TEMPORARY barriers (indices
            # past the real count) with their own Add lines, then
            # removes them — the first 'Build task control map' line
            # marks the end of the true input build
            if msg.startswith("Build task control map"):
                collecting = None
                continue
            # the OBSU brackets end the INPUT collection; any non-build
            # line in the OUTPUT section is not a build line either
            if "Optimize producers for barrier range" in msg or "No update barriers" in msg:
                collecting = None
    return input_state, output_state


PRE_RE = re.compile(r"^\[obsu\] PRE bar (\d+) P \[(.*)\] C \[(.*)\]$")
POST_RE = re.compile(r"^\[obsu\] POST bar (\d+) P \[(.*)\] C \[(.*)\]$")
FRD_RE = re.compile(
    r"^\[obsu\] FRD-([pc]) bar (\d+) iter \[(.*)\] sorted \[(.*)\] remove \[(.*)\]$"
)


def ints(s):
    if not s.strip():
        return set()
    return set(int(x) for x in s.split(","))


def ints_list(s):
    if not s.strip():
        return []
    return [int(x) for x in s.split(",")]


def parse_ours(path):
    pre = {}
    post = {}
    frd = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("[obsu]"):
                continue
            m = PRE_RE.match(line.rstrip("\n"))
            if m:
                pre[int(m.group(1))] = (ints(m.group(2)), ints(m.group(3)))
                continue
            m = POST_RE.match(line.rstrip("\n"))
            if m:
                post[int(m.group(1))] = (ints(m.group(2)), ints(m.group(3)))
                continue
            m = FRD_RE.match(line.rstrip("\n"))
            if m:
                frd.append(
                    (
                        m.group(1),
                        int(m.group(2)),
                        ints_list(m.group(3)),
                        ints_list(m.group(4)),
                        set(ints_list(m.group(5))),
                    )
                )
    return pre, post, frd


def setmap(state):
    """{bar: (P,C)} from the ref parse shape."""
    bars = set(state["p"].keys()) | set(state["c"].keys())
    return {b: (state["p"].get(b, set()), state["c"].get(b, set())) for b in bars}


def delta(ref, ours, label, limit=40):
    diffs = 0
    examples = []
    bars = set(ref.keys()) | set(ours.keys())
    for b in sorted(bars):
        rp, rc = ref.get(b, (set(), set()))
        op, oc = ours.get(b, (set(), set()))
        dp = rp.symmetric_difference(op)
        dc = rc.symmetric_difference(oc)
        if dp or dc:
            diffs += 1
            if len(examples) < limit:
                examples.append((b, sorted(dp), sorted(dc)))
    print(f"{label}: {diffs} barrier-index deltas of {len(bars)} ref barriers")
    for b, dp, dc in examples:
        print(f"  bar {b}: P-delta {dp} C-delta {dc}")
    return diffs


def main():
    ref_log = sys.argv[1]
    our_log = sys.argv[2]
    ri, ro = parse_ref(ref_log)
    ref_in = setmap(ri)
    ref_out = setmap(ro)
    pre, post, frd = parse_ours(our_log)
    print(f"ref INPUT barriers: {len(ref_in)}  (producers {sum(len(v[0]) for v in ref_in.values())}, "
          f"consumers {sum(len(v[1]) for v in ref_in.values())})")
    print(f"ref OUTPUT barriers: {len(ref_out)} (producers {sum(len(v[0]) for v in ref_out.values())}, "
          f"consumers {sum(v and len(v[1]) for v in ref_out.values())})")
    print(f"our PRE barriers: {len(pre)}  (producers {sum(len(v[0]) for v in pre.values())}, "
          f"consumers {sum(len(v[1]) for v in pre.values())})")
    print(f"our POST barriers: {len(post)} (producers {sum(len(v[0]) for v in post.values())}, "
          f"consumers {sum(len(v[1]) for v in post.values())})")

    d_in = delta(ref_in, pre, "INPUT-state (ref vs our PRE)")
    d_out = delta(ref_out, post, "OUTPUT-state (ref vs our POST)")

    # the derived removal sets
    ref_del = {}
    for b, (rp, rc) in ref_in.items():
        op, oc = ref_out.get(b, (set(), set()))
        if rp != op or rc != oc:
            ref_del[b] = (rp - op, op - rp, rc - oc, oc - rc)
    our_del = {}
    for b, (rp, rc) in pre.items():
        op, oc = post.get(b, (set(), set()))
        if rp != op or rc != oc:
            our_del[b] = (rp - op, op - rp, rc - oc, oc - rc)
    print(f"\nref removals at {len(ref_del)} barriers; ours at {len(our_del)}")
    rem_diffs = 0
    for b in sorted(set(ref_del) | set(our_del)):
        r = ref_del.get(b, (set(), set(), set(), set()))
        o = our_del.get(b, (set(), set(), set(), set()))
        if r != o:
            rem_diffs += 1
            if rem_diffs <= 40:
                print(f"  bar {b}: ref P-rem {sorted(r[0])} P-add {sorted(r[1])} "
                      f"C-rem {sorted(r[2])} C-add {sorted(r[3])}")
                print(f"        our P-rem {sorted(o[0])} P-add {sorted(o[1])} "
                      f"C-rem {sorted(o[2])} C-add {sorted(o[3])}")
    print(f"removal-set deltas: {rem_diffs}")

    # FRD scan-order evidence: how often the TaskSet iteration order
    # differs from sorted, and (for producer scans) whether the
    # removal set matches the SORTED scan's decision
    order_diff = 0
    for kind, bar, it, srt, rm in frd:
        if it != srt:
            order_diff += 1
    print(f"\nFRD scans: {len(frd)}; iteration order != sorted in {order_diff}")


if __name__ == "__main__":
    main()
