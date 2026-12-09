#!/usr/bin/env python3
"""qwen round 9 — the SimplifySchedule simulator COST PIN extractor.

The reference's InferenceExecutionSimulator consumes per-task cycle
costs from the CLOSED libvpu_cost_model (VPUNN) — trusted
infrastructure, but not source-translatable. The captured simplify
trace (q9-ref-sched.log, LOG_FILTER=simplify-schedule) prints every
simulated task's line: `Run <queue>[…][<queue-index>]: cost: N
cycleBegin: N cycleEnd: N` — the per-(queue, index) cost table
TaskConfig carries. This streams the trace and emits the pinned TSV
(kind<TAB>id<TAB>queue_index<TAB>cost); the pass under
ZEOLITE_DEBUG_WLML consumes it via the positional kind-sequence guard
(the DS36 discipline: any drift declines loud to the unit default).

usage: q9-sim-costs-extract.py <ref-sched.log> <out.tsv>
"""
import re
import sys

LINE = re.compile(
    r"Run (DMA_NN|DPU|SHAVE_ACT)\[(?:port = (\d+), channel = (\w+)|cluster = (\d+))\]\[(\d+)\]: cost: (\d+) "
)


def main():
    out = open(sys.argv[2], "w")
    n = 0
    kinds = {}
    with open(sys.argv[1], errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            kind, port, chan, cluster, idx, cost = m.groups()
            if kind == "DMA_NN":
                # getDMAQueueIdEncoding(port, DmaChannelType): the
                # serving classification's DMA_NN:0 (DDR) / DMA_NN:1 (CMX)
                chan_id = 0 if chan == "DDR" else 1
                qid = (int(port) << 1) | chan_id
            else:
                qid = int(cluster)
            out.write(f"{kind}\t{qid}\t{idx}\t{cost}\n")
            n += 1
            kinds[(kind, qid)] = kinds.get((kind, qid), 0) + 1
    out.close()
    print(f"{n} cost rows")
    for k, v in sorted(kinds.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
