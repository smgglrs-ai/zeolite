#!/usr/bin/env python3
"""qwen round 9 — the split-pass ENTRY TOPOLOGY instrument.

The split pass's initial `orderExecutionTasksAndBarriers` FIFO
simulation emits, per task in readiness order, the per-update-barrier
producer decrement — the entry wait/update TOPOLOGY expressed in queue
order. This slices that stream out of the reference's
wlm-split-graph-to-pages trace (its FIRST "Ordering tasks and barriers"
run — the split's own initial call) and out of our walk log (the LAST
"Ordering" run before our "Initializing barrier to page assignment"
probe line — the split's own initial call), then diffs them line by
line. The first divergence pins the task + barrier where the entry
graphs differ.

usage: q9-split-entry-topology-diff.py <ref-split.log> <our-walk.log> [n]
"""
import re
import sys

READY = re.compile(r"Task '(\d+)' is ready")
DEC = re.compile(r"Decrement producer count for barrier '(\d+)' to '(\d+)'")
RESET = re.compile(r"Reset barrier '(\d+)'")


def stream(path, ref):
    if ref:
        order_re = re.compile(
            r"\[TRACE\] \S+ \[wlm-split-graph-to-pages\]\s+Ordering tasks and barriers"
        )
        stop_re = re.compile(
            r"\[TRACE\] \S+ \[wlm-split-graph-to-pages\]\s+(Initializing barrier to page assignment"
            r"|Initializing task to page assignment"
            r"|Initializing boundary tasks data|Retrieve task to pages)"
        )
        tag = "[wlm-split-graph-to-pages]"
    else:
        order_re = None  # plain markers; the LAST before the assignment wins
        tag = "[wlm-legalize-split-graph-to-pages]"
        stop_re = re.compile(r"Initializing barrier to page assignment")
    lines = []
    order_seen = False
    with open(path, errors="replace") as f:
        for line in f:
            s = line.rstrip("\n")
            if tag not in s and not ref:
                # ours carry the legalizer tag only
                pass
            body = s.split(tag, 1)[1].strip() if tag in s else None
            if ref:
                if order_re.search(s):
                    lines = []  # FIRST ordering run: start collecting
                    order_seen = True
                    continue
                if order_seen and stop_re.search(s):
                    break
                if order_seen and (READY.search(s) or DEC.search(s) or RESET.search(s)):
                    m = READY.search(s) or DEC.search(s) or RESET.search(s)
                    lines.append(re.sub(r"\s+", " ", m.group(0)))
            else:
                if body == "Ordering tasks and barriers":
                    lines = []  # keep only the LAST ordering before the stop
                    order_seen = True
                    continue
                if order_seen and stop_re.search(body or ""):
                    break
                if order_seen and body != "Ordering tasks and barriers":
                    m = READY.search(body or "") or DEC.search(body or "") or RESET.search(body or "")
                    if m:
                        lines.append(re.sub(r"\s+", " ", m.group(0)))
    return lines


def main():
    ref = stream(sys.argv[1], ref=True)
    ours = stream(sys.argv[2], ref=False)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    print(f"ref stream {len(ref)} lines  ours stream {len(ours)} lines")
    limit = min(len(ref), len(ours))
    first = None
    for i in range(limit):
        if ref[i] != ours[i]:
            first = i
            break
    if first is None and len(ref) != len(ours):
        first = limit
    if first is None:
        print("ENTRY TOPOLOGY STREAMS IDENTICAL")
        return
    print(f"first divergence at line {first}:")
    lo = max(0, first - n // 2)
    for i in range(lo, min(limit, first + n // 2)):
        mark = "  " if ref[i] == ours[i] else ("R" if i < first else "*")
        print(f"{mark} [{i}] ref: {ref[i]}")
        print(f"  [{i}] our: {ours[i]}")


if __name__ == "__main__":
    main()
