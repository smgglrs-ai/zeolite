#!/usr/bin/env python3
"""scripts/r25-trace-diff.py <our-trace> <transcript-trace> — the
scheduler-transcript verdict diff (LFM round 25, item 2).

Our trace (ZDEC13_SCHED_TRACE) carries the driver's `=== ZDEC13: ...`
banners and the `pdma:` per-call debug lines (probe-only forms the
transcript emits to stderr); the transcript carries the C++ decision
sequence. The lens: after filtering those classes, the two streams must
be line-identical; the FIRST differing line names the decision point (a
transcription bug in either side). O(n) — the LFM-scale form (the gqa
shakedown used the same walk).
"""

import sys


def load(path, drop_banners):
    with open(path) as f:
        out = []
        for l in f:
            l = l.rstrip("\n")
            if not l.strip():
                continue
            if drop_banners and (l.startswith("=== ZDEC13:") or l.startswith("pdma:")):
                continue
            out.append(l)
        return out


def main():
    ours = load(sys.argv[1], drop_banners=True)
    trans = load(sys.argv[2], drop_banners=False)
    # drop the transcript's own banner lines (none expected, but the
    # shakedown DBG lines went to stderr already)
    n = min(len(ours), len(trans))
    for i in range(n):
        if ours[i] != trans[i]:
            print(f"FIRST DIVERGENCE at line {i}:")
            for j in range(max(0, i - 6), min(n, i + 6)):
                mark = ">>" if j == i else "  "
                print(f"  {mark} our[{j}] {ours[j]!r}")
                print(f"  {mark} trn[{j}] {trans[j]!r}")
            print(f"lengths: ours={len(ours)} transcript={len(trans)}")
            return 1
    if len(ours) != len(trans):
        print(f"PREFIX-MATCH then length divergence: ours={len(ours)} transcript={len(trans)}")
        i = n
        for j in range(max(0, i - 6), min(max(len(ours), len(trans)), i + 6)):
            if j < len(ours):
                print(f"  our[{j}] {ours[j]!r}")
            if j < len(trans):
                print(f"  trn[{j}] {trans[j]!r}")
        return 1
    print(f"MATCH — {len(trans)} trace lines identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
