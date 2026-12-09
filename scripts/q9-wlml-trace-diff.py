#!/usr/bin/env python3
"""qwen round 9 — the boundary-task wiring instrument.

Diffs our ZEOLITE_DEBUG_WLML legalizer probe (lines emitted at the
reference's own LOG_TRACE decision points, wlm_legalize_split_graph_
to_pages.cpp / barrier_pages_split.cpp) against the reference's
captured wlm-legalize trace `q8-ref-wlml.log`. Both sides normalized:
timestamps stripped, runs of whitespace collapsed. Streaming-friendly
(the reference trace is 133k lines); run under heavy-run.sh 4G.

usage: q9-wlml-trace-diff.py <ref-wlml.log> <our-walk.log> [max-diff-lines]
"""
import difflib
import re
import sys

REF_RE = re.compile(
    r"\[TRACE\] \d\d:\d\d:\d\d\.\d+ \[wlm-legalize-split-graph-to-pages\]\s*(.*)$"
)
OURS_TAG = "[wlm-legalize-split-graph-to-pages]"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def read(path, ref):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if ref:
                m = REF_RE.match(line)
                if not m:
                    continue
                out.append(norm(m.group(1)))
            else:
                if OURS_TAG not in line:
                    continue
                out.append(norm(line.split(OURS_TAG, 1)[1]))
    return out


def main():
    ref = read(sys.argv[1], ref=True)
    ours = read(sys.argv[2], ref=False)
    # our probe also catches the SPLIT pass's handler inits + order calls
    # (the shared members); the reference trace is legalizer-pass-only.
    # Slice ours from the init immediately preceding the legalizer's own
    # "Check and legalize schedule" header (the pass driver's first act).
    check = ours.index("Check and legalize schedule for barrier page split")
    start = max(i for i, l in enumerate(ours[:check]) if l == "Retrieve task to pages assignment from IR")
    ours = ours[start:]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    sm = difflib.SequenceMatcher(None, ref, ours, autojunk=False)
    changed = sum(
        1
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
        for _ in range(max(i2 - i1, j2 - j1))
    )
    print(f"ref lines {len(ref)}  ours lines {len(ours)}  changed-line units {changed}")
    shown = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        print(f"@@ ref[{i1}:{i2}] ours[{j1}:{j2}] {tag}")
        for l in ref[i1:i2]:
            print(f"  - {l}")
        for l in ours[j1:j2]:
            print(f"  + {l}")
        shown += 1
        if shown >= 40:
            print("… (further blocks elided)")
            break
        if shown * 8 > limit:
            break
    print(f"({shown} diff blocks shown)")


if __name__ == "__main__":
    main()
