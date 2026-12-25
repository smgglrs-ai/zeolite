#!/usr/bin/env python3
"""r26 — the BT38-entry NNDMA shape-class diff (the −26 delta's shape
decomposition, over the round-24 captures)."""
import re
import sys
from collections import Counter

sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")
REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
OURS_PATH = sys.argv[3]


def norm(shape):
    s = shape.replace(" ", "")
    if "x" in s and "," not in s:
        return s.replace("x", ",")
    return s


def ref_shapes():
    want = False
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    shapes = Counter()
    with open(REF_PATH, errors="replace") as f:
        for line in f:
            m = sec_re.match(line)
            if m:
                want = SECTION in f"{m.group(1)} {m.group(2)}"
                anchored = False
                done = False
                body_re = None
                continue
            if not want or done:
                continue
            if not anchored:
                fm = func_re.match(line)
                if fm:
                    header_indent = len(fm.group(1))
                    body_re = re.compile(
                        "^ {" + str(header_indent + 2) + "}"
                        r"(?:%(\S+) = )?((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({<]"
                    )
                    anchored = True
                    continue
                continue
            stripped = line.rstrip("\n")
            ind = len(stripped) - len(stripped.lstrip())
            if stripped.strip() and ind <= header_indent:
                if func_re.match(stripped) or not body_re.match(stripped):
                    done = True
                    continue
            m = body_re.match(stripped)
            if m and m.group(2) == "VPUIP.NNDMA":
                mems = re.findall(r"memref<([0-9x]+)x(\w+)", stripped)
                if mems:
                    shapes[norm(mems[-1][0])] += 1
    return shapes


def our_shapes():
    our_re = re.compile(r"^VPUIP\.NNDMA loc=\[(.*?)\] res=\[\[([0-9,x ]+)\]\|")
    shapes = Counter()
    locs = {}
    with open(OURS_PATH, errors="replace") as f:
        for line in f:
            m = our_re.match(line)
            if m:
                k = norm(m.group(2))
                shapes[k] += 1
                locs.setdefault(k, []).append(m.group(1))
    return shapes, locs


def main():
    rs = ref_shapes()
    os_, olocs = our_shapes()
    print(f"ref NNDMA {sum(rs.values())}, ours {sum(os_.values())}")
    print("=== SHAPE-CLASS DELTAS (ref - ours) ===")
    for k in sorted(set(rs) | set(os_), key=lambda k: -(rs.get(k, 0) - os_.get(k, 0))):
        d = rs.get(k, 0) - os_.get(k, 0)
        if d:
            print(f"{d:+5d}  ref {rs.get(k, 0):5d} ours {os_.get(k, 0):5d}  {k}")


if __name__ == "__main__":
    main()
