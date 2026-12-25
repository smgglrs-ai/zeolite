#!/usr/bin/env python3
"""r26 — the locs behind the NNDMA shape-class deltas at BT38-entry."""
import re
import sys
from collections import Counter

sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")
REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
OURS_PATH = sys.argv[3]

SHAPES = {"1,1,4,64", "1,1,16,64", "1,32,4,288", "1,1,8,64", "1,1,32,64",
          "1,32,1,1152", "2048,16,1,1"}


def norm(shape):
    s = shape.replace(" ", "")
    if "x" in s and "," not in s:
        return s.replace("x", ",")
    return s


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def stem(name):
    name = name.split(":")[0]
    return re.sub(r"_\d+$", "", name)


def ref_rows():
    want = False
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    rows = []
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
                    k = norm(mems[-1][0])
                    if k in SHAPES:
                        loc = demangle(stem(m.group(1))) if m.group(1) else ""
                        rows.append((k, loc))
    return rows


def our_rows():
    our_re = re.compile(r"^VPUIP\.NNDMA loc=\[(.*?)\] res=\[\[([0-9,x ]+)\]\|")
    rows = []
    with open(OURS_PATH, errors="replace") as f:
        for line in f:
            m = our_re.match(line)
            if m and norm(m.group(2)) in SHAPES:
                rows.append((norm(m.group(2)), m.group(1)))
    return rows


def main():
    rr = ref_rows()
    orow = our_rows()
    print("=== REF (dst-shape, loc) ===")
    for k, v in Counter(rr).most_common(40):
        print(f"  {v:4d}  {k}")
    print("=== OURS (dst-shape, loc) ===")
    for k, v in Counter(orow).most_common(40):
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
