#!/usr/bin/env python3
"""r26 — the marshalling tails under the BASE-LOC RULE: our suffixes
stripped (the .fused_with_other/.reshape_lhs/... chains), the two sides
re-counted, the RESIDUAL delta = the real content class."""
import re
import sys
from collections import Counter

sys.path.insert(0, "scripts")
sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")
REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
OURS_PATH = sys.argv[3]
KINDS = ("VPUIP.PermuteCast", "VPUIP.GenericReshape")

SUF = re.compile(
    r"(\.fused_with_other|\.slice_source|\.reshape_lhs|\.reshape_rhs|"
    r"\.input_reshape|\.reshape_out|\.target|\.source|\.reshape_indices|"
    r"\.as_scaleshift|\.materializer|\.subview|\.windowed)*$"
)


def base(loc):
    prev = None
    while prev != loc:
        prev = loc
        loc = SUF.sub("", loc)
    return loc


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
            if m and m.group(2) in KINDS:
                loc = demangle(stem(m.group(1))) if m.group(1) else ""
                rows.append((m.group(2), base(loc)))
    return rows


def our_rows():
    first = open(OURS_PATH, errors="replace").readline()
    if first.startswith("walk#"):
        our_re = re.compile(r"^walk#\s*\d+ (\S+) loc=(.*?) res=\[")
    else:
        our_re = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[")
    rows = []
    with open(OURS_PATH, errors="replace") as f:
        for line in f:
            m = our_re.match(line)
            if m and m.group(1) in KINDS:
                rows.append((m.group(1), base(m.group(2))))
    return rows


def main():
    rr = Counter(ref_rows())
    orow = Counter(our_rows())
    print("=== BASE-LOC DELTAS (ref - ours) ===")
    for k in sorted(set(rr) | set(orow), key=lambda k: -(rr.get(k, 0) - orow.get(k, 0))):
        d = rr.get(k, 0) - orow.get(k, 0)
        if d:
            print(f"{d:+4d}  ref {rr.get(k, 0):4d} ours {orow.get(k, 0):4d}  {k}")


if __name__ == "__main__":
    main()
