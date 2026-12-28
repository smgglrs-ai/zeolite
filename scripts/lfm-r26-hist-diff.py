#!/usr/bin/env python3
"""r26 — the BT38-entry per-name count deltas (the −26 async-op delta's
decomposition, over the round-24 captures: ref r24-ref-band.ir 'Before
WrapIntoAsyncRegions' vs our r24-ours-band-bt37.ir).

Usage: lfm-r26-hist-diff.py <ref.ir> <section> <ours.dump>
"""
import re
import sys
from collections import Counter

sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")
REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
OURS_PATH = sys.argv[3]


def parse_ref():
    ops = []
    want = False
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    with open(REF_PATH, errors="replace") as f:
        for line in f:
            m = sec_re.match(line)
            if m:
                header = f"{m.group(1)} {m.group(2)}"
                want = SECTION in header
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
                if func_re.match(stripped):
                    done = True
                    continue
                if not body_re.match(stripped):
                    done = True
                    continue
            m = body_re.match(stripped)
            if m:
                ops.append(m.group(2))
    if not ops:
        raise SystemExit(f"section '{SECTION}' not found / empty in {REF_PATH}")
    return ops


def parse_ours():
    first = open(OURS_PATH, errors="replace").readline()
    if first.startswith("walk#"):
        our_op = re.compile(r"^walk#\s*\d+ (\S+) loc=(.*?) res=\[")
    else:
        our_op = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[")
    ops = []
    with open(OURS_PATH, errors="replace") as f:
        for line in f:
            m = our_op.match(line)
            if m and m.group(1) not in ("func.func", "module"):
                ops.append(m.group(1))
    return ops


def main():
    ref = parse_ref()
    ours = parse_ours()
    print(f"ref ops: {len(ref)}  ours ops: {len(ours)}  total delta {len(ref) - len(ours):+d}")
    rh, oh = Counter(ref), Counter(ours)
    print(f"{'name':40s} {'ref':>7s} {'ours':>7s} {'delta':>7s}")
    for n in sorted(set(rh) | set(oh),
                    key=lambda n: (rh.get(n, 0) - oh.get(n, 0))):
        d = rh.get(n, 0) - oh.get(n, 0)
        if d != 0:
            print(f"{n:40s} {rh.get(n, 0):>7d} {oh.get(n, 0):>7d} {d:>+7d}")


if __name__ == "__main__":
    main()
