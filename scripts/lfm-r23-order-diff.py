#!/usr/bin/env python3
"""LFM round-23 — THE IE-EXIT ORDER DIFF (the front-chain root's bracket).

The exec-wiring diff (lfm-r23-align-diff.py) showed the net func's op
ORDER diverging pervasively (3,888 non-monotonic exec pairings — ours
interleaves the marshalling chains, the reference defers them). This tool
brackets WHERE the flip entered by comparing the op ORDER at the IE-EXIT
boundary (the earliest boundary both sides dump):

  the reference: lfm-ie-exit.BEFORE.ir (scripts/lfm-oracle.sh ie-exit —
  the pretty print): `  %<stem> = IE.<Op>(...)` / `  %<stem> = const.Declare`
  lines in func-body order.

  OURS: the ZEOLITE_DSIE_IE_IR_BT=271 dump (the compact form):
  `<name> loc=[<loc>] res=[...]` records in walk order.

Both reduce to (op_name, loc_stem) sequences; difflib aligns them and the
non-equal blocks name the ORDER-DIVERGENCE CLASSES (the first divergence,
the moved windows, the inserted/removed ops).

usage: lfm-r23-order-diff.py <ref-ie-exit.ir> <ours-ie271.ir> [max-diff]
"""
import re
import sys
from difflib import SequenceMatcher

REF_PATH = sys.argv[1]
OURS_PATH = sys.argv[2]
MAXDIFF = int(sys.argv[3]) if len(sys.argv) > 3 else 12

REF_OP = re.compile(r"^  %(\S+) = (const\.Declare|IE\.[A-Za-z]+|VPU\.[A-Za-z]+)[\s({<]")
OURS_OP = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[")
OURS_SKIP = {"func.func", "module"}


def stem(name):
    name = name.split(":")[0]
    return re.sub(r"_\d+$", "", name)


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    ops = []
    in_section = False
    for line in open(path, errors="replace"):
        if line.startswith("// -----// IR Dump "):
            in_section = not in_section
            continue
        if not in_section:
            continue
        m = REF_OP.match(line)
        if m:
            ops.append((m.group(2), demangle(stem(m.group(1)))))
    return ops


def parse_ours(path):
    ops = []
    for line in open(path, errors="replace"):
        m = OURS_OP.match(line)
        if m and m.group(1) not in OURS_SKIP:
            ops.append((m.group(1), stem(m.group(2))))
    return ops


def main():
    ref = parse_ref(REF_PATH)
    ours = parse_ours(OURS_PATH)
    print(f"REF  ie-exit ops: {len(ref)}")
    print(f"OURS ie-exit ops: {len(ours)}")

    sm = SequenceMatcher(None, ref, ours, autojunk=False)
    ops = sm.get_opcodes()
    eq = sum(1 for t, *_ in ops if t == "equal")
    print(f"alignment blocks: {len(ops)} ({eq} equal)")
    from collections import Counter
    rh = Counter(o[0] for o in ref)
    oh = Counter(o[0] for o in ours)
    print("REF  op-name histogram (top):",
          dict(sorted(rh.items(), key=lambda x: -x[1])[:8]))
    print("OURS op-name histogram (top):",
          dict(sorted(oh.items(), key=lambda x: -x[1])[:8]))

    print("\n=== THE FIRST NON-EQUAL BLOCKS ===")
    shown = 0
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal" or shown >= MAXDIFF:
            continue
        shown += 1
        print(f"\n--[{tag}] ref[{i1}:{i2}] ours[{j1}:{j2}]--")
        for k in range(i1, min(i2, i1 + 6)):
            print(f"  REF [{k}] {ref[k]}")
        for k in range(j1, min(j2, j1 + 6)):
            print(f"  OUR [{k}] {ours[k]}")

    # the class rollup over all non-equal blocks
    print("\n=== THE DIVERGENCE CLASS ROLLUP ===")
    refmiss = Counter()
    ourextra = Counter()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        for k in range(i1, i2):
            refmiss[ref[k]] += 1
        for k in range(j1, j2):
            ourextra[ours[k]] += 1
    print(f"ref-only op instances: {sum(refmiss.values())}; "
          f"ours-only: {sum(ourextra.values())}")
    for (name, loc), n in refmiss.most_common(MAXDIFF):
        print(f"  REF-ONLY {n:4d} x {name} {loc[:80]}")
    for (name, loc), n in ourextra.most_common(MAXDIFF):
        print(f"  OUR-ONLY {n:4d} x {name} {loc[:80]}")


if __name__ == "__main__":
    main()
