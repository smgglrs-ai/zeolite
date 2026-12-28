#!/usr/bin/env python3
"""Compare the const.Declare populations of the LFM final states (normalized).

Ours:   r18-ours-final (substrate print: `const.Declare loc=[..] res=[[shape]|[dims]|ELEM|MEM|..]`)
Golden: r17-ref-final.ir (MLIR text: `%sym = const.Declare memref<DIMSxELEM, {layout}?> = ..`)

Histogram by (shape, elem-normalized) + by loc-family, with byte mass per class.
"""
import re
import sys
from collections import Counter

OURS = sys.argv[1]
GOLD = sys.argv[2]

ELEM_BITS = {
    "u8": 8, "i8": 8, "ui4": 4, "i4": 4, "f16": 16, "bf16": 16,
    "f32": 32, "i32": 32, "i64": 64, "i1": 1, "u4": 4,
}

ours_re = re.compile(
    r"const\.Declare loc=\[([^\]]*)\] res=\[\[([0-9, ]+)\]\|[^|]*\|(\w+)\|"
)
# memref<DIMSxELEM> or memref<DIMSxELEM, {layout}>
gold_re = re.compile(r"const\.Declare memref<([0-9x]+)x([a-z0-9]+)(?:, \{[^}]*\})?>")


def parse_ours(path):
    rows = []
    bad = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = ours_re.search(line)
            if not m:
                if "const.Declare" in line:
                    bad += 1
                    if bad <= 3:
                        print("UNPARSED ours:", line[:220], file=sys.stderr)
                continue
            loc, shape, elem = m.group(1), m.group(2), m.group(3)
            dims = tuple(int(x) for x in shape.replace(" ", "").split(","))
            rows.append((loc, dims, elem.lower()))
    return rows, bad


def parse_gold(path):
    rows = []
    bad = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "const.Declare" not in line:
                continue
            m = gold_re.search(line)
            if not m:
                bad += 1
                if bad <= 6:
                    print("UNPARSED gold:", line[:220], file=sys.stderr)
                continue
            dims_s, elem = m.group(1), m.group(2)
            dims = tuple(int(x) for x in dims_s.split("x"))
            rows.append(("", dims, elem.lower()))
    return rows, bad


def mass(dims, elem):
    n = 1
    for d in dims:
        n *= d
    return n * ELEM_BITS.get(elem, 8) // 8


def hist(rows):
    c = Counter()
    tot = 0
    for (loc, dims, elem) in rows:
        c[(dims, elem)] += 1
        tot += mass(dims, elem)
    return c, tot


ours, obad = parse_ours(OURS)
gold, gbad = parse_gold(GOLD)
print(f"ours consts: {len(ours)} (bad {obad}), gold consts: {len(gold)} (bad {gbad})")
ho, to = hist(ours)
hg, tg = hist(gold)
print(f"ours total mass: {to:,} B, gold total mass: {tg:,} B, delta {to-tg:+,}")

keys = sorted(set(ho) | set(hg), key=lambda k: -abs(mass(*k) * (ho.get(k, 0) - hg.get(k, 0))))
print(f"\nclasses differing (count):")
ndiff = 0
for k in keys:
    o, g = ho.get(k, 0), hg.get(k, 0)
    if o == g:
        continue
    ndiff += 1
    print(f"  {k[0]} {k[1]}: ours {o} ({o*mass(*k):,} B), gold {g} ({g*mass(*k):,} B), "
          f"count {o-g:+d}, mass {(o-g)*mass(*k):+d}")
print(f"total differing classes: {ndiff}")
