#!/usr/bin/env python3
"""LFM round 29 — OUR const-slot manifest census (the ZEOLITE_DEBUG_CMX
stderr lines): per-size-class groups with the (shape, elem, loc) identity
and the per-loc-class counts — the our-side companion to
lfm-r29-pool-classes.py (the golden has no manifest; its classes come
from the rela decode + the final-IR census).

usage: lfm-r29-our-slots.py <rNN.err>
"""
import re
import sys
from collections import Counter, defaultdict

SLOT_RE = re.compile(
    r"const-slot: off=(\d+) size=(\d+) \[([0-9, ]*)\]x(\S+) head=[0-9a-f]* "
    r"attrs=\[(.*?)\] loc=Some\(\"(.*?)\"\)"
)


def main(path):
    per_size = defaultdict(Counter)
    ex = {}
    n = 0
    for line in open(path, errors="replace"):
        m = SLOT_RE.search(line)
        if not m:
            continue
        n += 1
        size, dims, elem, loc = int(m.group(2)), m.group(3), m.group(4), m.group(6)
        key = re.sub(r"layers\.\d+", "layers.N", loc)
        key = re.sub(r"(matmul|Concat)_\d+", r"\1_*", key)
        per_size[size][(dims, elem, key)] += 1
        ex.setdefault((size, dims, elem, key), loc)
    print(f"total slots: {n}")
    for s in sorted(per_size, key=lambda s: -len(per_size[s])):
        print(f"== {s:>10,} B x{sum(per_size[s].values())} ==")
        for (dims, elem, key), cnt in per_size[s].most_common(12):
            print(f"   x{cnt:<4} [{dims}] {elem}   e.g. {ex[(s, dims, elem, key)][:110]}")


if __name__ == "__main__":
    main(sys.argv[1])
