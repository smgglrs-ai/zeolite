#!/usr/bin/env python3
"""q2-loc-census.py — the per-(op-name, loc) census diff of the qwen IE exit.

Round-2 dump-first instrument: compares our ZEOLITE_DSIE_DUMP walk census
(keyed by op name + the loc path, the suffix-stripped production site)
against the reference's ConvertIEToVPUNCE.BEFORE.ir (SSA value names
encode the loc path — `2F`-escaped `/`, `3A3A`-escaped `::`, a trailing
`_<n>` uniquifier that is stripped). Prints the (name, loc) rows whose
counts differ, ours-vs-ref signed — THE tail-gap attribution table (which
exact productions the three un-translated tail members own).

usage: q2-loc-census.py OURS_DUMP REF_BEFORE_IR
"""
import re
import sys
from collections import Counter


def unescape(name: str) -> str:
    n = name.replace("2F", "/").replace("3A3A", "::")
    n = re.sub(r"_[0-9]+$", "", n)
    return n


def main(ours_path: str, ref_path: str) -> None:
    ours: Counter = Counter()
    with open(ours_path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("walk#"):
                continue
            m = re.match(r"walk# *\d+ (\S+) loc=(\S*)", line)
            if not m:
                continue
            name, loc = m.group(1), m.group(2)
            if name in ("func.func", "func.return"):
                continue
            ours[(name, loc)] += 1

    ref: Counter = Counter()
    op_re = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")
    name_re = re.compile(r"^%(__\S+?)(_[0-9]+)?\s")
    with open(ref_path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("//"):
                continue
            m = op_re.search(line)
            if not m:
                continue
            name = m.group(1)
            if name.startswith("func."):
                continue
            nm = name_re.match(line.strip())
            loc = unescape(nm.group(1)) if nm else ""
            ref[(name, loc)] += 1

    keys = set(ours) | set(ref)
    rows = []
    for k in sorted(keys):
        d = ours.get(k, 0) - ref.get(k, 0)
        if d != 0:
            rows.append((d, ours.get(k, 0), ref.get(k, 0), k))
    for d, o, r, k in rows:
        print(f"{d:+d}\tours={o}\tref={r}\t{k[0]}\t{k[1]}")
    print(f"# rows {len(rows)}  ours_total={sum(ours.values())} ref_total={sum(ref.values())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
