#!/usr/bin/env python3
"""ds34-const-attribute.py — the JOINT attribution: the golden's per-const
table (ds34-const-composition.py's layout model) vs OURS (the
ZEOLITE_CONST_MANIFEST sidecar + our blob), matched BY CONTENT.

For every reference const (sym, offset, size):
  - SAME: ours has byte-identical content at SOME manifest slot,
  - DIFFERENT: a same-size ours const exists but bytes differ,
  - ABSENT: no ours const of the same size (or content nowhere).
And the reverse: ours consts with no golden counterpart (the ours-only
band owners, with content previews).

Run via mem-gate.
"""
import mmap
import struct
import sys

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "ds34_const_composition", __file__.rsplit("/", 1)[0] + "/ds34-const-composition.py"
)
_c = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_c)
parse_dump, layout, sections, sha = _c.parse_dump, _c.layout, _c.sections, _c.sha


def read_manifest(path):
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split("\t")
            if len(parts) >= 3:
                out.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return out


def main(dump, golden, ours_blob, manifest):
    table = parse_dump(dump)
    lay, total = layout(table)
    mg, ng = sections(golden)
    mo, no = sections(ours_blob)
    (og, sg) = ng["buffer.Constant.0.constant"]
    (oo, so) = no["buffer.Constant.0.constant"]
    print(f"golden consts {len(table)} (layout {total} == section {sg}), "
          f"ours section {so}, delta {so - sg:+d}")

    man = read_manifest(manifest)
    print(f"ours consts {len(man)} (manifest)")

    # ours const content hashes (only same-size buckets are compared)
    ours_by_size = {}
    for (off, size, bits) in man:
        h = sha(mo[oo + off:oo + off + size])
        ours_by_size.setdefault(size, []).append((off, h))

    same = diff = absent = 0
    same_at_same = 0
    rows = []
    ours_matched = set()
    for (sym, off, size, elem, elems, line) in lay:
        g = sha(mg[og + off:og + off + size])
        cands = ours_by_size.get(size, [])
        hit = None
        for (moff, mh) in cands:
            if mh == g:
                hit = moff
                break
        if hit is not None:
            same += 1
            if hit == off:
                same_at_same += 1
            ours_matched.add(hit)
            rows.append(f"MATCH\t{sym}\tgolden@{off}\t{size}B\tours@{hit}")
        elif cands:
            diff += 1
            rows.append(f"DIFF \t{sym}\tgolden@{off}\t{size}B\t"
                        f"{len(cands)} same-size ours candidate(s) @ {[c[0] for c in cands[:4]]}")
        else:
            absent += 1
            rows.append(f"ABSENT\t{sym}\tgolden@{off}\t{size}B\t{elem}")
    print(f"golden consts: {same} MATCHED (of which {same_at_same} at the same offset), "
          f"{diff} DIFFERENT-CONTENT, {absent} ABSENT-size")

    with open("ds34-golden-vs-ours.txt", "w") as f:
        f.write("\n".join(rows) + "\n")

    # ours-only: manifest slots never matched
    only = [(o, s, b) for (o, s, b) in man if o not in ours_matched]
    tot = sum(s for _, s, _ in only)
    print(f"ours-only consts: {len(only)}, total {tot} B")
    with open("ds34-ours-only-consts.txt", "w") as f:
        for (o, s, b) in only[:600]:
            w = mo[oo + o:oo + o + 24]
            f.write(f"ours@{o}\t{s}B\t{b}b\thead={w.hex()}\n")
    print("wrote ds34-golden-vs-ours.txt / ds34-ours-only-consts.txt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
