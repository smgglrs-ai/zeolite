#!/usr/bin/env python3
"""q13-x-census.py — the X-class decomposition census (round 13): for
every const of the q13families stream that the windowed mapper failed
to locate (the r12 'not-found 4031'), search the FULL golden section
for the const's head 64 B (aligned hit + full-size verify) and split
the class:
  PERM  — found at some aligned slot (a placement/permutation member;
          emits ours->gold placement for the family ledger)
  ABSENT — not present anywhere in the golden: a true CONTENT
          divergence (the pointer-column / scale-column classes).
Emits the family histogram (PERM/ABSENT x size) + the PERM placement
map + the ABSENT sample rows with the first-divergent word column.

usage: q13-x-census.py OURS.blob GOLDEN.blob <q13families-file>
"""
import mmap
import struct
import sys
from collections import Counter, defaultdict

M64 = (1 << 20) - 1  # reserved


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append(
            (
                struct.unpack_from("<I", m, off)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if m[b:e].decode() == name:
            return m, off, size
    raise SystemExit(f"no section {name}")


def classify(loc):
    if "concat_matmul" in loc or "MatMulconcat" in loc:
        return "concat_mm"
    if "matmul_" in loc:
        return "mm_parts"
    if "conv_in" in loc:
        return "conv_in"
    if "branches_concat_to_conv" in loc:
        return "branches"
    if "expand_act_channels" in loc:
        return "expand_act"
    return "other"


def main():
    ours_path, gold_path, fam = sys.argv[1], sys.argv[2], sys.argv[3]
    ma, oa, sa = section(ours_path, "buffer.Constant.0.constant")
    mg, og, sg = section(gold_path, "buffer.Constant.0.constant")
    rows = []
    for line in open(fam):
        i, off, size, g, attrs, loc = line.rstrip("\n").split("\t")
        rows.append((int(i), int(off, 16), int(size), g, loc))
    xs = [r for r in rows if r[3] == "X"]
    print(f"{len(rows)} rows, {len(xs)} X rows to census")
    perm = []
    absent = []
    for i, slot, size, _, loc in xs:
        if slot + 64 > sa:
            absent.append((i, slot, size, loc, None))
            continue
        head = bytes(ma[oa + slot : oa + slot + 64])
        if head.strip(b"\x00") == b"":
            mid = slot + size // 2
            head = bytes(ma[ma and oa + mid : oa + mid + 64])
        hits = []
        pos = mg.find(head, og, og + sg)
        while pos != -1 and len(hits) < 3:
            g = pos - og
            if g % 64 == 0 and g + size <= sg:
                if bytes(ma[oa + slot : oa + slot + size]) == bytes(mg[og + g : og + g + size]):
                    hits.append(g)
            pos = mg.find(head, pos + 1, og + sg)
        if hits:
            perm.append((i, slot, size, loc, hits[0]))
        else:
            absent.append((i, slot, size, loc, None))
    print(f"PERM (found in golden): {len(perm)}; ABSENT: {len(absent)}")
    for name, data in (("PERM", perm), ("ABSENT", absent)):
        ch = Counter((classify(l), s) for _, _, s, l, _ in data)
        print(f"\n{name} by (family,size):")
        for (famname, size), c in ch.most_common(16):
            print(f"  {famname:12s} {size:8d}: {c}")
    # PERM placement deltas
    d = Counter(h - s for _, s, _, _, h in perm)
    print("\nPERM placement deltas:", d.most_common(8))
    # absent family x size top
    out = fam + ".q13x"
    with open(out, "w") as f:
        for i, slot, size, loc, _ in perm:
            f.write(f"PERM\t{i}\t{slot:#x}\t{size}\t{hits if False else ''}\n")
        for i, slot, size, loc, _ in absent:
            f.write(f"ABSENT\t{i}\t{slot:#x}\t{size}\t{classify(loc)}\t{loc}\n")
    print(f"detail -> {out}")
    # sample: for a few ABSENT, the first divergent word column vs
    # golden at slot+0x1800
    S4 = struct.Struct("<4i")
    for i, slot, size, loc, _ in absent[:4]:
        # candidate golden slot = slot + the dominant family delta
        for delta in (0x1800, 0x800, 0):
            g = slot + delta
            if g + 64 <= sg:
                o = S4.unpack_from(ma, oa + slot)
                gd = S4.unpack_from(mg, og + g)
                if o[2] == gd[2] and o[3] == gd[3]:
                    print(
                        f"sample row {i} len {size}: base/scale/bias ALIGN at +{delta:#x} "
                        f"(ours ptr {[hex(x) for x in o[:2]]} gold ptr {[hex(x) for x in gd[:2]]})"
                    )
                    break


if __name__ == "__main__":
    main()
