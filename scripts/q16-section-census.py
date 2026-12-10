#!/usr/bin/env python3
"""q16-section-census.py BLOB GOLDEN — for the 7 DIFF sections of the
qwen ledger, count differing 4-byte words (and first divergence word
index) — the before/after mass table for the round ledger.

usage: q16-section-census.py <ours.blob> <golden.blob>
"""
import mmap
import struct
import sys

SECTIONS = [
    "buffer.Constant.0.constant",
    "task.dpu.invariant.0.0",
    "task.dpu.variant.0.0",
    "task.dma.0.0",
    "task.dma.0.1",
    "perf.metrics",
    "rela.task.dma.0.0.symtab",
]


def sections(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append((struct.unpack_from("<I", m, off)[0],
                     struct.unpack_from("<Q", m, off + 0x18)[0],
                     struct.unpack_from("<Q", m, off + 0x20)[0]))
    st = hdrs[e_shstr][1]
    out = {}
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        out[m[b:e].decode()] = (off, size)
    return m, out


def main(a, g):
    ma, sa = sections(a)
    mg, sg = sections(g)
    blob = a.rsplit("/", 1)[-1]
    print(f"# census {blob}")
    for name in SECTIONS:
        if name not in sa or name not in sg:
            print(f"{name:36} MISSING")
            continue
        (oa, za), (og, zg) = sa[name], sg[name]
        n = min(za, zg)
        diffs = 0
        first = None
        step = 4
        for i in range(0, n, step):
            va = struct.unpack_from("<I", ma, oa + i)[0]
            vg = struct.unpack_from("<I", mg, og + i)[0]
            if va != vg:
                diffs += 1
                if first is None:
                    first = i
        print(f"{name:36} words {n // step:>10}  differ {diffs:>8}  first@word {first}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
