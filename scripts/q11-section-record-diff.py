#!/usr/bin/env python3
"""q11-section-record-diff.py — record-by-record diff of a 64-bit-ELF
section pair (round 11): per record, dump the differing 4-byte words
(+byte offsets); prints the first N differing records, the total
mismatching-record count, and a per-word-offset histogram. Streaming
mmap, 4G.

usage: q11-section-record-diff.py A.blob B.blob SECTION RECSIZE [--max N]
"""
import mmap
import struct
import sys
from collections import Counter


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert m[:4] == b"\x7fELF" and m[4] == 2, "ELF64 expected"
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        hdrs.append(
            (
                struct.unpack_from("<I", m, off)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    strtab_off = hdrs[e_shstrndx][1]
    for sh_name, sh_offset, sh_size in hdrs:
        base = strtab_off + sh_name
        end = m.find(b"\x00", base)
        if m[base:end].decode() == name:
            return m, sh_offset, sh_size
    raise SystemExit(f"no section {name}")


def main():
    a_path, b_path, name = sys.argv[1], sys.argv[2], sys.argv[3]
    rec = int(sys.argv[4])
    nmax = 12
    if "--max" in sys.argv:
        nmax = int(sys.argv[sys.argv.index("--max") + 1])
    ma, oa, sa = section(a_path, name)
    mb, ob, sb = section(b_path, name)
    assert sa == sb, f"section sizes differ: {sa} vs {sb}"
    n = sa // rec
    print(f"{name}: {n} records of {rec} B")
    hist = Counter()
    shown = 0
    nmis = 0
    mis_ids = []
    for i in range(n):
        ra = ma[oa + i * rec : oa + i * rec + rec]
        rb = mb[ob + i * rec : ob + i * rec + rec]
        # fast skip: 8-byte strided compare already covers everything
        if ra == rb:
            continue
        nmis += 1
        if len(mis_ids) < 40000:
            mis_ids.append(i)
        for off in range(0, rec, 4):
            va, vb = struct.unpack_from("<I", ra, off)[0], struct.unpack_from("<I", rb, off)[0]
            if va != vb:
                hist[off] += 1
        if shown < nmax:
            words = []
            for off in range(0, rec, 4):
                va, vb = struct.unpack_from("<I", ra, off)[0], struct.unpack_from("<I", rb, off)[0]
                if va != vb:
                    words.append(f"+{off}: {va:#010x} vs {vb:#010x}")
            print(f"rec {i}: {'; '.join(words)}")
            shown += 1
    print(f"total mismatching records: {nmis} / {n}")
    print(f"word-offset histogram: {dict(sorted(hist.items()))}")


if __name__ == "__main__":
    main()
