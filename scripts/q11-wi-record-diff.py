#!/usr/bin/env python3
"""q11-wi-record-diff.py — record-by-record program.workItem diff
(round 11): per 64-B record, the type/unit/sub_unit/nwi words and the
wi_desc_ptr (raw qword at +0); prints the first N mismatching records
and a field histogram. Streaming mmap, 4G.

usage: q11-wi-record-diff.py OURS.blob GOLDEN.blob [--max N]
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
    ours, gold = sys.argv[1], sys.argv[2]
    nmax = 20
    if "--max" in sys.argv:
        nmax = int(sys.argv[sys.argv.index("--max") + 1])
    mo, oo, so_ = section(ours, "program.workItem")
    mg, og, sg = section(gold, "program.workItem")
    n = min(so_, sg) // 64
    print(f"records: ours {so_//64}, golden {sg//64}")
    fields = Counter()
    shown = 0
    nmis = 0
    for i in range(n):
        ro = mo[oo + i * 64 : oo + i * 64 + 64]
        rg = mg[og + i * 64 : og + i * 64 + 64]
        if ro == rg:
            continue
        nmis += 1
        po = struct.unpack_from("<Q", ro, 0)[0]
        pg = struct.unpack_from("<Q", rg, 0)[0]
        to = struct.unpack_from("<BBBB", ro, 8)
        tg = struct.unpack_from("<BBBB", rg, 8)
        nwo = struct.unpack_from("<I", ro, 12)[0]
        nwg = struct.unpack_from("<I", rg, 12)[0]
        # field-level histogram over non-payload words
        if po != pg:
            fields["ptr"] += 1
        if to != tg:
            fields["type"] += 1
        if nwo != nwg:
            fields["nwi"] += 1
        for off in range(16, 64, 4):
            a, b = struct.unpack_from("<I", ro, off)[0], struct.unpack_from("<I", rg, off)[0]
            if a != b:
                fields[f"w+{off}"] += 1
        if shown < nmax:
            print(
                f"rec {i}: type o={to} g={tg} unit/nwi o={nwo} g={nwg} ptr o={po:#x} g={pg:#x}"
            )
            shown += 1
    print(f"total mismatching records: {nmis} / {n}")
    print(f"field histogram: {dict(fields)}")


if __name__ == "__main__":
    main()
