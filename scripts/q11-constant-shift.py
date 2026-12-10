#!/usr/bin/env python3
"""q11-constant-shift.py — locate OURS' raw constant bytes inside the
GOLDEN near a divergence offset: if the golden holds the same bytes at
offset+d (a placement shift / rotation), the search reports it.

usage: q11-constant-shift.py A.blob B.blob HEXAT [SEARCH MiB]
"""
import mmap
import struct
import sys


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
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
    a, b = sys.argv[1], sys.argv[2]
    at = int(sys.argv[3], 16)
    window = 1 << 20
    if len(sys.argv) > 4:
        window = int(sys.argv[4]) << 20
    ma, oa, sa = section(a, "buffer.Constant.0.constant")
    mb, ob, sb = section(b, "buffer.Constant.0.constant")
    probe = bytes(ma[oa + at : oa + at + 32])
    print(f"probe {probe.hex()} at {at:#x}")
    lo = max(0, at - window)
    hi = min(sb, at + window)
    pos = mb.find(probe, ob + lo, ob + hi)
    hits = []
    while pos != -1 and len(hits) < 12:
        hits.append(pos - ob)
        pos = mb.find(probe, pos + 1, ob + hi)
    for h in hits:
        print(f"  found in golden at {h:#x} (delta {h - at:+#x})")
    if not hits:
        print("  NOT found within window")


if __name__ == "__main__":
    main()
