#!/usr/bin/env python3
"""q11-constant-blocks.py — the buffer.Constant.0.constant divergence
census (round 11): compare at 1024-B block granularity (the NPU40XX
swizzle pattern stride — BufferSwizzleTransform permutes WITHIN each
1024-B block, swizzle_transform.hpp:23-25/setStaggerBits), and report
the differing-block ranges (start, len in blocks) + total count + the
max span, to distinguish a swizzled-weights story (tensor-sized
contiguous ranges) from a placement shift.

usage: q11-constant-blocks.py A.blob B.blob [--max-ranges N]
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
    nmax = 30
    if "--max-ranges" in sys.argv:
        nmax = int(sys.argv[sys.argv.index("--max-ranges") + 1])
    ma, oa, sa = section(a, "buffer.Constant.0.constant")
    mb, ob, sb = section(b, "buffer.Constant.0.constant")
    assert sa == sb
    block = 1024
    n = sa // block
    differing = []
    for i in range(n):
        ba = ma[oa + i * block : oa + i * block + block]
        bb = mb[ob + i * block : ob + i * block + block]
        if ba != bb:
            differing.append(i)
    print(f"{n} 1-KiB blocks, {len(differing)} differ ({100.0*len(differing)/n:.3f}%)")
    # coalesce into ranges
    ranges = []
    for i in differing:
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    print(f"{len(ranges)} differing ranges")
    for r in ranges[:nmax]:
        lo, hi = r
        print(
            f"  blocks [{lo}..{hi}] len {hi-lo+1}: bytes [{lo*block:#x}..{(hi+1)*block:#x}] ({(hi-lo+1)*block} B)"
        )
    if len(ranges) > nmax:
        print(f"  ... {len(ranges)-nmax} more ranges")
    # first/last
    if ranges:
        print(
            f"first range at byte {ranges[0][0]*block:#x}, last range ends {(ranges[-1][1]+1)*block:#x}"
        )


if __name__ == "__main__":
    main()
