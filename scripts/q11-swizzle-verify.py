#!/usr/bin/env python3
"""q11-swizzle-verify.py — apply the reference's BufferSwizzleTransform
(NPU40XX, key 5; swizzle_transform.hpp:56-73 + setStaggerBits 40XX arm:
log2RamCutDataWidth 5 (32-B chunks), stagger mask 31, shift 5,
ramCutAddressMask 1023) to OURS' constant bytes over a candidate range
and compare against the GOLDEN — the byte-exact proof that the
remaining buffer.Constant divergence is the weights swizzle.

usage: q11-swizzle-verify.py A.blob B.blob HEXSTART HEXLEN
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


def swizzle40xx_key5(data: bytes) -> bytearray:
    """swizzle_transform.hpp BufferSwizzleTransform::swizzle, the NPU40XX
    constructor state (setStaggerBits(5), arch 40XX: shift++, log2++)."""
    chunk = 32
    n = ((len(data) + chunk - 1) // chunk) * chunk
    out = bytearray(n)
    out[: len(data)] = data
    src = bytearray(out)
    for dpu_addr in range(0, n, chunk):
        stag = (dpu_addr >> 5) & ((1 << 11) - 1)
        stag >>= 5
        stag &= 31
        stag <<= 5
        phy = (dpu_addr + stag) & 1023
        phy += dpu_addr & ~1023
        out[phy : phy + chunk] = src[dpu_addr : dpu_addr + chunk]
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    start, length = int(sys.argv[3], 16), int(sys.argv[4], 16)
    ma, oa, sa = section(a, "buffer.Constant.0.constant")
    mb, ob, sb = section(b, "buffer.Constant.0.constant")
    ours = bytes(ma[oa + start : oa + start + length])
    gold = bytes(mb[ob + start : ob + start + length])
    sw = swizzle40xx_key5(ours)
    nmatch = sum(
        1
        for i in range(0, length, 32)
        if sw[i : i + 32] == gold[i : i + 32]
    )
    total = length // 32
    print(f"range [{start:#x}..{start+length:#x}) {length} B: {nmatch}/{total} 32-B chunks equal after swizzle")
    for i in range(0, min(length, 5 * 1024), 32):
        if sw[i : i + 32] != gold[i : i + 32]:
            print(f"first mismatch at +{i:#x}: sw={sw[i:i+16].hex()} gold={gold[i:i+16].hex()} ours={ours[i:i+16].hex()}")
            break
    else:
        print("first 5 KiB fully equal after the swizzle")


if __name__ == "__main__":
    main()
