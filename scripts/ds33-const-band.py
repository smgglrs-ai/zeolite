#!/usr/bin/env python3
"""ds33-const-band.py — decompose the buffer.Constant.0.constant
divergence between our LLM blob and the golden (the weights-table
band, +1,207,808 B).

Reads both ELF blobs (mmap, read-only), locates the constant section
via the section headers, and characterizes the divergence:
  - the common prefix / suffix lengths,
  - the divergence runs (offset, length) in both,
  - whether the delta is an INSERTION (ours has extra content the
    golden lacks at aligned boundaries) or a content rewrite.

Run via mem-gate (the blobs are 1.5 GB each; mmap keeps RSS small).
"""
import mmap
import struct
import sys


def sections(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert m[:4] == b"\x7fELF" and m[4] == 2, "64-bit LE ELF expected"
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    out = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", m, off)[0]
        sh_type = struct.unpack_from("<I", m, off + 4)[0]
        sh_offset = struct.unpack_from("<Q", m, off + 0x18)[0]
        sh_size = struct.unpack_from("<Q", m, off + 0x20)[0]
        # the name: read from the section-header string table
        out[i] = (sh_name, sh_type, sh_offset, sh_size)
    # section 0's sh_offset points at the shstrtab in this format? no —
    # resolve names via e_shstrndx
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    strtab_off = out[e_shstrndx][2]
    strtab_size = out[e_shstrndx][3]
    names = {}
    for i, (sh_name, sh_type, sh_offset, sh_size) in out.items():
        end = m.find(b"\0", strtab_off + sh_name)
        name = m[strtab_off + sh_name:end].decode()
        names[name] = (sh_offset, sh_size)
    return m, names


def main(a_path: str, b_path: str) -> None:
    ma, na = sections(a_path)
    mb, nb = sections(b_path)
    name = "buffer.Constant.0.constant"
    (oa, sa) = na[name]
    (ob, sb) = nb[name]
    print(f"{name}: ours {sa} B @ {oa}, golden {sb} B @ {ob}, delta {sa - sb:+d}")

    # common prefix / suffix
    n = min(sa, sb)
    prefix = 0
    CHUNK = 1 << 20
    while prefix < n and ma[oa + prefix] == mb[ob + prefix]:
        prefix += 1
    # byte-by-byte refine
    while prefix > 0 and ma[oa + prefix - 1] != mb[ob + prefix - 1]:
        prefix -= 1
    suffix = 0
    while suffix < n - prefix and ma[oa + sa - 1 - suffix] == mb[ob + sb - 1 - suffix]:
        suffix += 1
    print(f"common prefix {prefix} B, common suffix {suffix} B")
    print(
        f"divergent window: ours [{prefix}, {sa - suffix}) = {sa - suffix - prefix} B; "
        f"golden [{prefix}, {sb - suffix}) = {sb - suffix - prefix} B"
    )

    # the divergence runs inside the window (aligned-granularity blocks)
    # — coarse 4 KB block fingerprint comparison to see structure
    BLOCK = 4096
    a_win = ma[oa + prefix:oa + sa - suffix]
    b_win = mb[ob + prefix:ob + sb - suffix]
    runs = []
    cur = None
    for i in range(0, max(len(a_win), len(b_win)), BLOCK):
        ab = a_win[i:i + BLOCK]
        bb = b_win[i:i + BLOCK]
        same = ab == bb
        if cur is None or cur[0] != same:
            if cur:
                runs.append(cur)
            cur = [same, i, i + BLOCK]
        else:
            cur[2] = i + BLOCK
    if cur:
        runs.append(cur)
    print(f"4KB-block equality runs in the window: {len(runs)}")
    for same, s, e in runs[:40]:
        print(f"  {'SAME' if same else 'DIFF'}  ours@{prefix + s}-{prefix + e} ({e - s} B)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
