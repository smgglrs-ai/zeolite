#!/usr/bin/env python3
"""LFM round 29 — THE CONST-POOL CLASS CENSUS (both blobs, rela-derived).

The r28 mission named buffer.Constant +201,024 the new leading term; this
tool decomposes the pool delta into per-size-class count deltas (the exact
arithmetic: sum of class deltas == the pool byte delta) and walks the slot
streams around the first divergence. Companion to scripts/lfm-pool-slots.py
(the content-hash form): the classes here are SIZE classes — the
address-baked pointer blobs hash differently on every schedule move, but
their SIZES are the stable attribution surface.

usage: lfm-r29-pool-classes.py <ours.blob> <gold.blob>
"""
import mmap
import struct
import sys
from collections import Counter


def load(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (sh_name,) = struct.unpack_from("<I", m, off)
        sh_offset = struct.unpack_from("<Q", m, off + 0x18)[0]
        sh_size = struct.unpack_from("<Q", m, off + 0x20)[0]
        secs.append((sh_name, sh_offset, sh_size))
    strtab_off = secs[e_shstrndx][1]
    named = {}
    for i, (sh_name, sh_offset, sh_size) in enumerate(secs):
        end = m.find(b"\0", strtab_off + sh_name)
        name = m[strtab_off + sh_name:end].decode()
        named[name] = (i, sh_offset, sh_size)
    return m, named


def sym_index_for_const(m, named):
    _, off, size = named["symtab"]
    for i in range(size // 24):
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
            "<IBBHQQ", m, off + i * 24
        )
        if st_shndx == named["buffer.Constant.0.constant"][0] and st_value == 0:
            return i
    raise SystemExit("no const symbol")


def const_addends(m, named):
    sym_idx = sym_index_for_const(m, named)
    out = set()
    for rel in ("rela.task.dma.0.0.symtab", "rela.task.dma.0.1.symtab"):
        _, off, size = named[rel]
        for i in range(size // 24):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", m, off + i * 24)
            if (r_info >> 32) == sym_idx:
                out.add(r_addend)
    return sorted(out)


def slot_sizes(m, named):
    starts = const_addends(m, named)
    _, pool_off, pool_size = named["buffer.Constant.0.constant"]
    return [(s, (starts[k + 1] if k + 1 < len(starts) else pool_size) - s)
            for k, s in enumerate(starts)]


def main(ours_path, gold_path):
    mo, no = load(ours_path)
    mg, ng = load(gold_path)
    so = slot_sizes(mo, no)
    sg = slot_sizes(mg, ng)
    print(f"ours {len(so)} slots pool {no['buffer.Constant.0.constant'][2]:,}")
    print(f"gold {len(sg)} slots pool {ng['buffer.Constant.0.constant'][2]:,}")
    co = Counter(s for _, s in so)
    cg = Counter(s for _, s in sg)
    classes = sorted(set(co) | set(cg), key=lambda s: -s * abs(co[s] - cg[s]))
    total = 0
    print("\nsize-class census (size, ours x, gold x, byte delta):")
    for s in classes:
        d = co[s] - cg[s]
        if d == 0:
            continue
        b = s * d
        total += b
        print(f"  {s:>10,} B  ours {co[s]:>4}x  gold {cg[s]:>4}x  d={d:+4}  bytes {b:+,}")
    print(f"\nsum of class deltas: {total:+,} (pool delta "
          f"{no['buffer.Constant.0.constant'][2]-ng['buffer.Constant.0.constant'][2]:+,})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
