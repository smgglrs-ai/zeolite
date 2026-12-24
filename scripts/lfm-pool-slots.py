#!/usr/bin/env python3
"""The const-pool slot tables of both blobs, from the DMA rela addends.

sym[2] = buffer.Constant.0. Every rela entry with r_info>>32 == 2 carries an
addend = a const-slot offset a DMA reads. Sorted unique -> the slot starts;
the bytes at each slot (until the next start) -> the slot content.

Compare: content-hash match (present both sides), ours-only, gold-only, and
the ORDER of the shared slots (the first-misplaced-const localization).
"""
import hashlib
import mmap
import struct
import sys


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
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", m, off + i * 24)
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


def slots(m, named):
    starts = const_addends(m, named)
    _, pool_off, pool_size = named["buffer.Constant.0.constant"]
    out = []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else pool_size
        assert s % 64 == 0, f"slot {s} not 64-aligned"
        content = m[pool_off + s:pool_off + end]
        out.append({
            "off": s,
            "size": end - s,
            "sha": hashlib.sha256(content).hexdigest()[:16],
            "head": content[:24].hex(),
            "allzero": content.count(b"\x00") == len(content),
        })
    return out


def main(ours_path, gold_path):
    mo, no = load(ours_path)
    mg, ng = load(gold_path)
    so = slots(mo, no)
    sg = slots(mg, ng)
    print(f"ours: {len(so)} slots, {no['buffer.Constant.0.constant'][2]:,} B pool")
    print(f"gold: {len(sg)} slots, {ng['buffer.Constant.0.constant'][2]:,} B pool")

    # content-hash -> [slots]
    from collections import defaultdict
    ho, hg = defaultdict(list), defaultdict(list)
    for s in so:
        ho[s["sha"]].append(s)
    for s in sg:
        hg[s["sha"]].append(s)

    shared = set(ho) & set(hg)
    only_o = set(ho) - set(hg)
    only_g = set(hg) - set(ho)
    print(f"content classes: shared {len(shared)}, ours-only {len(only_o)}, gold-only {len(only_g)}")
    mo_ = sum(ho[h][0]["size"] * len(ho[h]) for h in only_o)
    mg_ = sum(hg[h][0]["size"] * len(hg[h]) for h in only_g)
    print(f"ours-only mass {mo_:,} B, gold-only mass {mg_:,} B, delta {mo_-mg_:+,}")

    # count multiplicity mismatches among shared
    mism = [(h, len(ho[h]), len(hg[h])) for h in shared if len(ho[h]) != len(hg[h])]
    mism.sort(key=lambda x: -ho[x[0]][0]["size"])
    print(f"shared classes with multiplicity mismatch: {len(mism)}")
    for h, o, g in mism[:10]:
        print(f"  {ho[h][0]['size']:,} B: ours {o}x, gold {g}x")

    # ours-only classes, largest first
    print("\nOURS-ONLY classes (top 12 by total mass):")
    rows = sorted(only_o, key=lambda h: -ho[h][0]["size"] * len(ho[h]))
    for h in rows[:12]:
        s = ho[h][0]
        print(f"  off={s['off']:>12,} size={s['size']:>10,} x{len(ho[h])} "
              f"allzero={s['allzero']} head={s['head'][:32]}")
    print("\nGOLD-ONLY classes (top 12 by total mass):")
    rows = sorted(only_g, key=lambda h: -hg[h][0]["size"] * len(hg[h]))
    for h in rows[:12]:
        s = hg[h][0]
        print(f"  off={s['off']:>12,} size={s['size']:>10,} x{len(hg[h])} "
              f"allzero={s['allzero']} head={s['head'][:32]}")

    # the ORDER of shared content: for the first N shared-in-both slots in
    # each pool, walk position-by-position
    print("\nFirst 24 slots side by side (off, size, shared?):")
    for k in range(24):
        a = so[k] if k < len(so) else None
        b = sg[k] if k < len(sg) else None
        sa = a["sha"][:8] if a else "-"
        sb = b["sha"][:8] if b else "-"
        mark = "  " if sa == sb else ">>"
        print(f" {mark} [{k:>3}] ours off={a['off']:>12,} sz={a['size']:>10,} {sa}   "
              f"gold off={b['off']:>12,} sz={b['size']:>10,} {sb}" if a and b else f" {mark} [{k}] short")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
