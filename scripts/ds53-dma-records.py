#!/usr/bin/env python3
"""ds53 DMA-record sequence compare: task.dma.0.{0,1} as 224-byte records.

Checks whether ours vs golden carry the same record MULTISET in a different
ORDER (the pair-swap signature), and finds the first reordered record.
"""
import struct
import sys
from collections import Counter

OURS = sys.argv[1]
GOLD = sys.argv[2]
REC = 224  # the DmaDescriptor record size (the +0xE0 linked-list addends)


def read_header(path):
    with open(path, "rb") as f:
        eh = f.read(64)
        (e_shoff,) = struct.unpack_from("<Q", eh, 0x28)
        (e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHH", eh, 0x3A)
        f.seek(e_shoff)
        raw = f.read(e_shentsize * e_shnum)
        f.seek(0)
        shstr_hdr = raw[e_shstrndx * e_shentsize : (e_shstrndx + 1) * e_shentsize]
        (sh_offset, sh_size) = struct.unpack_from("<QQ", shstr_hdr, 0x18)
        f.seek(sh_offset)
        shstrtab = f.read(sh_size)
        secs = {}
        for i in range(e_shnum):
            h = raw[i * e_shentsize : (i + 1) * e_shentsize]
            (name_off,) = struct.unpack_from("<I", h, 0)
            end = shstrtab.index(b"\0", name_off)
            name = shstrtab[name_off:end].decode()
            (sh_offset, sh_size) = struct.unpack_from("<QQ", h, 0x18)
            secs[name] = (sh_offset, sh_size)
        return secs


def read_section(path, offset, size):
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(size)


for name in ("task.dma.0.0", "task.dma.0.1", "program.managedBarrier"):
    so = read_header(OURS)
    sg = read_header(GOLD)
    if name not in so or name not in sg:
        print(f"!! {name} missing")
        continue
    oo, osz = so[name]
    go, gsz = sg[name]
    ob = read_section(OURS, oo, osz)
    gb = read_section(GOLD, go, gsz)
    print(f"\n=== {name}: {osz} B = {osz // REC} records x {REC} B (ours), {gsz // REC} (golden)")
    orecs = [ob[i * REC : (i + 1) * REC] for i in range(osz // REC)]
    grecs = [gb[i * REC : (i + 1) * REC] for i in range(gsz // REC)]
    co, cg = Counter(orecs), Counter(grecs)
    if co == cg:
        print("  RECORD MULTISET IDENTICAL — pure reorder")
        # first index where sequences differ
        n = min(len(orecs), len(grecs))
        div = next((i for i in range(n) if orecs[i] != grecs[i]), None)
        print(f"  first differing record index: {div}")
        # adjacent-swap decomposition
        i, swaps = 0, []
        while i < n:
            if orecs[i] != grecs[i]:
                if i + 1 < n and orecs[i] == grecs[i + 1] and orecs[i + 1] == grecs[i]:
                    swaps.append((i, i + 1))
                    i += 2
                    continue
                # try wider window: find grecs[i] in orecs[i:i+8]
                try:
                    k = orecs[i : i + 8].index(grecs[i])
                    swaps.append((i, i + k))
                    i += k + 1
                    continue
                except ValueError:
                    pass
            i += 1
        print(f"  window-reorder events: {len(swaps)}")
        for a, b in swaps[:12]:
            print(f"    records [{a}] <-> [{b}] (distance {b - a})")
    else:
        only_o = co - cg
        only_g = cg - co
        print(f"  multiset differs: ours-only {sum(only_o.values())}, golden-only {sum(only_g.values())}")
        # still find the sequence divergence
        n = min(len(orecs), len(grecs))
        div = next((i for i in range(n) if orecs[i] != grecs[i]), None)
        print(f"  first differing record index: {div}")
        # how many records are equal at the same index?
        same = sum(1 for i in range(n) if orecs[i] == grecs[i])
        print(f"  same-at-index records: {same}/{n}")
        if div is not None:
            for j in range(max(0, div - 2), min(n, div + 4)):
                # identify a record by a few fields: first 8 bytes + a hash
                h = hash(orecs[j]) & 0xFFFFFF
                g = hash(grecs[j]) & 0xFFFFFF
                mark = ">>" if orecs[j] != grecs[j] else "  "
                print(f"   {mark} [{j:>5}] ours#{h:06x} gold#{g:06x}")
        # try: multiset equal ignoring the barrier-mask words? too deep; report counts
