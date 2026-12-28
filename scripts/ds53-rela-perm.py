#!/usr/bin/env python3
"""ds53 rela-addend permutation compare: ours vs golden blob.

Extracts the (r_offset, r_info, r_addend) sequences of the differing RELA
sections and finds the first index where the two sequences diverge, then
checks whether a small number of ADJACENT SWAPS turns ours into the
golden's (the pair-swap signature the ledger names).
"""
import struct
import sys
from collections import Counter

OURS = sys.argv[1] if len(sys.argv) > 1 else None
GOLD = sys.argv[2] if len(sys.argv) > 2 else None

SECTIONS = [
    "rela.task.dma.0.0.symtab",
    "rela.task.dma.0.1.symtab",
    "rela.program.workItem.symtab",
    "program.managedBarrier",
    "task.dma.0.0",
    "task.dma.0.1",
]


def read_header(path):
    with open(path, "rb") as f:
        eh = f.read(64)
        assert eh[:4] == b"\x7fELF", "not ELF"
        assert eh[4] == 2 and eh[5] == 1, "not 64-bit LE"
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
            (sh_type,) = struct.unpack_from("<I", h, 4)
            (sh_offset, sh_size) = struct.unpack_from("<QQ", h, 0x18)
            secs[name] = (sh_type, sh_offset, sh_size)
        return secs


def read_section(path, offset, size):
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def rela_entries(buf):
    out = []
    for i in range(len(buf) // 24):
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", buf, i * 24)
        out.append((r_offset, r_info, r_addend))
    return out


ours_secs = read_header(OURS)
gold_secs = read_header(GOLD)

for name in SECTIONS:
    if name not in ours_secs or name not in gold_secs:
        print(f"!! section {name} missing")
        continue
    ot, oo, osz = ours_secs[name]
    gt, go, gsz = gold_secs[name]
    ob = read_section(OURS, oo, osz)
    gb = read_section(GOLD, go, gsz)
    if ob == gb:
        print(f"{name}: IDENTICAL ({osz} bytes)")
        continue
    print(f"\n=== {name}: ours {osz} B, golden {gsz} B")
    if name.startswith("rela."):
        oe = rela_entries(ob)
        ge = rela_entries(gb)
        print(f"  entries: ours {len(oe)}, golden {len(ge)}")
        # multiset equality check
        if Counter(oe) == Counter(ge):
            print("  MULTISET IDENTICAL — a pure permutation")
        else:
            co, cg = Counter(oe), Counter(ge)
            only_ours = co - cg
            only_gold = cg - co
            print(f"  multiset differs: {sum(only_ours.values())} ours-only, "
                  f"{sum(only_gold.values())} golden-only")
            for k, v in list(only_ours.items())[:6]:
                print(f"    ours-only {v}x off={k[0]:#x} info={k[1]:#x} add={k[2]:#x}")
            for k, v in list(only_gold.items())[:6]:
                print(f"    gold-only {v}x off={k[0]:#x} info={k[1]:#x} add={k[2]:#x}")
        # first divergence
        n = min(len(oe), len(ge))
        divs = [i for i in range(n) if oe[i] != ge[i]]
        print(f"  first divergence at entry {divs[0] if divs else 'none'} "
              f"of {n}; total differing indices: {len(divs)}")
        if divs:
            i = divs[0]
            print(f"  ours [{i}]:   off={oe[i][0]:#x} info={oe[i][1]:#x} add={oe[i][2]:#x}")
            print(f"  gold [{i}]:   off={ge[i][0]:#x} info={ge[i][1]:#x} add={ge[i][2]:#x}")
            # adjacent-swap signature: how many of the differing indices are
            # explained by oe[i+1] == ge[i] and oe[i] == ge[i+1]?
            swaps = 0
            i = 0
            while i < n:
                if oe[i] != ge[i]:
                    if i + 1 < n and oe[i] == ge[i + 1] and oe[i + 1] == ge[i]:
                        swaps += 1
                        i += 2
                        continue
                i += 1
            print(f"  adjacent pair-swaps explain {swaps} of the divergence")
            # window print around the first divergence
            lo = max(0, divs[0] - 3)
            for j in range(lo, min(n, divs[0] + 6)):
                mark = ">>" if oe[j] != ge[j] else "  "
                print(f"   {mark} [{j:>6}] ours off={oe[j][0]:#010x} add={oe[j][2]:>#12x}   "
                      f"gold off={ge[j][0]:#010x} add={ge[j][2]:>#12x}")
    else:
        # raw payload: find first + count differing bytes
        first = next((i for i in range(min(osz, gsz)) if ob[i] != gb[i]), None)
        nd = sum(1 for a, b in zip(ob, gb) if a != b)
        print(f"  first byte divergence at +{first}, differing bytes {nd}/{min(osz,gsz)}")
