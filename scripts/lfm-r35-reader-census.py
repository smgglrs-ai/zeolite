#!/usr/bin/env python3
"""The DMA reader census (round 35): both blobs' task.dma records matched by
list position, with their FULL relocation sets.

Round 34 named the reader-assignment class: the const-pool window
[489..2535] is permuted between the sides with identical content multisets,
sharpened to an adjacent swap of two identical-record DMA twins (records
2570/2571). This instrument makes the decode reproducible:

  1. per-record relocation sets -- every rela entry of the DMA queues,
     grouped into 224-B records (compose_dma_task's model), matched by
     record position ours-vs-gold;
  2. the class table of the diverging fields (symbol x addend delta);
  3. the record bytes at the diverging positions (the byte-equality check);
  4. the twins' neighborhood dump.

The rela sections come in two families (the blob's own sh_link): the main
rela.*.symtab against the 25-symbol `symtab`, and the
rela.*.symtab.io.Network{Input,Output} against the io symtabs.
"""
import hashlib
import mmap
import struct
import sys
from collections import Counter, defaultdict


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
        sh_link = struct.unpack_from("<I", m, off + 0x28)[0]
        secs.append((sh_name, sh_offset, sh_size, sh_link))
    shstr_off = secs[e_shstrndx][1]
    named = {}
    for i, (n, o, s, l) in enumerate(secs):
        end = m.find(b"\0", shstr_off + n)
        named[m[shstr_off + n:end].decode()] = (i, o, s, l)
    # every symtab in the blob: section index -> [symbol names]
    symtabs = {}
    for name, (i, o, s, l) in named.items():
        if not name.startswith("symtab"):
            continue
        strtab_off = secs[l][1]
        names = []
        for k in range(s // 24):
            (st_name,) = struct.unpack_from("<I", m, o + k * 24)
            end = m.find(b"\0", strtab_off + st_name)
            names.append(m[strtab_off + st_name:end].decode())
        symtabs[i] = names
    return m, named, symtabs


def rela(m, named, symtabs, rel_name):
    """The rela entries with their symbol NAMES (the sh_link'd symtab)."""
    _, off, size, link = named[rel_name]
    names = symtabs[link]
    out = []
    for i in range(size // 24):
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", m, off + i * 24)
        sym = r_info >> 32
        out.append((r_offset, names[sym], r_addend))
    return out


def per_record(entries):
    d = defaultdict(list)
    for r_offset, sym, addend in entries:
        d[r_offset // 224].append((sym, r_offset % 224, addend))
    return {k: sorted(v) for k, v in d.items()}


def main():
    ours_path, gold_path = sys.argv[1], sys.argv[2]
    mo, no, sto = load(ours_path)
    mg, ng, stg = load(gold_path)

    for sec in ("task.dma.0.0", "task.dma.0.1"):
        rel = f"rela.{sec}.symtab"
        ro = per_record(rela(mo, no, sto, rel))
        rg = per_record(rela(mg, ng, stg, rel))
        n = max(max(ro), max(rg)) + 1
        nsec_o, nsec_g = no[sec][2], ng[sec][2]
        print(f"== {sec}: section ours {nsec_o:,} B / gold {nsec_g:,} B; "
              f"records ours {len(ro):,} / gold {len(rg):,}")

        # the byte equality of the whole section
        po, pg = no[sec][1], ng[sec][1]
        bytes_equal = mo[po:po + nsec_o] == mg[pg:pg + nsec_g]
        print(f"   section bytes {'IDENTICAL' if bytes_equal else 'DIFFER'}")

        divs = []
        classes = Counter()
        firsts = {}
        for k in range(n):
            a = ro.get(k, [])
            b = rg.get(k, [])
            if a == b:
                continue
            divs.append(k)
            for s, f_, ad in a:
                gb = [x for x in b if x[0] == s and x[1] == f_]
                if gb and gb[0][2] != ad:
                    key = (s, ad - gb[0][2])
                elif gb:
                    continue
                else:
                    key = (s, "OURS-ONLY")
                classes[key] += 1
                firsts.setdefault(key, k)
            for s, f_, ad in b:
                ga = [x for x in a if x[0] == s and x[1] == f_]
                if not ga:
                    key = (s, "GOLD-ONLY")
                    classes[key] += 1
                    firsts.setdefault(key, k)
        print(f"   diverging records: {len(divs):,} (first {divs[0] if divs else '-'}, "
              f"last {divs[-1] if divs else '-'})")
        print(f"   diverging-field classes (symbol, ours-gold addend delta):")
        for (s, d), c in sorted(classes.items(), key=lambda x: -x[1])[:14]:
            print(f"      {s!r:44} delta={d!r:>12} count={c:>6} first_rec={firsts[(s, d)]}")

        # the twins: dump the neighborhood of the first divergence
        if not divs:
            print("   ZERO divergences — the queue is fully identical\n")
            continue
        first = divs[0]
        lo, hi = max(0, first - 3), min(n, first + 10)
        print(f"   the first-divergence neighborhood [{lo}..{hi}):")
        for k in range(lo, hi):
            a = ro.get(k, [])
            b = rg.get(k, [])
            mark = "  " if a == b else ">>"
            ra = mo[po + k * 224:po + (k + 1) * 224]
            rb = mg[pg + k * 224:pg + (k + 1) * 224]
            eq = "byteq" if ra == rb else "BYTEDIFF"
            print(f"   {mark}[{k:>5}] {eq}")
            if a != b:
                print(f"        ours: {a}")
                print(f"        gold: {b}")
        print()


if __name__ == "__main__":
    main()
