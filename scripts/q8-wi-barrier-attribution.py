#!/usr/bin/env python3
"""q8-wi-barrier-attribution.py — WHERE do the 166 missing workItem
records sit (round-8 workItem root): cross-index program.managedBarrier
(work_item_idx / enqueue_count per barrier, ds47's layout) with
program.workItem (the 64-B VpuWorkItem records, type 0=DPU 1=DMA 2=SHV)
on BOTH blobs; for every barrier whose enqueue_count differs, print the
(type-sequence) each side enqueues there.

usage: q8-wi-barrier-attribution.py OURS.blob GOLDEN.blob [--max N]
"""
import mmap
import struct
import sys


def sections(path):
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
                struct.unpack_from("<I", m, off + 4)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    strtab_off = hdrs[e_shstrndx][2]
    strtab_size = hdrs[e_shstrndx][3]
    out = {}
    for sh_name, sh_type, sh_offset, sh_size in hdrs:
        base = strtab_off + sh_name
        end = m.find(b"\x00", base, strtab_off + strtab_size)
        out[m[base:end].decode()] = (sh_offset, sh_size)
    return m, out


def managed(m, sec):
    off, size = sec
    n = size // 24
    out = []
    for i in range(n):
        base = off + i * 24
        rec = m[base : base + 24]
        wi_idx, enq_count = struct.unpack_from("<II", rec, 12)
        nxt = struct.unpack_from("<I", rec, 0)[0]
        prod, cons = struct.unpack_from("<HH", rec, 4)
        rid = rec[8]
        out.append((nxt, prod, cons, rid, wi_idx, enq_count))
    return out


def wis(m, sec):
    off, size = sec
    n = size // 64
    out = []
    for i in range(n):
        base = off + i * 64
        ptr = struct.unpack_from("<Q", m, base)[0]
        type_, unit, sub_unit, _pad = struct.unpack_from("<BBBB", m, base + 8)
        nwi = struct.unpack_from("<I", m, base + 12)[0]
        out.append((type_, unit, sub_unit, nwi, ptr))
    return out


def seq_str(items):
    tmap = {0: "DPU", 1: "DMA", 2: "SHV"}
    return ",".join(f"{tmap.get(t, t)}{'/' + str(s) if s else ''}" for t, _, s, _, _ in items)


def main():
    ours, gold = sys.argv[1], sys.argv[2]
    nmax = 40
    if "--max" in sys.argv:
        nmax = int(sys.argv[sys.argv.index("--max") + 1])
    mo, so = sections(ours)
    mg, sg = sections(gold)
    mb_o = managed(mo, so["program.managedBarrier"])
    mb_g = managed(mg, sg["program.managedBarrier"])
    wi_o = wis(mo, so["program.workItem"])
    wi_g = wis(mg, sg["program.workItem"])
    print(f"ours: {len(mb_o)} barriers / {len(wi_o)} wis; golden: {len(mb_g)} barriers / {len(wi_g)} wis")

    shown = 0
    short_by_type = {0: 0, 1: 0, 2: 0}
    for i in range(min(len(mb_o), len(mb_g))):
        _, _, _, _, wi_idx_o, enq_o = mb_o[i]
        _, _, _, _, wi_idx_g, enq_g = mb_g[i]
        if enq_o == enq_g:
            continue
        o_items = wi_o[wi_idx_o : wi_idx_o + enq_o]
        g_items = wi_g[wi_idx_g : wi_idx_g + enq_g]
        # the type multiset delta at this barrier
        from collections import Counter

        co = Counter((t, s) for t, _, s, _, _ in o_items)
        cg = Counter((t, s) for t, _, s, _, _ in g_items)
        d = cg - co
        for (t, s), k in d.items():
            short_by_type[t] += k
        if shown < nmax:
            print(
                f"barrier {i}: ours[{wi_idx_o:+{0}d}:+{enq_o}] {seq_str(o_items)} | golden[{wi_idx_g}:+{enq_g}] {seq_str(g_items)} | missing {dict((('DPU' if k==0 else 'DMA' if k==1 else 'SHV'), v) for (k, s), v in d.items())}"
            )
            shown += 1
    print("\nnet records the golden enqueues that ours does not, by type (all differing barriers):")
    tmap = {0: "DPU", 1: "DMA", 2: "SHV"}
    for t in short_by_type:
        print(f"  {tmap[t]}: +{short_by_type[t]}")


if __name__ == "__main__":
    main()
