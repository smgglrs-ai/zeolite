#!/usr/bin/env python3
"""q8-wi-census.py — the round-8 workItem attribution (the -10,624 root).

Streams BOTH blobs' `program.workItem` sections (ELF64 section table;
mmap, never slurp — the 4G cap) and censuses:
  - the (type, unit, sub_unit, next_workitem_idx) multiset per side
    (64-B VpuWorkItem records, workload.rs:173-183; type_: 0=DPU,
    1=DMA, 2=SHV), with the per-type count delta,
  - the first index where the record streams diverge, + a window.

usage: q8-wi-census.py OURS.blob GOLDEN.blob
"""
import sys
import struct
from collections import Counter
import mmap as mmap_mod
import mmap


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
        sh_name = struct.unpack_from("<I", m, off)[0]
        sh_type = struct.unpack_from("<I", m, off + 4)[0]
        sh_offset = struct.unpack_from("<Q", m, off + 0x18)[0]
        sh_size = struct.unpack_from("<Q", m, off + 0x20)[0]
        hdrs.append((sh_name, sh_type, sh_offset, sh_size))
    strtab_off = hdrs[e_shstrndx][2]
    strtab_size = hdrs[e_shstrndx][3]
    out = {}
    for i, (sh_name, sh_type, sh_offset, sh_size) in enumerate(hdrs):
        base = strtab_off + sh_name
        end = m.find(b"\x00", base, strtab_off + strtab_size)
        name = m[base:end].decode()
        out[name] = (sh_type, sh_offset, sh_size)
    return m, out


def wi_stream(m, sec):
    _, off, size = sec
    n = size // 64
    for i in range(n):
        base = off + i * 64
        ptr, type_, unit, sub_unit, _pad0, nxt = struct.unpack_from(
            "<QBBBBxxI", m, base
        )
        yield i, (type_, unit, sub_unit, nxt), ptr


def main():
    ours, gold = sys.argv[1], sys.argv[2]
    mo, so = sections(ours)
    mg, sg = sections(gold)
    o_sec, g_sec = so["program.workItem"], sg["program.workItem"]
    print(f"ours  program.workItem: {o_sec[2]} B = {o_sec[2]//64} records")
    print(f"golden program.workItem: {g_sec[2]} B = {g_sec[2]//64} records")
    print(f"delta: {(o_sec[2]-g_sec[2])//64:+d} records ({o_sec[2]-g_sec[2]:+d} B)")

    co, cg = Counter(), Counter()
    o_stream = list(wi_stream(mo, o_sec))
    g_stream = list(wi_stream(mg, g_sec))
    for _, k, _ in o_stream:
        co[k] += 1
    for _, k, _ in g_stream:
        cg[k] += 1
    keys = sorted(set(co) | set(cg))
    print("\n(type, unit, sub_unit, next_wi)   ours   golden   delta")
    for k in keys:
        d = co[k] - cg[k]
        mark = " <== " if d else ""
        print(f"{str(k):>40} {co[k]:>6} {cg[k]:>8} {d:>+6}{mark}")

    # per-type rollup
    to, tg = Counter(), Counter()
    for k in co:
        to[k[0]] += co[k]
    for k in cg:
        tg[k[0]] += cg[k]
    print("\nper-type: 0=DPU 1=DMA 2=SHV")
    for t in sorted(set(to) | set(tg)):
        print(f"  type {t}: ours {to[t]:>6} golden {tg[t]:>6} delta {to[t]-tg[t]:+d}")

    # first divergence + windows
    for i, ((_, ko, _), (_, kg, _)) in enumerate(zip(o_stream, g_stream)):
        if ko != kg:
            print(f"\nfirst record divergence at index {i}: ours {ko} golden {kg}")
            lo = max(0, i - 4)
            hi = min(len(o_stream), len(g_stream), i + 6)
            for j in range(lo, hi):
                print(
                    f"  [{j}] ours {o_stream[j][1]} ptr {o_stream[j][2]:#x} | "
                    f"golden {g_stream[j][1]} ptr {g_stream[j][2]:#x}"
                )
            break
    else:
        print("\nno divergence over the common prefix")


if __name__ == "__main__":
    main()
