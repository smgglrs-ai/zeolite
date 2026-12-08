#!/usr/bin/env python3
"""scripts/ds47-barrier-record-diff.py — MILE-47 instrument (2): the
record-level diff of program.managedBarrier between our blob and the
golden (24-B VpuTaskBarrierMap records: next_same, producers, consumers,
real_id, work_item_idx, enqueue_count — wlm_sections.rs
barrier_map_entry / the j.50 record-15 wiring class).

Usage: ds47-barrier-record-diff.py <ours.blob> <golden.blob> [--max N]
"""
import struct
import sys

FIELDS = [
    (0, 4, "next_same"),
    (4, 2, "producers"),
    (6, 2, "consumers"),
    (8, 1, "real_id"),
    (9, 1, "(pad/hi)"),
    (12, 4, "work_item_idx"),
    (16, 4, "enqueue_count"),
    (20, 4, "(tail)"),
]


def records(blob):
    # locate program.managedBarrier via the section table: fall back to
    # the known offset scan (the ELF header walk)
    import struct as s
    e_shoff = s.unpack_from("<Q", blob, 0x28)[0]
    e_shentsize = s.unpack_from("<H", blob, 0x3A)[0]
    e_shnum = s.unpack_from("<H", blob, 0x3C)[0]
    e_shstrndx = s.unpack_from("<H", blob, 0x3E)[0]

    def sh(i):
        base = e_shoff + i * e_shentsize
        (name_off, typ, flags, addr, off, size, link, info, align,
         entsize) = s.unpack_from("<IIQQQQIIQQ", blob, base)
        return name_off, typ, off, size

    strtab_off = sh(e_shstrndx)[2]

    def name(i):
        no = sh(i)[0]
        end = blob.index(b"\0", strtab_off + no)
        return blob[strtab_off + no:end].decode()

    for i in range(e_shnum):
        if name(i) == "program.managedBarrier":
            _, _, off, size = sh(i)
            data = blob[off:off + size]
            return [data[r * 24:(r + 1) * 24] for r in range(size // 24)]
    raise SystemExit("program.managedBarrier not found")


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    maxn = 20
    if "--max" in sys.argv:
        maxn = int(sys.argv[sys.argv.index("--max") + 1])
    A = records(open(a_path, "rb").read())
    B = records(open(b_path, "rb").read())
    print(f"ours {len(A)} records, golden {len(B)} records")
    n = min(len(A), len(B))
    mm = []
    for i in range(n):
        if A[i] != B[i]:
            mm.append(i)
    print(f"differing records: {len(mm)} of {n} (first: {mm[:10]})")
    shown = 0
    for i in mm:
        if shown >= maxn:
            break
        fields = []
        for off, sz, nm in FIELDS:
            av = A[i][off:off + sz]
            bv = B[i][off:off + sz]
            if av != bv:
                fields.append(f"{nm}: {av.hex()} vs {bv.hex()}")
        print(f"  rec {i}: " + "; ".join(fields))
        shown += 1
    # the census: which fields differ how often
    from collections import Counter
    c = Counter()
    for i in mm:
        for off, sz, nm in FIELDS:
            if A[i][off:off + sz] != B[i][off:off + sz]:
                c[nm] += 1
    print("per-field census:", dict(c))
    # the real_id HISTOGRAMS (the pid assignment divergence shape)
    ra = Counter(A[i][8] for i in range(n))
    rb = Counter(B[i][8] for i in range(n))
    pid_diff = [p for p in set(ra) | set(rb) if ra.get(p, 0) != rb.get(p, 0)]
    print(f"distinct real_id ours {len(ra)} vs golden {len(rb)}; "
          f"pids with differing counts: {len(pid_diff)}")
    for p in sorted(pid_diff)[:12]:
        print(f"  pid {p}: ours {ra.get(p,0)} golden {rb.get(p,0)}")


if __name__ == "__main__":
    main()
