#!/usr/bin/env python3
"""q11-const-placement-map.py — reconstruct the GOLDEN's per-const
placement (round 11): for every ZEOLITE_DEBUG_CMX const-slot manifest
line (ours' slot/size), locate the const's bytes in the GOLDEN blob
(probe = the const's first 32 B from OURS; fallback = a mid-const
probe), restricted to a search window, and emit the (ours_off ->
golden_off) placement map + the delta histogram + the ORDER
inversions. Streaming mmap, heavy-run 4G.

usage: q11-const-placement-map.py OURS.blob GOLDEN.blob <manifest-log>
"""
import mmap
import re
import struct
import sys
from collections import Counter

CHUNK = 512 * 1024 * 1024


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append(
            (
                struct.unpack_from("<I", m, off)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if m[b:e].decode() == name:
            return m, off, size
    raise SystemExit(f"no section {name}")


def main():
    ours_path, gold_path, manifest = sys.argv[1], sys.argv[2], sys.argv[3]
    ma, oa, sa = section(ours_path, "buffer.Constant.0.constant")
    mg, og, sg = section(gold_path, "buffer.Constant.0.constant")
    pat = re.compile(
        r"const-slot: off=(\d+) size=(\d+) .*?loc=Some\(\"([^\"]*)\"\)"
    )
    consts = []
    for line in open(manifest, errors="replace"):
        m = pat.search(line)
        if m:
            consts.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    print(f"{len(consts)} consts in the manifest")
    deltas = Counter()
    rows = []
    ambiguous = 0
    not_found = 0
    for slot, size, loc in consts:
        if size < 32:
            probe_off = slot
            probe = bytes(ma[oa + slot : oa + slot + min(size, 32)])
        else:
            probe_off = slot
            probe = bytes(ma[oa + slot : oa + slot + 32])
            if probe.strip(b"\x00") == b"":
                probe_off = slot + size // 2
                probe = bytes(ma[oa + probe_off : oa + probe_off + 32])
        if probe.strip(b"\x00") == b"" or len(probe) < 32:
            ambiguous += 1
            rows.append((slot, size, loc, None, "zero/short"))
            continue
        lo = max(0, probe_off - 0x40000)
        hi = min(sg, probe_off + 0x40000)
        pos = mg.find(probe, og + lo, og + hi)
        # accept only a hit at a 64-B boundary (the section packs 64-aligned)
        hit = None
        while pos != -1:
            g_off = pos - og
            if g_off % 64 == 0:
                hit = g_off
                break
            pos = mg.find(probe, pos + 1, og + hi)
        if hit is None:
            # also try exact-slot
            if bytes(mg[og + slot : og + slot + 32]) == probe and slot + 32 <= sg:
                hit = slot
        if hit is None:
            not_found += 1
            rows.append((slot, size, loc, None, "not-found"))
            continue
        rows.append((slot, size, loc, hit, "ok"))
        deltas[hit - slot] += 1
    print(f"located: {sum(1 for r in rows if r[3] is not None)}; not-found {not_found}; zero/short {ambiguous}")
    print("delta histogram (top 16):")
    for d, c in deltas.most_common(16):
        print(f"  delta {d:+#x} ({d}): {c} consts")
    # the first order inversion + timeline around the first shift
    okrows = [r for r in rows if r[3] is not None and r[4] == "ok"]
    okrows.sort()
    print("\nfirst 10 consts with nonzero delta:")
    n = 0
    for slot, size, loc, hit, st in okrows:
        if hit != slot:
            print(f"  ours {slot:#x} ({size} B) -> gold {hit:#x} delta {hit-slot:+#x}  {loc[:100]}")
            n += 1
            if n >= 10:
                break
    inv = 0
    prev_g = -1
    first_inv = None
    for slot, size, loc, hit, st in okrows:
        if hit < prev_g:
            inv += 1
            if first_inv is None:
                first_inv = (slot, size, loc, hit)
        prev_g = hit
    print(f"\norder inversions: {inv}; first at ours {first_inv[0]:#x} -> gold {first_inv[3]:#x} {first_inv[2][:100] if first_inv else ''}")


if __name__ == "__main__":
    main()
