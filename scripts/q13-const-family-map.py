#!/usr/bin/env python3
"""q13-const-family-map.py — the FULL-CONTENT per-const placement map
(round 13, the ORDER pillar): for every ZEOLITE_DEBUG_CMX const-slot
manifest line (ours' slot/size/loc/attrs, in EMIT order), locate the
const's FULL bytes in the GOLDEN buffer.Constant section (64-B aligned,
window +-0x40000; probe = head 64B + a mid 64B sample, then full-size
verify), and emit the complete (ours_off -> gold_off) stream with the
delta-family segmentation and the FIRST divergence boundaries between
ours' emit order and the golden's placement order.

Resolves the r12 mapper's not-found 4031 (the 32-B-head probeWindow
misses; full-content verify distinguishes PLACEMENT shifts from real
CONTENT divergences).

usage: q13-const-family-map.py OURS.blob GOLDEN.blob <manifest-log>
"""
import mmap
import re
import struct
import sys
from collections import Counter

CHUNK = 256 * 1024 * 1024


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


PAT = re.compile(
    r"const-slot: off=(\d+) size=(\d+) (.*) head=([0-9a-f]*) attrs=\[([^\]]*)\] loc=Some\(\"([^\"]*)\"\)"
)


def main():
    ours_path, gold_path, manifest = sys.argv[1], sys.argv[2], sys.argv[3]
    ma, oa, sa = section(ours_path, "buffer.Constant.0.constant")
    mg, og, sg = section(gold_path, "buffer.Constant.0.constant")
    consts = []
    for line in open(manifest, errors="replace"):
        m = PAT.search(line)
        if m:
            consts.append(
                (
                    int(m.group(1)),
                    int(m.group(2)),
                    m.group(3),  # shape x elem
                    m.group(5),  # attrs
                    m.group(6),  # loc
                )
            )
    print(f"{len(consts)} consts in the manifest")

    rows = []  # (idx, ours_off, size, gold_off|None, loc, attrs)
    content_diff = []
    not_found = 0
    for i, (slot, size, ty, attrs, loc) in enumerate(consts):
        head = bytes(ma[oa + slot : oa + slot + 64])
        if head.strip(b"\x00") == b"":
            mid = slot + size // 2
            head = bytes(ma[oa + mid : oa + mid + 64])
            hoff = mid
        else:
            hoff = slot
        lo = max(0, hoff - 0x40000)
        hi = min(sg, hoff + 0x40000)
        found = None
        pos = mg.find(head, og + lo, og + hi)
        while pos != -1:
            g_off = pos - og
            if g_off % 64 == 0 and g_off + size <= sg:
                if bytes(ma[oa + slot : oa + slot + size]) == bytes(
                    mg[og + g_off : og + g_off + size]
                ):
                    found = g_off
                    break
            pos = mg.find(head, pos + 1, og + hi)
        if found is None:
            # second probe with the mid sample before declaring failure
            mid2 = slot + (size * 3) // 4 if size > 512 else slot + 32
            pr = bytes(ma[oa + mid2 : oa + mid2 + 64])
            if pr.strip(b"\x00") != b"":
                pos = mg.find(pr, og + lo, og + hi)
                while pos != -1:
                    g_off = pos - og - (mid2 - slot)
                    if g_off % 64 == 0 and g_off >= 0 and g_off + size <= sg:
                        if bytes(ma[oa + slot : oa + slot + size]) == bytes(
                            mg[og + g_off : og + g_off + size]
                        ):
                            found = g_off
                            break
                    pos = mg.find(pr, pos + 1, og + hi)
        if found is None:
            not_found += 1
            rows.append((i, slot, size, None, loc, attrs))
            continue
        rows.append((i, slot, size, found, loc, attrs))

    print(f"located: {sum(1 for r in rows if r[3] is not None)}; not-found {not_found}")

    # family segmentation: contiguous runs (in ours' stream order) of the
    # same delta
    fam = []  # (start_idx, end_idx, delta, count)
    prev = None
    for idx, (i, slot, size, g, loc, attrs) in enumerate(rows):
        if g is None:
            d = "X"
        else:
            d = g - slot
        if fam and fam[-1][2] == d:
            fam[-1][1] = idx
            fam[-1][3] += 1
        else:
            fam.append([idx, idx, d, 1])
    print(f"{len(fam)} delta families (contiguous runs):")
    for s, e, d, c in fam[:40]:
        ds = f"{d:+#x}" if d != "X" else "X"
        print(f"  [{s:5d}..{e:5d}] {c:5d} x {ds}")

    # the boundaries: the first divergence between ours' emit order and
    # the golden's placement order
    ok = [r for r in rows if r[3] is not None]
    print("\nboundary inspection (the first divergence per family):")
    for s, e, d, c in fam[:40]:
        r0 = rows[s]
        ds = d if d != "X" else None
        print(
            f"  fam[{s}] ours {r0[1]:#x} size {r0[2]} -> gold {r0[3] if r0[3] is None else hex(r0[3])}"
            f" {r0[4][:96]}"
        )

    # inversions: pairs where ours order != golden order
    gold_sorted = sorted(ok, key=lambda r: r[3])
    inv = 0
    first_inv = []
    for a, b in zip(gold_sorted, gold_sorted[1:]):
        if b[0] != a[0] + 1:
            inv += b[0] - (a[0] + 1)
            if len(first_inv) < 6:
                first_inv.append((a, b))
    print(f"\norder inversions: {inv}")
    for a, b in first_inv:
        print(
            f"  ours#{a[0]} {a[1]:#x}->gold {a[3]:#x} {a[4][:60]}"
            f"  ...then ours#{b[0]} {b[1]:#x}->gold {b[3]:#x} {b[4][:60]}"
        )

    # full stream dump for further analysis
    dump = manifest + ".q13families"
    with open(dump, "w") as f:
        for i, slot, size, g, loc, attrs in rows:
            f.write(
                f"{i}\t{slot:#x}\t{size}\t"
                + (f"{g:#x}" if g is not None else "X")
                + f"\t{attrs}\t{loc}\n"
            )
    print(f"full stream -> {dump}")


if __name__ == "__main__":
    main()
