#!/usr/bin/env python3
"""q16-word0-delta.py OURS.blob GOLDEN.blob OURS-CMX-log — the
per-position word0 delta census at the r16 state: for every down part
(layer, k), ours-vs-golden matched/rotated/reversed classification.
Streams the same const-slot manifest as q14-down-addr-map.py.
"""
import mmap
import re
import struct
import sys
from collections import Counter

PAT = re.compile(
    r"const-slot: off=(\d+) size=(\d+) (.*) head=([0-9a-f]*) attrs=\[([^\]]*)\] loc=Some\(\"([^\"]*)\"\)"
)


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
        hdrs.append((struct.unpack_from("<I", m, off)[0],
                     struct.unpack_from("<Q", m, off + 0x18)[0],
                     struct.unpack_from("<Q", m, off + 0x20)[0]))
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if m[b:e].decode() == name:
            return m, off, size
    raise SystemExit(f"no section {name}")



def main(ours_path, gold_path, manifest):
    ma, oa, _ = section(ours_path, "buffer.Constant.0.constant")
    mg, og, _ = section(gold_path, "buffer.Constant.0.constant")
    parts = []
    for line in open(manifest, errors="replace"):
        m = PAT.search(line)
        if not m:
            continue
        loc = m.group(6)
        if "mlp.down_proj" not in loc or "as_convolution_fused_constant" not in loc:
            continue
        mm = re.search(r"layers\.(\d+)\..*MatMulmatmul_(\d+)\.", loc)
        parts.append((int(mm.group(1)), int(mm.group(2)), int(m.group(1))))
    parts.sort()
    ours = {}
    gold = {}
    for L, k, off in parts:
        ours[(L, k)] = struct.unpack_from("<I", ma, oa + off)[0] & 0x0FFFFFFF
        gold[(L, k)] = struct.unpack_from("<I", mg, og + off)[0] & 0x0FFFFFFF
    total = len(parts)
    stats = Counter()
    mism = []
    for L, k, off in parts:
        o, g = ours[(L, k)], gold[(L, k)]
        if o == g:
            stats["match"] += 1
        else:
            stats["differ"] += 1
            mism.append((L, k, o, g))
    print(f"total parts {total}: match {stats['match']} differ {stats['differ']}")
    # per-position classification of the differing (k) values
    ks = Counter(k for (_L, k, _o, _g) in mism)
    print("differing k positions (top):", sorted(ks.items())[:20])
    # the differing classes
    classes = Counter((o, g) for (_L, _k, o, g) in mism)
    print("ours->gold base classes (top 12):", classes.most_common(12))
    # is ours[k] == gold[(k+d) % 70] for some d? test the rotations
    for L in (0,):
        seq_o = [ours[(L, k)] for k in range(70)]
        seq_g = [gold[(L, k)] for k in range(70)]
        for d in range(70):
            r = sum(1 for k in range(70) if seq_o[k] == seq_g[(k + d) % 70])
            if r > 55:
                print(f"layer {L}: ours == gold rotated by {d} on {r}/70 positions")
        r = sum(1 for k in range(70) if seq_o[k] == seq_g[69 - k])
        print(f"layer {L}: reverse match {r}/70")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
