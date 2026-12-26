#!/usr/bin/env python3
"""LFM round 36 — THE DPU RESIDUE CENSUS (the two remaining DIFF sections).

task.dpu.invariant.0.0 / task.dpu.variant.0.0 are size-equal with a
handful of diverging bytes after the r36 fixes. This instrument decodes
every diverging record against the VpuDPUInvariant (352 B) /
VpuDPUVariant (224 B) record models (workload_dpu.rs), names the field
groups, and — given our BT99 dump — joins the record index to the DPU
task's loc (the NCEClusterTask-bearing VPURT.Task in task-list order).

The r36 residue decomposes to the marshalling-order/form class:
  - the `to_maxpool` conv-state READ tasks (2 per conv layer, 10
    layers): odu_cfg's configurePermuteMode (bits 27-29) — ours
    NCHW (5) vs the gold NWCH (2), one byte at invariant +99;
  - the layer-14 SDPA task: the tensor/workload geometry carrying the
    [1,32,4,288] (ours) vs [1,1152,32,1] (gold) shape-form pair (the
    r32-named residual form class), same 73,728 B.

usage: lfm-r36-dpu-residue.py <ours.blob> <gold.blob> [our-bt99-dump]
"""
import mmap
import struct
import sys

INV_FIELDS = {  # VpuDPUInvariantRegisters offsets (workload_dpu.rs:109)
    40: "tensor_size0 (x:14|y:14)", 44: "tensor_size1 (z:14|npo2_se_size:9)",
    96: "odu_cfg", 112: "te_dim0 (y:13|z:13)", 116: "te_dim1 (x:13)",
}
VAR_FIELDS = {  # VpuDPUVariantRegisters offsets (workload_dpu.rs:268)
    4: "workload_size0 (x:14|y:14)", 8: "workload_size1 (z:14|pads)",
    172: "te_end0 (y:13|z:13)", 174: "te_end1 (x:13)", 176: "weight_size",
    184: "weight_num",
}


def sections(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    es = struct.unpack_from("<H", m, 0x3A)[0]
    n = struct.unpack_from("<H", m, 0x3C)[0]
    sx = struct.unpack_from("<H", m, 0x3E)[0]
    shstr = struct.unpack_from("<Q", m, e_shoff + sx * es + 0x18)[0]
    out = {}
    for i in range(n):
        off = e_shoff + i * es
        no, = struct.unpack_from("<I", m, off)
        end = m.find(b"\0", shstr + no)
        out[m[shstr + no:end].decode()] = (
            struct.unpack_from("<Q", m, off + 0x18)[0],
            struct.unpack_from("<Q", m, off + 0x20)[0],
        )
    return m, out


def dpu_locs(bt99_path):
    """The DPU task locs in task-list order (the invariant index join)."""
    if not bt99_path:
        return []
    locs = []
    cur = None
    for line in open(bt99_path, errors="replace"):
        if line.startswith("VPURT.Task loc="):
            cur = line.split("loc=[")[1].split("]")[0]
        elif line.startswith("  VPUIP.NCEClusterTask "):
            locs.append(cur)
    return locs


def main():
    ours, gold = sys.argv[1], sys.argv[2]
    bt99 = sys.argv[3] if len(sys.argv) > 3 else None
    mo, so = sections(ours)
    mg, sg = sections(gold)
    locs = dpu_locs(bt99)
    for name, rec_size, fields in (
        ("task.dpu.invariant.0.0", 352, INV_FIELDS),
        ("task.dpu.variant.0.0", 224, VAR_FIELDS),
    ):
        po, sz = so[name]
        pg, _ = sg[name]
        a = mo[po:po + sz]
        b = mg[pg:pg + sz]
        diffs = sorted(set(i // rec_size for i in range(sz) if a[i] != b[i]))
        print(f"== {name}: {len(diffs)} diverging records of {sz // rec_size}")
        for r in diffs:
            ra = a[r * rec_size:(r + 1) * rec_size]
            rb = b[r * rec_size:(r + 1) * rec_size]
            offs = sorted(set(i % rec_size for i in
                              range(r * rec_size, (r + 1) * rec_size)
                              if a[i] != b[i]))
            groups = []
            for f in offs:
                if groups and f == groups[-1][-1] + 1:
                    groups[-1].append(f)
                else:
                    groups.append([f])
            loc = locs[r] if r < len(locs) else "?"
            print(f"   rec {r:>5}: {loc[:100]}")
            for g in groups:
                f0, f1 = g[0], g[-1] + 1
                va = int.from_bytes(ra[f0:f1], "little")
                vb = int.from_bytes(rb[f0:f1], "little")
                fname = fields.get(f0, f"+{f0}")
                # the odu_cfg perm decode (bits 27-29)
                extra = ""
                if f0 <= 99 < f1 and f1 - f0 == 4:
                    perms = {0: "ZXY", 1: "NWHC", 2: "NWCH", 3: "NCWH",
                             4: "NHCW", 5: "NCHW"}
                    pa = perms[(va >> 27) & 7]
                    pb = perms[(vb >> 27) & 7]
                    extra = f"  perm: ours={pa} gold={pb}"
                print(f"      +{f0:>3} {fname:<34}: ours={va:>12,} "
                      f"gold={vb:>12,} delta={va - vb:>+11,}{extra}")
        print()


if __name__ == "__main__":
    main()
