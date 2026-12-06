#!/usr/bin/env python3
# scripts/ds44-dpu-record-diff.py — MILE-44 instrument: record-level diff of
# task.dpu.invariant.0.0 / task.dpu.variant.0.0 between our blob and the
# golden. The sections are SIZE-EXACT since mile-43 (the BatchMatMulToMatMul
# unroll fired); the CONTENT deltas are the unrolled tasks' address words.
# Splits each section into 352-B invariant / 224-B variant records, prints
# per-record divergent fields decoded per the VpuDPUInvariant/VpuDPUVariant
# register map (workload_dpu.rs, vpu_nnrt_api_40xx.h).
#
# Usage: ds44-dpu-record-diff.py <ours.blob> <golden.blob> [--max N] [--inv-fields]
import struct, sys

INV_FIELDS = [
    (0, "cmx_slice0_low_addr"), (4, "cmx_slice1_low_addr"), (8, "cmx_slice2_low_addr"),
    (12, "cmx_slice3_low_addr"), (16, "cmx_slice_size"), (20, "se_addr"),
    (24, "sparsity_addr"), (28, "se_size"), (32, "z_config"), (36, "kernel_pad_cfg"),
    (40, "tensor_size0"), (44, "tensor_size1"), (48, "tensor_start"), (52, "tensor_mode"),
    (56, "elops_sparsity_addr"), (60, "elops_se_addr"), (64, "elops_wload"),
    (68, "act_offset[0]"), (72, "act_offset[1]"), (76, "act_offset[2]"), (80, "act_offset[3]"),
    (84, "base_offset_a"), (88, "base_offset_b"), (92, "wt_offset"), (96, "odu_cfg"),
    (100, "odu_be_size"), (104, "odu_be_cnt"), (108, "odu_se_size"), (112, "te_dim0"),
    (116, "te_dim1"), (120, "pt_base"), (124, "sp_base"), (128, "mpe_cfg"),
    (132, "mpe_bus_data_sel"), (136, "elop_scale"), (140, "ppe_cfg"), (144, "ppe_bias"),
    (148, "ppe_scale"), (152, "ppe_scale_ctrl"), (156, "ppe_prelu"), (160, "ppe_scale_hclamp"),
    (164, "ppe_scale_lclamp"), (168, "ppe_misc"), (172, "ppe_fp_bias"), (176, "ppe_fp_scale"),
    (180, "ppe_fp_prelu"), (184, "ppe_fp_cfg"), (188, "odu_ac_base"), (192, "hwp_ctrl"),
    (196, "hwp_cmx_mem_addr"), (200, "odu_cast[0]"), (204, "odu_cast[1]"), (208, "odu_cast[2]"),
    (212, "tensor2_start"), (216, "ppe_lut_ptr"), (220, "ppe_lut_ptr2"), (224, "nvar_tag"),
    (228, "pallet[0]"), (232, "pallet[1]"), (236, "pallet[2]"), (240, "pallet[3]"),
    (244, "pallet[4]"), (248, "pallet[5]"), (252, "pallet[6]"), (256, "pallet[7]"),
    (260, "se_addr1"), (264, "sparsity_addr1"), (268, "se_addr2"), (272, "sparsity_addr2"),
    (276, "se_addr3"), (280, "sparsity_addr3"), (284, "se_sp_size1"), (288, "se_sp_size2"),
    (292, "barriers.wait_mask_hi"), (296, "barriers.wait_mask_lo"),
    (300, "barriers.post_mask_hi"), (304, "barriers.post_mask_lo"),
    (308, "barriers.deprecated_pad"),
    (312, "sched.start_after"), (316, "sched.clean_after"),
    (320, "deprecated0_lo"), (324, "deprecated0_hi"),
    (328, "variant_count_u16+cluster"), (332, "tail"),
    (336, "tail2"), (340, "tail3"), (344, "tail4"), (348, "tail5"),
]

VAR_FIELDS = [
    (0, "invar_ptr|var_tag"), (4, "workload_size0"), (8, "workload_size1"),
    (12, "workload_start0"), (16, "workload_start1"), (20, "offset_addr"),
    (24, "hwp_wload_id"), (28, "var_cfg"), (32, "cbarrier_lo"), (40, "cbarrier_hi"),
    (48, "pbarrier_lo"), (56, "pbarrier_hi"), (64, "halo_region[0..96]"),
    (160, "dpu_cfg"), (164, "te_beg0"), (168, "te_beg1"), (172, "te_end0"),
    (176, "te_end1"), (180, "weight_size"), (184, "weight_num"), (188, "weight_start"),
    (192, "invariant_"), (200, "invariant_index"), (204, "deprecated"),
]


def sections(path):
    with open(path, "rb") as f:
        data = f.read()
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, ty, flags, addr, offset, size = struct.unpack_from("<IIQQQQ", data, off)
        shdrs.append((name, ty, offset, size))
    # section name string table
    _, _, stro, strs = shdrs[e_shstrndx]
    out = {}
    for name_off, ty, offset, size in shdrs:
        end = data.index(b"\0", stro + name_off)
        name = data[stro + name_off:end].decode()
        out[name] = (offset, size)
    return out


def u32(rec, off):
    return struct.unpack_from("<I", rec, off)[0]


def main():
    ours, gold = sys.argv[1], sys.argv[2]
    maxrec = 40
    if "--max" in sys.argv:
        maxrec = int(sys.argv[sys.argv.index("--max") + 1])
    so, sg = sections(ours), sections(gold)
    for sec, recsz, fields in [
        ("task.dpu.invariant.0.0", 352, INV_FIELDS),
        ("task.dpu.variant.0.0", 224, VAR_FIELDS),
    ]:
        oo, osz = so[sec]
        go, gsz = sg[sec]
        with open(ours, "rb") as f:
            f.seek(oo)
            a = f.read(osz)
        with open(gold, "rb") as f:
            f.seek(go)
            b = f.read(gsz)
        n = min(len(a), len(b)) // recsz
        diffs = 0
        print(f"== {sec}: {len(a)//recsz} vs {len(b)//recsz} records")
        for i in range(n):
            ra, rb = a[i*recsz:(i+1)*recsz], b[i*recsz:(i+1)*recsz]
            if ra == rb:
                continue
            diffs += 1
            if diffs > maxrec:
                continue
            fields_diff = []
            for off, name in fields:
                if off + 4 <= recsz:
                    va, vb = u32(ra, off), u32(rb, off)
                    if ra[off:off+4] != rb[off:off+4]:
                        fields_diff.append(f"{name}@{off}: {va:#x} vs {vb:#x}")
            # also catch any byte diff outside named fields
            bytes_diff = sorted({j for j in range(recsz) if ra[j] != rb[j]})
            print(f"  rec {i}: {'; '.join(fields_diff) if fields_diff else '(unnamed bytes)'}")
            if not fields_diff:
                print(f"    bytes: {bytes_diff}")
        print(f"  -> {diffs} of {n} records differ")


if __name__ == "__main__":
    main()
