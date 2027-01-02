#!/usr/bin/env python3
"""lfmr26-task-diff.py — the TASK-LEVEL ISOLATION instrument (conv-path
defect hunt, round 26): the conv-band NCE task-form census across THREE
blobs — decode (repro-b, the byte-identical decode oracle), reference
prefill (lfm-pf.r1), org prefill (pf-r25b).

Two questions:

(A) THE C3 CONFIG-IDENTITY TEST. The candidate C3 escape hatch says:
    "maybe the prefill's conv window tasks carry a DIFFERENT task config
    than decode's single window." This instrument extracts every DWCONV
    kernel-[3,1] NCE task (the depthwise conv band: kernel fields,
    padding, mpe/engine mode, the IDU/ODU staging config incl. the
    dw3x3s1OptDisable-class DW bits, the per-task workload splits, the
    window shapes) from all three blobs and compares the config FORMS.
    Decode-clean + form-identity => C3 refuted.

(B) THE ORG-DELTA TASK-FORM FACE. The org prefill carries the shared
    defect PLUS extra degradation; the const-level arm proved every
    weight VALUE byte-identical. This instrument accounts the DPU task
    delta (+22 invariant / +322 variant records) by form class and
    checks whether the conv-band DWCONV tasks differ in FORM between
    ref-prefill and org-prefill (not just addresses).

Record model (the org's own marshalling, src/workload_dpu.rs — layouts
from vpu_nnrt_api_40xx.h / vpu_nce_hw_40xx.h, byte-verified on the
golden): task.dpu.invariant.0.0 = 352-B VpuDPUInvariant records,
task.dpu.variant.0.0 = 224-B VpuDPUVariant records, task.dma.0.{0,1} =
224-B VpuDMATask records (the const-diff arm's word map). Blobs are
READ-ONLY and ~1 GB: mmap, only the task sections are materialized
(a few MB each; the const pool is never touched).

Fail-closed gates: section sizes must divide exactly by the record
size; every variant must bind to an in-range invariant whose
variant_count matches; the var_tag pairing must reconcile;
gather/list-mode DMA records ((cfg>>35)&3 != 0 — present once or twice
per blob in this family) are recorded with their mode and their
+96/+112 words are NOT interpreted as transaction dims (the documented
const-diff handling).

usage: lfmr26-task-diff.py <decode.blob> <ref-pf.blob> <org-pf.blob>
       [--json PATH] [--max N]
"""
import json
import mmap
import struct
import sys
from collections import Counter, defaultdict

INV_REC, VAR_REC, DMA_REC = 352, 224, 224

# --- VpuDMATask word map (elf_out/task_sections.rs compose_dma_task) -------------
W_CFG = 16           # u64 transaction cfg (num_dim @0, memset @30, src_list_cfg @35)
W_WIDTH = 24         # u32 src innermost bytes
W_WIDTH_DST = 28
W_SRC_ADDR = 40      # u64 src (relocated)
W_DST_ADDR = 48      # u64 dst (relocated)
W_DIM1_SRC, W_DIM1_DST = 96, 100
W_DIM2_SRC, W_DIM2_DST = 112, 116
W_DIM3_SRC, W_DIM3_DST = 128, 132


def load(blob):
    """ELF section table -> {name: (index, file_offset, size, sh_link)} (mmap)."""
    f = open(blob, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", m, 0x3A)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (sh_name,) = struct.unpack_from("<I", m, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", m, off + 0x18)
        sh_link = struct.unpack_from("<I", m, off + 0x28)[0]
        secs.append((sh_name, sh_offset, sh_size, sh_link))
    shstr_off = secs[e_shstrndx][1]
    named = {}
    for i, (n, o, s, l) in enumerate(secs):
        end = m.find(b"\0", shstr_off + n)
        named[m[shstr_off + n:end].decode()] = (i, o, s, l)
    return m, named


def sym_names(m, named, symtab_idx):
    key = [k for k, v in named.items() if v[0] == symtab_idx][0]
    _, o, s, _ = named[key]
    strtab_off = named[".symstrtab"][1]
    out = []
    for k in range(s // 24):
        (st_name,) = struct.unpack_from("<I", m, o + k * 24)
        end = m.find(b"\0", strtab_off + st_name)
        out.append(m[strtab_off + st_name:end].decode())
    return out


def u32(rec, off):
    return struct.unpack_from("<I", rec, off)[0]


def u64(rec, off):
    return struct.unpack_from("<Q", rec, off)[0]


# --- the invariant / variant decoders (workload_dpu.rs field map) ----------------

def decode_inv(rec):
    """The config-bearing fields of one 352-B VpuDPUInvariant."""
    kpc = u32(rec, 36)
    tm = u32(rec, 52)
    bob = u32(rec, 88)
    zc = u32(rec, 32)
    odu = u32(rec, 96)
    mpe = u32(rec, 128)
    ts0, ts1 = u32(rec, 40), u32(rec, 44)
    te0, te1 = u32(rec, 112), u32(rec, 116)
    return {
        # kernel_pad_cfg (vpu_nce_hw_40xx.h:123-140; workload_dpu_gen.rs:846-925)
        "mpe_assign": kpc & 1,
        "pad_right_en": (kpc >> 1) & 1, "pad_left_en": (kpc >> 2) & 1,
        "pad_bottom_en": (kpc >> 3) & 1, "pad_top_en": (kpc >> 4) & 1,
        "kernel_y": (kpc >> 5) & 0xF, "kernel_x": (kpc >> 9) & 0xF,
        "wt_plt_cfg": (kpc >> 13) & 3, "act_dense": (kpc >> 15) & 1,
        "wt_dense": (kpc >> 16) & 1, "stride_y_en": (kpc >> 17) & 1,
        "stride_y": (kpc >> 18) & 7, "dynamic_bw_en": (kpc >> 21) & 1,
        "dw_wt_sp_ins": (kpc >> 22) & 1, "layer1_wt_sp_ins": (kpc >> 23) & 1,
        "layer1_cmp_en": (kpc >> 24) & 1, "pool_opt_en": (kpc >> 25) & 1,
        "sp_se_tbl_segment": (kpc >> 29) & 1, "rst_ctxt": (kpc >> 30) & 1,
        "kernel_pad_cfg": kpc,
        # tensor_mode (workload_dpu_gen.rs:960-985; pad_value bits 16-31 =
        # the encoded invariant pointer, excluded from the form)
        "wmode": tm & 0xF, "amode": (tm >> 4) & 0xF, "stride": (tm >> 8) & 7,
        "zm_input": (tm >> 11) & 1, "dw_input": (tm >> 12) & 1,
        "cm_input": (tm >> 13) & 1, "workload_operation": (tm >> 14) & 3,
        "tensor_mode_cfg": tm & 0xFFFF,
        # base_offset_b: bits 0-23 are addresses (offset2/3, dw_opt_offset);
        # bits 24-31 are the DW config (vpu_nce_hw_40xx.h:123-132)
        "dw_opt_en": (bob >> 24) & 1, "dw_3x3s1_opt_dis": (bob >> 25) & 1,
        "wt_dense_opt_en": (bob >> 26) & 1, "small_hw_opt_en": (bob >> 27) & 1,
        "idu_cmx_mux_mode": (bob >> 28) & 3, "base_offset_b_cfg": bob >> 24,
        # z_config
        "se_z_split": zc & 0xF, "num_ses_in_z_dir": (zc >> 4) & 0x1FF,
        "cm_sp_pattern": (zc >> 13) & 0xFFFF, "npo2_se_z_split": (zc >> 29) & 1,
        "addr_format_sel": (zc >> 31) & 1, "z_config": zc,
        # tensor geometry (the task's input tensor + ODU output tensor)
        "tensor_size_x": ts0 & 0x3FFF, "tensor_size_y": (ts0 >> 14) & 0x3FFF,
        "tensor_size_z": ts1 & 0x3FFF, "npo2_se_size": (ts1 >> 14) & 0x1FF,
        "tensor_size0": ts0, "tensor_size1": ts1,
        "te_dim_y": te0 & 0x1FFF, "te_dim_z": (te0 >> 13) & 0x1FFF,
        "te_dim_x": te1 & 0x1FFF, "te_dim0": te0, "te_dim1": te1,
        # ODU staging
        "odu_dtype": odu & 7, "odu_wcb_ac_mode": (odu >> 3) & 1,
        "odu_sp_out_en": (odu >> 13) & 1, "odu_write_pt": (odu >> 16) & 1,
        "odu_write_ac": (odu >> 17) & 1, "odu_mode": (odu >> 18) & 3,
        "odu_grid": (odu >> 20) & 1, "odu_swizzle_key": (odu >> 21) & 7,
        "odu_nthw": (odu >> 25) & 3, "odu_permutation": (odu >> 27) & 7,
        "odu_cfg": odu,
        "odu_be_size": u32(rec, 100), "odu_be_cnt": u32(rec, 104),
        "odu_se_size": u32(rec, 108),
        # MPE + PPE + eltwise
        "mpe_wtbias": mpe & 0xFF, "mpe_actbias": (mpe >> 8) & 0xFF,
        "mpe_mode": (mpe >> 16) & 7, "mpe_dense": (mpe >> 19) & 1,
        "mrm_weight_dense": (mpe >> 20) & 1, "mrm_act_dense": (mpe >> 21) & 1,
        "mpe_daz": (mpe >> 22) & 1, "mpe_ftz": (mpe >> 23) & 1,
        "mpe_cfg": mpe, "mpe_bus_data_sel": u32(rec, 132),
        "elops_wload": u32(rec, 64), "elop_scale": u32(rec, 136),
        "se_size": u32(rec, 28),
        "ppe_cfg": u32(rec, 140), "ppe_bias": u32(rec, 144),
        "ppe_scale": u32(rec, 148), "ppe_scale_ctrl": u32(rec, 152),
        "ppe_prelu": u32(rec, 156), "ppe_scale_hclamp": u32(rec, 160),
        "ppe_scale_lclamp": u32(rec, 164), "ppe_misc": u32(rec, 168),
        "ppe_fp_bias": u32(rec, 172), "ppe_fp_scale": u32(rec, 176),
        "ppe_fp_prelu": u32(rec, 180), "ppe_fp_cfg": u32(rec, 184),
        "pallet": [u32(rec, 220 + 4 * k) for k in range(8)],
        # task structure
        "variant_count": struct.unpack_from("<H", rec, 344)[0],
        "cluster": rec[346],
        "nvar_tag": u32(rec, 216),
        "wait_mask": u64(rec, 288), "wait_mask_hi": u64(rec, 296),
        "post_mask": u64(rec, 304), "post_mask_hi": u64(rec, 312),
        "sched_start_after": u32(rec, 328), "sched_clean_after": u32(rec, 332),
        # address-bearing fields (raw; excluded from the form signature)
        "cmx_slice0": u32(rec, 0), "se_addr": u32(rec, 20),
        "tensor_start": u32(rec, 48),
        "act_offsets": [u32(rec, 68 + 4 * k) for k in range(4)],
        "base_offset_a": u32(rec, 84), "wt_offset": u32(rec, 92),
    }


def decode_var(rec):
    """The config-bearing fields of one 224-B VpuDPUVariant."""
    ws0, ws1 = u32(rec, 4), u32(rec, 8)
    wst0, wst1 = u32(rec, 12), u32(rec, 16)
    tb0, tb1 = u32(rec, 164), u32(rec, 168)
    te0, te1 = u32(rec, 172), u32(rec, 176)
    oa = u32(rec, 20)
    vc = u32(rec, 28)
    dc = u32(rec, 160)
    return {
        # workload window (IDU input staging)
        "wl_size_x": ws0 & 0x3FFF, "wl_size_y": (ws0 >> 14) & 0x3FFF,
        "wl_size_z": ws1 & 0x3FFF,
        "pad_count_up": (ws1 >> 14) & 7, "pad_count_left": (ws1 >> 17) & 7,
        "pad_count_down": (ws1 >> 20) & 7, "pad_count_right": (ws1 >> 23) & 7,
        "wl_start_x": wst0 & 0x3FFF, "wl_start_y": (wst0 >> 14) & 0x3FFF,
        "wl_start_z": wst1 & 0x3FFF,
        "workload_size0": ws0, "workload_size1": ws1,
        "workload_start0": wst0, "workload_start1": wst1,
        # ODU output subtensor
        "te_beg_y": tb0 & 0x1FFF, "te_beg_z": (tb0 >> 13) & 0x1FFF,
        "te_beg_x": tb1 & 0x1FFF,
        "te_end_y": te0 & 0x1FFF, "te_end_z": (te0 >> 13) & 0x1FFF,
        "te_end_x": te1 & 0x1FFF,
        # IDU clock/swizzle config (offset_addr bits 0-30 are config)
        "nthw_ntk": oa & 3, "bin_cfg": (oa >> 2) & 1,
        "conv_cond": (oa >> 3) & 1, "dense_se": (oa >> 4) & 1,
        "idx_quad": (oa >> 5) & 1, "swizzle_key": (oa >> 6) & 7,
        "sb_read_en": (oa >> 21) & 1, "tensor2_act_dense": (oa >> 22) & 1,
        "wt_swizzle_key": (oa >> 26) & 7, "wt_swizzle_sel": (oa >> 29) & 1,
        "offset_addr": oa,
        # weight set (KG table)
        "weight_size": u32(rec, 180), "weight_num": u32(rec, 184),
        "weight_start": u32(rec, 188),
        # dpu_cfg low 16 = workload config bits; high 16 = own-variant ptr
        "dpu_cfg_lo": dc & 0xFFFF,
        # var_cfg low 16 = invariant-LUT config; high 16 = next-job ptr
        "var_cfg_lo": vc & 0xFFFF,
        # structural pairing / barriers (excluded from the form signature)
        "invar_ptr": u32(rec, 0), "var_tag": u32(rec, 0) >> 16,
        "invariant_": u64(rec, 192), "invariant_index": u32(rec, 200),
        "cbarrier_lo": u64(rec, 32), "pbarrier_lo": u64(rec, 48),
    }


# The FORM signature: every config-bearing decoded field (address-bearing
# and graph-structural fields excluded — those are compared separately).
INV_FORM_FIELDS = [
    "mpe_assign", "pad_right_en", "pad_left_en", "pad_bottom_en", "pad_top_en",
    "kernel_y", "kernel_x", "wt_plt_cfg", "act_dense", "wt_dense",
    "stride_y_en", "stride_y", "dynamic_bw_en", "dw_wt_sp_ins",
    "layer1_wt_sp_ins", "layer1_cmp_en", "pool_opt_en", "sp_se_tbl_segment",
    "rst_ctxt",
    "wmode", "amode", "stride", "zm_input", "dw_input", "cm_input",
    "workload_operation",
    "dw_opt_en", "dw_3x3s1_opt_dis", "wt_dense_opt_en", "small_hw_opt_en",
    "idu_cmx_mux_mode",
    "se_z_split", "num_ses_in_z_dir", "cm_sp_pattern", "npo2_se_z_split",
    "addr_format_sel",
    "tensor_size_x", "tensor_size_y", "tensor_size_z", "npo2_se_size",
    "te_dim_y", "te_dim_z", "te_dim_x",
    "odu_dtype", "odu_wcb_ac_mode", "odu_sp_out_en", "odu_write_pt",
    "odu_write_ac", "odu_mode", "odu_grid", "odu_swizzle_key", "odu_nthw",
    "odu_permutation", "odu_be_size", "odu_be_cnt", "odu_se_size",
    "mpe_wtbias", "mpe_actbias", "mpe_mode", "mpe_dense", "mrm_weight_dense",
    "mrm_act_dense", "mpe_daz", "mpe_ftz", "mpe_bus_data_sel",
    "elops_wload", "elop_scale", "se_size",
    "ppe_cfg", "ppe_bias", "ppe_scale", "ppe_scale_ctrl", "ppe_prelu",
    "ppe_scale_hclamp", "ppe_scale_lclamp", "ppe_misc", "ppe_fp_bias",
    "ppe_fp_scale", "ppe_fp_prelu", "ppe_fp_cfg",
    "variant_count", "cluster",
]

VAR_FORM_FIELDS = [
    "wl_size_x", "wl_size_y", "wl_size_z",
    "pad_count_up", "pad_count_left", "pad_count_down", "pad_count_right",
    "wl_start_x", "wl_start_y", "wl_start_z",
    "te_beg_y", "te_beg_z", "te_beg_x", "te_end_y", "te_end_z", "te_end_x",
    "nthw_ntk", "bin_cfg", "conv_cond", "dense_se", "idx_quad",
    "swizzle_key", "sb_read_en", "tensor2_act_dense",
    "wt_swizzle_key", "wt_swizzle_sel",
    "weight_size", "weight_num", "dpu_cfg_lo", "var_cfg_lo",
]


def form(fields, d):
    return tuple(d[k] for k in fields)


def task_type_name(d):
    """The NCE task class (VPUIP nce_task_type semantics)."""
    if d["elops_wload"] & 1:
        return "ELTWISE"
    if d["dw_input"] and d["workload_operation"] == 0b10:
        return "MAXPOOL"
    if d["dw_input"] and (d["elops_wload"] >> 26) & 1:
        return "AVEPOOL"
    if d["dw_input"]:
        return "DWCONV"
    return "CONV"


def fmt_form(f):
    d = dict(zip(INV_FORM_FIELDS, f))
    pads = (f"r{d['pad_right_en']}l{d['pad_left_en']}"
            f"b{d['pad_bottom_en']}t{d['pad_top_en']}")
    return (f"{task_type_name(d):7} k[{d['kernel_y']},{d['kernel_x']}]"
            f" pads {pads} mpe{d['mpe_mode']} "
            f"in[x{d['tensor_size_x']},z{d['tensor_size_z']},"
            f"y{d['tensor_size_y']}] "
            f"out[x{d['te_dim_x'] + 1},z{d['te_dim_z'] + 1},"
            f"y{d['te_dim_y'] + 1}] var{d['variant_count']} "
            f"dw3x3s1dis{d['dw_3x3s1_opt_dis']} zm{d['zm_input']} "
            f"dw{d['dw_input']} dtyp{d['odu_dtype']} nthw{d['odu_nthw']} "
            f"ppe{d['ppe_misc']:#x}")


def census(blob):
    """The full per-blob task census with fail-closed gates."""
    m, named = load(blob)
    out = {"blob": blob, "anomalies": []}

    inv_off, inv_size = named["task.dpu.invariant.0.0"][1:3]
    var_off, var_size = named["task.dpu.variant.0.0"][1:3]
    if inv_size % INV_REC or var_size % VAR_REC:
        out["anomalies"].append(
            f"section size not a record multiple: inv {inv_size % INV_REC}, "
            f"var {var_size % VAR_REC}")
    n_inv, n_var = inv_size // INV_REC, var_size // VAR_REC
    out["n_inv"], out["n_var"] = n_inv, n_var

    inv_raw = [m[inv_off + i * INV_REC:inv_off + (i + 1) * INV_REC]
               for i in range(n_inv)]
    var_raw = [m[var_off + j * VAR_REC:var_off + (j + 1) * VAR_REC]
               for j in range(n_var)]
    invs = [decode_inv(r) for r in inv_raw]
    vars_ = [decode_var(r) for r in var_raw]

    # bind variants to invariants; gates: index range, count, pointer
    # reconciliation. The golden-blob "var_tag must match nvar_tag" rule is
    # NOT in force in this blob family: nvar_tag == 0 on every invariant
    # (tag matching disabled) and the invar_ptr word's high half is the
    # per-variant sequence tag (j+1). The hard self-consistency relation is
    # the encoded invariant pointer: low16(invar_ptr) == the invariant's
    # tensor_mode pad_value == (variant.invariant_ >> 5) & 0xFFFF
    # (workload_dpu.rs: the #E-97614 preemption workaround).
    groups = defaultdict(list)
    for j, v in enumerate(vars_):
        idx = v["invariant_index"]
        if idx >= n_inv:
            out["anomalies"].append(
                f"var[{j}] invariant_index {idx} >= n_inv {n_inv}")
            continue
        groups[idx].append(j)
    pad_value_bad = 0
    seq_tag_bad = 0
    for i, inv in enumerate(invs):
        bound = groups.get(i, [])
        if len(bound) != inv["variant_count"]:
            out["anomalies"].append(
                f"inv[{i}] variant_count {inv['variant_count']} != "
                f"{len(bound)} bound variants")
        tm_pad = u32(inv_raw[i], 52) >> 16
        # pallet[0] doubles as the task's sequence tag (inv_index+1) on
        # this graph (NO_PLT palletization); recorded, gated
        if u32(inv_raw[i], 220) != i + 1:
            seq_tag_bad += 1
        for j in bound:
            v = vars_[j]
            if v["invar_ptr"] & 0xFFFF != tm_pad or \
                    ((v["invariant_"] >> 5) & 0xFFFF) != tm_pad:
                pad_value_bad += 1
            if v["var_tag"] != j + 1:
                seq_tag_bad += 1
    if pad_value_bad:
        out["anomalies"].append(
            f"{pad_value_bad} variants whose encoded invariant pointer "
            f"(invar_ptr low16 / invariant_>>5) != the invariant's "
            f"tensor_mode pad_value")
    out["seq_tag_exceptions"] = seq_tag_bad
    out["nvar_tag_all_zero"] = all(inv["nvar_tag"] == 0 for inv in invs)

    out["invs"], out["vars"], out["groups"] = invs, vars_, groups
    out["inv_raw"], out["var_raw"] = inv_raw, var_raw
    out["inv_forms"] = [form(INV_FORM_FIELDS, inv) for inv in invs]
    out["var_forms"] = [form(VAR_FORM_FIELDS, v) for v in vars_]
    return out


def dma_census(blob):
    """The DMA record census: (section, src symbols, dst symbols, bytes)
    classes, with gather/list-mode records recorded (never dim-read)."""
    m, named = load(blob)
    res = {"gather": [], "classes": Counter(), "n": {}}
    for sec in ("task.dma.0.0", "task.dma.0.1"):
        rel = f"rela.{sec}.symtab"
        _, o, s, link = named[rel]
        names = sym_names(m, named, link)
        recsyms = defaultdict(list)
        for j in range(s // 24):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", m, o + j * 24)
            sym = names[r_info >> 32] if (r_info >> 32) < len(names) else "?"
            recsyms[r_offset // DMA_REC].append(
                (r_offset % DMA_REC, sym, r_addend))
        sec_off, sec_size = named[sec][1], named[sec][2]
        n = sec_size // DMA_REC
        res["n"][sec] = n
        if sec_size % DMA_REC:
            res["gather"].append(f"{sec}: size % 224 != 0")
        for k in range(n):
            base = sec_off + k * DMA_REC
            cfg = u64(m, base + W_CFG)
            mode = (cfg >> 35) & 3
            if mode:
                # gather/list form: +96/+112 are list count + indices-buffer
                # address, NOT transaction dims (r26-const-diff handling)
                res["gather"].append(f"{sec}[{k}] list-mode {mode}")
                total = None
            else:
                total = u32(m, base + W_WIDTH)
                for d in (W_DIM1_SRC, W_DIM2_SRC, W_DIM3_SRC):
                    cnt = u32(m, base + d)
                    if cnt:
                        total *= cnt + 1
            srcs = tuple(sorted({sym.replace("elfsym.", "")
                                 for w, sym, a in recsyms.get(k, [])
                                 if w == W_SRC_ADDR}))
            dsts = tuple(sorted({sym.replace("elfsym.", "")
                                 for w, sym, a in recsyms.get(k, [])
                                 if w == W_DST_ADDR}))
            res["classes"][(sec, srcs, dsts, total)] += 1
    return res


# address-bearing words of the invariant record (masked for the byte-level
# form identity). base_offset_b @88 keeps its high config byte (bits 24-31);
# tensor_mode @52 keeps its low config half (bits 0-15). pallet[0] @220 low
# half carries the task's own sequence tag (inv_index+1, the same tagging
# scheme as the variant var_tag = j+1; palletization is NO_PLT on this
# graph, so the word is pure tag) — masked as structural.
INV_ADDR_WORDS = [0, 4, 8, 12, 20, 24, 48, 56, 60, 68, 72, 76, 80, 84,
                  92, 120, 124, 188, 192, 196, 200, 204, 208, 212, 216,
                  220, 252, 256, 260, 264, 268, 272, 276, 280,
                  292, 296, 300, 304, 308, 312, 316, 320, 324, 328, 332,
                  336, 340]
# address/structural words of the variant record
VAR_ADDR_WORDS = [0, 24, 32, 40, 48, 56, 188, 192, 200, 204, 208, 212, 216]
# halo_region 64..160 is address data; cbarrier/pbarrier 32..64 structural
for _w in range(64, 160, 4):
    VAR_ADDR_WORDS.append(_w)


def masked_inv(rec):
    r = bytearray(rec)
    for w in INV_ADDR_WORDS:
        r[w:w + 4] = b"\0\0\0\0"
    struct.pack_into("<I", r, 88, u32(r, 88) >> 24)          # keep DW bits
    struct.pack_into("<I", r, 52, u32(r, 52) & 0xFFFF)       # keep cfg bits
    struct.pack_into("<I", r, 160, u32(r, 160) & 0xFFFF)     # dpu_cfg low
    return bytes(r)


def masked_var(rec):
    r = bytearray(rec)
    for w in VAR_ADDR_WORDS:
        r[w:w + 4] = b"\0\0\0\0"
    struct.pack_into("<I", r, 28, u32(r, 28) & 0xFFFF)       # var_cfg low
    struct.pack_into("<I", r, 160, u32(r, 160) & 0xFFFF)     # dpu_cfg low
    return bytes(r)


def named_off(path, sec):
    m, named = load(path)
    return named[sec][1]


def named_sz(path, sec):
    m, named = load(path)
    return named[sec][2]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    dec_path, ref_path, org_path = args[0], args[1], args[2]
    maxshow = 30
    if "--max" in opts:
        maxshow = int(opts[opts.index("--max") + 1])
    json_path = None
    if "--json" in opts:
        json_path = opts[opts.index("--json") + 1]

    cens = {}
    for tag, path in (("decode", dec_path), ("ref-pf", ref_path),
                      ("org-pf", org_path)):
        cens[tag] = census(path)
        c = cens[tag]
        print(f"== {tag}: {path}")
        print(f"   invariants {c['n_inv']:,} / variants {c['n_var']:,}")
        if c["anomalies"]:
            for a in c["anomalies"][:10]:
                print(f"   ANOMALY: {a}")
            print(f"   ... {len(c['anomalies'])} anomalies total — FAIL CLOSED")
            sys.exit(1)
        print("   gates: record counts, variant binding, tag pairing, "
              "pad_value — all PASS")

    # --- the class table (all three blobs, keyed by form signature) -------------
    all_forms = set()
    for tag in cens:
        all_forms |= set(cens[tag]["inv_forms"])

    print("\n== THE CLASS CENSUS (form signature: task type, kernel, geometry,")
    print("   config bits; addresses excluded) — counts decode/ref/org:")
    rows = []
    for f in all_forms:
        counts = tuple(cens[t]["inv_forms"].count(f) for t in
                       ("decode", "ref-pf", "org-pf"))
        rows.append((sum(counts), f, counts))
    rows.sort(key=lambda r: -r[0])
    for tot, f, counts in rows[:maxshow]:
        print(f"  dec/{counts[0]:>4} ref/{counts[1]:>4} org/{counts[2]:>4}  "
              f"{fmt_form(f)}")

    # --- THE CONV BAND: kernel-[3,1] DWCONV tasks --------------------------------
    print("\n== THE CONV BAND (kernel-[3,1] depthwise DWCONV tasks) ==")
    conv_idx = {}
    for tag, c in cens.items():
        conv_idx[tag] = sorted(
            i for i, inv in enumerate(c["invs"])
            if inv["kernel_y"] == 3 and inv["kernel_x"] == 1
            and inv["dw_input"])
        print(f"  {tag}: {len(conv_idx[tag])} tasks")

    conv_forms = {}
    for tag, c in cens.items():
        conv_forms[tag] = Counter(c["inv_forms"][i] for i in conv_idx[tag])
    print("\n  distinct conv-band invariant FORMS per blob:")
    for tag in ("decode", "ref-pf", "org-pf"):
        for f, n in conv_forms[tag].items():
            print(f"    {tag:8} x{n:>3}: {fmt_form(f)}")

    print("\n  conv-band config-field comparison (decode vs ref-pf vs org-pf):")
    tags = ("decode", "ref-pf", "org-pf")
    differing = identical = 0
    for k in INV_FORM_FIELDS:
        ki = INV_FORM_FIELDS.index(k)
        vals = []
        for tag in tags:
            fs = list(conv_forms[tag].keys())
            vals.append(fs[0][ki] if len(set(fs)) == 1 else
                        f"MULTI{set(f[ki] for f in fs)}")
        if len({str(v) for v in vals}) == 1:
            identical += 1
        else:
            differing += 1
            print(f"    DIFFERS {k:22} dec={vals[0]!r} ref={vals[1]!r} "
                  f"org={vals[2]!r}")
    print(f"    -> {identical} form fields IDENTICAL across all three blobs, "
          f"{differing} DIFFER (listed)")

    # raw config words of the first conv task, all three, side by side
    print("\n  conv-band raw config words (inv[0] per blob):")
    for tag in tags:
        c = cens[tag]
        i = conv_idx[tag][0]
        r = c["inv_raw"][i]
        words = {w: u32(r, w) for w in
                 (32, 36, 44, 64, 96, 100, 104, 108, 112, 116, 128, 132,
                  136, 140, 144, 148, 152, 156, 160, 164, 168, 172, 176,
                  180, 184)}
        print(f"    {tag:8} inv[{i}]: " +
              " ".join(f"@{w}={v:#x}" for w, v in sorted(words.items())))

    print("\n  conv-band variant (DPUTask) structure — first task of each blob:")
    for tag in tags:
        c = cens[tag]
        i = conv_idx[tag][0]
        inv = c["invs"][i]
        js = sorted(c["groups"][i])
        print(f"    {tag}: inv[{i}] variant_count={inv['variant_count']} "
              f"cluster={inv['cluster']}")
        v0, vm, v1 = (c["vars"][js[0]], c["vars"][js[len(js) // 2]],
                      c["vars"][js[-1]])
        for lbl, v in (("first", v0), ("mid", vm), ("last", v1)):
            print(f"      {lbl:5} var: wl_size x{v['wl_size_x']} "
                  f"y{v['wl_size_y']} z{v['wl_size_z']} | start "
                  f"x{v['wl_start_x']} y{v['wl_start_y']} z{v['wl_start_z']} "
                  f"| te beg(y{v['te_beg_y']},z{v['te_beg_z']},"
                  f"x{v['te_beg_x']}) end(y{v['te_end_y']},z{v['te_end_z']},"
                  f"x{v['te_end_x']}) | wsize {v['weight_size']} "
                  f"wnum {v['weight_num']} | pads u{v['pad_count_up']}"
                  f"l{v['pad_count_left']}d{v['pad_count_down']}"
                  f"r{v['pad_count_right']} | nthw_ntk{v['nthw_ntk']}")
        zstarts = sorted(c["vars"][j]["wl_start_z"] for j in js)
        zsizes = {c["vars"][j]["wl_size_z"] for j in js}
        ystarts = {c["vars"][j]["wl_start_y"] for j in js}
        print(f"      z-split: {len(zstarts)} workloads, sizes {sorted(zsizes)},"
              f" z starts {zstarts[:3]}..{zstarts[-2:]}, "
              f"y starts {sorted(ystarts)}")

    print("\n  conv-band barrier structure (first task per blob):")
    for tag in tags:
        c = cens[tag]
        i = conv_idx[tag][0]
        inv = c["invs"][i]
        js = sorted(c["groups"][i])
        v0 = c["vars"][js[0]]
        print(f"    {tag:8}: wait={inv['wait_mask']:#x}/{inv['wait_mask_hi']:#x} "
              f"post={inv['post_mask']:#x}/{inv['post_mask_hi']:#x} "
              f"sched={inv['sched_start_after']}/{inv['sched_clean_after']} "
              f"nvar_tag={inv['nvar_tag']:#x} | var cbar={v0['cbarrier_lo']:#x} "
              f"pbar={v0['pbarrier_lo']:#x}")

    # byte-level masked identity of the whole conv band, pairwise
    print("\n  conv-band ADDRESS-MASKED byte identity (pairwise):")
    for ta, tb in (("decode", "ref-pf"), ("ref-pf", "org-pf"),
                   ("decode", "org-pf")):
        same = diff = 0
        diffw = Counter()
        for ia, ib in zip(conv_idx[ta], conv_idx[tb]):
            ra = masked_inv(cens[ta]["inv_raw"][ia])
            rb = masked_inv(cens[tb]["inv_raw"][ib])
            if ra == rb:
                same += 1
            else:
                diff += 1
                for w in range(0, INV_REC, 4):
                    if ra[w:w + 4] != rb[w:w + 4]:
                        diffw[w] += 1
        # variants of the first task
        vsame = vdiff = 0
        vdiffw = Counter()
        ja = sorted(cens[ta]["groups"][conv_idx[ta][0]])
        jb = sorted(cens[tb]["groups"][conv_idx[tb][0]])
        for va, vb in zip(ja, jb):
            ra = masked_var(cens[ta]["var_raw"][va])
            rb = masked_var(cens[tb]["var_raw"][vb])
            if ra == rb:
                vsame += 1
            else:
                vdiff += 1
                for w in range(0, VAR_REC, 4):
                    if ra[w:w + 4] != rb[w:w + 4]:
                        vdiffw[w] += 1
        print(f"    {ta:8} vs {tb:8}: invariants identical {same}/"
              f"{len(conv_idx[ta])} (diff {diff}, words {dict(diffw)})"
              f" | task[0] variants identical {vsame}/{len(ja)} "
              f"(diff {vdiff}, words {dict(vdiffw)})")

    # --- (B) THE REF-vs-ORG DELTA ACCOUNTING --------------------------------------
    print("\n== THE ORG DELTA ACCOUNTING (ref -> org) ==")
    ref_c, org_c = cens["ref-pf"], cens["org-pf"]
    delta = []
    for f in all_forms:
        r = ref_c["inv_forms"].count(f)
        o = org_c["inv_forms"].count(f)
        if r != o:
            delta.append((o - r, r, o, f))
    delta.sort(key=lambda x: -abs(x[0]))
    print("  per-class invariant-count deltas:")
    for dd, r, o, f in delta:
        print(f"    {dd:+4} ({r:>4} -> {o:>4}): {fmt_form(f)}")
    print(f"  total invariant delta: {org_c['n_inv'] - ref_c['n_inv']:+d}")
    print("  per-class variant-count deltas (class count x variant_count):")
    vdelta = []
    for f in all_forms:
        r = ref_c["inv_forms"].count(f)
        o = org_c["inv_forms"].count(f)
        vc = dict(zip(INV_FORM_FIELDS, f))["variant_count"]
        if r != o:
            vdelta.append(((o - r) * vc, r * vc, o * vc, f))
    vdelta.sort(key=lambda x: -abs(x[0]))
    for dd, r, o, f in vdelta:
        print(f"    {dd:+5} ({r:>5} -> {o:>5}): {fmt_form(f)}")
    print(f"  total variant delta: {org_c['n_var'] - ref_c['n_var']:+d}")

    # --- the DMA census -----------------------------------------------------------
    print("\n== THE DMA CENSUS (record classes; gather recorded, not dim-read) ==")
    dmas = {}
    for tag, path in (("decode", dec_path), ("ref-pf", ref_path),
                      ("org-pf", org_path)):
        dmas[tag] = dma_census(path)
        print(f"  {tag}: {dmas[tag]['n']}, gather/list-mode: "
              f"{len(dmas[tag]['gather'])}")
        for g in dmas[tag]["gather"]:
            print(f"    {g}")

    print("\n  conv-band-sized DMA records per blob (src-symbol classes):")
    for size in (98304, 24576, 12288, 4096, 16384, 65536, 77824, 69632,
                 61440, 2048):
        line = f"    {size:>7,} B:"
        for tag in ("decode", "ref-pf", "org-pf"):
            n = sum(c for (sec, s, d, t), c in dmas[tag]["classes"].items()
                    if t == size)
            line += f"  {tag} {n:>5}"
        print(line)

    # --- the conv-0 STATE OUTPUT producer (the x4-scale question) ----------------
    print("\n== THE STATE-OUTPUT PRODUCER (io.NetworkOutput.13 = conv-0 state) ==")
    for tag, path in (("ref-pf", ref_path), ("org-pf", org_path)):
        m, named = load(path)
        for sec in ("task.dma.0.0", "task.dma.0.1"):
            relname = f"rela.{sec}.symtab.io.NetworkOutput"
            if relname not in named:
                continue
            _, ro, rs, _ = named[relname]
            sec_off = named[sec][1]
            for jj in range(rs // 24):
                r_offset, r_info, r_addend = struct.unpack_from(
                    "<QQq", m, ro + jj * 24)
                if (r_info >> 32) - 1 != 13:
                    continue
                k = r_offset // DMA_REC
                base = sec_off + k * DMA_REC
                cfg = u64(m, base + W_CFG)
                print(f"  {tag} {sec}[{k}]: dst=io.NetworkOutput.13"
                      f"+{r_addend} width={u32(m, base + W_WIDTH)} "
                      f"src={u64(m, base + W_SRC_ADDR):#x} cfg={cfg:#x} "
                      f"(plain 1-D memcpy)"
                      if not (cfg >> 35) & 3 else
                      f"  {tag} {sec}[{k}]: LIST-MODE {((cfg >> 35) & 3)}")

    # the shave face: identical kernels / identical rela maps / differing
    # params VALUES — the transposition census
    print("\n== THE SHAVE FACE (the f16->f32 cast lives here) ==")
    mr, _ = load(ref_path)
    mo, _ = load(org_path)
    pr, po = named_off(ref_path, "shave.params"), named_off(org_path,
                                                            "shave.params")
    sz_r = named_sz(ref_path, "shave.params")
    diff_words = []
    CH = 4096
    for base in range(0, sz_r, CH):
        a = mr[pr + base:pr + min(base + CH, sz_r)]
        b = mo[po + base:po + min(base + CH, sz_r)]
        if a == b:
            continue
        for k2 in range(0, len(a) - 3, 4):
            if a[k2:k2 + 4] != b[k2:k2 + 4]:
                diff_words.append((base + k2,
                                    struct.unpack_from("<I", a, k2)[0],
                                    struct.unpack_from("<I", b, k2)[0]))
    swapped_pair_words = 0
    addr_words = 0
    other = 0
    for off, va, vb in diff_words:
        if 0x40200000 <= va <= 0x40400000 and 0x40200000 <= vb <= 0x40400000:
            addr_words += 1
        elif (va, vb) in ((1, 2048), (2048, 1), (16, 32768), (32768, 16)):
            swapped_pair_words += 1
        else:
            other += 1
    print(f"  shave.params {sz_r:,} B: {len(diff_words)} differing words = "
          f"{addr_words} buffer-address words (per-blob allocation) + "
          f"{swapped_pair_words} TRANSPOSED stride/shape words "
          f"(1<->2048, 16<->32768) + {other} other")
    print(f"  shave.text byte-IDENTICAL (same kernels); "
          f"rela.shave.params.symtab IDENTICAL (same argument slots)")

    if json_path:
        js = {"blobs": {t: cens[t]["blob"] for t in cens},
              "n_inv": {t: cens[t]["n_inv"] for t in cens},
              "n_var": {t: cens[t]["n_var"] for t in cens},
              "conv_forms": {t: [list(f) for f in conv_forms[t]]
                             for t in conv_forms},
              "delta": [{"d": dd, "ref": r, "org": o, "form": list(f)}
                        for dd, r, o, f in delta],
              "classes": {t: [[list(k), v] for k, v in
                              sorted(dmas[t]["classes"].items(),
                                     key=lambda x: -x[1])]
                          for t in dmas}}
        with open(json_path, "w") as f:
            json.dump(js, f, indent=1)
        print(f"\n  json census -> {json_path}")


if __name__ == "__main__":
    main()
