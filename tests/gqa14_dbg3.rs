//! gqa14 probe 3 — decode the golden's task.dpu.variant.0.0 per
//! 224-B entry (the C-split ground truth for the mask_add expand
//! task's two variants).

use std::path::PathBuf;

mod gqa_emit {
    include!("gqa_emit_common.rs");
}

#[test]
fn gqa14_our_variant_decode() {
    // Emitted INLINE (org #9 sweep): the ds31 refdump-cache handoff
    // (gqa7's probe writes ~/.cache/zeolite/refdump/gqa7.blob, this
    // read it back) was a cross-test ORDER dependency that cannot
    // hold on a fresh runner — gqa14_dbg3 sorts before gqa7_dbg, so
    // the read fired before the write. The emission is hermetic now
    // (the committed corpus + the embedded shave kernels), so there
    // is no reason to stage through the cache.
    let blob = gqa_emit::emit_gqa_blob();
    let e = zeolite::elf::ElfFile::parse(&blob).unwrap();
    let sec = e.find("task.dpu.variant.0.0").unwrap();
    let d = &sec.data;
    let n = d.len() / 224;
    println!("our variants: {n}");
    for i in 0..n {
        let b = &d[i * 224..(i + 1) * 224];
        let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        println!(
            "O{i}: invar_ptr={:#010x} wsize0={:#010x} wsize1={:#010x} wstart0={:#010x} wstart1={:#010x} offset_addr={:#010x} var_cfg={:#010x} cbar={:#010x} pbar={:#010x} dpu_cfg={:#010x} te_beg0={:#010x} te_end0={:#010x} te_end1={:#010x} wsize={:#010x} wnum={:#010x} wstart={:#010x} inv_={:#018x} inv_idx={}",
            w(0), w(4), w(8), w(12), w(16), w(20), w(28), q(32), q(48), w(160), w(164), w(172), w(176), w(180), w(184), w(188), q(192), w(200)
        );
    }
}

#[test]
fn gqa14_golden_variant_decode() {
    // Repo-first corpus_dir (the committed tests/*.blob fixtures — the
    // direct cache path failed on CI runners, the no-fail-fast census).
    let dir = gqa_emit::corpus_dir();
    let golden = std::fs::read(dir.join("zattn-gqa-rot.blob")).unwrap();
    let e = zeolite::elf::ElfFile::parse(&golden).unwrap();
    let sec = e.find("task.dpu.variant.0.0").unwrap();
    let d = &sec.data;
    assert_eq!(d.len() % 224, 0);
    let n = d.len() / 224;
    println!("golden variants: {n}");
    for i in 0..n {
        let b = &d[i * 224..(i + 1) * 224];
        let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        println!(
            "V{i}: invar_ptr={:#010x} wsize0={:#010x} wsize1={:#010x} wstart0={:#010x} wstart1={:#010x} offset_addr={:#010x} hwp={:#010x} var_cfg={:#010x} cbar={:#010x} pbar={:#010x} dpu_cfg={:#010x} te_beg0={:#010x} te_beg1={:#010x} te_end0={:#010x} te_end1={:#010x} wsize={:#010x} wnum={:#010x} wstart={:#010x}",
            w(0), w(4), w(8), w(12), w(16), w(20), w(24), w(28), q(32), q(48), w(160), w(164), w(168), w(172), w(176), w(180), w(184), w(188)
        );
        println!(
            "    tail: invariant_={:#018x} invariant_index={:#010x} more={:?}",
            q(192),
            w(200),
            &b[204..224]
        );
    }
}
