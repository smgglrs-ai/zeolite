//! THE MILE-46 LEVER-3 PIN — the arena free-list (erased-op recycling)
//! is BYTE-NEUTRAL on the full corpus chain. The gate runs the zdec2
//! chain (the densest small corpus entry — the most rewrite churn per
//! member) TWICE: once plain, once with the recycling fence bumped
//! before every member (the vpux-dsie walk's discipline), and asserts
//! the two emitted blobs are byte-identical (and match the zdec17
//! full-blob gate's pinned length). The gate also asserts the fenced
//! run actually RECYCLED — a free-list that never pops proves nothing.
//! The invariant battery (the fence gate, the used-result skip, the
//! double-erase guard, the compaction reset) lives in the substrate's
//! own unit tests (src/vpux/ir/mod.rs `freelist_*`).

mod zdec17_common {
    include!("zdec17_dbg_common.rs");
}

/// THE BLOB-BYTE PIN: fenced recycling vs the append-only path.
#[test]
fn ds46_freelist_blob_is_byte_identical() {
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[2254; 5], [1844; 5], [1560; 5], [1352; 5], [1193; 5]],
        activity_factor: 0.037_824_52,
    };
    let (ctx_a, module_a) = zdec17_common::run_chain_fenced("zdec2", false, false);
    let blob_a =
        zeolite::vpux::elf_out::blob::emit_blob(&ctx_a, &module_a, &perf).expect("emission a");
    let (ctx_b, module_b) = zdec17_common::run_chain_fenced("zdec2", false, true);
    let stats = ctx_b.freelist_stats();
    eprintln!("ds46 free-list: {stats:?}");
    assert!(
        stats.recycled_ops > 0 && stats.recycled_values > 0,
        "the fenced run never recycled — the pin is vacuous ({stats:?})"
    );
    let blob_b =
        zeolite::vpux::elf_out::blob::emit_blob(&ctx_b, &module_b, &perf).expect("emission b");
    assert_eq!(blob_a.len(), blob_b.len());
    assert_eq!(
        blob_a, blob_b,
        "the fenced free-list run diverged from the append-only run"
    );
    assert_eq!(blob_a.len(), 852248, "the zdec17 full-blob gate length");
}
