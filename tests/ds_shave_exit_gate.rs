//! THE SHAVE-EXIT CENSUS GATE (mile-21, the SHAVE classes on the LLM
//! graph) — the DeepSeek genai walk's SECOND VPU-DIALECT MEMBER:
//! ConvertLayers2VPU (the LowerIE2VPU member 3, conversion/pipelines.cpp:31)
//! run over the CLOSED NCE-exit graph, its exit census == the reference's
//! own census at the ConvertLayers2VPU.AFTER boundary, every type exact,
//! 15877 ops total (docs/data/census/ds-shave-exit.txt, derived from the
//! 695 MB reference AFTER dump ds21-shave-after.ir by scripts/ds-ie-census.sh
//! — the ORDER=AFTER probe protocol, the mile-20 nce-after precedent).
//! THE BOUNDARY IS A PURE RENAME SET: every IE row of the NCE-exit census
//! crosses as IE.X -> VPU.X with its count unchanged (Slice 3109, PC 960,
//! SC 420, LC 168, Convert 117, RMS 57, RoPE 28, Multiply 85, BitwiseAnd
//! 2, Sin/Cos/Select/Tile/ReduceSum 1 each).
//!
//! The IE-exit + NCE-exit gates must PASS first — the SHAVE stage is
//! skipped when either earlier walk stage stops. Member 4 (the
//! canonicalizer) runs after the SHAVE gate and its exit census is
//! gated too: the DHW-ENTRY gate (docs/data/census/ds-dhw-entry.txt,
//! the reference's census at the section entering
//! ConcatRepeatingBlocksOutlining — the LowerIE2VPU exit IS the
//! DefaultHW entry; 15741 ops, the 56 marshalling MemPermutes folded
//! to PermuteCasts by the reference's canonicalizer). MILE-22 adds
//! the WALK assertions: the CRBO decline gate (member 2 — the 170
//! Concats declined by the reference's own outliner), the walk stop
//! at member 6 (AdjustForOptimizedLayers — the next-mile owner) and
//! the WALK-BOUNDARY gate (docs/data/census/ds-afol-entry.txt, the
//! reference's census entering member 6: 15747 ops, the two Gathers'
//! GatherDMA conversion with the const indices chain folded into the
//! const). Run with:
//! `cargo test --test ds_shave_exit_gate --release -- --ignored`
//! (skips when the DeepSeek genai golden is absent from the cache).

use std::path::PathBuf;
use std::process::Command;

fn golden_dir() -> PathBuf {
    PathBuf::from(format!(
        "{}/.cache/zeolite/deepseek-r1-1.5b-genai",
        env!("HOME")
    ))
}

#[test]
#[ignore]
fn shave_exit_census_gate() {
    let dir = golden_dir();
    let xml = dir.join("openvino_model.xml");
    let bin = dir.join("openvino_model.bin");
    if !xml.is_file() || !bin.is_file() {
        eprintln!("ds_shave_exit_gate: the DeepSeek genai golden is absent, skipping");
        return;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ie_ref = manifest.join("docs/data/census/ds-ie-exit.txt");
    let nce_ref = manifest.join("docs/data/census/ds-nce-exit.txt");
    let shave_ref = manifest.join("docs/data/census/ds-shave-exit.txt");
    let dhw_ref = manifest.join("docs/data/census/ds-dhw-entry.txt");
    let afol_ref = manifest.join("docs/data/census/ds-afol-entry.txt");
    for r in [&ie_ref, &nce_ref, &shave_ref, &dhw_ref, &afol_ref] {
        assert!(
            r.is_file(),
            "the committed reference census is missing: {r:?}"
        );
    }
    let exe = env!("CARGO_BIN_EXE_zeolite");
    let out = Command::new("bash")
        .arg("-c")
        .arg(format!(
            "ulimit -v 12000000; exec '{}' vpux-dsie '{}' '{}' '{}'",
            exe,
            xml.display(),
            bin.display(),
            ie_ref.display()
        ))
        .env("ZEOLITE_DSIE_NCE_CENSUS", &nce_ref)
        .env("ZEOLITE_DSIE_SHAVE_CENSUS", &shave_ref)
        .env("ZEOLITE_DSIE_DHW_CENSUS", &dhw_ref)
        .env("ZEOLITE_DSIE_DHW_WALK", "1")
        .env("ZEOLITE_DSIE_DHW_EXIT_CENSUS", &afol_ref)
        .output()
        .expect("spawn the dsie walk");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    print!("{stdout}{stderr}");
    assert!(
        out.status.success(),
        "the dsie walk itself failed (see the printed walk table)"
    );
    assert!(
        stdout.contains("IE-EXIT CENSUS GATE PASS"),
        "THE IE-EXIT CENSUS GATE IS OPEN — the SHAVE gate presupposes it"
    );
    assert!(
        stdout.contains("NCE-EXIT CENSUS GATE PASS"),
        "THE NCE-EXIT CENSUS GATE IS OPEN — the SHAVE gate presupposes it"
    );
    assert!(
        stdout.contains("SHAVE-EXIT CENSUS GATE PASS"),
        "THE SHAVE-EXIT CENSUS GATE IS OPEN — ConvertLayers2VPU's exit \
         census no longer matches docs/data/census/ds-shave-exit.txt (the \
         reference's ConvertLayers2VPU.AFTER census, 15877 ops)"
    );
    assert!(
        stdout.contains("DHW-ENTRY CENSUS GATE PASS"),
        "THE DHW-ENTRY CENSUS GATE IS OPEN — the post-canonicalizer state \
         (the LowerIE2VPU exit = the DefaultHW entry) no longer matches \
         docs/data/census/ds-dhw-entry.txt (the reference's census entering \
         ConcatRepeatingBlocksOutlining, 15741 ops)"
    );
    // MILE-22: the CRBO decline gate holds on the LLM graph (the 170
    // Concats all declined — the reference's own member no-op,
    // dump-pinned ds21-crbo-after.ir) and the walk crosses it.
    assert!(
        stdout.contains("[DHW  2] PASS VPU.ConcatRepeatingBlocksOutlining"),
        "THE CRBO DECLINE GATE IS OPEN — member 2 no longer passes (the \
         no-op predicate broke: a Concat's repeating input branches would \
         be outlined — concat_repeating_blocks_outlining.rs)"
    );
    // MILE-22: the walk boundary — members 0-5 crossed, the stop at
    // member 6 (AdjustForOptimizedLayers, the next-mile owner), and
    // the crossed prefix's exit census == the reference's own census
    // entering member 6 (docs/data/census/ds-afol-entry.txt, 15747
    // ops — the GatherDMA conversion with the const indices chain
    // folded into the const).
    assert!(
        stdout.contains("DHW walk STOP at member 6 'VPU.AdjustForOptimizedLayers'"),
        "the walk no longer stops at member 6 AdjustForOptimizedLayers — \
         if it crossed further, re-derive the boundary census gate at the \
         new stop (the ORDER=BEFORE probe protocol)"
    );
    assert!(
        stdout.contains("DHW-EXIT CENSUS GATE PASS"),
        "THE DHW-EXIT CENSUS GATE IS OPEN — the crossed prefix's exit \
         census no longer matches docs/data/census/ds-afol-entry.txt (the \
         reference's census entering AdjustForOptimizedLayers, 15747 ops)"
    );
}
