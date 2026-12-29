//! THE NCE-EXIT CENSUS GATE (mile-20, the VPU dialect on the LLM graph)
//! — the DeepSeek genai walk's FIRST VPU-DIALECT MEMBER:
//! ConvertIEToVPUNCE (the LowerIE2VPU member, conversion/pipelines.cpp:30)
//! run over the CLOSED IE-exit graph, its exit census == the reference's
//! own census at the ConvertIEToVPUNCE.AFTER boundary, every type exact,
//! 15877 ops total (docs/data/census/ds-nce-exit.txt, derived from the
//! 695 MB reference AFTER dump ds20-nce-after.ir by scripts/ds-ie-census.sh
//! — the same ORDER=AFTER probe protocol as mile-17's mpe-after).
//!
//! The IE-exit gate (tests/ds_ie_exit_gate.rs) must PASS first — the
//! NCE stage is skipped when the IE walk stops early. Run with:
//! `cargo test --test ds_nce_exit_gate --release -- --ignored`
//! (FAILS CLOSED when the DeepSeek genai golden is absent -- regeneration: scripts/dsgolden-export.py, docs/vpux-dsgolden.md steps 1-3).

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
fn nce_exit_census_gate() {
    let dir = golden_dir();
    let xml = dir.join("openvino_model.xml");
    let bin = dir.join("openvino_model.bin");
    if !xml.is_file() || !bin.is_file() {
        panic!(
            "ds_nce_exit_gate: FAIL-CLOSED -- the DeepSeek genai golden is absent: {xml:?}/{bin:?}. \
This gate does not silently skip (an unrun harness is a vacuous pass). \
Regenerate with scripts/dsgolden-export.py over ~/.cache/zeolite/deepseek-r1-1.5b/ \
(the NPU genai export, docs/vpux-dsgolden.md steps 1-3), or run the gate on a \
host that carries the golden export.",
            xml = xml,
            bin = bin
        );
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ie_ref = manifest.join("docs/data/census/ds-ie-exit.txt");
    let nce_ref = manifest.join("docs/data/census/ds-nce-exit.txt");
    for r in [&ie_ref, &nce_ref] {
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
        "THE IE-EXIT CENSUS GATE IS OPEN — the NCE gate presupposes it"
    );
    assert!(
        stdout.contains("NCE-EXIT CENSUS GATE PASS"),
        "THE NCE-EXIT CENSUS GATE IS OPEN — ConvertIEToVPUNCE's exit \
         census no longer matches docs/data/census/ds-nce-exit.txt (the \
         reference's ConvertIEToVPUNCE.AFTER census, 15877 ops)"
    );
}
