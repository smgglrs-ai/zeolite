//! THE IE-EXIT CENSUS GATE (mile-19, THE LAST PERMUTECAST) — the
//! DeepSeek genai walk's exit census == the reference's own census at
//! the ConvertIEToVPUNCE.BEFORE boundary, every type exact, 12431 ops
//! total (docs/data/census/ds-ie-exit.txt, derived from the 692 MB
//! reference exit dump by scripts/ds-ie-census.sh). THE HEADLINE GATE
//! the nineteen miles built to: the same IE DefaultHW member chain,
//! run over the same graph, ending at the same op-type multiset.
//!
//! Ignored by default — the walk is a ~3-minute, ~7 GB process (the
//! mile-19 arena compaction holds the peak; the same ulimit -v
//! 12000000 the mem-gated runs use). Run with:
//! `cargo test --test ds_ie_exit_gate --release -- --ignored`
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
fn ie_exit_census_gate() {
    let dir = golden_dir();
    let xml = dir.join("openvino_model.xml");
    let bin = dir.join("openvino_model.bin");
    if !xml.is_file() || !bin.is_file() {
        panic!(
            "ds_ie_exit_gate: FAIL-CLOSED -- the DeepSeek genai golden is absent: {xml:?}/{bin:?}. \
This gate does not silently skip (an unrun harness is a vacuous pass). \
Regenerate with scripts/dsgolden-export.py over ~/.cache/zeolite/deepseek-r1-1.5b/ \
(the NPU genai export, docs/vpux-dsgolden.md steps 1-3), or run the gate on a \
host that carries the golden export.",
            xml = xml,
            bin = bin
        );
    }
    let ref_census =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/data/census/ds-ie-exit.txt");
    assert!(
        ref_census.is_file(),
        "the committed reference census is missing: {ref_census:?}"
    );
    let exe = env!("CARGO_BIN_EXE_zeolite");
    let out = Command::new("bash")
        .arg("-c")
        .arg(format!(
            "ulimit -v 12000000; exec '{}' vpux-dsie '{}' '{}' '{}'",
            exe,
            xml.display(),
            bin.display(),
            ref_census.display()
        ))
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
        "THE IE-EXIT CENSUS GATE IS OPEN — the walk's exit census no \
         longer matches docs/data/census/ds-ie-exit.txt (the reference's \
         ConvertIEToVPUNCE.BEFORE census, 12431 ops)"
    );
}
