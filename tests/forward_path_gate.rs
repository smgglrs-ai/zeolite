//! THE FORWARD-PATH HARDWARE GATE (zeolite #3 rung 1,
//! docs/forward-path.md) — the first EXECUTION of a compiled vpux-pipeline
//! blob through zeolite's own translated stack, verified bit-exactly
//! against the reference arm's captured output.
//!
//! The two-oracle discipline at execution scope: the same mnist-12 blob
//! bytes (the corpus byte gate's own product, sha-pinned byte-identical
//! to Intel's compiler output) run through (A) Intel's own
//! `libze_intel_npu` via the L0 graph extension (`bench/l0run.c`) and
//! (B) zeolite's `exec-graph` (the full Graph→HPI→VPUXLoader→
//! VPUInferenceExecute→queue path). Both arms stage the SAME input bytes
//! (the committed replay fixture) and their outputs must be BIT-IDENTICAL
//! — both arms drive the same firmware on the same device, so any diff
//! is a named divergence in OUR stack.
//!
//! The fixtures were captured 2026-12-28 on the laptop's Lunar Lake NPU
//! (device 0x643E, firmware MI 11.4.10, Intel UMD 1.39.1):
//!   mnist-12.input.bin    3136 B  the staged input (arm A's replay)
//!   mnist-12.expected.f32   40 B  arm A's output (CPU-verified at
//!                                 0.0026 max abs diff, argmax equal)
//!
//! HARDWARE GATE: needs /dev/accel/accel0 (the `intel_vpu` KMD) and the
//! corpus goldens cache — it cannot run in CI (AGENTS.md). An explicit
//! #[ignore] gate; the recorded invocation:
//!
//!   cargo test --release --test forward_path_gate -- --ignored
//!
//! (run it TWICE — the determinism protocol; the two runs' outputs must
//! be byte-equal to each other AND to the fixture).

use std::path::PathBuf;
use std::process::Command;

/// The staged-input fixture's sha256 (arm A's replay bytes).
const INPUT_SHA256: &str = "df2a85c6e23dc7ce356a8bfb4089c5e5104f699f7c2d4c776a4ae7300af0112e";

/// The reference arm's output sha256 (Intel UMD, same blob, same input).
const EXPECTED_SHA256: &str = "25f5b793e9e9b4e8a398dd166bfc0fa5548b6a10027931817fd40281236a1815";

fn sha256_file(path: &std::path::Path) -> String {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("sha256sum");
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned()
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/forward-path")
        .join(name)
}

fn corpus_blob() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME"))).join("mnist-12.blob")
}

fn require(cond: bool, msg: &str) {
    if !cond {
        panic!("forward_path_gate: {msg}");
    }
}

#[ignore]
#[test]
fn mnist12_forward_bit_exact_vs_intel_umd() {
    // Fixtures must be exactly what arm A captured.
    let input = fixture("mnist-12.input.bin");
    let expected = fixture("mnist-12.expected.f32");
    require(input.is_file(), "missing input fixture");
    require(expected.is_file(), "missing expected fixture");
    require(
        sha256_file(&input) == INPUT_SHA256,
        "input fixture sha mismatch",
    );
    require(
        sha256_file(&expected) == EXPECTED_SHA256,
        "expected fixture sha mismatch",
    );

    // The hardware + the corpus blob must be present (NPU-host gate).
    let blob = corpus_blob();
    require(
        blob.is_file(),
        "missing corpus blob (run scripts/vpux-golden.sh)",
    );
    require(
        std::path::Path::new("/dev/accel/accel0").exists(),
        "no /dev/accel/accel0 (this is an NPU-host gate)",
    );

    let zeolite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/release/zeolite");
    require(
        zeolite.is_file(),
        "missing target/release/zeolite (cargo build --release)",
    );

    // Determinism protocol: TWO runs, each bit-equal to the fixture.
    for run in 0..2 {
        let out_path = std::env::temp_dir().join(format!("zeolite-fp-gate-run{run}.out"));
        let status = Command::new(&zeolite)
            .arg("exec-graph")
            .arg(&blob)
            .arg(&input)
            .arg(&out_path)
            .status()
            .expect("spawn zeolite exec-graph");
        require(status.success(), "zeolite exec-graph exited nonzero");
        let out_file = out_path.with_file_name(format!("zeolite-fp-gate-run{run}.out.0"));
        require(out_file.is_file(), "exec-graph wrote no output");
        let got = sha256_file(&out_file);
        require(
            got == EXPECTED_SHA256,
            &format!(
                "run {run}: output sha {got} != reference {EXPECTED_SHA256} — \
                      the zeolite exec path diverges from Intel's UMD on the \
                      same blob+input (docs/forward-path.md §2: bit-exact is \
                      the required verdict)"
            ),
        );
        let _ = std::fs::remove_file(&out_file);
    }
}
