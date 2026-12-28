//! THE FORWARD-PATH HARDWARE GATE (zeolite #3, docs/forward-path.md) —
//! the EXECUTION of the compiled corpus chains through zeolite's own
//! translated stack, verified bit-exactly against the reference arm's
//! captured outputs.
//!
//! The two-oracle discipline at execution scope: each corpus blob (the
//! byte gates' own products, sha-pinned byte-identical to Intel's
//! compiler output) ran through (A) Intel's own `libze_intel_npu` via
//! the L0 graph extension (`bench/l0run.c`, `ZE_GRAPH_FORMAT_NATIVE`)
//! and (B) zeolite's `exec-graph` (the full Graph→HPI→VPUXLoader→
//! VPUInferenceExecute→queue path). Both arms stage the SAME input
//! bytes (the committed fixtures, per-chain input dirs) and their
//! outputs must be BIT-IDENTICAL — both arms drive the same firmware on
//! the same device, so any diff is a named divergence in OUR stack.
//!
//! The five chains (the task-class ladder, each captured 2026-12-28 on
//! the laptop's Lunar Lake NPU — device 0x643E, firmware MI 11.4.10,
//! Intel UMD 1.39.1; fixtures = arm A's staged inputs + arm A's output):
//!   mnist-12       the MNIST-12 CNN (conv/eltwise/MaxPool/GEMM head;
//!                  f32 IO) — 86-KB blob, 44 sections
//!   zattn-m4       the [4,128]×[128,8] GEMM chain (f16)
//!   zattn-rope     the fused RoPE SHAVE kernel chain (3 inputs)
//!   zattn-gqa-rot  the internal GroupQueryAttention + RoPE chain — the
//!                  attention-DMA form, 9 inputs (the FULL-WINDOW
//!                  semantics: seqlens_k = total_sequence_length = 8,
//!                  the compiled window — values below fault the
//!                  append on ANY stack, DEVICE_LOST at sync)
//!   zdec2          the 12-layer decoder (input_ids embedding + RoPE +
//!                  GEMMs; f16)
//!
//! HARDWARE GATE: needs /dev/accel/accel0 (the `intel_vpu` KMD) and the
//! corpus goldens cache — it cannot run in CI (AGENTS.md). An explicit
//! #[ignore] gate; the recorded invocation:
//!
//!   cargo test --release --test forward_path_gate -- --ignored
//!
//! (run it TWICE — the determinism protocol; the runs' outputs must be
//! byte-equal to each other AND to the fixtures).

use std::path::PathBuf;
use std::process::Command;

const CHAINS: &[&str] = &[
    "mnist-12",
    "zattn-m4",
    "zattn-rope",
    "zattn-gqa-rot",
    "zdec2",
];

fn fixture_dir(chain: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/forward-path")
        .join(chain)
}

fn corpus_blob(chain: &str) -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
        .join(format!("{chain}.blob"))
}

fn require(cond: bool, msg: &str) {
    if !cond {
        panic!("forward_path_gate: {msg}");
    }
}

#[ignore]
#[test]
fn corpus_ladder_forward_bit_exact_vs_intel_umd() {
    // The hardware + the corpus blobs must be present (NPU-host gate).
    require(
        std::path::Path::new("/dev/accel/accel0").exists(),
        "no /dev/accel/accel0 (this is an NPU-host gate)",
    );
    let zeolite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/release/zeolite");
    require(
        zeolite.is_file(),
        "missing target/release/zeolite (cargo build --release)",
    );

    for &chain in CHAINS {
        let dir = fixture_dir(chain);
        let expected = dir.join("expected.0.bin");
        require(expected.is_file(), "{chain}: missing expected fixture");
        let blob = corpus_blob(chain);
        require(
            blob.is_file(),
            "{chain}: missing corpus blob (run scripts/vpux-golden.sh)",
        );

        // Determinism protocol: TWO runs, each bit-equal to the fixture.
        for run in 0..2 {
            let out_path = std::env::temp_dir().join(format!("zeolite-fp-{chain}-run{run}.out"));
            let status = Command::new(&zeolite)
                .arg("exec-graph")
                .arg(&blob)
                .arg(&dir)
                .arg(&out_path)
                .status()
                .unwrap_or_else(|e| panic!("{chain}: spawn zeolite exec-graph: {e}"));
            require(
                status.success(),
                "{chain}: exec-graph exited nonzero (run {run})",
            );
            let out_file = out_path.with_file_name(format!("zeolite-fp-{chain}-run{run}.out.0"));
            require(
                out_file.is_file(),
                "{chain}: exec-graph wrote no output (run {run})",
            );
            let got = std::fs::read(&out_file).unwrap_or_else(|e| panic!("read output: {e}"));
            let want = std::fs::read(&expected).unwrap();
            require(
                got == want,
                &format!(
                    "{chain}: run {run}: output differs from the reference arm's \
                     captured bytes ({}/{} B) — the zeolite exec path diverges from \
                     Intel's UMD on the same blob+input (docs/forward-path.md §2: \
                     bit-exact is the required verdict)",
                    got.len(),
                    want.len()
                ),
            );
            let _ = std::fs::remove_file(&out_file);
        }
        println!("{chain}: BIT-IDENTICAL (2 runs)");
    }
}
