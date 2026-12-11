//! THE QWEN FULL-BLOB BYTE GATE — the campaign's finish line
//! (stage53-q1..q20, docs/vpux-qwen-golden.md (cc)): after round 20's
//! ResolveDMAWithSwizzling input-keyed fix (the [13] record-157
//! `width_dst` root), the ENTIRE 1,530,556,736-byte Qwen2.5-1.5B
//! genai blob is byte-identical to the frozen golden — the five
//! corpus byte gates' shape, at 1.5-GB scale: emit ours through the
//! SAME full-chain protocol (scripts/qg-walk.sh's `vpux-dsie` knob
//! set — NCE → SHAVE → DHW → bufferize → the backend tail → the
//! blob), byte-compare via `zeolite vpux-diff`, and pin BOTH sides'
//! sha256 to the frozen golden's —
//!
//! 9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13
//!
//! THE REGIONAL CONTEXT: this is the compliant replacement target's
//! end-to-end byte-equivalence after the 2026-12-08 DeepSeek halt —
//! same io-signature model class, non-DeepSeek corpus, no ds_* paths.
//!
//! HEAVY: the walk is ~700 s wall + ~5.7 GB RSS — the standing
//! one-instance rule (never two chains at once) makes it an explicit
//! #[ignore] gate; the recorded invocation:
//!
//!   cargo test --release --test vpux_qwen_full_blob_gate -- --ignored
//!
//! (run it TWICE — the round-20 close's determinism protocol).

use std::path::PathBuf;
use std::process::Command;

/// The frozen golden's sha256 (docs/vpux-qwen-golden.md (b): the
/// release-wheel vcl blob, byte-stable across two oracle runs,
/// FROZEN read-only).
const GOLDEN_SHA256: &str = "9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13";

/// The golden blob size (bytes).
const GOLDEN_SIZE: usize = 1_530_556_736;

fn sha256_file(path: &std::path::Path) -> String {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("sha256sum (the gate's own hash tool)");
    assert!(out.status.success(), "sha256sum failed");
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .expect("the hash word")
        .to_string()
}

/// THE QWEN FULL-BLOB BYTE GATE: the full-chain emission is
/// IDENTICAL to the frozen golden — every section, every byte of the
/// 1.5-GB blob.
#[test]
#[ignore = "the qwen full-chain blob gate: ~700 s wall + ~5.7 GB RSS, one instance at a time"]
fn the_qwen_full_blob_is_identical_to_the_golden() {
    let model = PathBuf::from(format!("{}/.cache/zeolite/qwen25-1.5b/genai", env!("HOME")));
    let golden_path = model.join("qwen-genai.blob");
    let out_dir = PathBuf::from(format!("{}/.cache/zeolite/refdump/qwen", env!("HOME")));
    // scripts/qg-walk.sh's census stubs — the walk's intermediate
    // boundary gates (the full RECORDED knob set; the walk stops
    // early without them)
    let census_dir = out_dir.join("census");
    std::fs::create_dir_all(&census_dir).expect("the census dir");
    let ours_path = out_dir.join("qwen-ours-gate.blob");
    std::fs::create_dir_all(&out_dir).expect("the refdump out dir");

    // the frozen golden must BE the frozen golden — the gate is keyed
    // on the pinned hash, not on whatever file sits at the path
    let golden_meta = std::fs::metadata(&golden_path)
        .expect("the frozen qwen golden (~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob)");
    assert_eq!(
        golden_meta.len() as usize,
        GOLDEN_SIZE,
        "the frozen golden's size moved"
    );
    let golden_sha = sha256_file(&golden_path);
    assert_eq!(
        golden_sha, GOLDEN_SHA256,
        "the frozen golden's sha256 moved — the gate's pin is stale"
    );

    // OURS: the recorded full-chain protocol (scripts/qg-walk.sh's
    // knob set). The host build semaphore caps every test process at
    // 6 GB SOFT VIRTUAL — the chain peaks at 5.7 GB RSS (well over
    // that in mappings) and dies SILENTLY (exit 0, no blob) under the
    // cap, and systemd-run --scope children INHERIT the caller's
    // rlimits — so the test raises its own soft limit first (the same
    // uncapped-shell condition scripts/qg-walk.sh runs under), then
    // rides the heavy-run cgroup runner (MemoryMax 19G) for the RSS
    // blast protection. The FULL qg-walk knob set below is REQUIRED —
    // the walk stops early (exit 0, no blob) without the census envs.
    // The round-19 debug probes stay OFF — the censuses and probes
    // are byte-neutral, pinned rounds 5-19)
    let _ = std::fs::remove_file(&ours_path);
    let run_line = |heavy: bool| {
        let xml = model.join("openvino_model.xml").display().to_string();
        let binpath = model.join("openvino_model.bin").display().to_string();
        if heavy {
            format!(
                "ulimit -Sv 19922944 2>/dev/null || true; \
                 exec systemd-run --user --scope -q -p MemoryMax=19G \
                 -p MemorySwapMax=4G '{}' vpux-dsie '{}' '{}'",
                env!("CARGO_BIN_EXE_zeolite"),
                xml,
                binpath
            )
        } else {
            format!(
                "ulimit -Sv 19922944 2>/dev/null || true; \
                 exec '{}' vpux-dsie '{}' '{}'",
                env!("CARGO_BIN_EXE_zeolite"),
                xml,
                binpath
            )
        }
    };
    let use_cgroup = Command::new("systemd-run")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let status = Command::new("bash")
        .arg("-c")
        .arg(run_line(use_cgroup))
        .env(
            "ZEOLITE_DSIE_NCE_CENSUS",
            census_dir.join("qwen-nce-exit.txt"),
        )
        .env(
            "ZEOLITE_DSIE_SHAVE_CENSUS",
            census_dir.join("qwen-shave-exit.txt"),
        )
        .env(
            "ZEOLITE_DSIE_DHW_CENSUS",
            census_dir.join("qwen-dhw-entry.txt"),
        )
        .env("ZEOLITE_DSIE_DHW_WALK", "1")
        .env(
            "ZEOLITE_DSIE_DHW_EXIT_CENSUS",
            census_dir.join("qwen-dhw-exit.txt"),
        )
        .env("ZEOLITE_DSIE_BUFFERIZE", "1")
        .env(
            "ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS",
            census_dir.join("qwen-bufferize-exit.txt"),
        )
        .env("ZEOLITE_DSIE_BACKEND", "1")
        .env("ZEOLITE_DSIE_BACKEND_CENSUS", "14")
        .env("ZEOLITE_DSIE_BLOB", &ours_path)
        .status()
        .expect("the zeolite vpux-dsie full-chain walk");
    assert!(status.success(), "the full-chain walk failed");

    // the walk must have EMITTED the full-size blob — a truncated or
    // missing emission fails LOUDLY here (a silent-failure class the
    // 6-GB-cap repro surfaced: the chain can exit 0 without a blob)
    let ours_meta = std::fs::metadata(&ours_path)
        .expect("the walk emitted no blob — the chain truncated silently");
    assert_eq!(
        ours_meta.len() as usize,
        GOLDEN_SIZE,
        "the emitted blob's size moved — the chain diverged structurally"
    );

    // THE BYTE GATE: sha-identical to the frozen golden
    let ours_sha = sha256_file(&ours_path);
    assert_eq!(
        ours_sha, GOLDEN_SHA256,
        "the qwen blob diverged from the golden — the campaign's gate is RED"
    );

    // and the canonical verdict through the same gate CLI the ledger
    // used: `zeolite vpux-diff` must print IDENTICAL
    let diff = Command::new(env!("CARGO_BIN_EXE_zeolite"))
        .arg("vpux-diff")
        .arg(&ours_path)
        .arg(&golden_path)
        .output()
        .expect("zeolite vpux-diff");
    assert!(diff.status.success(), "vpux-diff failed");
    let rendered = String::from_utf8_lossy(&diff.stdout);
    assert!(
        rendered.trim_start().starts_with("IDENTICAL"),
        "the qwen blob's vpux-diff verdict is not IDENTICAL:\n{rendered}"
    );
}
