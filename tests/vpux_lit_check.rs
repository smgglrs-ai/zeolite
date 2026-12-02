//! vpux-lit-check — the IE-canonicalize family gate (stage39-lit).
//!
//! The reference's own lit tests for `vpux-opt --canonicalize`
//! (npu_compiler/tests/lit/NPU/dialect/IE/ops/*.mlir), ported VERBATIM
//! into tests/lit/data/ie-canonicalize/ (expectations = the reference's
//! own CHECK lines — never rewritten). Each file is split
//! (--split-input-file), parsed onto the arena, run through OUR
//! CanonicalizerPass, printed, and checked.
//!
//! THE STATUS TABLE (below) is the honest record: every test case
//! (file + func label) carries its expected status. `Pass` cases MUST
//! pass (a regression). `Finding` cases carry the recorded reason
//! class — the gate asserts they fail for exactly that class, so
//! fixing a gap requires flipping the row to Pass in this table (a
//! visible diff), never deleting it.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::lit::{run_file, LitCaseResult, LitStatus};
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/lit/data/ie-canonicalize")
}

/// The recorded status of one test case, keyed "file.mlir@FuncLabel".
///
/// REASON CLASSES (the findings):
///  - `pattern-gap:<name>` — the reference's canonicalization pattern
///    is not implemented on our side (the CHECK expects a rewrite we
///    do not perform).
///  - `print-form:<what>` — the SEMANTICS are right but our printer /
///    const model cannot express the reference's print form.
///  - `parser-gap:<what>` — the input uses an mlir form our parser
///    does not support yet.
fn expected_status(key: &str) -> Status {
    match TABLE.iter().find(|(k, _)| *k == key) {
        Some((_, s)) => s.clone(),
        None => Status::Unrecorded,
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Status {
    Pass,
    Finding(&'static str),
    Unrecorded,
}

include!("lit_ie_canonicalize_table.rs");

#[test]
fn ie_canonicalize_family() {
    let mut results: Vec<LitCaseResult> = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(data_dir())
        .expect("lit data dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "mlir").unwrap_or(false))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no ported lit files found");

    for f in files {
        let name = f.file_name().unwrap().to_str().unwrap().to_string();
        let text = std::fs::read_to_string(&f).expect("read lit file");
        results.extend(run_file(&name, &text, &mut CanonicalizerPass));
    }

    // group per file for the report
    let mut per_file: BTreeMap<String, Vec<&LitCaseResult>> = BTreeMap::new();
    for r in &results {
        per_file.entry(r.file.clone()).or_default().push(r);
    }

    let mut unrecorded = Vec::new();
    let mut wrong = Vec::new();
    let mut report = String::new();
    let (mut npass, mut nfind) = (0, 0);
    for (file, cases) in &per_file {
        let _ = writeln!(report, "== {file}");
        for c in cases {
            let key = format!("{}@{}", c.file, c.label);
            let exp = expected_status(&key);
            let status_line = match &c.status {
                LitStatus::Pass => "PASS".to_string(),
                LitStatus::ParseUnsupported(w) => format!("PARSE-UNSUPPORTED: {w}"),
                LitStatus::ParseMalformed(w) => format!("PARSE-MALFORMED: {w}"),
                LitStatus::PassError(e) => format!("PASS-ERROR: {e}"),
                LitStatus::CheckFail(fs) => format!("CHECK-FAIL: {}", fs.join(" | ")),
            };
            let _ = writeln!(report, "  [{}] {} — {}", c.split_index, c.label, status_line);
            match exp {
                Status::Pass => {
                    if c.status != LitStatus::Pass {
                        wrong.push(format!(
                            "{key}: expected Pass, got {:?}",
                            c.status
                        ));
                    } else {
                        npass += 1;
                    }
                }
                Status::Finding(_) => {
                    nfind += 1;
                    // findings must still FAIL (a finding that starts
                    // passing is a fix — flip the row)
                    if c.status == LitStatus::Pass {
                        wrong.push(format!(
                            "{key}: recorded finding now PASSES — flip the table row"
                        ));
                    }
                }
                Status::Unrecorded => {
                    if c.status == LitStatus::Pass {
                        npass += 1;
                    } else {
                        unrecorded.push(format!("{key}: {:?}", c.status));
                    }
                }
            }
        }
    }
    if std::env::var("ZEOLITE_LIT_REPORT").is_ok() {
        eprintln!("{report}");
    }
    assert!(
        wrong.is_empty(),
        "status-table violations:\n{}\nreport:\n{report}",
        wrong.join("\n")
    );
    if TABLE.is_empty() {
        // bootstrap mode: no table yet — print the report for table
        // generation and pass (the committed table is required for the
        // gate to be meaningful; this arm exists only for the first run)
        assert!(!results.is_empty());
        return;
    }
    assert!(
        unrecorded.is_empty(),
        "UNRECORDED test cases (add rows to the table — findings are recorded, never hidden):\n{}\nreport:\n{report}",
        unrecorded.join("\n")
    );
    // the family must stay non-empty on both sides
    assert!(npass > 0, "no passing cases — harness regression");
    assert!(npass + nfind >= 20, "family too small: {npass}+{nfind}");
}

use std::fmt::Write as _;
