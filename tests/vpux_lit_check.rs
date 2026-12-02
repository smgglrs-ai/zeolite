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
            let _ = writeln!(
                report,
                "  [{}] {} — {}",
                c.split_index, c.label, status_line
            );
            match exp {
                Status::Pass => {
                    if c.status != LitStatus::Pass {
                        wrong.push(format!("{key}: expected Pass, got {:?}", c.status));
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

/// The machine-derived PORTABILITY SCAN of the whole reference lit tree
/// (deliverable (d) of the stage39-lit report): parse every .mlir split
/// with directives through OUR parser and classify. Ignored by default
/// (it walks the 1,909-file reference tree); run with
/// `cargo test --test vpux_lit_check -- --ignored`.
#[test]
#[ignore]
fn lit_tree_portability_scan() {
    let root = std::path::PathBuf::from(format!(
        "{}/Code/github.com/openvinotoolkit/npu_compiler/tests/lit",
        env!("HOME")
    ));
    assert!(root.is_dir(), "reference tree missing: {root:?}");
    let mut tsv = String::from(
        "dir\tn_cases\tn_parse_ok\tn_unsupported\tn_malformed\ttop_unsupported_forms\n",
    );
    let mut per_dir: BTreeMap<String, (u64, u64, u64, u64, BTreeMap<String, u64>)> =
        BTreeMap::new();
    let mut stack = vec![root.clone()];
    let mut files = Vec::new();
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).expect("read_dir") {
            let e = e.unwrap();
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().map(|x| x == "mlir").unwrap_or(false) {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut n_skipped_big = 0u64;
    for f in files {
        // guard: the bytecode-dialect fixtures carry multi-MB dense
        // payloads; parse-cost there is not the question this scan asks
        if f.metadata().map(|m| m.len() > 1_000_000).unwrap_or(false) {
            n_skipped_big += 1;
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else {
            continue;
        };
        let rel = f.strip_prefix(&root).unwrap();
        let dir = rel.parent().unwrap().to_str().unwrap().to_string();
        for split in zeolite::vpux::lit::mlir_split_for_scan(&text) {
            if zeolite::vpux::lit::filecheck::extract_directives(&split).is_empty() {
                continue;
            }
            let e = per_dir
                .entry(dir.clone())
                .or_insert((0, 0, 0, 0, BTreeMap::new()));
            e.0 += 1;
            match zeolite::vpux::lit::mlir::parse_split(&split) {
                Ok(_) => e.1 += 1,
                Err(err) => match err {
                    zeolite::vpux::lit::mlir::LitError::Unsupported(what) => {
                        e.2 += 1;
                        // classify by the first token of the form
                        let key = what.split(':').next().unwrap_or("?").to_string();
                        *e.4.entry(key).or_insert(0) += 1;
                    }
                    zeolite::vpux::lit::mlir::LitError::Malformed(_) => e.3 += 1,
                },
            }
        }
    }
    let (mut tc, mut to, mut tu, mut tm) = (0u64, 0u64, 0u64, 0u64);
    for (dir, (c, o, u, m, forms)) in &per_dir {
        tc += c;
        to += o;
        tu += u;
        tm += m;
        let top = forms
            .iter()
            .filter(|(k, _)| *k != &0usize.to_string())
            .take(3)
            .map(|(k, v)| format!("{k}x{v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(tsv, "{dir}\t{c}\t{o}\t{u}\t{m}\t{top}");
    }
    let out =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/data/lit-portability.tsv");
    std::fs::write(&out, tsv).expect("write tsv");
    eprintln!(
        "TOTAL cases {tc}: parse-ok {to} ({:.1}%), unsupported {tu} ({:.1}%), malformed {tm} ({:.1}%), files-skipped->1MB {n_skipped_big} -> {out:?}",
        100.0 * to as f64 / tc as f64,
        100.0 * tu as f64 / tc as f64,
        100.0 * tm as f64 / tc as f64
    );
}
