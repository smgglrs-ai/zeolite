//! The lit-test porting harness (stage39-lit) — the verification
//! framework's per-pass ground truth at scale.
//!
//! RATIONALE (docs/vpux-coverage-census.md §5): the five corpus byte
//! gates prove aggregate equivalence on five models, but the corpus
//! never carries the full op surface — and corpus goldens do not scale
//! to 100% coverage. The reference compiler's OWN lit-test tree
//! (npu_compiler/tests/lit, 1,909 .mlir files) is the only per-pass
//! ground truth at scale: every pass has RUN-line-driven tests with
//! FileCheck expectations written by the pass's own authors.
//!
//! This module runs those tests against OUR translated passes:
//!
//!   1. `filecheck` — the FileCheck-subset matcher (CHECK / -NEXT /
//!      -SAME / -NOT / -LABEL / -COUNT-N / -DAG / {LITERAL}), cited
//!      from the LLVM FileCheck docs.
//!   2. `mlir` — the mlir-text parser (the vpux pretty-assembly subset
//!      the IE canonicalize family uses) onto the arena IrContext, and
//!      the printer back to the same grammar so the reference's own
//!      CHECK lines gate our output.
//!   3. `run_file` — the runner: split the test file
//!      (`--split-input-file` semantics, the `// -----` marker), parse
//!      each split, run OUR pass, print, check the split's directives.
//!
//! HARD RULE (TRANSLATION_PLAN.md 1:1): a ported test's expectations
//! are the reference's own CHECK lines — never rewritten. A test we
//! cannot express (parser gap) or that fails (real divergence) is
//! RECORDED as a finding, never weakened or skipped silently.

pub mod filecheck;
pub mod mlir;

use crate::vpux::passes::{Pass, PassContext};

/// One test case's outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LitStatus {
    /// The split parsed, the pass ran, and every CHECK directive
    /// matched our printed output.
    Pass,
    /// The split's input uses an mlir form the parser does not support
    /// (recorded with the form's name — a parser-work item, not a pass
    /// divergence).
    ParseUnsupported(String),
    /// A malformed input (not expected on reference files).
    ParseMalformed(String),
    /// The pass run itself errored.
    PassError(String),
    /// CHECK failures (real divergences OR print-form gaps — the
    /// failure list carries the distinguishing message).
    CheckFail(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct LitCaseResult {
    /// The source .mlir file's path (relative name).
    pub file: String,
    /// The split's func symbol (the CHECK-LABEL anchor).
    pub label: String,
    /// 1-based split index in the file.
    pub split_index: usize,
    pub status: LitStatus,
}

/// The `// -----` split marker (mlir's --split-input-file).
fn split_input(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in text.lines() {
        if line.trim() == "// -----" {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    out.push(cur);
    // drop empty splits (leading license header / trailing marker)
    while out.len() > 1 && out.last().map(|s| s.trim().is_empty()).unwrap_or(false) {
        out.pop();
    }
    out
}

/// The raw `--split-input-file` chunks (exposed for the portability
/// scan — run_file uses this internally).
pub fn mlir_split_for_scan(text: &str) -> Vec<String> {
    split_input(text)
}

/// The split's func symbol (for reporting).
fn split_label(split: &mlir::LitSplit) -> String {
    match split.ctx.get_attr(split.func, "sym_name") {
        Some(crate::vpux::ir::Attribute::Str(s)) => s.clone(),
        _ => format!("split{}", split.func.0),
    }
}

/// Run one ported lit file end-to-end against OUR pass: per split,
/// parse -> run -> print -> check that split's directives.
///
/// NOTE vs lit's exact semantics: lit concatenates all splits' outputs
/// and runs FileCheck once; we check PER SPLIT (equivalent when every
/// split anchors its directives with CHECK-LABEL of its function — the
/// form the IE canonicalize family uses throughout). The divergence is
/// recorded here; a cross-split-checking file would surface as an
/// unexpected failure.
pub fn run_file(file_name: &str, text: &str, pass: &mut dyn Pass) -> Vec<LitCaseResult> {
    run_file_chain(file_name, text, &mut [pass])
}

/// Run one ported lit file end-to-end against a CHAIN of our passes
/// (the reference RUN lines that pipe several passes — e.g.
/// `--fuse-rmsnorm --canonicalize`): per split, parse -> run each
/// pass in order -> print -> check that split's directives.
pub fn run_file_chain(
    file_name: &str,
    text: &str,
    passes: &mut [&mut dyn Pass],
) -> Vec<LitCaseResult> {
    run_file_chain_opts(file_name, text, passes, &[])
}

/// run_file_chain with the `--init-compiler="... K=V"` stamp: the RUN
/// lines that set pipeline options on the CLI (e.g. the sep-enabled
/// files' `enable-experimental-se-ptrs-operations=true`) reach the
/// passes through the module's config.PipelineOptions — the stamp
/// vpux-opt's SetupPipelineOptionsPass creates
/// (VPU/transforms/passes/setup_pipeline_options.cpp:73-89) and the
/// config readers see (config/utils/config_option_utils.cpp). The
/// stamped op carries no lit_verbatim print form (the reference's own
/// CHECK lines never reference it).
pub fn run_file_chain_opts(
    file_name: &str,
    text: &str,
    passes: &mut [&mut dyn Pass],
    init_options: &[(&str, &str)],
) -> Vec<LitCaseResult> {
    let empty: Vec<(&str, &str)> = Vec::new();
    let init_options = if init_options.is_empty() {
        &empty
    } else {
        init_options
    };
    let mut results = Vec::new();
    for (i, split_text) in split_input(text).into_iter().enumerate() {
        let directives = filecheck::extract_directives(&split_text);
        if directives.is_empty() {
            continue; // not a test split (e.g. the license header)
        }
        let mut parsed = mlir::parse_split(&split_text);
        let label = parsed.as_ref().ok().map(split_label);
        let status = match parsed {
            Err(ref e) => match e {
                mlir::LitError::Unsupported(what) => LitStatus::ParseUnsupported(what.clone()),
                mlir::LitError::Malformed(what) => LitStatus::ParseMalformed(what.clone()),
            },
            Ok(ref mut split) => {
                if !init_options.is_empty() {
                    stamp_init_options(&mut split.ctx, init_options);
                }
                let mut err = None;
                for pass in passes.iter_mut() {
                    if let Err(e) = pass.run(&mut split.ctx, &PassContext::default()) {
                        err = Some(e.message);
                        break;
                    }
                }
                match err {
                    Some(e) => LitStatus::PassError(e),
                    None => {
                        let out = mlir::print_split(split);
                        if std::env::var("ZEOLITE_LIT_DUMP").is_ok() {
                            eprintln!("== {file_name} split {} output ==\n{out}", i + 1);
                        }
                        match filecheck::check(&out, &directives) {
                            Ok(()) => LitStatus::Pass,
                            Err(fails) => {
                                LitStatus::CheckFail(fails.iter().map(|f| f.to_string()).collect())
                            }
                        }
                    }
                }
            }
        };
        // one result per FUNC in the split — the multi-func splits the
        // reference files carry (a split without `// -----` markers
        // between its funcs, checked as one unit against the whole
        // split's directives) keep the per-case census keys per func
        let mut labels = vec![label.unwrap_or_else(|| format!("split#{i}"))];
        if let Ok(split) = &parsed {
            let funcs = split
                .ctx
                .get_ops_by_name(split.ctx.module_block(), "func", "func");
            if funcs.len() > 1 {
                labels = funcs
                    .into_iter()
                    .map(|f| match split.ctx.get_attr(f, "sym_name") {
                        Some(crate::vpux::ir::Attribute::Str(s)) => s.clone(),
                        _ => format!("split{}", f.0),
                    })
                    .collect();
            }
        }
        for label in labels {
            results.push(LitCaseResult {
                file: file_name.to_string(),
                label,
                split_index: i + 1,
                status: status.clone(),
            });
        }
    }
    results
}

/// The init-compiler stamp: the config.PipelineOptions op carrying
/// each RUN-line option as an attr (the config.Option the reference's
/// SetupPipelineOptionsPass creates from the CLI flags).
fn stamp_init_options(ctx: &mut crate::vpux::ir::IrContext, options: &[(&str, &str)]) {
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};
    let mb = ctx.module_block();
    let op = {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb)
    };
    for (k, v) in options {
        let attr = match *v {
            "true" => Attribute::Bool(true),
            "false" => Attribute::Bool(false),
            other => match other.parse::<i64>() {
                Ok(n) => Attribute::Int {
                    value: n,
                    width: 64,
                },
                Err(_) => Attribute::Str((*other).to_string()),
            },
        };
        ctx.set_attr(op, k, attr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_input_marker() {
        let parts = split_input("a\n// -----\nb\n// -----\n");
        // the trailing marker's empty split is dropped (lit semantics)
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], "a\n");
        assert_eq!(parts[1], "b\n");
    }

    #[test]
    fn license_header_is_skipped() {
        // a file whose first split has no directives contributes no case
        let results = run_file(
            "t.mlir",
            "//\n// license\n//\n",
            &mut crate::vpux::passes::canonicalizer::CanonicalizerPass,
        );
        assert!(results.is_empty());
    }
}
