//! vpux-lit-check — the lit family gates (stage39-lit + the stage40
//! rounds).
//!
//! The reference's own lit tests (npu_compiler/tests/lit/NPU/...),
//! ported VERBATIM into tests/lit/data/<family>/ (expectations = the
//! reference's own CHECK lines — never rewritten). Each file is split
//! (--split-input-file), parsed onto the arena, run through OUR pass
//! chain, printed, and checked.
//!
//! THE STATUS TABLES (per family) are the honest record: every test
//! case (file + func label) carries its expected status. `Pass` cases
//! MUST pass (a regression). `Finding` cases carry the recorded
//! reason class — the gate asserts they fail, so fixing a gap
//! requires flipping the row to Pass in the table (a visible diff),
//! never deleting it.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::lit::{run_file_chain_opts, LitCaseResult, LitStatus};
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::Pass;

#[allow(dead_code)]
fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/lit/data/ie-canonicalize")
}

/// The recorded status of one test case, keyed "file.mlir@FuncLabel".
///
/// REASON CLASSES (the findings):
///  - `pattern-gap:<name>` — the reference's pattern is not
///    implemented on our side (the CHECK expects a rewrite we do not
///    perform).
///  - `pattern-divergence:<w>` — our pattern fires differently than
///    the reference's.
///  - `print-form:<what>` — the SEMANTICS are right but our printer /
///    const model cannot express the reference's print form.
///  - `parser-gap:<what>` — the input uses an mlir form our parser
///    does not support yet.
#[allow(dead_code)]
fn expected_status(key: &str) -> Status {
    match TABLE.iter().find(|(k, _)| *k == key) {
        Some((_, s)) => s.clone(),
        None => Status::Unrecorded,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Pass,
    Finding(&'static str),
    Unrecorded,
}

include!("lit/ie_canonicalize_table.rs");

/// The generic family gate: run every ported .mlir in
/// tests/lit/data/<dir>/ through the pass chain, classify each case
/// against the family's status table (Pass rows are the regression
/// net; Finding rows assert the recorded divergence still fails).
fn family_gate(dir: &str, table: &[(&str, Status)], passes: &mut [&mut dyn Pass]) {
    family_gate_min(dir, table, passes, 20)
}

/// family_gate with an explicit minimum-case floor (the small
/// sibling families — e.g. the 7-case transpose variant — legitimately
/// sit under the default 20).
fn family_gate_min(
    dir: &str,
    table: &[(&str, Status)],
    passes: &mut [&mut dyn Pass],
    min_cases: usize,
) {
    family_gate_opts(dir, table, passes, min_cases, &|_| Vec::new())
}

/// family_gate_min with the per-file `--init-compiler` options (the
/// RUN lines that stamp pipeline options on the CLI — the sep-enabled
/// platform variants). The resolver maps a file name to its options;
/// files it returns empty for run bare.
fn family_gate_opts(
    dir: &str,
    table: &[(&str, Status)],
    passes: &mut [&mut dyn Pass],
    min_cases: usize,
    file_options: &dyn Fn(&str) -> Vec<(&'static str, &'static str)>,
) {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/lit/data")
        .join(dir);
    let mut results: Vec<LitCaseResult> = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(&data)
        .unwrap_or_else(|_| panic!("lit data dir {data:?}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "mlir").unwrap_or(false))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no ported lit files found in {data:?}");

    for f in files {
        let name = f.file_name().unwrap().to_str().unwrap().to_string();
        let text = std::fs::read_to_string(&f).expect("read lit file");
        let opts = file_options(&name);
        results.extend(run_file_chain_opts(&name, &text, passes, &opts));
    }

    let mut per_file: BTreeMap<String, Vec<&LitCaseResult>> = BTreeMap::new();
    for r in &results {
        per_file.entry(r.file.clone()).or_default().push(r);
    }

    let expected_status = |key: &str| -> Status {
        match table.iter().find(|(k, _)| *k == key) {
            Some((_, s)) => s.clone(),
            None => Status::Unrecorded,
        }
    };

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
    if table.is_empty() {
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
    assert!(
        npass + nfind >= min_cases,
        "family too small: {npass}+{nfind}"
    );
}

#[test]
fn ie_canonicalize_family() {
    family_gate("ie-canonicalize", TABLE, &mut [&mut CanonicalizerPass]);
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
    // The malformed-reason histogram counter (kept as a struct so the
    // match arm below can mutate through the map entry).
    struct MalformedCount {
        count: u64,
        example: Option<String>,
    }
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
    let mut malformed_hist: BTreeMap<String, MalformedCount> = BTreeMap::new();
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
                    zeolite::vpux::lit::mlir::LitError::Malformed(m) => {
                        e.3 += 1;
                        // key: the reason class +, for stmt-shaped
                        // messages, the op name after `%r = `
                        let head = m.split(':').next().unwrap_or("?").to_string();
                        let key = match m.find(" = ") {
                            Some(p)
                                if m[..p].starts_with("missing type sig")
                                    || m[..p].starts_with("op stmt")
                                    || m[..p].starts_with("op name") =>
                            {
                                let rhs = &m[p + 3..];
                                let tok = rhs
                                    .split(|c: char| c == '(' || c == ' ' || c == '{')
                                    .next()
                                    .unwrap_or("?")
                                    .to_string();
                                format!("{head}:{tok}")
                            }
                            _ => head,
                        };
                        let ent = malformed_hist.entry(key).or_insert(MalformedCount {
                            count: 0,
                            example: None,
                        });
                        ent.count += 1;
                        if ent.example.is_none() {
                            ent.example = Some(format!("{} | {}", f.display(), m));
                        }
                    }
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
    if std::env::var("ZEOLITE_LIT_MALFORMED").is_ok() {
        let mut hist: Vec<(&String, &MalformedCount)> = malformed_hist.iter().collect();
        hist.sort_by_key(|(_, c)| std::cmp::Reverse(c.count));
        eprintln!("MALFORMED reasons (first token):");
        for (k, ent) in hist.iter().take(30) {
            eprintln!(
                "  {k}x{}  e.g. {}",
                ent.count,
                ent.example.as_deref().unwrap_or("")
            );
        }
    }
    eprintln!(
        "TOTAL cases {tc}: parse-ok {to} ({:.1}%), unsupported {tu} ({:.1}%), malformed {tm} ({:.1}%), files-skipped->1MB {n_skipped_big} -> {out:?}",
        100.0 * to as f64 / tc as f64,
        100.0 * tu as f64 / tc as f64,
        100.0 * tm as f64 / tc as f64
    );
}

include!("lit/convert_to_scale_shift_table.rs");
include!("lit/propagate_affine_reshape_table.rs");
include!("lit/propagate_affine_reshape_transpose_table.rs");
include!("lit/fuse_rms_norm_table.rs");
include!("lit/convert_paddings_to_floor_mode_table.rs");
include!("lit/convert_negative_pad_to_slice_table.rs");
include!("lit/convert_non_constant_pad_to_slice_and_concat_table.rs");
include!("lit/convert_pad_to_concat_table.rs");
include!("lit/convert_nearest_to_broadcast_or_strided_concat_table.rs");
include!("lit/convert_bilinear_to_strided_concat_and_conv_table.rs");
include!("lit/convert_upsampling_to_strided_concat_table.rs");
include!("lit/legalize_dilated_conv_table.rs");
include!("lit/convert_transposedconv_to_conv_table.rs");
include!("lit/convert_grouptransposedconv_to_groupconv_table.rs");
include!("lit/convert_grouptransposedconv_to_transposedconv_table.rs");
include!("lit/convert_groupconv_to_conv_table.rs");
include!("lit/convert_depth2space_table.rs");
include!("lit/convert_space2depth_table.rs");
include!("lit/convert_split_concat_to_affinereshape_table.rs");
include!("lit/reassociate_multiply_table.rs");
include!("lit/swap_d2s_and_scale_shift_table.rs");
include!("lit/swap_pad_table.rs");
include!("lit/convert_grn_to_normalize_l2_table.rs");
include!("lit/convert_subtract_to_negative_add_table.rs");
include!("lit/optimize_op_slice_table.rs");
include!("lit/swap_transpose_concat_table.rs");
include!("lit/convert_d2s_to_transpose_conv_table.rs");
include!("lit/convert_reverse_to_dw_conv_table.rs");
include!("lit/convert_gather_elements_to_gather_table.rs");
include!("lit/convert_to_spatial_op_table.rs");
include!("lit/convert_divide_to_multiply_table.rs");

#[test]
fn convert_paddings_to_floor_mode_family() {
    // the reference RUN line: --convert-paddings-to-floor-mode
    family_gate_min(
        "convert-paddings-to-floor-mode",
        CONVERT_PADDINGS_TO_FLOOR_MODE_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_paddings_to_floor_mode::ConvertPaddingsToFloorModePass,
        ],
        6,
    );
}

#[test]
fn convert_negative_pad_to_slice_family() {
    // the reference RUN line: --convert-negative-pad-to-slice
    family_gate_min(
        "convert-negative-pad-to-slice",
        CONVERT_NEGATIVE_PAD_TO_SLICE_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_negative_pad_to_slice::ConvertNegativePadToSlicePass,
        ],
        11,
    );
}

#[test]
fn convert_non_constant_pad_to_slice_and_concat_family() {
    // the reference RUN line: --convert-non-constant-pad-to-slice-and-concat
    family_gate_min(
        "convert-non-constant-pad-to-slice-and-concat",
        CONVERT_NON_CONSTANT_PAD_TO_SLICE_AND_CONCAT_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_non_constant_pad_to_slice_and_concat::ConvertNonConstantPadToSliceAndConcatPass,
        ],
        6,
    );
}

#[test]
fn convert_pad_to_concat_family() {
    // the reference RUN line: --convert-pad-to-concat
    family_gate_min(
        "convert-pad-to-concat",
        CONVERT_PAD_TO_CONCAT_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_pad_to_concat::ConvertPadToConcatPass],
        12,
    );
}

#[test]
fn convert_nearest_to_broadcast_or_strided_concat_family() {
    // the reference RUN line:
    // --convert-nearest-to-broadcast-or-strided-concat
    family_gate_min(
        "convert-nearest-to-broadcast-or-strided-concat",
        CONVERT_NEAREST_TO_BROADCAST_OR_STRIDED_CONCAT_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::ConvertNearestToBroadcastOrStridedConcatPass,
        ],
        16,
    );
}

#[test]
fn convert_bilinear_to_strided_concat_and_conv_family() {
    // the reference RUN line:
    // --convert-bilinear-to-strided-concat-and-conv --canonicalize
    family_gate_min(
        "convert-bilinear-to-strided-concat-and-conv",
        CONVERT_BILINEAR_TO_STRIDED_CONCAT_AND_CONV_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_bilinear_to_strided_concat_and_conv::ConvertBilinearToStridedConcatAndConvPass,
            &mut CanonicalizerPass,
        ],
        19,
    );
}

#[test]
fn convert_upsampling_to_strided_concat_family() {
    // the reference RUN line: --convert-upsampling-to-strided-concat
    // (the 37XX platform-variant file — the pass's only lit coverage)
    family_gate_min(
        "convert-upsampling-to-strided-concat",
        CONVERT_UPSAMPLING_TO_STRIDED_CONCAT_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_upsampling_to_strided_concat::ConvertUpsamplingToStridedConcatPass,
        ],
        9,
    );
}

#[test]
fn legalize_dilated_conv_family() {
    // the reference RUN lines: --legalize-dilated-conv; the
    // sep-enabled variant's RUN line stamps
    // enable-experimental-se-ptrs-operations=true through
    // --init-compiler (the family's other files run bare)
    family_gate_opts(
        "legalize-dilated-conv",
        LEGALIZE_DILATED_CONV_TABLE,
        &mut [&mut zeolite::vpux::passes::legalize_dilated_conv::LegalizeDilatedConvolutionPass],
        11,
        &|file| {
            if file == "legalize_dilated_conv_sep_enabled_40XX+.mlir" {
                vec![("EnableExperimentalSEPtrsOperations", "true")]
            } else {
                Vec::new()
            }
        },
    );
}

#[test]
fn convert_transposed_conv_to_conv_family() {
    // the reference RUN lines:
    // --convert-transposed-conv-to-conv (both files carry their own
    // config.PipelineOptions blocks for the SEPtrs cases)
    family_gate_min(
        "convert-transposed-conv-to-conv",
        CONVERT_TRANSPOSEDCONV_TO_CONV_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_transposedconv_to_conv::ConvertTransposedConv2DToConv2DPass,
        ],
        12,
    );
}

#[test]
fn convert_group_transposed_conv_to_groupconv_family() {
    // the reference RUN line:
    // --convert-group-transposed-conv-to-groupconv
    family_gate_min(
        "convert-group-transposed-conv-to-groupconv",
        CONVERT_GROUPTRANSPOSEDCONV_TO_GROUPCONV_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_grouptransposedconv_to_groupconv::ConvertGroupTransposedConvToGroupConvPass,
        ],
        6,
    );
}

#[test]
fn convert_group_transposed_conv_to_transposed_conv_family() {
    // the reference RUN line (the 37XX_40XX_50XX_60XX file — the
    // pass's only lit coverage): --init-compiler="...
    // enable-se-ptrs-operations=true"
    // --convert-group-transposed-conv-to-transposed-conv --canonicalize
    family_gate_opts(
        "convert-group-transposed-conv-to-transposed-conv",
        CONVERT_GROUPTRANSPOSEDCONV_TO_TRANSPOSEDCONV_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_grouptransposedconv_to_transposedconv::ConvertGroupTransposedConvToTransposedConvPass,
            &mut CanonicalizerPass,
        ],
        5,
        &|_| vec![("EnableSEPtrsOperations", "true")],
    );
}

#[test]
fn convert_group_conv_to_conv_family() {
    // the reference RUN line: --convert-groupconv-to-conv
    family_gate_min(
        "convert-groupconv-to-conv",
        CONVERT_GROUPCONV_TO_CONV_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_groupconv_to_conv::ConvertGroupConvToConvPass],
        17,
    );
}

#[test]
fn convert_depth2space_family() {
    // the reference RUN line: --convert-depthToSpace (the RUN line's
    // compilation-mode=DefaultHW is inert — the substrate pins it)
    family_gate_min(
        "convert-depth2space",
        CONVERT_DEPTH2SPACE_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_depth2space::ConvertDepth2SpaceLayerPass],
        1,
    );
}

#[test]
fn convert_space2depth_family() {
    // the reference RUN line: --convert-spaceToDepth (the 40XX+
    // platform-variant file — the pass's lit coverage at the pin)
    family_gate_min(
        "convert-space2depth",
        CONVERT_SPACE2DEPTH_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_space2depth::ConvertSpace2DepthLayerPass],
        4,
    );
}

#[test]
fn convert_split_concat_to_affinereshape_family() {
    // the reference RUN line: --convert-split-concat-to-affinereshape
    family_gate_min(
        "convert-split-concat-to-affinereshape",
        CONVERT_SPLIT_CONCAT_TO_AFFINERESHAPE_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_split_concat_to_affinereshape::ConvertSplitConcatToAffineReshapePass,
        ],
        1,
    );
}

#[test]
fn reassociate_multiply_family() {
    // the reference RUN line: --reassociate-multiply
    family_gate_min(
        "reassociate-multiply",
        REASSOCIATE_MULTIPLY_TABLE,
        &mut [&mut zeolite::vpux::passes::reassociate_multiply::ReassociateMultiplyPass],
        9,
    );
}

#[test]
fn swap_d2s_and_scale_shift_family() {
    // the reference RUN line: --swap-d2s-and-scale-shift
    family_gate_min(
        "swap-d2s-and-scale-shift",
        SWAP_D2S_AND_SCALE_SHIFT_TABLE,
        &mut [&mut zeolite::vpux::passes::swap_d2s_scale_shift::SwapD2SAndScaleShiftPass],
        1,
    );
}

#[test]
fn swap_pad_layer_family() {
    // the reference RUN line: --swap-pad-layer
    family_gate_min(
        "swap-pad-layer",
        SWAP_PAD_LAYER_TABLE,
        &mut [&mut zeolite::vpux::passes::swap_pad::SwapPadLayerPass],
        1,
    );
}

#[test]
fn convert_grn_to_normalizel2_family() {
    // the reference RUN line: --convert-grn-to-normalizel2
    family_gate_min(
        "convert-grn-to-normalizel2",
        CONVERT_GRN_TO_NORMALIZEL2_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_grn_to_normalize_l2::ConvertGRNToNormalizeL2Pass],
        2,
    );
}

#[test]
fn convert_subtract_to_add_family() {
    // the reference RUN line: --convert-subtract-to-add --canonicalize
    family_gate_min(
        "convert-subtract-to-add",
        CONVERT_SUBTRACT_TO_ADD_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_subtract_to_negative_add::ConvertSubtractToAddPass,
            &mut CanonicalizerPass,
        ],
        21,
    );
}

#[test]
fn optimize_op_slice_family() {
    // the reference RUN line: --optimize-op-slice
    family_gate_min(
        "optimize-op-slice",
        OPTIMIZE_OP_SLICE_TABLE,
        &mut [&mut zeolite::vpux::passes::optimize_op_slice::OptimizeOpSlicePass],
        31,
    );
}

#[test]
fn swap_transpose_concat_family() {
    // the reference RUN line: --swap-transpose-concat
    family_gate_min(
        "swap-transpose-concat",
        SWAP_TRANSPOSE_CONCAT_TABLE,
        &mut [&mut zeolite::vpux::passes::swap_transpose_with_concat::SwapTransposeConcatPass],
        2,
    );
}

#[test]
fn convert_d2s_to_transposed_conv_family() {
    // the reference RUN line: --convert-d2s-to-transposed-conv (the
    // 40XX platform variant — the family's only NPU4000 coverage)
    family_gate_min(
        "convert-d2s-to-transposed-conv",
        CONVERT_D2S_TO_TRANSPOSED_CONV_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_d2s_to_transpose_conv::ConvertDepth2SpaceToTransposedConvPass,
        ],
        3,
    );
}

#[test]
fn convert_reverse_to_dw_conv_family() {
    // the reference RUN line: --convert-reverse-to-dw-conv
    family_gate_min(
        "convert-reverse-to-dw-conv",
        CONVERT_REVERSE_TO_DW_CONV_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_reverse_to_dw_conv::ConvertReverseToDWConvPass],
        7,
    );
}

#[test]
fn convert_gather_elements_to_gather_family() {
    // the reference RUN line: --convert-gather-elements-to-gather
    family_gate_min(
        "convert-gather-elements-to-gather",
        CONVERT_GATHER_ELEMENTS_TO_GATHER_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_gather_elements_to_gather::ConvertGatherElementsToGatherPass,
        ],
        10,
    );
}

#[test]
fn convert_to_spatial_op_family() {
    // the reference RUN line: --init-compiler="... enable-se-ptrs-
    // operations=true" --convert-to-spatial-op --canonicalize — the
    // SEPtrs stamp registers TransposeRoll as in the reference run
    // (the resolver reproduces the --init-compiler options; the
    // canonicalizer contributes nothing this file's CHECKs pin)
    family_gate_opts(
        "convert-to-spatial-op",
        CONVERT_TO_SPATIAL_OP_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_to_spatial_op::ConvertToSpatialOpPass],
        11,
        &|_| {
            vec![
                ("EnableSEPtrsOperations", "true"),
                ("AllowCustomValues", "true"),
            ]
        },
    );
}

#[test]
fn convert_divide_to_multiply_family() {
    // the reference RUN line: --convert-divide-to-multiply --canonicalize
    family_gate_min(
        "convert-divide-to-multiply",
        CONVERT_DIVIDE_TO_MULTIPLY_TABLE,
        &mut [
            &mut zeolite::vpux::passes::convert_divide_to_multiply::ConvertDivideToMultiplyPass,
            &mut CanonicalizerPass,
        ],
        22,
    );
}

#[test]
fn convert_to_scale_shift_family() {
    family_gate(
        "convert-to-scale-shift",
        CONVERT_TO_SCALE_SHIFT_TABLE,
        &mut [&mut zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass],
    );
}

#[test]
fn propagate_affine_reshape_family() {
    family_gate(
        "propagate-affine-reshape",
        PROPAGATE_AFFINE_RESHAPE_TABLE,
        &mut [&mut zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass],
    );
}

#[test]
fn propagate_affine_reshape_transpose_family() {
    // the reference RUN line:
    // --propagate-affine-reshape --propagate-transpose --canonicalize
    family_gate_min(
        "propagate-affine-reshape-transpose",
        PROPAGATE_AFFINE_RESHAPE_TRANSPOSE_TABLE,
        &mut [
            &mut zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass,
            &mut zeolite::vpux::passes::propagate_transpose::PropagateTransposePass,
            &mut CanonicalizerPass,
        ],
        7,
    );
}

#[test]
fn fuse_rms_norm_family() {
    // the reference RUN line: --fuse-rmsnorm --canonicalize
    family_gate(
        "fuse-rms-norm",
        FUSE_RMS_NORM_TABLE,
        &mut [
            &mut zeolite::vpux::passes::fuse_rms_norm::FuseRMSNormPass,
            &mut CanonicalizerPass,
        ],
    );
}
