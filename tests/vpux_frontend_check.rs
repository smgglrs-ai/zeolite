//! vpux-frontend-check — the wave-2 gate: the OV IR reader + IE import
//! (src/vpux/frontend) characterized against the reference compiler's
//! observable output for the frozen corpus (docs/vpux-corpus.md).
//!
//! The reference characterization is derived from THREE independent sources:
//! 1. the corpus `.xml` layer census (the reference import is one IE op per
//!    non-Parameter/Result layer — frontend/IE.cpp:883-911 — so the xml
//!    counts ARE the reference op counts, modulo the op-name transcription
//!    this gate pins);
//! 2. the GOLDEN BLOBS' NETDESC sections (VPU_SHT_NETDESC, deserialized
//!    through the 1:1 vpux_hpi reader): the real compiler's own record of
//!    the network IO — names, shapes, element types — is ground truth for
//!    the imported module's NetworkInfo;
//! 3. the `.bin` bytes themselves: every const.Declare's content window must
//!    be byte-identical to the weights the real compiler consumed.
//!
//! The corpus lives under ~/.cache/zeolite/compiler-goldens/ (never /tmp);
//! the tests skip when it is absent. The DeepSeek entry's 1.1 GB .bin is
//! NEVER read (parse-only with an empty weights buffer).

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::elf::*;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::{IeAttr, IeModule};
use zeolite::vpux::frontend::marshal_ov_ir;
use zeolite::vpux::frontend::ov_ir::deserialize_ir_model_base;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux_hpi::deserialize_network_metadata;

fn corpus_dir() -> PathBuf {
    // Repo-first (tests/corpus — the five small pinned fixtures,
    // committed so the default-suite gates are hermetic and
    // CI-runnable; the first CI runs failed or vacuously skipped on
    // the corpus-absent runner — org #9 sweep, 24055fd), cache
    // fallback (the campaign working corpus incl. the GB-class
    // goldens). Callers append "corpus" — this returns the PARENT.
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
    if repo.join("corpus/zdec2.xml").is_file() {
        return repo;
    }
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn corpus(name: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    Some((xml, bin))
}

fn import_or_panic<'a>(xml: &'a [u8], bin: &'a [u8]) -> IeModule<'a> {
    let model = read_model(xml, bin).expect("read_model");
    match import_network(&model, None, &ImportNetworkConfig::default()) {
        Ok(m) => m,
        Err(e) => panic!("import_network failed: {e}"),
    }
}

/// The reference characterization, per entry: IE op name -> count.
/// Derived from the xml census (source 1) via the one-op-per-layer import
/// semantics; the op NAMES are the IE.cpp transcription (e.g. xml "SoftMax"
/// -> IE.SoftMax, xml "MaxPool" v8 -> IE.MaxPool8, xml "Const" ->
/// const.Declare).
fn expected_inventory(name: &str) -> BTreeMap<&'static str, u32> {
    let table: &[(&'static str, u32)] = match name {
        "zattn-m4" => &[("const.Declare", 1u32), ("IE.MatMul", 1u32)],
        "zattn-rope" => &[("IE.RoPE", 1u32)],
        "zattn-gqa-rot" => &[("IE.GroupQueryAttention", 1u32)],
        "zdec2" => &[
            ("IE.Add", 4),
            ("IE.Gather", 1),
            ("IE.MatMul", 17),
            ("IE.Multiply", 4),
            ("IE.Reshape", 8),
            ("IE.RoPE", 4),
            ("IE.Sigmoid", 2),
            ("IE.SoftMax", 2),
            ("IE.Split", 2),
            ("IE.Transpose", 8),
            ("const.Declare", 33),
        ],
        "mnist-12" => &[
            ("IE.Add", 3),
            ("IE.Convolution", 2),
            ("IE.MatMul", 1),
            ("IE.MaxPool8", 2),
            ("IE.ReLU", 2),
            ("IE.Reshape", 2),
            ("const.Declare", 8),
        ],
        _ => panic!("unknown corpus entry {name}"),
    };
    table.iter().copied().collect()
}

fn inventory(m: &IeModule) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for op in &m.ops {
        *counts.entry(op.name.to_string()).or_insert(0u32) += 1;
    }
    counts
}

fn golden_netdesc(name: &str) -> Option<zeolite::vpux_hpi::NetworkMetadata> {
    let blob = std::fs::read(corpus_dir().join(format!("{name}.blob"))).ok()?;
    let elf = ElfFile::parse(&blob).ok()?;
    let sec = elf.find_by_type(VPU_SHT_NETDESC).into_iter().next()?;
    deserialize_network_metadata(&sec.data).ok()
}

fn cstr(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.iter().position(|&x| x == 0).unwrap_or(b.len())]).into_owned()
}

fn ovn_shape(p: &zeolite::vpux_hpi::OvNode) -> Vec<u64> {
    let ss = p.shape_size as usize;
    (0..ss)
        .map(|i| unsafe { std::ptr::read_unaligned(std::ptr::addr_of!(p.shape[i])) })
        .collect()
}

// ---------------------------------------------------------------------------
// Gate A+B+C+D over the five compilable entries
// ---------------------------------------------------------------------------

#[test]
fn corpus_import_matches_reference_characterization() {
    for name in [
        "zattn-m4",
        "zattn-rope",
        "zattn-gqa-rot",
        "zdec2",
        "mnist-12",
    ] {
        let Some((xml, bin)) = corpus(name) else {
            // FAIL-CLOSED: the five small fixtures are COMMITTED at
            // tests/corpus/ (repo-first corpus_dir) — absence means the
            // repo copy is broken, not that the gate should skip (an
            // unrun harness is a vacuous pass; the first CI runs
            // skipped all five silently on the corpus-absent runner).
            panic!("{name}: the committed corpus fixture is missing from tests/corpus/");
        };
        let m = import_or_panic(&xml, &bin);

        // ---- Gate A: op inventory (source 1: the xml census) ----
        let expected: BTreeMap<String, u32> = expected_inventory(name)
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let actual = inventory(&m);
        assert_eq!(
            actual, expected,
            "{name}: imported op inventory differs from the reference characterization"
        );

        // ---- Gate B: NetworkInfo vs the golden blob's NETDESC ----
        if let Some(meta) = golden_netdesc(name) {
            assert_eq!(
                m.input_infos.len(),
                meta.m_ov_parameters.len(),
                "{name}: parameter count"
            );
            for (info, p) in m.input_infos.iter().zip(&meta.m_ov_parameters) {
                // The blob's OvNode.friendly_name is the ORIGINAL parameter
                // node's name (buildOVResults/Params keep the xml layer
                // name, IE.cpp:6620-6648) — our DataInfo.primary_name.
                assert_eq!(
                    cstr(&p.friendly_name),
                    info.primary_name,
                    "{name}: parameter name"
                );
                assert_eq!(
                    cstr(&p.input_name),
                    info.primary_name,
                    "{name}: parameter input_name"
                );
                let want: Vec<u64> = info.user_type.shape.iter().map(|&d| d as u64).collect();
                assert_eq!(
                    ovn_shape(p),
                    want,
                    "{name}: parameter {} shape",
                    info.primary_name
                );
                let nt = unsafe { std::ptr::read_unaligned(std::ptr::addr_of!(p.node_type)) };
                assert_eq!(
                    nt,
                    info.user_type.elem.ov_node_type(),
                    "{name}: parameter {} element type",
                    info.primary_name
                );
            }
            assert_eq!(
                m.output_infos.len(),
                meta.m_ov_results.len(),
                "{name}: result count"
            );
            for (info, r) in m.output_infos.iter().zip(&meta.m_ov_results) {
                // The blob's result friendly_name is the xml Result layer's
                // name (the ORIGINAL Result node), which the importer
                // carries in DataInfo.friendly_name.
                let want_name = info
                    .friendly_name
                    .clone()
                    .unwrap_or_else(|| info.primary_name.clone());
                assert_eq!(cstr(&r.friendly_name), want_name, "{name}: result name");
                let want: Vec<u64> = info.user_type.shape.iter().map(|&d| d as u64).collect();
                assert_eq!(ovn_shape(r), want, "{name}: result shape");
            }
        } else {
            panic!("{name}: golden blob/NETDESC missing — cannot run gate B");
        }

        // ---- Gate C: constant fidelity (source 3: the .bin bytes) ----
        // Every Const layer in the xml must have produced a const.Declare
        // whose content window is byte-identical to the .bin slice at the
        // declared (offset, size) — the zero-copy weights-provider window.
        let model = read_model(&xml, &bin).unwrap();
        let xml_consts: Vec<(u64, u64)> = model
            .layers
            .iter()
            .filter(|l| l.type_name == "Constant")
            .map(|l| {
                let d = l.const_decl.as_ref().unwrap();
                (d.offset, d.size)
            })
            .collect();
        let mut decl_windows: Vec<(u64, u64)> = Vec::new();
        for op in &m.ops {
            if let Some(IeAttr::Content(c)) = op.attr("content") {
                decl_windows.push((c.offset, c.size));
                assert_eq!(
                    c.as_slice(),
                    &bin[c.offset as usize..(c.offset + c.size) as usize],
                    "{name}: const window at {} drifted",
                    c.offset
                );
            }
        }
        // The window multiset matches the xml declarations exactly (OV
        // constant fusing may share a window between layers — the multiset
        // comparison is the faithful check).
        let mut a = xml_consts.clone();
        let mut b = decl_windows.clone();
        a.sort();
        b.sort();
        assert_eq!(a, b, "{name}: const window multiset differs from the xml");
    }
}

// ---------------------------------------------------------------------------
// Gate D: the vcl marshalling path end-to-end (what vclImportNetwork feeds
// the frontend)
// ---------------------------------------------------------------------------

#[test]
fn vcl_marshalled_stream_imports() {
    for name in ["zattn-m4", "zdec2", "mnist-12"] {
        let Some((xml, bin)) = corpus(name) else {
            // FAIL-CLOSED: the five small fixtures are COMMITTED at
            // tests/corpus/ (repo-first corpus_dir) — absence means the
            // repo copy is broken, not that the gate should skip (an
            // unrun harness is a vacuous pass; the first CI runs
            // skipped all five silently on the corpus-absent runner).
            panic!("{name}: the committed corpus fixture is missing from tests/corpus/");
        };
        // The vcl stream (the format pinned by marshal_ov_ir /
        // xml_deserializer.cpp:76-160) round-trips through the reader.
        let stream = marshal_ov_ir((8, 5), &xml, &bin);
        let (xml2, bin2) = deserialize_ir_model_base(&stream, (8, 5)).expect("stream split");
        assert_eq!(xml2, &xml[..]);
        assert_eq!(bin2, &bin[..]);
        let m = import_or_panic(xml2, bin2);
        assert_eq!(
            m.ops.len() as u32,
            expected_inventory(name).values().sum::<u32>(),
            "{name}: marshalled-path op count"
        );
        // A wrong API version is rejected with the reference's message.
        let err = match deserialize_ir_model_base(&stream, (7, 10)) {
            Err(e) => e,
            Ok(_) => panic!("version mismatch must fail"),
        };
        assert_eq!(err, "Unsupported IR API version! Val: 8.5");
    }
}

// ---------------------------------------------------------------------------
// Attributed-op spot checks (semantics the later waves consume)
// ---------------------------------------------------------------------------

#[test]
fn corpus_op_attributes_match_reference_semantics() {
    // mnist-12: both convs are auto_pad=same_upper with 5x5 kernels, stride
    // 1, dilation 1 — tryConvertSameUpperToExplicitPads (IE.cpp:189-235)
    // yields pads (2,2)/(2,2).
    let Some((xml, bin)) = corpus("mnist-12") else {
        eprintln!("mnist-12: corpus absent, skipping");
        return;
    };
    let m = import_or_panic(&xml, &bin);
    let mut convs = m.ops.iter().filter(|o| o.name.op == "Convolution");
    for _ in 0..2 {
        let conv = convs.next().expect("two convolutions");
        assert_eq!(
            conv.attr("pads_begin"),
            Some(&IeAttr::I64Array(vec![2, 2])),
            "SAME_UPPER pads_begin"
        );
        assert_eq!(
            conv.attr("pads_end"),
            Some(&IeAttr::I64Array(vec![2, 2])),
            "SAME_UPPER pads_end"
        );
        assert_eq!(
            conv.attr("strides"),
            Some(&IeAttr::I64Array(vec![1, 1])),
            "strides"
        );
    }

    // zdec2: the RoPE ops are config.is_interleaved=true, rotary_ndims=256,
    // cos_sin_ndims unserialized (ov default 0) -> importRoPEMode
    // (IE.cpp:5556-5570) yields INTERLEAVED.
    let Some((xml, bin)) = corpus("zdec2") else {
        eprintln!("zdec2: corpus absent, skipping");
        return;
    };
    let m = import_or_panic(&xml, &bin);
    let rope = m
        .ops
        .iter()
        .find(|o| o.name.op == "RoPE")
        .expect("a RoPE op");
    assert_eq!(rope.attr("mode"), Some(&IeAttr::Enum("INTERLEAVED")));

    // zdec2: the embedding Gather folds its constant axis (gather.cpp:23-51)
    // — axis 0 on a [96,128] table.
    let gather = m
        .ops
        .iter()
        .find(|o| o.name.op == "Gather")
        .expect("a Gather op");
    assert_eq!(gather.operands.len(), 2, "the axis operand is folded away");
    assert_eq!(gather.attr("axis"), Some(&IeAttr::I64(0)));

    // zdec2: every Reshape's folded shape attr equals its serialized output
    // port dims (parseOutShape resolution).
    for op in m.ops.iter().filter(|o| o.name.op == "Reshape") {
        let folded = match op.attr("shape") {
            Some(IeAttr::I64Array(v)) => v.clone(),
            other => panic!("Reshape without a folded shape: {other:?}"),
        };
        assert_eq!(
            folded, op.result_types[0].shape,
            "Reshape {} folded shape != output shape",
            op.loc.name
        );
    }

    // zattn-gqa-rot: the GQA op carries the reference's attribute set.
    let Some((xml, bin)) = corpus("zattn-gqa-rot") else {
        eprintln!("zattn-gqa-rot: corpus absent, skipping");
        return;
    };
    let m = import_or_panic(&xml, &bin);
    let gqa = m
        .ops
        .iter()
        .find(|o| o.name.op == "GroupQueryAttention")
        .expect("the GQA op");
    assert_eq!(gqa.operands.len(), 9, "the 9 present GQA inputs");
    assert_eq!(gqa.result_types.len(), 3, "the 3 GQA outputs");
    assert_eq!(gqa.attr("num_heads"), Some(&IeAttr::I64(1)));
    assert_eq!(gqa.attr("kv_num_heads"), Some(&IeAttr::I64(1)));
    assert_eq!(gqa.attr("causal"), Some(&IeAttr::Unit));
    assert_eq!(gqa.attr("do_rotary"), Some(&IeAttr::Unit));
    assert_eq!(gqa.attr("rotary_interleaved"), Some(&IeAttr::Unit));
}

// ---------------------------------------------------------------------------
// Gate E: the DeepSeek entry (honest negative — see docs/vpux-corpus.md)
// ---------------------------------------------------------------------------

// DSIMPORT RECONCILE (stage38-dsimport): the wave-4 importer surface
// covers the static export's opset past ShapeOf — the import now reads
// Constants (the axes/shape folds), so the parse-only form (empty
// weights) stops at the weights-window check. With the real .bin the
// walk's stop is ReadValue_85904: the 56 stateful ReadValue/Assign KV
// ops (the stateful KV machinery the genai export replaces) — the
// recorded gap. The genai entry's import COMPLETES (docs/vpux-dsgolden.md
// (c)-(e)).
#[test]
fn deepseek_entry_parses_import_is_recorded_gap() {
    let xml = match std::fs::read(
        corpus_dir()
            .join("corpus")
            .join("deepseek-r1-1.5b-static.xml"),
    ) {
        Ok(x) => x,
        Err(_) => {
            eprintln!("deepseek: corpus absent, skipping");
            return;
        }
    };
    // Parse-only: the weights buffer is NEVER read (the 1.1 GB .bin stays
    // on disk; Const windows are only sliced at import time).
    let model = read_model(&xml, b"").expect("deepseek xml parses");
    assert_eq!(model.layers.len(), 4682, "layer count");
    assert_eq!(model.parameter_idxs.len(), 4);
    assert_eq!(model.result_idxs.len(), 1);
    assert_eq!(model.sink_idxs.len(), 56, "Assign sinks");

    // With the wave-4 surface the import proceeds past ShapeOf (the old
    // stop) into the constant folds — the empty weights buffer ends it at
    // the window check. With the real .bin the stop is the stateful KV
    // machinery (ReadValue_85904, the 56 ReadValue/Assign ops — the
    // reference's own stateful->stateless conversion removes them; the
    // genai entry carries the stateless form and imports COMPLETE — see
    // docs/vpux-dsgolden.md (c)). Reproducing the REFERENCE's deeper
    // rejection (Broadcast_86441, "Missing upper bound ...", IE.cpp:786)
    // verbatim additionally needs the full dynamic-shape opset + OV
    // ngraph partial-shape re-inference — the recorded wave-2 follow-up
    // (docs/vpux-frontend.md, honest gaps).
    match import_network(&model, None, &ImportNetworkConfig::default()) {
        Ok(_) => panic!("deepseek should not import with the corpus opset"),
        Err(e) => {
            let is_window = e.starts_with("constant window");
            let is_unsupported = e.starts_with("[NOT IMPLEMENTED] Unsupported operation");
            assert!(is_window || is_unsupported, "unexpected error class: {e}");
            eprintln!("deepseek import stops at: {e}");
        }
    }
}
