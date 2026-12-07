//! litdbg — dev-only diagnostic: run one lit split through a pass chain
//! and print our output (usage: `litdbg <family-dir> <split-index> [pass...]`).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("family dir").clone();
    let idx: usize = args.get(2).expect("split index").parse().unwrap();
    let path = format!("tests/lit/data/{dir}");
    let mut files: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "mlir").unwrap_or(false))
        .collect();
    files.sort();
    let mut seen = 0usize;
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap();
        for split in zeolite::vpux::lit::mlir_split_for_scan(&text) {
            if zeolite::vpux::lit::filecheck::extract_directives(&split).is_empty() {
                continue;
            }
            let i = seen;
            seen += 1;
            if i + 1 != idx {
                continue;
            }
            println!("==== split {} ====", i + 1);
            let mut sp = match zeolite::vpux::lit::mlir::parse_split(&split) {
                Ok(s) => s,
                Err(e) => {
                    println!("PARSE ERROR: {e:?}");
                    return;
                }
            };
            use zeolite::vpux::passes::Pass;
            let mut css = zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass;
            let mut par =
                zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass;
            let mut rms = zeolite::vpux::passes::fuse_rms_norm::FuseRMSNormPass;
            let mut can = zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
            let mut chain: Vec<&mut dyn Pass> = match dir.as_str() {
                "propagate-affine-reshape" => vec![&mut par],
                "fuse-rms-norm" => vec![&mut rms, &mut can],
                _ => vec![&mut css],
            };
            for p in chain.iter_mut() {
                if let Err(e) = p.run(&mut sp.ctx, &Default::default()) {
                    println!("PASS ERROR: {}", e.message);
                }
            }
            println!("{}", zeolite::vpux::lit::mlir::print_split(&sp));
            return;
        }
    }
    eprintln!("split {idx} not found (total {seen})");
}
