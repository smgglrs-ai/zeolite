//! The vcl import smoke (wave 2): drive a real corpus OV IR pair through the
//! translated frontend — the vcl model stream split (deserializeIrModelBase)
//! and the IE-dialect import (NGraphImporter) — and dump the imported IR.
//!
//! This is the import half of `vclImportNetwork`: the compile step is still
//! honestly UNSUPPORTED (the vpux passes/backend are later waves), but the
//! model bytes now take the REAL path the compiler will take.
//!
//! Usage: import_dump <model.xml> [model.bin] [--stream]
//!   --stream  treat the INPUT as a vcl-marshalled model stream (what
//!             vclImportNetwork actually receives) instead of raw xml+bin.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("usage: import_dump <model.xml> [model.bin] [--stream]");
        return ExitCode::from(2);
    }
    let stream_mode = args.iter().any(|a| a == "--stream");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();

    let (xml, bin): (Vec<u8>, Vec<u8>) = if stream_mode {
        let path = paths[0];
        let stream = match std::fs::read(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("import_dump: read {path}: {e}");
                return ExitCode::from(2);
            }
        };
        // The vcl API version the loader accepts (vclGetVersion: 8.5 for
        // the 1.39.1 / UD2026.44 compiler).
        match zeolite::vpux::frontend::ov_ir::deserialize_ir_model_base(&stream, (8, 5)) {
            Ok((xml, bin)) => (xml.to_vec(), bin.to_vec()),
            Err(e) => {
                eprintln!("vclImportNetwork: InvalidIrError: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let xml_path = paths[0].clone();
        let bin_path: String = match paths.get(1) {
            Some(p) => (*p).clone(),
            None => xml_path.trim_end_matches(".xml").to_string() + ".bin",
        };
        let xml = std::fs::read(&xml_path).unwrap_or_else(|e| {
            eprintln!("import_dump: read {xml_path}: {e}");
            std::process::exit(2);
        });
        let bin = std::fs::read(&bin_path).unwrap_or_default();
        (xml, bin)
    };

    let model = match zeolite::vpux::frontend::ov_ir::read_model(&xml, &bin) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("read_model: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "import_dump: {} layers, {} parameters, {} results",
        model.layers.len(),
        model.parameter_idxs.len(),
        model.result_idxs.len()
    );
    match zeolite::vpux::frontend::ie::import_network(
        &model,
        &zeolite::vpux::frontend::ie::ImportNetworkConfig::default(),
    ) {
        Ok(m) => {
            print!("{}", m.dump_mlir());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("import_network: {e}");
            ExitCode::FAILURE
        }
    }
}
