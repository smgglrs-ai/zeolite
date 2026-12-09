//! A lit-parse repro helper (dev tool): parse each split of a .mlir
//! file, run OUR canonicalizer, and print the outcome + printed form.
fn main() {
    use zeolite::vpux::passes::Pass as _;
    let path = std::env::args().nth(1).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    for (i, split) in zeolite::vpux::lit::mlir_split_for_scan(&text)
        .into_iter()
        .enumerate()
    {
        if zeolite::vpux::lit::filecheck::extract_directives(&split).is_empty() {
            continue;
        }
        match zeolite::vpux::lit::mlir::parse_split(&split) {
            Ok(mut s) => {
                let mut pass = zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
                match pass.run(&mut s.ctx, &zeolite::vpux::passes::PassContext::default()) {
                    Ok(()) => {
                        println!("== split {i}");
                        println!("{}", zeolite::vpux::lit::mlir::print_split(&s));
                    }
                    Err(e) => println!("split {i}: PASS-ERROR {e:?}"),
                }
            }
            Err(e) => println!("split {i}: {e}"),
        }
    }
}
