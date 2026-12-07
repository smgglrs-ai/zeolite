fn main() {
    let text = std::fs::read_to_string(
        "tests/lit/data/propagate-affine-reshape/propagate_affine_reshape.mlir",
    )
    .unwrap();
    for split in zeolite::vpux::lit::mlir_split_for_scan(&text) {
        if split.contains("NoPropagateAfiineReshapeForOneInputEltwiseWithPerAxisQuantIO") {
            let sp = zeolite::vpux::lit::mlir::parse_split(&split).unwrap();
            println!("{}", zeolite::vpux::lit::mlir::print_split(&sp));
        }
    }
}
