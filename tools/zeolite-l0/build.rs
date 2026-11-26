//! The cdylib link finish (Stage 7b item 6): give libzeolite_l0.so the
//! soname libze_intel_npu.so.1 and export ONLY the ze*/zes*/zet*
//! ProcAddrTable symbols (the C++ build's api/ze.exports; the zet/zes
//! prefixes are added because the loader resolves those tables by name).

use std::path::PathBuf;

fn main() {
    let exports =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("zeolite.exports");
    println!("cargo:rerun-if-changed={}", exports.display());
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libze_intel_npu.so.1");
    // NOTE: rustc passes its own (anonymous) version script for cdylibs,
    // so a second --version-script fails to link ("anonymous version tag
    // cannot be combined with other version tags"). The export surface is
    // instead enforced post-link (scripts/l0-exports.sh: objcopy
    // --localize-hidden is not applicable; the anonymous script already
    // restricts the dynamic table to the #[no_mangle] ze*/zes*/zet*
    // entries — verified by nm in the Stage-7b gates).
}
