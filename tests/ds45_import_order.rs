//! MILE-45 diagnostic: read_model's get_ordered_ops order — does
//! layer-27's v_proj chain precede its q_proj chain (the network-result
//! boundary order)? Ignored by default (reads the ~3 GB golden).
use std::path::PathBuf;
use zeolite::vpux::frontend::ov_ir::read_model;

#[test]
#[ignore]
fn layer27_v_before_q() {
    let dir = PathBuf::from(format!(
        "{}/.cache/zeolite/deepseek-r1-1.5b-genai",
        env!("HOME")
    ));
    let xml = std::fs::read(dir.join("openvino_model.xml")).unwrap();
    let bin = std::fs::read(dir.join("openvino_model.bin")).unwrap();
    let m = read_model(&xml, &bin).unwrap();
    let pos = |pat: &str| {
        m.layers
            .iter()
            .position(|l| l.friendly_name.contains(pat))
            .unwrap_or(usize::MAX)
    };
    for layer in [0usize, 26, 27] {
        let q = pos(&format!("layers.{layer}.self_attn.q_proj"));
        let k = pos(&format!("layers.{layer}.self_attn.k_proj"));
        let v = pos(&format!("layers.{layer}.self_attn.v_proj"));
        println!(
            "L{layer}: q@{q} k@{k} v@{v} -> {}",
            if v < q { "V-FIRST" } else { "q-first" }
        );
    }
    // the reference's layer-27 network-result boundary order
    let q27 = pos("layers.27.self_attn.q_proj");
    let v27 = pos("layers.27.self_attn.v_proj");
    assert!(
        v27 < q27,
        "layer-27 v_proj must precede q_proj after the get_ordered_ops sort (got v@{v27} q@{q27})"
    );
}
