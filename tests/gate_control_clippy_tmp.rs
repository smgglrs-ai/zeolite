#[test]
fn gate_control_clippy_tmp() {
    let parts: Vec<&str> = "a-b".split("-").collect();
    assert_eq!(parts.len(), 2);
}
