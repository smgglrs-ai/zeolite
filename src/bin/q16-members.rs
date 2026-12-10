fn main() {
    let entries = zeolite::vpux::passes::ie::build_ie_pipeline_40xx(
        &zeolite::vpux::passes::ie::IEPipelineOptions::default(),
    );
    for (i, e) in entries.iter().enumerate() {
        println!("{:3} {}", i + 1, e.name());
    }
}
