fn main() {
    let spec = zeolite::workload_decode::DecodeWindowSpec::gate();
    let blob = zeolite::workload_decode::build_decode_blob(&spec);
    let elf = zeolite::elf::ElfFile::parse(&blob).unwrap();
    let nd = elf.find("meta.NetworkMetadata").unwrap();
    println!("netdesc len {}", nd.data.len());
    match zeolite::vpux_hpi::deserialize_network_metadata(&nd.data) {
        Ok(m) => println!("ok: in={} out={}", m.m_in_tensor_descriptors.len(), m.m_out_tensor_descriptors.len()),
        Err(e) => println!("err: {:?} {}", e.kind, e.message),
    }
}
