//! STAGE 18 — host-side L=28 memory-architecture measurement (the mission's
//! (a)/(b)/(c) decision data): per-layer dequant time, blob build time, blob
//! size, reference step time. No device touched.
fn main() {
    let mut spec = zeolite::workload_layer::QwenLayerSpec::full_width();
    spec.intermediate = 7040;
    let model = zeolite::ov_model::OvModel::open_default();
    let t = std::time::Instant::now();
    let rw = model.layer_weights(0, &spec);
    println!(
        "layer_weights(0): {:?} ({} f16 elems, {:.1} MB)",
        t.elapsed(),
        rw.w.iter().map(|w| w.len()).sum::<usize>(),
        rw.w.iter().map(|w| w.len()).sum::<usize>() as f64 * 2.0 / 1e6
    );
    let t = std::time::Instant::now();
    let blob = zeolite::workload_layer::build_layer_blob_w(&spec, 1, Some(&rw));
    println!(
        "build_layer_blob_w: {:?}, {} B ({:.1} MB)",
        t.elapsed(),
        blob.len(),
        blob.len() as f64 / 1e6
    );
    // reference step timing (weights cached in RAM)
    let h = spec.hidden();
    let mut shadow = vec![0u16; spec.kv_elems()];
    let x = model.embed_row(151_643);
    let cos = model.real_cos_row(&spec, 0);
    let sin = model.real_sin_row(&spec, 0);
    let mask = zeolite::workload_layer::layer_mask_rows(&spec, 0, 1);
    let t = std::time::Instant::now();
    for _ in 0..4 {
        let _ = zeolite::workload_layer::layer_reference_chunk_w(
            &spec,
            0,
            1,
            &[x.clone()],
            &mut shadow,
            &[cos.clone()],
            &[sin.clone()],
            &mask,
            false,
            Some(&rw),
        );
    }
    println!(
        "layer_reference_chunk_w: {:?}/step (cached weights)",
        t.elapsed() / 4
    );
}
