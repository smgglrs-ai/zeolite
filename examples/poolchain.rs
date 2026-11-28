// The POOL->CONV blocker experiment vehicle (stage11-poolconv).
// Emits OUR conv(16->16,3x3,p1,8x8)+relu -> maxpool2x2s2 -> conv(16->16,k)
// chain blob (the emitter driven directly — the front-end keeps the named
// rejection until the fix is real) and optionally executes it on
// /dev/accel/accel0, verifying bit-exactness against the chained CPU
// reference.
//
//   cargo run --release --example poolchain -- out.blob [--exec] [conv1_k]
//
// Default conv1_k = 1 (the mission fixture topology; the oracle blob
// pool_chain_oracle{,_1x1}.blob was emitted by /tmp/opencode/zoracle_pool*.cpp
// for the same shapes).
use std::sync::Arc;

use zeolite::workload_dpu_gen::{
    build_dpu_blob_gen_data, maxpool_reference_gen, DpuChainWeights, DpuConvSpec, DpuGenConfig,
    DpuKgPlacement, DpuPostOp, DpuTaskType,
};

fn spec_conv(c: usize, k: usize, in_h: usize, in_w: usize, relu: bool) -> DpuConvSpec {
    DpuConvSpec {
        task: DpuTaskType::Conv,
        c_in: c,
        c_out: c,
        kernel_h: k,
        kernel_w: k,
        stride_y: 1,
        stride_x: 1,
        pad_top: if k == 3 { 1 } else { 0 },
        pad_bottom: if k == 3 { 1 } else { 0 },
        pad_left: if k == 3 { 1 } else { 0 },
        pad_right: if k == 3 { 1 } else { 0 },
        in_h,
        in_w,
        post_op: if relu {
            DpuPostOp::Relu
        } else {
            DpuPostOp::None
        },
    }
}

fn spec_pool(c: usize, k: usize, s: usize, in_h: usize, in_w: usize) -> DpuConvSpec {
    DpuConvSpec {
        task: DpuTaskType::MaxPool,
        c_in: c,
        c_out: c,
        kernel_h: k,
        kernel_w: k,
        stride_y: s,
        stride_x: s,
        pad_top: 0,
        pad_bottom: 0,
        pad_left: 0,
        pad_right: 0,
        in_h,
        in_w,
        post_op: DpuPostOp::None,
    }
}

/// Pseudorandom integer weight in [-8, 8), deterministic per
/// (layer, o, i, ky, kx) — f16-exact and every product with the [-4, 4)
/// integer inputs stays exact in f32.
fn w(layer: usize, o: usize, i: usize, ky: usize, kx: usize) -> f32 {
    let mut st = (layer as u32).wrapping_mul(2654435761)
        ^ (o as u32).wrapping_mul(2246822519)
        ^ (i as u32).wrapping_mul(3266489917)
        ^ ((ky * 16 + kx) as u32).wrapping_mul(668265263);
    st = st.wrapping_mul(1664525).wrapping_add(1013904223);
    st ^= st >> 13;
    ((st >> 8) % 17) as i32 as f32 - 8.0
}

fn conv_ref_relu(spec: &DpuConvSpec, input: &[u16], layer: usize) -> Vec<u16> {
    let f16 = |h: u16| zeolite::workload_dpu::f16_bits_to_f32_pub(h);
    let mut out = vec![0u16; spec.out_h() * spec.out_w() * spec.c_out];
    for oy in 0..spec.out_h() {
        for ox in 0..spec.out_w() {
            for o in 0..spec.c_out {
                let mut acc = 0.0f32;
                for ky in 0..spec.kernel_h {
                    for kx in 0..spec.kernel_w {
                        let iy = (oy * spec.stride_y + ky) as isize - spec.pad_top as isize;
                        let ix = (ox * spec.stride_x + kx) as isize - spec.pad_left as isize;
                        if iy < 0 || ix < 0 || iy >= spec.in_h as isize || ix >= spec.in_w as isize
                        {
                            continue;
                        }
                        for i in 0..spec.c_in {
                            let v =
                                f16(input
                                    [((iy as usize) * spec.in_w + ix as usize) * spec.c_in + i]);
                            acc += w(layer, o, i, ky, kx) * v;
                        }
                    }
                }
                let activated = if spec.post_op == DpuPostOp::Relu && acc < 0.0 {
                    0.0
                } else {
                    acc
                };
                out[(oy * spec.out_w() + ox) * spec.c_out + o] =
                    zeolite::workload_dpu::f32_to_f16_bits_generic_pub(activated);
            }
        }
    }
    out
}

fn chain_reference(specs: &[DpuConvSpec], input: &[u16]) -> Vec<u16> {
    let mut cur = input.to_vec();
    for (layer, s) in specs.iter().enumerate() {
        match s.task {
            DpuTaskType::Conv => cur = conv_ref_relu(s, &cur, layer),
            DpuTaskType::MaxPool => cur = maxpool_reference_gen(s, &cur),
            // The pool-chain vehicle never emits MatMul layers.
            DpuTaskType::MatMul => unreachable!("poolchain: no MatMul layers"),
        }
    }
    cur
}

fn build_weights(specs: &[DpuConvSpec]) -> DpuChainWeights {
    // Mirrors onnx::compile::emit_blob's constant-section assembly with the
    // generator's own pseudorandom weights: [conv0 pad | per-conv KG data |
    // KG table], pools carry zero placements.
    let s0 = &specs[0];
    let pad_bytes = s0.act_region_bytes() - s0.act_bytes();
    let mut cursor = zeolite::workload_dpu_gen::align_up(pad_bytes, 64);
    let mut placements = Vec::new();
    let mut regions: Vec<(usize, usize, Vec<u8>)> = Vec::new(); // (kg_data_off, slot, data)
    for (layer, s) in specs.iter().enumerate() {
        if s.task == DpuTaskType::MaxPool {
            placements.push(DpuKgPlacement {
                kg_data_off: 0,
                kg_table_off: 0,
                kg_slot_bytes: 0,
                kg_entry_count: 0,
            });
            continue;
        }
        let ic_stored = s.kg_ic();
        let slot = zeolite::workload_dpu_gen::align_up(s.kg_stride(), 32);
        let count = s.kg_count();
        let kg_data_off = cursor;
        cursor = zeolite::workload_dpu_gen::align_up(cursor + slot * count, 64);
        let kg_table_off = cursor;
        cursor = zeolite::workload_dpu_gen::align_up(cursor + count * 16, 64);
        // KG data: [o][kykx][z] swizzle
        let mut data = vec![0u8; slot * count];
        for o in 0..s.c_out {
            for ky in 0..s.kernel_h {
                for kx in 0..s.kernel_w {
                    for i in 0..s.c_in {
                        let p = ic_stored * (ky * s.kernel_w + kx) + i;
                        let off = slot * o + 2 * p;
                        let bits = zeolite::workload_dpu::f32_to_f16_bits_generic_pub(w(
                            layer, o, i, ky, kx,
                        ));
                        data[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
        }
        regions.push((kg_data_off, slot, data));
        placements.push(DpuKgPlacement {
            kg_data_off,
            kg_table_off,
            kg_slot_bytes: slot,
            kg_entry_count: count,
        });
    }
    let mut constant = vec![0u8; cursor];
    // The KG table's data offsets are relative to the LAYER's wt_base, which
    // the chain plan sets to the layer's kg_data region start - 0x240 (KG[0]
    // at wt_base + 0x240 like the golden; see DpuCmxPlan::for_chain). The
    // table entry offset must therefore be 0x240 + slot*k.
    for (r, p) in regions
        .iter()
        .zip(placements.iter().filter(|p| p.kg_entry_count > 0))
    {
        constant[r.0..r.0 + r.2.len()].copy_from_slice(&r.2);
        for k in 0..p.kg_entry_count {
            let off = p.kg_table_off + 16 * k;
            let data_off = 0x240 + p.kg_slot_bytes * k;
            constant[off..off + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
            constant[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
            constant[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    DpuChainWeights {
        constant_bytes: constant,
        pad_bytes,
        convs: placements,
    }
}

fn monotonic_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_path = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "poolchain.blob".into());
    let exec = args.iter().any(|a| a == "--exec");
    let conv1_k: usize = args
        .iter()
        .filter(|a| !a.starts_with("--") && a.as_str() != out_path.as_str())
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let in_dim: usize = std::env::var("PC_IN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let pooled = in_dim / 2;
    let specs = vec![
        spec_conv(16, 3, in_dim, in_dim, true),
        spec_pool(16, 2, 2, in_dim, in_dim),
        spec_conv(16, conv1_k, pooled, pooled, false),
    ];
    let weights = build_weights(&specs);
    let blob = build_dpu_blob_gen_data(
        &specs,
        &DpuGenConfig {
            input_name: "input",
            output_name: "output",
        },
        &weights,
    );
    std::fs::write(&out_path, &blob).expect("write blob");
    println!("wrote {out_path} ({} bytes), conv1 k={conv1_k}", blob.len());
    if !exec {
        return;
    }

    // Execute + verify (the compile --exec flow, specs-driven).
    let ctx = {
        let osi: Arc<dyn zeolite::vpu::os_interface::OsInterface> =
            Arc::new(zeolite::vpu::os_interface::OsInterfaceImp);
        let devices = zeolite::vpu::device_factory::DeviceFactory::create_devices(osi.clone());
        assert!(!devices.is_empty(), "no VPU device");
        let hw_info = devices[0].get_hw_info().clone();
        let drv_api = zeolite::vpu::driver_api::VpuDriverApi::open_driver_api(
            "/dev/accel/accel0".to_string(),
            osi,
        )
        .expect("open driver api");
        Arc::new(zeolite::vpu::device_context::VpuDeviceContext::new(
            drv_api, hw_info,
        ))
    };
    let in_bytes = specs[0].act_bytes();
    let out_bytes = specs.last().unwrap().out_bytes();
    let mut input_f16 = vec![0u16; in_bytes / 2];
    let mut state = 0x1234_5678u32;
    for v in input_f16.iter_mut() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = ((state >> 8) % 9) as i32 as f32 - 4.0;
        *v = zeolite::workload_dpu::f32_to_f16_bits_generic_pub(x);
    }
    let expected = chain_reference(&specs, &input_f16);

    let input_ptr = ctx.create_mem_alloc(
        in_bytes,
        zeolite::vpu::buffer_object::BoType::CACHED_DMA,
        zeolite::vpu::buffer_object::Location::Internal,
    );
    let output_ptr = ctx.create_mem_alloc(
        out_bytes,
        zeolite::vpu::buffer_object::BoType::CACHED_DMA,
        zeolite::vpu::buffer_object::Location::Internal,
    );
    assert!(!input_ptr.is_null() && !output_ptr.is_null());
    unsafe {
        let iv = std::slice::from_raw_parts_mut(input_ptr as *mut u8, in_bytes);
        for (k, v) in input_f16.iter().enumerate() {
            iv[2 * k..2 * k + 2].copy_from_slice(&v.to_le_bytes());
        }
        std::ptr::write_bytes(output_ptr as *mut u8, 0, out_bytes);
    }
    let mut graph = zeolite::elf_parser::Graph::new(
        ctx.clone(),
        zeolite::elf_parser::GraphDesc {
            format: zeolite::elf_parser::ZeGraphFormat::Native,
            flags: 0,
            input: blob.clone(),
        },
    );
    let factory: zeolite::elf_parser::HostParsedInferenceFactory = zeolite::vpux_hpi::hpi_factory;
    let mut log = String::new();
    graph
        .initialize(&mut log, &factory)
        .expect("graph initialize failed");
    let arg_ptrs: Vec<usize> = graph
        .argument_properties()
        .iter()
        .map(|prop| {
            if prop.type_ == zeolite::elf_parser::ZeGraphArgumentType::Input {
                input_ptr as usize
            } else {
                output_ptr as usize
            }
        })
        .collect();
    for (i, ptr) in arg_ptrs.iter().enumerate() {
        graph.set_argument_property(i as u32, *ptr);
    }
    graph.parser_initialize().expect("parser initialize failed");
    let cmd = graph.allocate_graph_execute_command(None).expect("cmd");
    let mut job = zeolite::vpu::command::job::VpuJob::new(ctx.clone());
    assert!(job.append_command(cmd));
    assert!(job.close_commands());
    let mut queue = zeolite::vpu::command_queue::create(
        ctx.as_ref(),
        zeolite::vpu::command_queue::Priority::Normal,
        zeolite::vpu::command_queue::mode_flags::DEFAULT,
    )
    .expect("queue");
    if let Some(preempt) = ctx.preemption_cache_acquire() {
        if ctx.is_preemption_buffer_supported() {
            job.add_preemption_buffer(&preempt);
        }
    }
    assert!(job.update_on_submit());
    assert!(queue.submit(&mut job), "submit");
    let deadline = monotonic_ns() + 30_000_000_000i64;
    assert!(job.wait_for_completion(deadline), "wait");
    if !job.is_success() {
        println!("poolchain --exec: FAIL job status {}", job.get_status());
        std::process::exit(1);
    }
    let out = unsafe { std::slice::from_raw_parts(output_ptr as *const u8, out_bytes) };
    let mut got = vec![0u16; out_bytes / 2];
    for (k, o) in got.iter_mut().enumerate() {
        *o = u16::from_le_bytes([out[2 * k], out[2 * k + 1]]);
    }
    let mut bad = 0;
    for (k, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        if g != e {
            if bad < 8 {
                println!(
                    "  MISMATCH[{k}]: got {g:#06x} ({}) want {e:#06x} ({})",
                    zeolite::workload_dpu::f16_bits_to_f32_pub(*g),
                    zeolite::workload_dpu::f16_bits_to_f32_pub(*e)
                );
            }
            bad += 1;
        }
    }
    if bad == 0 {
        println!(
            "poolchain --exec: PASS bit-exact ({} outputs)",
            expected.len()
        );
    } else {
        println!(
            "poolchain --exec: FAIL {bad}/{} outputs differ",
            expected.len()
        );
        std::process::exit(1);
    }
}
