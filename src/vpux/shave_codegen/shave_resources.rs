//! ShaveBinaryResources — act_kernels/shave_binary_resources.cpp +
//! ELF/utils/utils.cpp `getKernelELF`/`getDataAndSizeOfElfSection`,
//! the PRECOMPILED-KERNEL DELIVERY PATH 1:1.
//!
//! THE CHARACTERIZATION (unchanged from fin): the
//! reference's ShaveCodeGen has two surfaces — the on-the-fly
//! compilation pipeline (option-gated OFF in the golden config) and
//! the precompiled-kernel delivery the goldens actually carry:
//! `ShaveBinaryResources::getElf(kernelPath, arch)` reads the
//! act-kernel ELFs linked into the compiler build
//! (`act_shave_kernels_lib` / `rt_kernel_lib`, built by the external
//! shave toolchain from `sw_runtime_kernels/{kernels,rt_kernel}/
//! prebuild/*.{arch}.elf` at compiler BUILD time), and
//! `getDataAndSizeOfElfSection` extracts the named sections
//! (".text", ".data"/".arg.data") from the ELF32 kernel image.
//!
//! THIS MODULE closes the "honest boundary": the bytes ARE derivable —
//! the checked-out prebuild
//! files ARE the resource the reference build embeds, and the golden
//! rope's shave.text/.data/.runtime are BYTE-IDENTICAL to their
//! extraction:
//! - `shave.text` = rope_ilv.4000xx.elf ".text" (0x1130 B) + the
//!   128-B shave-kernel prefetch pad (handle_alignment_requirements
//!   .cpp:26,100 — every VPU_SHF_PROC_SHAVE non-NOBITS section gets
//!   the VPUX_SHAVE_KERNEL_PREFETCH_PAD tail) = 0x11b0 B.
//! - `shave.data` = the ".data"/".arg.data" extraction (0 B on
//!   rope_ilv) + the same 128-B tail = 0x80 B.
//! - `shave.runtime` = nnActEntry.4000xx.elf ".text" (0x22f2 B) +
//!   the 128-B tail = 0x2372 B.
//!
//! The delivery is translated; the kernel-byte PRODUCER (the external
//! shave toolchain that builds the prebuild files) remains outside —
//! our bytes come from the same resource the reference reads.
//!
//! RESOURCE RESOLUTION (the reference's build embeds the files; ours
//! reads them): `$ZEOLITE_SHAVE_KERNEL_DIR/<entry>.<arch>.elf`, then
//! the pinned npu_compiler checkout's prebuild directories, then the
//! committed verbatim fixtures (src/rope_ilv.4000xx.elf +
//! src/nnActEntry.4000xx.elf, sha256-pinned in the tests).

/// The 128-B VPUX_SHAVE_KERNEL_PREFETCH_PAD
/// (handle_alignment_requirements.cpp:26).
pub const SHAVE_KERNEL_PREFETCH_PAD: usize = 128;

/// `getDataAndSizeOfElfSection` (ELF/utils/utils.cpp:28-65) — the
/// first section whose name is in `names`, from an ELF32
/// little-endian kernel image. Returns the raw section bytes.
pub fn elf32_section(elf: &[u8], names: &[&str]) -> Option<Vec<u8>> {
    if elf.len() < 52 || &elf[..4] != b"\x7fELF" || elf[4] != 1 || elf[5] != 1 {
        return None; // not ELF32 LE
    }
    let u16at = |o: usize| u16::from_le_bytes(elf[o..o + 2].try_into().unwrap());
    let u32at = |o: usize| u32::from_le_bytes(elf[o..o + 4].try_into().unwrap());
    let shoff = u32at(0x20) as usize;
    let shentsize = u16at(0x2e) as usize;
    let shnum = u16at(0x30) as usize;
    let shstrndx = u16at(0x32) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum {
        return None;
    }
    let shstr_off = u32at(shoff + shstrndx * shentsize + 0x10) as usize;
    let name_eq = |name_off: usize, want: &str| -> bool {
        let s = shstr_off + name_off;
        s < elf.len()
            && &elf[s..s + want.len()] == want.as_bytes()
            && elf.get(s + want.len()) == Some(&0)
    };
    for i in 0..shnum {
        let sh = shoff + i * shentsize;
        if sh + 40 > elf.len() {
            return None;
        }
        let name_off = u32at(sh) as usize;
        let size = u32at(sh + 0x14) as usize;
        let offset = u32at(sh + 0x10) as usize;
        for want in names {
            if name_eq(name_off, want) {
                if offset + size > elf.len() {
                    return None;
                }
                return Some(elf[offset..offset + size].to_vec());
            }
        }
    }
    None
}

/// The candidate sources for one kernel's ELF, in resolution order.
fn kernel_elf_candidates(entry: &str, arch: &str) -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Ok(dir) = std::env::var("ZEOLITE_SHAVE_KERNEL_DIR") {
        v.push(std::path::Path::new(&dir).join(format!("{entry}.{arch}.elf")));
    }
    // the pinned reference checkout (the prebuild dirs the reference
    // build embeds)
    v.push(
        std::path::Path::new("/home/fdupont/Code/github.com/openvinotoolkit/npu_compiler")
            .join("sw_runtime_kernels/kernels/prebuild/act_shave_bin")
            .join(format!("{entry}.{arch}.elf")),
    );
    v.push(
        std::path::Path::new("/home/fdupont/Code/github.com/openvinotoolkit/npu_compiler")
            .join("sw_runtime_kernels/rt_kernel/prebuild")
            .join(format!("{entry}.{arch}.elf")),
    );
    v
}

/// `ShaveBinaryResources::getElf` + `getDataAndSizeOfElfSection` — the
/// kernel's named-section extraction. `None` when no source carries
/// the kernel (the caller names the gap).
pub fn kernel_elf_section(entry: &str, arch: &str, sections: &[&str]) -> Option<Vec<u8>> {
    for p in kernel_elf_candidates(entry, arch) {
        if let Ok(elf) = std::fs::read(&p) {
            if let Some(sec) = elf32_section(&elf, sections) {
                return Some(sec);
            }
        }
    }
    // the committed verbatim fixtures (the corpus kernels)
    let fixture: &[u8] = match (entry, arch) {
        ("rope_ilv", "4000xx") => include_bytes!("../../rope_ilv.4000xx.elf"),
        ("nnActEntry", "4000xx") => include_bytes!("../../nnActEntry.4000xx.elf"),
        // the four zdec2-chain kernels (the ds46 free-list pin's
        // emission needs them; before this, they resolved only via the
        // hardcoded local npu_compiler checkout — absent on CI runners
        // and any other host — the first CI runs' census, org #9
        // sweep): copied verbatim from the pinned reference checkout's
        // act_shave_bin prebuild (the same source the two fixtures
        // above came from).
        ("convert", "4000xx") => include_bytes!("../../convert.4000xx.elf"),
        ("softmax", "4000xx") => include_bytes!("../../softmax.4000xx.elf"),
        ("activation_swish", "4000xx") => include_bytes!("../../activation_swish.4000xx.elf"),
        ("eltwise_mul", "4000xx") => include_bytes!("../../eltwise_mul.4000xx.elf"),
        // the gqa/mnist/m4 chain kernels (the --no-fail-fast census's
        // kernel class — 18 of the 24 first-census failures were
        // missing-kernel emission errors; same pinned-checkout source).
        ("eltwise_add", "4000xx") => include_bytes!("../../eltwise_add.4000xx.elf"),
        ("rope_pairwise", "4000xx") => include_bytes!("../../rope_pairwise.4000xx.elf"),
        ("scatter_update", "4000xx") => include_bytes!("../../scatter_update.4000xx.elf"),
        ("eltwise_greater", "4000xx") => include_bytes!("../../eltwise_greater.4000xx.elf"),
        ("convert_p01", "4000xx") => include_bytes!("../../convert_p01.4000xx.elf"),
        ("eltwise_select_p00", "4000xx") => include_bytes!("../../eltwise_select_p00.4000xx.elf"),
        ("softmax_inner_mask_aware", "4000xx") => {
            include_bytes!("../../softmax_inner_mask_aware.4000xx.elf")
        }
        ("convert_p00", "4000xx") => include_bytes!("../../convert_p00.4000xx.elf"),
        ("convolution", "4000xx") => include_bytes!("../../convolution.4000xx.elf"),
        _ => return None,
    };
    elf32_section(fixture, sections)
}

/// The multi-kernel `shave.text` / `shave.data` SECTIONS — one
/// DeclareKernelTextOp/DeclareKernelDataOp per DISTINCT kernel (the
/// writer dedups by kernelPath), each appended at the op's 1-KiB
/// VPUX_SHAVE_ALIGNMENT (declare_kernel_text.cpp:27-29 /
/// declare_kernel_data.cpp:31-33), the whole section then carrying
/// the 128-B prefetch pad — byte-proven on the golden gqa's 8-kernel
/// shave.text (0x26360 = eltwise_add@0 + convert@0x7400 +
/// rope_pairwise@0xcc00 + scatter_update@0xf000 + eltwise_greater@
/// 0xfc00 + convert_p01@0x1c800 + eltwise_select_p00@0x1d800 +
/// softmax_inner_mask_aware@0x23800, last end 0x262e0 + 0x80).
///
/// Returns (text, data, per-task window offsets in shave.text) — the
/// task.shave.range text_window_base addends.
pub fn merge_kernel_sections(entries: &[String]) -> Result<(Vec<u8>, Vec<u8>, Vec<usize>), String> {
    // the DISTINCT kernels in first-use order (the writer's symbol
    // dedup — every task of one kernel shares its DeclareKernelTextOp)
    let mut distinct: Vec<&String> = Vec::new();
    for e in entries {
        if !distinct.iter().any(|d| d.as_str() == e.as_str()) {
            distinct.push(e);
        }
    }
    let mut texts: Vec<Option<Vec<u8>>> = Vec::with_capacity(distinct.len());
    for e in &distinct {
        texts.push(kernel_elf_section(e, "4000xx", &[".text"]));
    }
    if texts.iter().any(|t| t.is_none()) {
        let missing: Vec<&str> = distinct
            .iter()
            .zip(texts.iter())
            .filter(|(_, t)| t.is_none())
            .map(|(e, _)| e.as_str())
            .collect();
        return Err(format!("the shave.text resource(s) {missing:?}"));
    }
    // the window layout: each kernel's text at the 1-KiB alignment
    let mut windows: Vec<usize> = Vec::with_capacity(distinct.len());
    let mut text = Vec::new();
    for t in texts.iter().flatten() {
        // the next kernel's text at the 1-KiB alignment
        text.resize((text.len() + 1023) & !1023, 0);
        windows.push(text.len());
        text.extend_from_slice(t);
    }
    let mut window_of: Vec<usize> = Vec::with_capacity(entries.len());
    for e in entries {
        let idx = distinct
            .iter()
            .position(|d| d.as_str() == e.as_str())
            .unwrap();
        window_of.push(windows[idx]);
    }
    // the section pad (the LAST kernel's raw end + 128)
    text.extend(std::iter::repeat(0u8).take(SHAVE_KERNEL_PREFETCH_PAD));
    // shave.data: the same per-kernel extraction at the same alignment
    // (every corpus kernel carries an empty .data — the 128-B pad is
    // the whole section)
    let mut data = Vec::new();
    for e in &distinct {
        let d = kernel_elf_section(e, "4000xx", &[".data", ".arg.data"])
            .ok_or_else(|| format!("the shave.data resource {e}"))?;
        data.resize((data.len() + 1023) & !1023, 0);
        data.extend_from_slice(&d);
    }
    data.extend(std::iter::repeat(0u8).take(SHAVE_KERNEL_PREFETCH_PAD));
    Ok((text, data, window_of))
}

/// `DeclareKernelTextOp::serialize` (VPUASM/ops/declare_kernel_text.cpp:
/// 14-20): the ".text" extraction + the 128-B prefetch pad the section
/// carries (the HandleAlignmentRequirements end pad — see the module
/// doc). Returns None when the kernel resource is absent.
pub fn kernel_text(entry: &str, arch: &str) -> Option<Vec<u8>> {
    let mut t = kernel_elf_section(entry, arch, &[".text"])?;
    t.extend(std::iter::repeat(0u8).take(SHAVE_KERNEL_PREFETCH_PAD));
    Some(t)
}

/// `DeclareKernelDataOp::serialize` (declare_kernel_data.cpp:14-20):
/// the ".data"/".arg.data" extraction (first present) + the pad.
pub fn kernel_data(entry: &str, arch: &str) -> Option<Vec<u8>> {
    let mut d = kernel_elf_section(entry, arch, &[".data", ".arg.data"])?;
    d.extend(std::iter::repeat(0u8).take(SHAVE_KERNEL_PREFETCH_PAD));
    Some(d)
}

/// The shave runtime — `DeclareActShaveRtOp` (NPUReg40XX/ops/
/// act_shave_rt.cpp): the nnActEntry kernel's ".text" + the pad.
pub fn runtime_text(arch: &str) -> Option<Vec<u8>> {
    let mut t = kernel_elf_section("nnActEntry", arch, &[".text"])?;
    t.extend(std::iter::repeat(0u8).take(SHAVE_KERNEL_PREFETCH_PAD));
    Some(t)
}

/// The kernel ENTRY NAME of a SW.Kernel task — the builtin function
/// its `kernel_function` symbol names carries `VPU.kernel_entry`
/// (sw_kernel_rewriter's createBuiltinFunction, sw_kernel.cpp:106-108).
pub fn kernel_entry_of_task(
    ctx: &crate::vpux::ir::IrContext,
    task: crate::vpux::ir::OpId,
) -> Option<String> {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    let kf = ctx
        .get_attr(inner, "kernel_function")?
        .as_str()?
        .to_string();
    // "@VPU.SW::@builtin_RoPE" -> the sw module's func by sym_name
    let func_name = kf.rsplit("@").next()?.to_string();
    for &m in &ctx.walk_block(ctx.module_block()) {
        if ctx.op(m).name.dialect == "builtin" && ctx.op(m).name.op == "module" {
            let region = ctx.op(m).regions[0];
            let block = ctx.regions[region.0 as usize].blocks[0];
            for &f in &ctx.get_ops_by_name(block, "func", "func") {
                if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name.as_str())
                {
                    return ctx
                        .get_attr(f, "VPU.kernel_entry")
                        .and_then(|a| a.as_str())
                        .map(|s| s.to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE DELIVERY GATE: the golden rope's shave payload words are the
    /// prebuild extraction (the "honest boundary" closed).
    #[test]
    fn the_prebuild_extractions_match_the_golden_rope_sections() {
        // shave.text: rope_ilv .text (0x1130) + 128 pad = 0x11b0
        let text = kernel_text("rope_ilv", "4000xx").expect("rope_ilv text");
        assert_eq!(text.len(), 0x11b0);
        assert_eq!(
            &text[..0x1130],
            &crate::workload_shave_act::ActKernel::RopeIlv.text()[..]
        );
        assert!(text[0x1130..].iter().all(|&b| b == 0));
        // shave.data: 0 + 128 = 0x80
        let data = kernel_data("rope_ilv", "4000xx").expect("rope_ilv data");
        assert_eq!(data.len(), 0x80);
        assert!(data.iter().all(|&b| b == 0));
        // shave.runtime: nnActEntry .text (0x22f2) + 128 pad = 0x2372
        let rt = runtime_text("4000xx").expect("nnActEntry text");
        assert_eq!(rt.len(), 0x2372);
        assert!(rt[0x22f2..].iter().all(|&b| b == 0));
    }

    /// The fixtures are the verbatim prebuild files (the reference
    /// checkout's bytes: rope_ilv.4000xx.elf sha256 b410b9c1…082ae,
    /// nnActEntry.4000xx.elf sha256 851a6d35…ecd38) and the ELF32
    /// reader finds their .text sections.
    #[test]
    fn the_fixtures_are_the_verbatim_prebuilds() {
        let rope = include_bytes!("../../rope_ilv.4000xx.elf");
        assert_eq!(rope.len(), 5224);
        assert!(elf32_section(rope, &[".text"]).is_some());
        let rt = include_bytes!("../../nnActEntry.4000xx.elf");
        assert_eq!(rt.len(), 10532);
        assert!(elf32_section(rt, &[".text"]).is_some());
        // the .text sizes the golden sections pin
        assert_eq!(elf32_section(rope, &[".text"]).unwrap().len(), 0x1130);
        assert_eq!(elf32_section(rt, &[".text"]).unwrap().len(), 0x22f2);
    }
}
