//! Minimal workload-blob loader + executor.
//!
//! The Rust counterpart of the driver's ElfParser path (elf_parser.cpp +
//! npu_compiler_elf's VPUXLoader/HostParsedInference), specialized to the
//! minimal one-DMA blob we emit:
//!   - parse the ELF, validate notes / platform info / metadata,
//!   - allocate NPU buffers for SHF_ALLOC PROGBITS sections,
//!   - apply non-JIT relocations (R_VPU_64),
//!   - synthesize the 384-byte VpuHostParsedInference (vpux_hpi.cpp
//!     createParsedInference / hpi_4000.cpp setHostParsedInference),
//!   - at execute time patch the JIT relocations (DMA src/dst) with the user
//!     buffers' VPU addresses and submit VPU_CMD_INFERENCE_EXECUTE.

use std::io;

use crate::bo::{Bo, BoUsage};
use crate::cmd::CmdBuffer;
use crate::device::Device;
use crate::elf::*;
use crate::uapi::*;
use crate::workload::*;

pub struct LoadedGraph {
    /// Allocated section buffers, keyed by section index.
    section_bos: Vec<Option<Bo>>,
    /// Section views in the same order.
    sections: Vec<SectionView>,
    /// Non-JIT relocations still to apply at load: (target section, rela).
    /// (Applied eagerly in `load`.)
    /// JIT relocations: (target section index, offset, is_input).
    jit_relocs: Vec<(usize, u64, bool)>,
    /// The HPI device buffer.
    hpi_bo: Bo,
    pub input_size: u64,
    pub output_size: u64,
    pub input_name: String,
    pub output_name: String,
    inference_id: u64,
}

fn rd_u64(buf: &[u8], off: usize) -> Result<u64, &'static str> {
    if off + 8 > buf.len() {
        return Err("read out of bounds");
    }
    Ok(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()))
}

impl LoadedGraph {
    pub fn load(dev: &Device, blob: &[u8]) -> io::Result<LoadedGraph> {
        let elf = ElfFile::parse(blob).map_err(|e| io::Error::other(e))?;

        // --- validations mirroring HostParsedInference's ctor gates ---------

        let abi_note = elf
            .find_by_type(SHT_NOTE)
            .into_iter()
            .find(|s| s.data.len() == 32 && s.name.contains("LoaderABIVersion"))
            .ok_or_else(|| io::Error::other("missing ABI version note"))?;
        let (maj, min) = note_version(&abi_note.data).ok_or_else(|| io::Error::other("bad ABI note"))?;
        if maj != ELF_LIB_ABI_VERSION.0 || min > ELF_LIB_ABI_VERSION.1 {
            return Err(io::Error::other(format!(
                "ABI note {maj}.{min} incompatible with lib {ELF_LIB_ABI_VERSION:?}"
            )));
        }

        let mi_note = elf
            .find_by_type(SHT_NOTE)
            .into_iter()
            .find(|s| s.data.len() == 32 && s.name.contains("MIVersion"))
            .ok_or_else(|| io::Error::other("missing MI version note"))?;
        let (mi_maj, mi_min) =
            note_version(&mi_note.data).ok_or_else(|| io::Error::other("bad MI note"))?;
        if mi_maj != NNRT_40XX_API_VER_MAJOR || mi_min > NNRT_40XX_API_VER_MINOR {
            return Err(io::Error::other(format!(
                "MI note {mi_maj}.{mi_min} incompatible with structs {NNRT_40XX_API_VER_MAJOR}.{NNRT_40XX_API_VER_MINOR}"
            )));
        }

        let platform = elf
            .find_by_type(VPU_SHT_PLATFORM_INFO)
            .into_iter()
            .next()
            .ok_or_else(|| io::Error::other("missing platform info"))?;
        // descriptor(count=1, esize=8) then u64 ArchKind.
        let arch = rd_u64(&platform.data, 32).map_err(io::Error::other)?;
        if arch != 4 {
            return Err(io::Error::other(format!(
                "platform {arch} is not NPU4000"
            )));
        }

        let netdesc = elf
            .find_by_type(VPU_SHT_NETDESC)
            .into_iter()
            .next()
            .ok_or_else(|| io::Error::other("missing network metadata"))?;

        // --- user IO from the symtabs ---------------------------------------
        let inputs = elf
            .find(".symtab.inputs")
            .ok_or_else(|| io::Error::other("missing .symtab.inputs"))?;
        let outputs = elf
            .find(".symtab.outputs")
            .ok_or_else(|| io::Error::other("missing .symtab.outputs"))?;
        let input_syms = elf.symbols(inputs);
        let output_syms = elf.symbols(outputs);
        if input_syms.len() != 2 || output_syms.len() != 2 {
            return Err(io::Error::other("expected exactly one input and one output"));
        }
        let (input_size, output_size) = (input_syms[1].st_size, output_syms[1].st_size);

        // tensor names from the metadata: element 2 = mNetInputs[0], 3 = mNetOutputs[0]
        let (input_name, output_name) = parse_io_names(&netdesc.data)?;

        // --- allocate + load sections ---------------------------------------
        let mut section_bos: Vec<Option<Bo>> =
            (0..elf.sections.len()).map(|_| None).collect();
        for sec in &elf.sections {
            if sec.shdr.sh_type == SHT_PROGBITS
                && sec.shdr.sh_flags & SHF_ALLOC != 0
                && !sec.data.is_empty()
            {
                // SHF_EXECINSTR -> WriteCombineFw, else WriteCombineDma
                // (elf_parser.cpp getBufferType). Both are WC for us.
                let mut bo = Bo::create(dev, sec.data.len(), BoUsage::InputLow)?;
                bo.as_mut_slice()[..sec.data.len()].copy_from_slice(&sec.data);
                section_bos[sec.index] = Some(bo);
            }
        }

        let _dma_sec = elf
            .find(".text.dmaTasks")
            .ok_or_else(|| io::Error::other("missing .text.dmaTasks"))?;
        let mi_sec = elf
            .find(".text.mappedInference")
            .ok_or_else(|| io::Error::other("missing .text.mappedInference"))?;
        if mi_sec.data.len() < 1728 {
            return Err(io::Error::other("mapped inference section < 1728 bytes"));
        }

        // --- non-JIT relocations --------------------------------------------
        let mut jit_relocs = Vec::new();
        for sec in elf.sections.iter().filter(|s| s.shdr.sh_type == SHT_RELA) {
            let target = sec.shdr.sh_info as usize;
            let is_jit = sec.shdr.sh_flags & VPU_SHF_JIT != 0;
            let symtab_idx = sec.shdr.sh_link as usize;
            for rela in elf.relas(sec) {
                let rtype = (rela.r_info & 0xffff_ffff) as u32;
                let sym_idx = (rela.r_info >> 32) as usize;
                if rtype != R_VPU_64 {
                    return Err(io::Error::other(format!("unsupported reloc type {rtype}")));
                }
                if is_jit {
                    let is_input = sec.shdr.sh_flags & VPU_SHF_USERINPUT != 0;
                    jit_relocs.push((target, rela.r_offset, is_input));
                    continue;
                }
                // S = sym.st_value + vpu_addr(symbol's section)
                let sym = &elf.sections[symtab_idx];
                let symbols = elf.symbols(sym);
                let s = symbols
                    .get(sym_idx)
                    .ok_or_else(|| io::Error::other("symbol index out of range"))?;
                let sym_sec_bo = section_bos[s.st_shndx as usize]
                    .as_ref()
                    .ok_or_else(|| io::Error::other("reloc against unallocated section"))?;
                let value = s.st_value + sym_sec_bo.vpu_addr + rela.r_addend as u64;
                let tgt = section_bos[target]
                    .as_mut()
                    .ok_or_else(|| io::Error::other("reloc target unallocated"))?;
                let off = rela.r_offset as usize;
                if off + 8 > tgt.size {
                    return Err(io::Error::other("reloc offset out of bounds"));
                }
                tgt.as_mut_slice()[off..off + 8].copy_from_slice(&value.to_le_bytes());
            }
        }

        // --- synthesize the HPI ----------------------------------------------
        // getParsedInferenceBufferSpecs: SHF_EXECINSTR, alignUp(384, 64).
        // getParsedInferenceBufferSpecs: SHF_EXECINSTR -> WriteCombineFw
        // (WC | MAPPABLE, vpu_buffer_object.hpp:31).
        let mut hpi_bo = Bo::create(dev, 384, BoUsage::InputLow)?;
        let entry_bo = section_bos[mi_sec.index]
            .as_ref()
            .ok_or_else(|| io::Error::other("entry section unallocated"))?;
        let hpi = VpuHostParsedInference {
            resource_requirements: VpuResourceRequirements {
                nn_slice_length: crate::workload::NPU4000_NN_SLICE_LENGTH,
                nn_slice_count: crate::workload::NPU4000_NN_SLICE_COUNT,
                nn_barriers: 0,
                ..Default::default()
            },
            mmi_access: 0, // INDIRECT
            performance_metrics: VpuPerformanceMetrics::default(),
            mapped: VpuTaskReference {
                address: entry_bo.vpu_addr,
                count: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let hpi_bytes =
            unsafe { std::slice::from_raw_parts(&hpi as *const _ as *const u8, 384) };
        hpi_bo.as_mut_slice()[..384].copy_from_slice(hpi_bytes);

        let inference_id = dev
            .try_get_param(DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID, 0)
            .unwrap_or(1);
        println!("  inference_id: {inference_id}");

        Ok(LoadedGraph {
            section_bos,
            sections: elf.sections,
            jit_relocs,
            hpi_bo,
            input_size,
            output_size,
            input_name,
            output_name,
            inference_id,
        })
    }

    /// applyInputOutputs + VPUInferenceExecute: patch the JIT relocations with
    /// the user buffers, then submit VPU_CMD_INFERENCE_EXECUTE.
    pub fn execute(
        &mut self,
        dev: &Device,
        input: &Bo,
        output: &Bo,
        cb: &mut CmdBuffer,
        cmdq_id: Option<u32>,
    ) -> io::Result<u32> {
        for (target, offset, is_input) in &self.jit_relocs {
            let bo = self
                .section_bos[*target]
                .as_mut()
                .ok_or_else(|| io::Error::other("jit target unallocated"))?;
            let addr = if *is_input { input.vpu_addr } else { output.vpu_addr };
            let off = *offset as usize;
            if off + 8 > bo.size {
                return Err(io::Error::other("jit offset out of bounds"));
            }
            bo.as_mut_slice()[off..off + 8].copy_from_slice(&addr.to_le_bytes());
        }

        // The inference-execute command.
        cb.add_inference_execute_cmd(self.inference_id, self.hpi_bo.vpu_addr, 384);

        // Referenced buffers: command buffer (already handle 0), HPI, all
        // allocated sections, and the user IO.
        for bo in self.section_bos.iter().filter_map(|b| b.as_ref()) {
            cb.add_handle(bo.handle);
        }
        cb.add_handle(self.hpi_bo.handle);
        cb.add_handle(input.handle);
        cb.add_handle(output.handle);

        match cmdq_id {
            Some(id) => cb.cmdq_submit(dev, id)?,
            None => cb.submit(dev, DRM_IVPU_ENGINE_COMPUTE, DRM_IVPU_JOB_PRIORITY_DEFAULT)?,
        }
        cb.wait(dev, 60_000)
    }
}

fn note_version(data: &[u8]) -> Option<(u32, u32)> {
    // 32-byte note: namesz, descsz, type, name[4], desc[4 x u32]
    if data.len() != 32 {
        return None;
    }
    let major = u32::from_le_bytes(data[20..24].try_into().ok()?);
    let minor = u32::from_le_bytes(data[24..28].try_into().ok()?);
    Some((major, minor))
}

/// Element order in the NETDESC chain: Identification, ResourceRequirements,
/// mNetInputs, mNetOutputs, mInTensorDescriptors, ... — so the input name is
/// element 2's TensorRef.name and the output name element 3's.
fn parse_io_names(netdesc: &[u8]) -> io::Result<(String, String)> {
    let tensor_at = |index: usize| -> io::Result<String> {
        let mut off = 0usize;
        for i in 0..=index {
            if off + 32 > netdesc.len() {
                return Err(io::Error::other("netdesc chain truncated"));
            }
            let count = u64::from_le_bytes(netdesc[off + 16..off + 24].try_into().unwrap());
            let esize = u64::from_le_bytes(netdesc[off + 24..off + 32].try_into().unwrap());
            let next = u64::from_le_bytes(netdesc[off + 8..off + 16].try_into().unwrap());
            if i == index {
                if count != 1 || esize != TENSOR_REF_SIZE as u64 {
                    return Err(io::Error::other("unexpected tensor vector shape"));
                }
                let t = &netdesc[off + 32..off + 32 + TENSOR_REF_SIZE];
                // TensorRef.name is at offset 104.
                let name = &t[104..360];
                let len = name.iter().position(|&b| b == 0).unwrap_or(0);
                return Ok(String::from_utf8_lossy(&name[..len]).into_owned());
            }
            off = next as usize;
            if off == 0 {
                return Err(io::Error::other("netdesc chain ended early"));
            }
        }
        Err(io::Error::other("unreachable"))
    };
    Ok((tensor_at(2)?, tensor_at(3)?))
}
