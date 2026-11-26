//! VPUCopyCommand, translated 1:1 from
//! vpu_driver/source/command/copy_command.{hpp,cpp} (112 + 71 lines),
//! plus the arch-specific descriptor builders the HwInfo fn pointers are
//! wired to (vpu_hw_37xx.cpp:22-32, vpu_hw_40xx.cpp:22-32 — placed here in
//! C++ terms next to the templates they instantiate; the hw tables in
//! vpu/hw/*.rs reference them).

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::{
    Command, CommandBase, CommandStorage, ScheduleType, VpuDescriptor,
};
use crate::vpu::command::VpuDeviceContext;
use crate::vpu::log::LOGM_MISC;
use crate::vpu::log::LOGM_VPU_CMD;

/// copy_command.hpp:49-89 `template <class T> fillDescriptor` — T needs the
/// src_address/dst_address/size fields the C++ template dereferences.
pub trait CopyDescriptor: Default {
    fn set_src_address(&mut self, addr: u64);
    fn set_dst_address(&mut self, addr: u64);
    fn set_size(&mut self, size: u32);
}

impl CopyDescriptor for VpuCmdCopyDescriptor40xx {
    fn set_src_address(&mut self, addr: u64) {
        self.src_address = addr;
    }
    fn set_dst_address(&mut self, addr: u64) {
        self.dst_address = addr;
    }
    fn set_size(&mut self, size: u32) {
        self.size = size;
    }
}

impl CopyDescriptor for VpuCmdCopyDescriptor37xx {
    fn set_src_address(&mut self, addr: u64) {
        self.src_address = addr;
    }
    fn set_dst_address(&mut self, addr: u64) {
        self.dst_address = addr;
    }
    fn set_size(&mut self, size: u32) {
        self.size = size;
    }
}

pub struct VpuCopyCommand {
    base: CommandBase,
}

impl VpuCopyCommand {
    /// copy_command.hpp:49-89 fillDescriptor<T>.
    pub fn fill_descriptor<T: CopyDescriptor>(
        mut src_addr: u64,
        mut dst_addr: u64,
        size: usize,
        descriptor: &mut VpuDescriptor,
    ) -> bool {
        // Some hardware limits the DMA descriptor copy size to 16MB because
        // a copy operation cannot be interrupted; for efficiency reasons we
        // limit a single operation to 8 MB (copy_command.hpp:52-55).
        const COPY_SIZE_LIMIT: u32 = 8 << 20;

        if src_addr == 0 || dst_addr == 0 {
            log_e!("Failed to get vpu address for copy descriptor");
            return false;
        }

        descriptor.num_descriptors =
            ((size + COPY_SIZE_LIMIT as usize - 1) / COPY_SIZE_LIMIT as usize) as u32;
        descriptor.data.resize(
            std::mem::size_of::<T>() * descriptor.num_descriptors as usize,
            0,
        );

        let mut size_left = size;
        for i in 0..descriptor.num_descriptors as usize {
            let mut desc = T::default();
            desc.set_src_address(src_addr);
            desc.set_dst_address(dst_addr);
            let desc_size;
            if size_left < COPY_SIZE_LIMIT as usize {
                desc_size = size_left as u32;
                desc.set_size(desc_size);
            } else {
                desc_size = COPY_SIZE_LIMIT;
                desc.set_size(desc_size);
                size_left -= COPY_SIZE_LIMIT as usize;
            }

            log_m!(
                LOGM_MISC,
                "Updated copy descriptor: src_address = {:#x},  dst_address  = {:#x}, size = {:#x}",
                src_addr,
                dst_addr,
                desc_size
            );

            unsafe {
                std::ptr::copy_nonoverlapping(
                    &desc as *const T as *const u8,
                    descriptor
                        .data
                        .as_mut_ptr()
                        .add(i * std::mem::size_of::<T>()),
                    std::mem::size_of::<T>(),
                );
            }

            src_addr += COPY_SIZE_LIMIT as u64;
            dst_addr += COPY_SIZE_LIMIT as u64;
        }

        true
    }

    /// copy_command.hpp:91-109 printCopyDesc<T>.
    pub fn print_copy_desc<T: CopyDescriptor>(desc_base_ptr: *mut c_void, cmd: *mut VpuCmdHeader) {
        if desc_base_ptr.is_null() || cmd.is_null() {
            crate::log_w!("Passed descriptor or cmd header as nullptr");
            return;
        }

        let desc_count = unsafe { (*(cmd as *mut VpuCmdCopyBuffer)).desc_count };
        let mut desc_ptr = desc_base_ptr as *mut T;
        for i in 0..desc_count {
            let desc = unsafe { &*desc_ptr };
            let (src, dst, size) = copy_desc_fields(desc);
            log_m!(
                LOGM_VPU_CMD,
                "Desc {}:\n\tsrc_address = {:#x}\n\tdst_address = {:#x}\n\tsize = {} bytes",
                i,
                src,
                dst,
                size
            );
            desc_ptr = unsafe { desc_ptr.add(1) };
        }
    }

    /// copy_command.cpp:18-49 create.
    pub fn create(
        ctx: &dyn VpuDeviceContext,
        src_ptr: *const c_void,
        src_bo: &Arc<VpuBufferObject>,
        dst_ptr: *mut c_void,
        dst_bo: &Arc<VpuBufferObject>,
        size: usize,
    ) -> Option<Arc<VpuCopyCommand>> {
        if src_ptr.is_null() || dst_ptr.is_null() {
            log_e!("nullptr in arguments. Copy command creation failed! ");
            return None;
        }
        if !dst_bo.is_in_range(dst_ptr as *const c_void) {
            log_e!("Destination pointer {:p} outside allocated memory", dst_ptr);
            return None;
        }
        if !src_bo.is_in_range(src_ptr) {
            log_e!("Source pointer {:p} outside allocated memory", src_ptr);
            return None;
        }

        let mut descriptor = VpuDescriptor::default();
        if !ctx.get_copy_command_descriptor(
            src_bo.get_vpu_addr_of(src_ptr),
            dst_bo.get_vpu_addr_of(dst_ptr as *const c_void),
            size,
            &mut descriptor,
        ) {
            return None;
        }

        Some(Arc::new(VpuCopyCommand::new(
            src_bo.clone(),
            dst_bo.clone(),
            size,
            descriptor,
        )))
    }

    /// copy_command.cpp:51-69 ctor.
    pub fn new(
        src_bo: Arc<VpuBufferObject>,
        dst_bo: Arc<VpuBufferObject>,
        _size: usize,
        descriptor: VpuDescriptor,
    ) -> VpuCopyCommand {
        let mut cmd = VpuCmdCopyBuffer::default();
        cmd.header.type_ = VPU_CMD_COPY;
        cmd.header.size = std::mem::size_of::<VpuCmdCopyBuffer>() as u16;
        cmd.desc_start_offset = 0;
        cmd.desc_count = descriptor.num_descriptors;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::CopyBuffer(cmd);
        base.set_descriptor(descriptor);
        base.append_associate_buffer_object(&src_bo);
        base.append_associate_buffer_object(&dst_bo);

        log_m!(LOGM_VPU_CMD, "Copy Command successfully created!");
        VpuCopyCommand { base }
    }
}

/// Field reader for print_copy_desc (the C++ template reads the T members
/// directly; the trait only has setters, so read via the concrete layouts).
fn copy_desc_fields<T: CopyDescriptor>(desc: &T) -> (u64, u64, u32) {
    let any = desc as *const T as *const c_void;
    unsafe {
        if std::mem::size_of::<T>() == std::mem::size_of::<VpuCmdCopyDescriptor40xx>() {
            let d = &*(any as *const VpuCmdCopyDescriptor40xx);
            (d.src_address, d.dst_address, d.size)
        } else {
            let d = &*(any as *const VpuCmdCopyDescriptor37xx);
            (d.src_address, d.dst_address, d.size)
        }
    }
}

impl Command for VpuCopyCommand {
    fn base(&self) -> &CommandBase {
        &self.base
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// copy_command.hpp:45-47 patchDescriptorAddress.
    fn patch_descriptor_address(&self, vpu_addr: u64) {
        if let CommandStorage::CopyBuffer(cmd) = &mut *self.base.command.borrow_mut() {
            cmd.desc_start_offset = vpu_addr;
        }
    }
}

/// vpu_hw_40xx.cpp:22-27 getCopyCommandDescriptor40xx.
pub fn get_copy_command_descriptor40xx(
    src_addr: u64,
    dst_addr: u64,
    size: usize,
    desc: &mut VpuDescriptor,
) -> bool {
    VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(src_addr, dst_addr, size, desc)
}

/// vpu_hw_40xx.cpp:29-32 printCopyDescriptor40xx.
pub fn print_copy_descriptor40xx(desc: *mut c_void, cmd: *mut VpuCmdHeader) {
    VpuCopyCommand::print_copy_desc::<VpuCmdCopyDescriptor40xx>(desc, cmd)
}

/// vpu_hw_37xx.cpp:22-27 getCopyCommandDescriptor37xx.
pub fn get_copy_command_descriptor37xx(
    src_addr: u64,
    dst_addr: u64,
    size: usize,
    desc: &mut VpuDescriptor,
) -> bool {
    VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor37xx>(src_addr, dst_addr, size, desc)
}

/// vpu_hw_37xx.cpp:29-32 printCopyDescriptor37xx.
pub fn print_copy_descriptor37xx(desc: *mut c_void, cmd: *mut VpuCmdHeader) {
    VpuCopyCommand::print_copy_desc::<VpuCmdCopyDescriptor37xx>(desc, cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    // copy_command.hpp:52-89 — the 8 MB COPY_SIZE_LIMIT split and the
    // descriptor sizing/alignment math that allocateCommandBuffer relies on.
    #[test]
    fn copy_descriptor_split() {
        let mut desc = VpuDescriptor::default();

        // Small copy: one 40xx descriptor, size carried verbatim.
        assert!(VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(
            0x1000, 0x2000, 4096, &mut desc
        ));
        assert_eq!(desc.num_descriptors, 1);
        assert_eq!(desc.data.len(), 192);
        let d = unsafe { &*(desc.data.as_ptr() as *const VpuCmdCopyDescriptor40xx) };
        assert_eq!(d.src_address, 0x1000);
        assert_eq!(d.dst_address, 0x2000);
        assert_eq!(d.size, 4096);

        // Exactly at the limit: still one descriptor.
        assert!(VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(
            1,
            2,
            8 << 20,
            &mut desc
        ));
        assert_eq!(desc.num_descriptors, 1);

        // One byte over: two descriptors, second carries the remainder and
        // advanced addresses.
        assert!(VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(
            0x1_0000,
            0x2_0000,
            (8 << 20) + 512,
            &mut desc
        ));
        assert_eq!(desc.num_descriptors, 2);
        assert_eq!(desc.data.len(), 384);
        let d1 = unsafe { &*(desc.data.as_ptr() as *const VpuCmdCopyDescriptor40xx) };
        let d2 = unsafe { &*(desc.data.as_ptr().add(192) as *const VpuCmdCopyDescriptor40xx) };
        assert_eq!(d1.size, 8 << 20);
        assert_eq!(d2.size, 512);
        assert_eq!(d2.src_address, d1.src_address + (8 << 20) as u64);

        // Null addresses are rejected (copy_command.hpp:57-60).
        assert!(!VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(0, 1, 8, &mut desc));

        // 37xx descriptor layout: 64 bytes each.
        assert!(VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor37xx>(
            0x1000, 0x2000, 4096, &mut desc
        ));
        assert_eq!(desc.data.len(), 64);
    }

    // cmdSize math from command_buffer.cpp:55-68 with a copy command: the
    // gate's "descriptor-alignment math" — descOffset is the command list
    // end aligned up to the 64-byte FW cache line.
    #[test]
    fn descriptor_alignment_math() {
        use crate::vpu::command::get_fw_data_cache_align;
        assert_eq!(get_fw_data_cache_align(0), 0);
        assert_eq!(get_fw_data_cache_align(1), 64);
        assert_eq!(get_fw_data_cache_align(296), 320);
        assert_eq!(get_fw_data_cache_align(320), 320);
        // command_buffer.cpp:66-68: cmdOffset=224, cmdSize=72 (copy+fence+
        // trailing nop) -> descOffset = align(296) = 320; + 192 descriptor.
        let cmd_offset = 224usize;
        let cmd_size = 24 + 24 + 24;
        let desc_offset = get_fw_data_cache_align(cmd_offset + cmd_size);
        assert_eq!(desc_offset, 320);
        assert_eq!(desc_offset + 192, 512);
    }

    // copy_command.cpp:51-69 — ctor shape: type/size/desc_count and both
    // associated BOs.
    #[test]
    fn copy_command_ctor() {
        let src = crate::vpu::command::test_util::make_bo(64);
        let dst = crate::vpu::command::test_util::make_bo(64);
        let mut desc = VpuDescriptor::default();
        assert!(VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(
            1, 2, 64, &mut desc
        ));
        let cmd = VpuCopyCommand::new(src, dst, 64, desc);
        assert_eq!(cmd.get_command_type(), VPU_CMD_COPY);
        assert_eq!(cmd.get_commit_size(), 24);
        assert_eq!(cmd.get_associate_buffer_objects().len(), 2);
        // patchDescriptorAddress (copy_command.hpp:45-47)
        cmd.patch_descriptor_address(0xdead_beef);
        assert_eq!(cmd.get_commit_stream()[8..16], 0xdead_beefu64.to_ne_bytes());
    }
}
