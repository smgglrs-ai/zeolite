//! VPUCommand base, translated 1:1 from
//! vpu_driver/source/command/command.{hpp,cpp} (122 + 60 lines).
//!
//! Ownership / mutability judgment calls:
//! - C++ `std::any command` (command.hpp:113) -> `CommandStorage` enum over
//!   the fw command structs; getCommitSize() reads hdr->size exactly as the
//!   C++ does (sizeof of the active variant, except the custom-size NOP).
//! - C++ holds shared_ptr<VPUCommand> and mutates through it
//!   (patchDescriptorAddress command_buffer.cpp:173, update/eraseAssociated
//!   inference_execute.cpp:160-168). The base fields are therefore interior-
//!   mutable (RefCell/Cell); the commands themselves are Arc-shared.
//! - getCommitStream() returns a borrowed pointer in C++
//!   (command.hpp:61-63); here it copies the active variant's bytes (a few
//!   dozen bytes per command add — the bytes written to the BO are
//!   identical).

#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::nop_command::VpuCmdNop;
use crate::vpu::command::VpuDeviceContext;

/// command.hpp:30-33 struct VPUDescriptor.
#[derive(Default)]
pub struct VpuDescriptor {
    pub data: Vec<u8>,
    pub num_descriptors: u32,
}

/// command.hpp:37-45 enum class ScheduleType.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ScheduleType {
    /// Generic command that is added to the command buffer.
    #[default]
    Generic,
    /// Synchronize command ends the command buffer. All the following
    /// commands are added to a new command buffer.
    Synchronize,
}

/// command.hpp:86-93 ArgumentUpdates / ArgumentUpdatesMap. The C++ stores a
/// `const void *` argument pointer; here a usize address (keeps the map
/// Send/Sync-free of raw-pointer semantics).
#[derive(Clone, Copy, Default)]
pub struct ArgumentUpdates {
    pub ptr: Option<usize>,
    pub strides: Option<ArgumentStrides>,
}

/// command.hpp:91-93 — key: argument index, value: ptr and/or strides.
pub type ArgumentUpdatesMap = HashMap<u32, ArgumentUpdates>;

/// umd_common.hpp:75-76.
pub type ArgumentStrides = [u32; crate::vpu::command::DEVICE_BUFFER_MAX_STRIDES];
pub type ArgumentStridesMap = HashMap<u32, ArgumentStrides>;

/// The `std::any command` member (command.hpp:113): one variant per fw
/// command struct any_cast'd by the concrete getHeader() implementations.
/// The NOP carries a zero-filled body so a size-larger-than-struct NOP
/// commits exactly `header.size` bytes (see nop_command.cpp:16-24 — the C++
/// reads past the 8-byte std::any storage, which is UB-but-benign because
/// the FW ignores NOP bodies; here the body is explicit and deterministic).
pub enum CommandStorage {
    Nop { cmd: VpuCmdNop, body: Vec<u8> },
    Barrier(VpuCmdBarrier),
    CopyBuffer(VpuCmdCopyBuffer),
    MemoryFill(VpuCmdMemoryFill),
    MetricQuery(VpuCmdMetricQuery),
    Timestamp(VpuCmdTimestamp),
    Fence(VpuCmdFence),
    InferenceExecute(VpuCmdInferenceExecute),
}

impl CommandStorage {
    /// The header of the active variant — the C++ reinterpret_casts the
    /// any_cast result (each concrete getHeader, e.g. nop_command.hpp:37-40).
    pub fn header(&self) -> &VpuCmdHeader {
        match self {
            CommandStorage::Nop { cmd, .. } => &cmd.header,
            CommandStorage::Barrier(c) => &c.header,
            CommandStorage::CopyBuffer(c) => &c.header,
            CommandStorage::MemoryFill(c) => &c.header,
            CommandStorage::MetricQuery(c) => &c.header,
            CommandStorage::Timestamp(c) => &c.header,
            CommandStorage::Fence(c) => &c.header,
            CommandStorage::InferenceExecute(c) => &c.header,
        }
    }

    pub fn header_mut(&mut self) -> &mut VpuCmdHeader {
        match self {
            CommandStorage::Nop { cmd, .. } => &mut cmd.header,
            CommandStorage::Barrier(c) => &mut c.header,
            CommandStorage::CopyBuffer(c) => &mut c.header,
            CommandStorage::MemoryFill(c) => &mut c.header,
            CommandStorage::MetricQuery(c) => &mut c.header,
            CommandStorage::Timestamp(c) => &mut c.header,
            CommandStorage::Fence(c) => &mut c.header,
            CommandStorage::InferenceExecute(c) => &mut c.header,
        }
    }

    /// command.hpp:61-63 getCommitStream — the byte stream of the active
    /// variant, `header.size` bytes long (a copy; see module doc).
    pub fn commit_bytes(&self) -> Vec<u8> {
        match self {
            CommandStorage::Nop { cmd, body } => {
                let mut v = Vec::with_capacity(8 + body.len());
                v.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(cmd as *const VpuCmdNop as *const u8, 8)
                });
                v.extend_from_slice(body);
                v
            }
            CommandStorage::Barrier(c) => c.to_ne_bytes(),
            CommandStorage::CopyBuffer(c) => c.to_ne_bytes(),
            CommandStorage::MemoryFill(c) => c.to_ne_bytes(),
            CommandStorage::MetricQuery(c) => c.to_ne_bytes(),
            CommandStorage::Timestamp(c) => c.to_ne_bytes(),
            CommandStorage::Fence(c) => c.to_ne_bytes(),
            CommandStorage::InferenceExecute(c) => c.to_ne_bytes(),
        }
    }

    /// Copy of the active fence command, for setSyncFenceAddr
    /// (command_buffer.cpp:305-306 reinterpret_casts the commit stream of a
    /// synchronize command; only fence commands are synchronize commands).
    pub fn as_fence(&self) -> Option<VpuCmdFence> {
        match self {
            CommandStorage::Fence(c) => Some(*c),
            _ => None,
        }
    }
}

trait NeBytes {
    fn to_ne_bytes(&self) -> Vec<u8>;
}

impl NeBytes for VpuCmdBarrier {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdCopyBuffer {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdMemoryFill {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdMetricQuery {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdTimestamp {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdFence {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}
impl NeBytes for VpuCmdInferenceExecute {
    fn to_ne_bytes(&self) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
        .to_vec()
    }
}

/// The VPUCommand data members (command.hpp:113-120) + non-virtual API.
/// Concrete commands embed this and implement `Command`.
pub struct CommandBase {
    /// command.hpp:118 ScheduleType sType.
    s_type: ScheduleType,
    /// command.hpp:113 std::any command.
    pub(crate) command: RefCell<CommandStorage>,
    /// command.hpp:119 associated buffer objects.
    buffer_objects: RefCell<Vec<Arc<VpuBufferObject>>>,
    /// command.hpp:120 std::optional<VPUDescriptor> descriptor.
    descriptor: RefCell<Option<VpuDescriptor>>,
    /// command.hpp:115 bool cmdNeedsUpdate.
    pub(crate) cmd_needs_update: Cell<bool>,
}

impl CommandBase {
    /// command.cpp:21-22 VPUCommand(ScheduleType).
    pub fn new(s_type: ScheduleType) -> CommandBase {
        CommandBase {
            s_type,
            command: RefCell::new(CommandStorage::Barrier(VpuCmdBarrier::default())),
            buffer_objects: RefCell::new(Vec::new()),
            descriptor: RefCell::new(None),
            cmd_needs_update: Cell::new(false),
        }
    }

    /// command.hpp:54-59 getCommitSize — hdr->size, 0 without a header.
    pub fn get_commit_size(&self) -> usize {
        self.command.borrow().header().size as usize
    }

    /// command.hpp:65-70 getCommandType.
    pub fn get_command_type(&self) -> u16 {
        self.command.borrow().header().type_
    }

    /// command.hpp:61-63 getCommitStream (as bytes; see module doc).
    pub fn get_commit_stream(&self) -> Vec<u8> {
        self.command.borrow().commit_bytes()
    }

    /// command.hpp:72-75 getDescriptorData/getDescriptorSize.
    pub fn get_descriptor_data(&self) -> Vec<u8> {
        self.descriptor
            .borrow()
            .as_ref()
            .map(|d| d.data.clone())
            .unwrap_or_default()
    }

    pub fn get_descriptor_size(&self) -> usize {
        self.descriptor
            .borrow()
            .as_ref()
            .map_or(0, |d| d.data.len())
    }

    /// command.hpp:80-82 getAssociateBufferObjects (snapshot — the C++
    /// returns a reference; callers only iterate).
    pub fn get_associate_buffer_objects(&self) -> Vec<Arc<VpuBufferObject>> {
        self.buffer_objects.borrow().clone()
    }

    /// command.hpp:84 isSynchronizeCommand.
    pub fn is_synchronize_command(&self) -> bool {
        self.s_type == ScheduleType::Synchronize
    }

    /// command.hpp:110 setDescriptor(VPUDescriptor &&).
    pub(crate) fn set_descriptor(&self, d: VpuDescriptor) {
        *self.descriptor.borrow_mut() = Some(d);
    }

    // command.cpp:24-33 appendAssociateBufferObject(ctx, assocPtr).
    pub(crate) fn append_associate_buffer_object_ptr(
        &self,
        ctx: &dyn VpuDeviceContext,
        assoc_ptr: *const c_void,
    ) -> bool {
        let bo = match ctx.find_buffer_object(assoc_ptr) {
            Some(bo) => bo,
            None => {
                log_e!(
                    "Failed to find a pointer {:p} associated with VPUCommand",
                    assoc_ptr
                );
                return false;
            }
        };
        self.append_associate_buffer_object(&bo);
        true
    }

    // command.cpp:35-40 appendAssociateBufferObject(vector).
    pub(crate) fn append_associate_buffer_objects(
        &self,
        buffer_objects_input: &[Arc<VpuBufferObject>],
    ) {
        for bo in buffer_objects_input {
            self.append_associate_buffer_object(bo);
        }
    }

    // command.cpp:47-54 appendAssociateBufferObject(shared_ptr) — dedup by
    // object identity.
    pub(crate) fn append_associate_buffer_object(&self, bo: &Arc<VpuBufferObject>) {
        let mut bos = self.buffer_objects.borrow_mut();
        if !bos.iter().any(|b| Arc::ptr_eq(b, bo)) {
            bos.push(bo.clone());
        }
    }

    // command.cpp:42-45 appendAssociateBufferObject(ctx, bo).
    pub(crate) fn append_associate_buffer_object_ctx(
        &self,
        ctx: &dyn VpuDeviceContext,
        bo: &VpuBufferObject,
    ) {
        if let Some(bo_as_shared) = ctx.find_buffer_object(bo.get_base_pointer() as *const c_void) {
            self.append_associate_buffer_object(&bo_as_shared);
        }
    }

    // command.cpp:56-58 eraseAssociatedBufferObjects(pos).
    pub(crate) fn erase_associated_buffer_objects(&self, pos: usize) {
        self.buffer_objects.borrow_mut().truncate(pos);
    }
}

/// command.hpp:35-121 class VPUCommand — the virtual surface. The default
/// bodies are the C++ base implementations.
pub trait Command {
    /// Access to the VPUCommand base subobject.
    fn base(&self) -> &CommandBase;

    /// dynamic_cast support (command_buffer.cpp:187, 432;
    /// command_buffer_trace.cpp:302).
    fn as_any(&self) -> &dyn std::any::Any;

    // Non-virtual VPUCommand API, forwarded to the base:

    /// command.hpp:54-59.
    fn get_commit_size(&self) -> usize {
        self.base().get_commit_size()
    }
    /// command.hpp:61-63.
    fn get_commit_stream(&self) -> Vec<u8> {
        self.base().get_commit_stream()
    }
    /// command.hpp:65-70.
    fn get_command_type(&self) -> u16 {
        self.base().get_command_type()
    }
    /// command.hpp:72-73.
    fn get_descriptor_data(&self) -> Vec<u8> {
        self.base().get_descriptor_data()
    }
    /// command.hpp:75.
    fn get_descriptor_size(&self) -> usize {
        self.base().get_descriptor_size()
    }
    /// command.hpp:80-82.
    fn get_associate_buffer_objects(&self) -> Vec<Arc<VpuBufferObject>> {
        self.base().get_associate_buffer_objects()
    }
    /// command.hpp:84.
    fn is_synchronize_command(&self) -> bool {
        self.base().is_synchronize_command()
    }

    // Virtuals with base implementations:

    /// command.hpp:76-78 patchDescriptorAddress — only VPUCopyCommand
    /// overrides (copy_command.hpp:45-47).
    fn patch_descriptor_address(&self, _vpu_addr: u64) {
        log_e!(
            "Command with type {:#x} does not implement patchDescriptorAddress",
            self.get_command_type()
        );
    }

    /// command.hpp:95-98 setUpdates — only VPUInferenceExecute overrides
    /// (inference_execute.cpp:105-141).
    fn set_updates(&self, _updates_map: &ArgumentUpdatesMap) -> bool {
        log_e!(
            "Command with type {:#x} does not support changing arguments",
            self.get_command_type()
        );
        false
    }

    /// command.hpp:100 update — only VPUInferenceExecute overrides
    /// (inference_execute.cpp:143-170).
    fn update(
        &self,
        _command_buffer: &crate::vpu::command::command_buffer::VpuCommandBuffer,
    ) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // command.cpp:47-54 — associated BO dedup is by object identity
    // (b.get() == bo.get()), two Arcs to the same BO collapse to one entry.
    #[test]
    fn associate_buffer_object_dedup() {
        let bo = crate::vpu::command::test_util::make_bo(16);
        let base = CommandBase::new(ScheduleType::Generic);
        base.append_associate_buffer_object(&bo);
        base.append_associate_buffer_object(&bo);
        assert_eq!(base.get_associate_buffer_objects().len(), 1);

        // command.cpp:56-58 eraseAssociatedBufferObjects truncates from pos.
        let other = crate::vpu::command::test_util::make_bo(16);
        base.append_associate_buffer_object(&other);
        assert_eq!(base.get_associate_buffer_objects().len(), 2);
        base.erase_associated_buffer_objects(1);
        assert_eq!(base.get_associate_buffer_objects().len(), 1);
        assert!(Arc::ptr_eq(&base.get_associate_buffer_objects()[0], &bo));
    }
}
