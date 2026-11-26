//! VPUInferenceExecute, translated 1:1 from
//! vpu_driver/source/command/inference_execute.{hpp,cpp} (100 + 196 lines).
//!
//! TRAIT BOUNDARIES (wired in Stage 4):
//! - `ElfParser` — the C++ holds shared_ptr<L0::ElfParser>
//!   (inference_execute.hpp:38, 83) and calls applyInputOutputs
//!   (elf_parser.hpp:118-127), getSharedScratchSize (:88),
//!   updateSharedScratchBuffers (:114-117) and getBlobName (:128);
//!   implemented by crate::elf_parser::ElfParser.
//! - `GraphProfilingQuery` — L0::GraphProfilingQuery (inference_execute.hpp:29,
//!   46, 89); the graph.hpp shape (bo, queryPtr, size).
//! - `elf::HostParsedInference` — reused from the translated boundary trait
//!   crate::elf_parser::HostParsedInference (Arc<dyn _>), implemented by
//!   crate::vpux_hpi::HostParsedInference.

#![allow(dead_code)]

use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::command::{
    ArgumentStridesMap, Command, CommandBase, CommandStorage, ScheduleType,
};
use crate::vpu::command::command_buffer::VpuCommandBuffer;
use crate::vpu::log::LOGM_VPU_CMD;

/// L0::ElfParser trait boundary (elf_parser.hpp:88-128) — the methods
/// VPUInferenceExecute calls.
pub trait ElfParser {
    /// elf_parser.hpp:118-127 applyInputOutputs.
    fn apply_input_outputs(
        &self,
        hpi: &Arc<dyn crate::elf_parser::HostParsedInference>,
        inputs: &[*const c_void],
        outputs: &[*const c_void],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<&GraphProfilingQuery>,
        user_bos: &mut Vec<Arc<VpuBufferObject>>,
    ) -> bool;

    /// elf_parser.hpp:88 getSharedScratchSize. The C++ returns a const
    /// reference to the parser's map; the Rust port returns an owned copy
    /// (the driver-side map lives behind a mutex).
    fn get_shared_scratch_size(&self) -> HashMap<BoType, usize>;

    /// elf_parser.hpp:114-117 updateSharedScratchBuffers.
    fn update_shared_scratch_buffers(
        &self,
        hpi: &Arc<dyn crate::elf_parser::HostParsedInference>,
        scratch_buffers: &HashMap<BoType, Arc<VpuBufferObject>>,
    );

    /// elf_parser.hpp:128 getBlobName.
    fn get_blob_name(&self) -> &str;
}

/// L0::GraphProfilingQuery (graph.hpp) — the query buffer the L0 layer
/// allocates for profiling-enabled graphs; applyInputOutputs reads its BO,
/// query pointer and size (elf_parser.cpp:1015-1031).
#[derive(Clone)]
pub struct GraphProfilingQuery {
    pub bo: Option<Arc<VpuBufferObject>>,
    pub query_ptr: usize,
    pub size: u64,
}

impl GraphProfilingQuery {
    /// graph.hpp getBo.
    pub fn get_bo(&self) -> Option<Arc<VpuBufferObject>> {
        self.bo.clone()
    }
    /// graph.hpp getQueryPtr.
    pub fn get_query_ptr(&self) -> usize {
        self.query_ptr
    }
    /// graph.hpp getSize.
    pub fn get_size(&self) -> u64 {
        self.size
    }
}

pub struct VpuInferenceExecute {
    base: CommandBase,
    parser: Arc<dyn ElfParser>,
    hpi: Arc<dyn crate::elf_parser::HostParsedInference>,
    inputs: std::cell::RefCell<Vec<*const c_void>>,
    outputs: std::cell::RefCell<Vec<*const c_void>>,
    input_strides: std::cell::RefCell<ArgumentStridesMap>,
    output_strides: std::cell::RefCell<ArgumentStridesMap>,
    profiling_query: Option<GraphProfilingQuery>,

    /// inputs, outputs and graph profiling buffer (inference_execute.hpp:92).
    user_arg_index: usize,
    user_arg_handles: std::cell::RefCell<Vec<u32>>,

    /// shared scratch buffer, on command create the value is invalid
    /// (inference_execute.hpp:96).
    last_scratch_bo_handle: std::cell::RefCell<HashMap<BoType, u32>>,
    optimize_for_dynamic_shapes: bool,
}

impl VpuInferenceExecute {
    /// inference_execute.cpp:24-66 ctor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        parser: Arc<dyn ElfParser>,
        hpi: Arc<dyn crate::elf_parser::HostParsedInference>,
        inputs: &[*const c_void],
        outputs: &[*const c_void],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<GraphProfilingQuery>,
        inference_id: u64,
        bos: &[Arc<VpuBufferObject>],
        user_bos: &[Arc<VpuBufferObject>],
        optimize_for_dynamic_shapes: bool,
    ) -> VpuInferenceExecute {
        let mut cmd = VpuCmdInferenceExecute::default();
        cmd.header.type_ = VPU_CMD_INFERENCE_EXECUTE;
        cmd.header.size = std::mem::size_of::<VpuCmdInferenceExecute>() as u16;
        cmd.inference_id = inference_id;
        cmd.host_mapped_inference.address = bos[0].get_vpu_addr();
        cmd.host_mapped_inference.width = bos[0].get_alloc_size() as u32;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::InferenceExecute(cmd);

        base.append_associate_buffer_objects(bos);
        let user_arg_index = base.get_associate_buffer_objects().len();

        base.append_associate_buffer_objects(user_bos);

        let user_arg_handles = user_bos.iter().map(|bo| bo.get_handle()).collect();

        log_m!(
            LOGM_VPU_CMD,
            "VPUInferenceExecute command created - inference_id: {}",
            inference_id
        );

        VpuInferenceExecute {
            base,
            parser,
            hpi,
            inputs: std::cell::RefCell::new(inputs.to_vec()),
            outputs: std::cell::RefCell::new(outputs.to_vec()),
            input_strides: std::cell::RefCell::new(input_strides.clone()),
            output_strides: std::cell::RefCell::new(output_strides.clone()),
            profiling_query,
            user_arg_index,
            user_arg_handles: std::cell::RefCell::new(user_arg_handles),
            last_scratch_bo_handle: std::cell::RefCell::new(HashMap::new()),
            optimize_for_dynamic_shapes,
        }
    }

    /// inference_execute.cpp:68-103 create — applyInputOutputs then ctor;
    /// collects the user BOs.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        parser: Arc<dyn ElfParser>,
        cmd_hpi: &Arc<dyn crate::elf_parser::HostParsedInference>,
        input_ptrs: &[*const c_void],
        output_ptrs: &[*const c_void],
        input_strides: &ArgumentStridesMap,
        output_strides: &ArgumentStridesMap,
        profiling_query: Option<GraphProfilingQuery>,
        inference_id: u64,
        bos: &[Arc<VpuBufferObject>],
        optimize_for_dynamic_shapes: bool,
    ) -> Option<Arc<VpuInferenceExecute>> {
        let mut user_bos: Vec<Arc<VpuBufferObject>> =
            Vec::with_capacity(input_ptrs.len() + output_ptrs.len());
        if !parser.apply_input_outputs(
            cmd_hpi,
            input_ptrs,
            output_ptrs,
            input_strides,
            output_strides,
            profiling_query.as_ref(),
            &mut user_bos,
        ) {
            log_e!("Failed to apply arguments to elf executor");
            return None;
        }

        Some(Arc::new(VpuInferenceExecute::new(
            parser,
            cmd_hpi.clone(),
            input_ptrs,
            output_ptrs,
            input_strides,
            output_strides,
            profiling_query,
            inference_id,
            bos,
            &user_bos,
            optimize_for_dynamic_shapes,
        )))
    }

    /// inference_execute.cpp:105-141 setUpdates.
    fn set_updates_impl(
        &self,
        updates_map: &crate::vpu::command::command::ArgumentUpdatesMap,
    ) -> bool {
        let num_input_args = self.inputs.borrow().len() as u32;
        let num_output_args = self.outputs.borrow().len() as u32;
        let num_args = num_input_args + num_output_args;

        for (&arg_index, arg_update) in updates_map {
            if arg_index >= num_args {
                log_e!(
                    "Invalid argument index ({}). It exceeds the number of graph arguments {}",
                    arg_index,
                    num_args
                );
                return false;
            }

            if arg_index < num_input_args {
                if let Some(ptr) = arg_update.ptr {
                    self.inputs.borrow_mut()[arg_index as usize] = ptr as *const c_void;
                }
                if let Some(strides) = arg_update.strides {
                    self.input_strides.borrow_mut().insert(arg_index, strides);
                } else if !self.optimize_for_dynamic_shapes {
                    self.input_strides.borrow_mut().remove(&arg_index);
                }
            } else {
                let output_index = (arg_index - num_input_args) as usize;
                if let Some(ptr) = arg_update.ptr {
                    self.outputs.borrow_mut()[output_index] = ptr as *const c_void;
                }
                if let Some(strides) = arg_update.strides {
                    self.output_strides.borrow_mut().insert(arg_index, strides);
                } else if !self.optimize_for_dynamic_shapes {
                    self.output_strides.borrow_mut().remove(&arg_index);
                }
            }
        }
        self.base.cmd_needs_update.set(true);
        true
    }

    /// inference_execute.cpp:143-170 update — re-applies arguments and
    /// swaps the user BO handles in the command buffer.
    fn update_impl(&self, command_buffer: &VpuCommandBuffer) -> bool {
        if !self.base.cmd_needs_update.get() {
            return true;
        }

        self.base.cmd_needs_update.set(false);

        let mut user_args: Vec<Arc<VpuBufferObject>> = Vec::new();
        if !self.parser.apply_input_outputs(
            &self.hpi,
            &self.inputs.borrow(),
            &self.outputs.borrow(),
            &self.input_strides.borrow(),
            &self.output_strides.borrow(),
            self.profiling_query.as_ref(),
            &mut user_args,
        ) {
            return false;
        }

        let new_handles: Vec<u32> = user_args.iter().map(|bo| bo.get_handle()).collect();

        command_buffer.replace_buffer_handles(&self.user_arg_handles.borrow(), &new_handles);
        *self.user_arg_handles.borrow_mut() = new_handles;

        self.base
            .erase_associated_buffer_objects(self.user_arg_index);
        self.base.append_associate_buffer_objects(&user_args);
        true
    }

    /// inference_execute.cpp:172-175 getSharedScratchSize.
    pub fn get_shared_scratch_size(&self) -> HashMap<BoType, usize> {
        self.parser.get_shared_scratch_size()
    }

    /// inference_execute.cpp:177-188 updateScratchBuffer.
    pub fn update_scratch_buffer(
        &self,
        cmd_buffer: &VpuCommandBuffer,
        scratch_buffers: &HashMap<BoType, Arc<VpuBufferObject>>,
    ) {
        self.parser
            .update_shared_scratch_buffers(&self.hpi, scratch_buffers);
        for (ty, scratch_buffer) in scratch_buffers {
            let handle = self
                .last_scratch_bo_handle
                .borrow()
                .get(ty)
                .copied()
                .unwrap_or(u32::MAX);
            cmd_buffer.replace_buffer_handles(&[handle], &[scratch_buffer.get_handle()]);
            self.last_scratch_bo_handle
                .borrow_mut()
                .insert(*ty, scratch_buffer.get_handle());
        }
    }

    /// inference_execute.cpp:190-196 getBlobName.
    pub fn get_blob_name(&self) -> &str {
        self.parser.get_blob_name()
    }

    /// inference_execute.hpp:80 getUserArgHandles.
    pub fn get_user_arg_handles(&self) -> Vec<u32> {
        self.user_arg_handles.borrow().clone()
    }
}

impl Command for VpuInferenceExecute {
    fn base(&self) -> &CommandBase {
        &self.base
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// inference_execute.hpp:71 / cpp:105-141.
    fn set_updates(&self, updates_map: &crate::vpu::command::command::ArgumentUpdatesMap) -> bool {
        self.set_updates_impl(updates_map)
    }

    /// inference_execute.hpp:72 / cpp:143-170.
    fn update(&self, command_buffer: &VpuCommandBuffer) -> bool {
        self.update_impl(command_buffer)
    }
}
