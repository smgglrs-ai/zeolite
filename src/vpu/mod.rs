//! Stage 1 of the zeolite translation plan: the vpu_driver leaf layer
//! (os_interface, driver api, device factory, device, hw info, buffer
//! object, logger), translated 1:1 from
//! linux-npu-driver/umd/vpu_driver/source/. Not yet wired into the runtime
//! paths (Stage 4); `zeolite info2` exercises it.

#![allow(dead_code)]

pub mod buffer_object;
pub mod command;
pub mod command_queue;
pub mod device;
pub mod device_context;
pub mod device_factory;
pub mod driver_api;
pub mod hw;
pub mod hw_info;
pub mod log;
pub mod null_interface;
pub mod os_interface;
pub mod trace;
