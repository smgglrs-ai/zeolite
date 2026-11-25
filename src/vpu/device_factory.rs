//! DeviceFactory, translated 1:1 from
//! vpu_driver/source/os_interface/vpu_device_factory.cpp (45 lines).

#![allow(dead_code)]

use std::sync::Arc;

use crate::log_e;
use crate::vpu::device::VpuDevice;
use crate::vpu::os_interface::{OsInterface, DEV_ACCEL_PATH_};

pub struct DeviceFactory;

impl DeviceFactory {
    /// vpu_device_factory.cpp:21-43 createDevices — scan /dev/accel/accel0
    /// .. accel63; each node becomes a VPUDevice that must init() (the
    /// driver-name check happens inside init via DRM_IOCTL_VERSION,
    /// vpu_device.cpp:334-336).
    pub fn create_devices(osi: Arc<dyn OsInterface>) -> Vec<VpuDevice> {
        let mut devices = Vec::new();

        let dev_prefix = DEV_ACCEL_PATH_;
        let min_minor = 0;
        let max_minor = min_minor + 63;

        for minor in min_minor..=max_minor {
            let dev_path = format!("{}{}", dev_prefix, minor);
            let mut device = VpuDevice::new(dev_path, osi.clone());
            if !device.init() {
                continue;
            }
            devices.push(device);
        }

        if devices.is_empty() {
            log_e!("Failed to detect any VPU device");
        }

        devices
    }
}
