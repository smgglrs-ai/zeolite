//! vcl_compiler.cpp — VPUXCompilerL0 (vcl_compiler.cpp:132-330) + the
//! platform/option tables from its anonymous namespace
//! (vcl_compiler.cpp:35-130).

use crate::vcl::executable::VpuExecutableL0;
use crate::vcl::logger::VclLogger;
use crate::vcl::types::*;
use crate::vpux_utils::error::VpuxException;

/// vcl_compiler.cpp:35-36 — COMPILER_VERSION = "<build-id>.<major>.<minor>".
/// The C++ embeds a CI build id (DRIVER_COMPILER_ID from CMake,
/// vcl_compiler_l0/CMakeLists.txt:26); this translation uses the same
/// shape with the repo-local id.
pub const COMPILER_VERSION: &str = "zeolite-vpux-leaf.7.10";

/// vcl_compiler.hpp — NPU_COMPILER_VERSION (vpux/compiler/version.hpp:12-13)
pub const NPU_COMPILER_VERSION_MAJOR: u16 = 8;
pub const NPU_COMPILER_VERSION_MINOR: u16 = 5;

/// icompiler.hpp:29
pub const SUPPORTED_OPSET: u32 = 11;

/// vcl_compiler.cpp:38-45 — Platform
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum Platform {
    NPU3720 = 3720,
    NPU4000 = 4000,
    NPU5010 = 5010,
    NPU5020 = 5020,
    NPU6010 = 6010,
}

/// vcl_compiler.cpp:63-79 — the standardized platform for a PCI device ID.
pub fn platform_for_device_id(device_id: u32) -> Option<&'static str> {
    match device_id {
        0x7D1D => Some("3720"), // MeteorLake (MTL-P, MTL-H)
        0xAD1D => Some("3720"), // ArrowLake (ARL)
        0x643E => Some("4000"), // LunarLake (LNL)
        0xB03E => Some("5010"), // PantherLake Mobile (PTL-P)
        0xFD3E => Some("5020"), // Wildcatlake (WCL)
        0xD71D => Some("6010"), // Novalake (NVL)
        _ => None,
    }
}

pub fn platform_id(platform: &str) -> Result<Platform, VpuxException> {
    match platform {
        "3720" => Ok(Platform::NPU3720),
        "4000" => Ok(Platform::NPU4000),
        "5010" => Ok(Platform::NPU5010),
        "5020" => Ok(Platform::NPU5020),
        "6010" => Ok(Platform::NPU6010),
        _ => crate::vpux_throw!("Unsupported NPU platform"),
    }
}

/// vcl_compiler.cpp:189-224 — the per-platform option registry. The full
/// vpux::OV option set lives in vpux_utils/ov/options (deferred subtree);
/// the NAMES are carried here so vclGetCompilerSupportedOptions and
/// vclGetCompilerIsOptionSupported behave like the C++ shell.
pub const OPTIONS_NPU37XX: &[&str] = &[
    "PERFORMANCE_HINT",
    "PERFORMANCE_HINT_NUM_REQUESTS",
    "INFERENCE_PRECISION_HINT",
    "PERF_COUNT",
    "LOG_LEVEL",
    "NPU_PLATFORM",
    "NPU_DEVICE_ID",
    "NPU_BATCH_MODE",
    "NPU_COMPILATION_MODE",
    "NPU_COMPILATION_MODE_PARAMS",
    "NPU_BACKEND_COMPILATION_PARAMS",
    "NPU_COMPILATION_NUM_THREADS",
    "NPU_TILES",
    "NPU_STEPPING",
    "NPU_MAX_TILES",
    "NPU_DMA_ENGINES",
    "NPU_DYNAMIC_SHAPE_TO_STATIC",
    "NPU_EXECUTION_MODE_HINT",
    "NPU_COMPILER_DYNAMIC_QUANTIZATION",
    "NPU_BATCH_COMPILER_MODE_SETTINGS",
    "NPU_QDQ_OPTIMIZATION_AGGRESSIVE",
    "NPU_QDQ_OPTIMIZATION",
    "NPU_TURBO",
    "NPU_MODEL_SERIALIZER_VERSION",
    "NPU_ENABLE_WEIGHTLESS",
    "NPU_SEPARATE_WEIGHTS_VERSION",
    "NPU_WS_COMPILE_CALL_NUMBER",
    "NPU_CACHE_MODE",
    "NPU_COMPATIBILITY_CHECK",
    "NPU_EXTENSION_LIB_PATH",
    "NPU_COMPILER_CUSTOM_KERNEL_CONFIG_PATH",
    "NPU_POWER_OPTIMIZED",
    "NPU_OPTIMIZATION_LEVEL",
];

/// vcl_compiler.cpp:226-229 — NPU40XX adds ENABLE_STRIDES_FOR.
pub const OPTIONS_NPU40XX_EXTRA: &[&str] = &["NPU_ENABLE_STRIDES_FOR"];

/// vcl_compiler.cpp:231-237 — the per-platform table.
pub fn options_for_platform(platform: Option<&str>) -> Result<Vec<&'static str>, VpuxException> {
    match platform {
        None => Ok(all_options()),
        Some("3720") => Ok(OPTIONS_NPU37XX.to_vec()),
        Some("4000" | "5010" | "5020" | "6010") => Ok(OPTIONS_NPU37XX
            .iter()
            .chain(OPTIONS_NPU40XX_EXTRA)
            .copied()
            .collect()),
        Some(p) => crate::vpux_throw!("Unknown platform: {0}", p),
    }
}

fn all_options() -> Vec<&'static str> {
    OPTIONS_NPU37XX
        .iter()
        .chain(OPTIONS_NPU40XX_EXTRA)
        .copied()
        .collect()
}

/// vcl_compiler.hpp — VPUXCompilerL0.
pub struct VpuCompilerL0 {
    #[allow(dead_code)]
    pub(crate) compiler_desc: vcl_compiler_desc_t,
    pub(crate) device_desc: vcl_device_desc_t,
    pub(crate) is_device_desc_empty: bool,
    pub(crate) compiler_prop_id: String,
    pub(crate) supported_opsets: u32,
    pub(crate) device_supported_options: Vec<&'static str>,
    pub(crate) logger: std::sync::Arc<VclLogger>,
}

impl VpuCompilerL0 {
    /// vcl_compiler.cpp:245-275 — the ctor: zero/absent deviceID means an
    /// empty descriptor; properties filled from COMPILER_VERSION.
    pub fn new(
        compiler_desc: &vcl_compiler_desc_t,
        device_desc: Option<&vcl_device_desc_t>,
        vcl_logger: std::sync::Arc<VclLogger>,
    ) -> Result<Self, VpuxException> {
        let (device_desc, is_device_desc_empty) = match device_desc {
            Some(d) if d.device_id > 0 => (*d, false),
            _ => {
                vcl_logger.debug(
                    "DeviceDesc is empty or has no device ID. Using user config value for offline compilation.",
                );
                (
                    vcl_device_desc_t {
                        size: 0,
                        device_id: 0,
                        revision: 0,
                        tile_count: 0,
                    },
                    true,
                )
            }
        };

        let device_supported_options =
            options_for_platform(platform_for_device_id(device_desc.device_id))?;

        Ok(VpuCompilerL0 {
            compiler_desc: *compiler_desc,
            device_desc,
            is_device_desc_empty,
            compiler_prop_id: COMPILER_VERSION.to_string(),
            supported_opsets: SUPPORTED_OPSET,
            device_supported_options,
            logger: vcl_logger,
        })
    }

    /// vcl_compiler.hpp — getCompilerProp
    pub fn get_compiler_prop(&self) -> (String, vcl_version_info_t, u32) {
        (
            self.compiler_prop_id.clone(),
            vcl_version_info_t {
                major: NPU_COMPILER_VERSION_MAJOR,
                minor: NPU_COMPILER_VERSION_MINOR,
            },
            self.supported_opsets,
        )
    }

    /// vcl_compiler.cpp:277-305 — importNetwork. The WAVE-2 increment: the
    /// model bytes now take the real path — the vcl stream split
    /// (frontend::ov_ir::deserialize_ir_model_base, the translated
    /// xml_deserializer.cpp:76-169) and the IE-dialect import
    /// (frontend::ie::import_network, the translated NGraphImporter). The
    /// COMPILE step (the vpux pass pipeline + ELF emit) is still later
    /// waves: after a successful import this returns the documented
    /// UNSUPPORTED_FEATURE error — honest, no stand-ins. An import failure
    /// surfaces the frontend's error message through the log handle.
    pub fn import_network(
        &self,
        desc: &vcl_executable_desc_t,
    ) -> Result<VpuExecutableL0, vcl_result_t> {
        if desc.model_ir_data.is_null() {
            // vcl_bridge.cpp:293-296 checks this before dispatch; keep the
            // direct-call path equally safe.
            return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
        }
        let model_ir =
            unsafe { std::slice::from_raw_parts(desc.model_ir_data, desc.model_ir_size as usize) };
        // The API version this compiler reports (vclGetVersion).
        let version = (NPU_COMPILER_VERSION_MAJOR, NPU_COMPILER_VERSION_MINOR);
        let (xml, bin) =
            match crate::vpux::frontend::ov_ir::deserialize_ir_model_base(model_ir, version) {
                Ok(split) => split,
                Err(e) => {
                    self.logger.output_error(&format!("InvalidIrError: {e}"));
                    return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
                }
            };
        let model = match crate::vpux::frontend::ov_ir::read_model(xml, bin) {
            Ok(m) => m,
            Err(e) => {
                self.logger.output_error(&format!("read_model: {e}"));
                return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
            }
        };
        match crate::vpux::frontend::ie::import_network(
            &model,
            // no nGraph passes on this path — the model is the
            // original; no buildOVResults snapshot needed
            None,
            &crate::vpux::frontend::ie::ImportNetworkConfig::default(),
        ) {
            Ok(m) => {
                // The call FAILS with UNSUPPORTED_FEATURE; the error log
                // explains why: the import succeeded, the compile pipeline
                // (pass manager + backend) is the later-wave gap.
                self.logger.output_error(&format!(
                    "zeolite-vcl: model '{}' imported into the IE dialect ({} ops, {} inputs, \
                     {} outputs), but the compile pipeline is not translated yet (later wave)",
                    m.net_name,
                    m.ops.len(),
                    m.input_infos.len(),
                    m.output_infos.len()
                ));
                Err(VCL_RESULT_ERROR_UNSUPPORTED_FEATURE)
            }
            Err(e) => {
                self.logger.output_error(&e);
                Err(VCL_RESULT_ERROR_INVALID_ARGUMENT)
            }
        }
    }

    /// vcl_compiler.cpp:331-335
    pub fn get_options_for_platform(
        platform: Option<&str>,
    ) -> Result<Vec<&'static str>, VpuxException> {
        options_for_platform(platform)
    }

    /// vcl_compiler.cpp:337-352 — getSupportedOptions
    pub fn get_supported_options(&self, buffer: &mut [u8]) -> Result<usize, vcl_result_t> {
        let opt_list_str = self.supported_options_string();
        let string_size = opt_list_str.len() + 1;
        if string_size > buffer.len() {
            self.logger.output_error(
                "Compiler supported options list does not fit into the provided buffer!",
            );
            return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
        }
        buffer[..opt_list_str.len()].copy_from_slice(opt_list_str.as_bytes());
        buffer[opt_list_str.len()] = 0;
        Ok(string_size)
    }

    /// vcl_compiler.cpp:354-360 — getSupportedOptionsSize
    pub fn get_supported_options_size(&self) -> usize {
        self.supported_options_string().len() + 1
    }

    /// The C++ serializes the registered option list as a NUL-separated
    /// string (OptionsDesc::getSupportedAsString).
    fn supported_options_string(&self) -> String {
        // space-separated (config.cpp:231-245 getSupportedAsString)
        self.device_supported_options.join(" ")
    }

    /// vcl_compiler.cpp:362-394 — isOptionValueSupported
    pub fn is_option_value_supported(
        &self,
        option: &str,
        value: Option<&str>,
    ) -> Result<bool, VpuxException> {
        // vcl_compiler.cpp:366 — the compatibility-config set
        const COMPATIBILITY_CONFIG: &[&str] = &["NPU_DPU_GROUPS"];
        if COMPATIBILITY_CONFIG.contains(&option) {
            return Ok(true);
        }
        if option == "NPU_COMPATIBILITY_CHECK" {
            if value.is_none() {
                return Ok(true);
            }
            // checkRuntimeRequirements needs the compiled-model metadata
            // parser (compat_string_parser) + the config system; the ID /
            // tile checks that are translatable today are done inline
            if self.is_device_desc_empty || self.device_desc.tile_count == u32::MAX {
                self.logger.output_error(
                    "Cannot validate the compatibility string: device descriptor is missing or MAX_TILES is invalid.",
                );
                crate::vpux_throw!(
                    "Cannot validate the compatibility string: device descriptor is missing or MAX_TILES is invalid."
                );
            }
            if platform_for_device_id(self.device_desc.device_id).is_none() {
                return Ok(false);
            }
            // The full compatibility-string parse is deferred with the
            // frontend; report unsupported rather than a wrong answer.
            return Ok(false);
        }
        if !self.device_supported_options.contains(&option) {
            return Ok(false);
        }
        // value validation (OptionsDesc::isValueSupported) is part of the
        // deferred ov/config subtree; accept known options with values
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux_utils::logger::LogLevel;

    fn logger() -> std::sync::Arc<VclLogger> {
        std::sync::Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true))
    }

    fn lnl_desc() -> vcl_device_desc_t {
        vcl_device_desc_t {
            size: 24,
            device_id: 0x643E,
            revision: 0,
            tile_count: 2,
        }
    }

    #[test]
    fn platform_table() {
        assert_eq!(platform_for_device_id(0x7D1D), Some("3720"));
        assert_eq!(platform_for_device_id(0xAD1D), Some("3720"));
        assert_eq!(platform_for_device_id(0x643E), Some("4000"));
        assert_eq!(platform_for_device_id(0xB03E), Some("5010"));
        assert_eq!(platform_for_device_id(0xFD3E), Some("5020"));
        assert_eq!(platform_for_device_id(0xD71D), Some("6010"));
        assert_eq!(platform_for_device_id(0x1234), None);
    }

    #[test]
    fn platform_ids() {
        assert_eq!(platform_id("3720").unwrap(), Platform::NPU3720);
        assert_eq!(platform_id("6010").unwrap(), Platform::NPU6010);
        assert!(platform_id("9999").is_err());
    }

    #[test]
    fn empty_device_desc() {
        let log = logger();
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            None,
            log.clone(),
        )
        .unwrap();
        assert!(c.is_device_desc_empty);
        // all options when the device is unknown (vcl_compiler.cpp:199-201)
        assert_eq!(c.device_supported_options.len(), OPTIONS_NPU37XX.len() + 1);

        let c2 = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&vcl_device_desc_t {
                size: 24,
                device_id: 0,
                revision: 0,
                tile_count: 0,
            }),
            log,
        )
        .unwrap();
        assert!(c2.is_device_desc_empty); // deviceID == 0 -> empty (vcl_compiler.cpp:254)
    }

    #[test]
    fn per_platform_options() {
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        assert!(!c.is_device_desc_empty);
        // NPU40XX family: 37XX options + ENABLE_STRIDES_FOR
        assert_eq!(c.device_supported_options.len(), OPTIONS_NPU37XX.len() + 1);
        assert!(c
            .device_supported_options
            .contains(&"NPU_ENABLE_STRIDES_FOR"));
        assert!(!c.device_supported_options.contains(&"NPU_BOGUS"));
    }

    #[test]
    fn compiler_prop() {
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        let (id, version, opsets) = c.get_compiler_prop();
        assert_eq!(version.major, 8); // version.hpp:12
        assert_eq!(version.minor, 5);
        assert_eq!(opsets, 11); // icompiler.hpp:29
        assert_eq!(id, COMPILER_VERSION);
    }

    #[test]
    fn options_serialization_and_size() {
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        let expected = c.get_supported_options_size();
        let mut buf = vec![0u8; expected];
        let written = c.get_supported_options(&mut buf).unwrap();
        assert_eq!(written, expected);
        assert_eq!(buf[expected - 1], 0); // NUL-terminated
        let s = std::ffi::CStr::from_bytes_until_nul(&buf)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(s.contains("NPU_TILES"));
        assert!(s.contains("NPU_ENABLE_STRIDES_FOR"));

        // too-small buffer -> INVALID_ARGUMENT (vcl_compiler.cpp:344-347)
        let mut small = vec![0u8; 4];
        assert_eq!(
            c.get_supported_options(&mut small),
            Err(VCL_RESULT_ERROR_INVALID_ARGUMENT)
        );
    }

    #[test]
    fn option_support() {
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        assert!(c.is_option_value_supported("NPU_DPU_GROUPS", None).unwrap()); // compat set
        assert!(c.is_option_value_supported("NPU_TILES", Some("2")).unwrap());
        assert!(!c.is_option_value_supported("NPU_BOGUS", None).unwrap());
        // NPU_COMPATIBILITY_CHECK with a value but an incomplete backend:
        // no wrong answers (vcl_compiler.cpp:383-386 -> false for safety)
        assert!(!c
            .is_option_value_supported("NPU_COMPATIBILITY_CHECK", Some("x"))
            .unwrap());
        assert!(c
            .is_option_value_supported("NPU_COMPATIBILITY_CHECK", None)
            .unwrap());
    }

    #[test]
    fn import_network_reports_missing_backend() {
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        let r = c.import_network(&vcl_executable_desc_t {
            model_ir_data: std::ptr::null(),
            model_ir_size: 0,
            options: std::ptr::null(),
            options_size: 0,
        });
        assert_eq!(r.err(), Some(VCL_RESULT_ERROR_INVALID_ARGUMENT));
    }

    #[test]
    fn import_network_runs_the_real_frontend() {
        // A real (tiny) OV IR through the marshalled vcl stream: the import
        // succeeds, the compile step is honestly UNSUPPORTED_FEATURE.
        let c = VpuCompilerL0::new(
            &vcl_compiler_desc_t {
                version: Default::default(),
                debug_level: VCL_LOG_INFO as i32,
            },
            Some(&lnl_desc()),
            logger(),
        )
        .unwrap();
        let xml = br#"<?xml version="1.0"?>
<net name="tiny" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="4,128" element_type="f16" />
			<output><port id="0" precision="FP16"><dim>4</dim><dim>128</dim></port></output>
		</layer>
		<layer id="1" name="w" type="Const" version="opset1">
			<data element_type="f16" shape="128, 8" offset="0" size="2048" />
			<output><port id="0" precision="FP16"><dim>128</dim><dim>8</dim></port></output>
		</layer>
		<layer id="2" name="mm" type="MatMul" version="opset1">
			<data transpose_a="false" transpose_b="false" />
			<input>
				<port id="0" precision="FP16"><dim>4</dim><dim>128</dim></port>
				<port id="1" precision="FP16"><dim>128</dim><dim>8</dim></port>
			</input>
			<output><port id="2" precision="FP16"><dim>4</dim><dim>8</dim></port></output>
		</layer>
		<layer id="3" name="y" type="Result" version="opset1">
			<input><port id="0" precision="FP16"><dim>4</dim><dim>8</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1" />
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0" />
	</edges>
	<rt_info />
</net>
"#;
        let bin = vec![0u8; 2048];
        let stream = crate::vpux::frontend::marshal_ov_ir(
            (NPU_COMPILER_VERSION_MAJOR, NPU_COMPILER_VERSION_MINOR),
            xml,
            &bin,
        );
        let r = c.import_network(&vcl_executable_desc_t {
            model_ir_data: stream.as_ptr(),
            model_ir_size: stream.len() as u64,
            options: std::ptr::null(),
            options_size: 0,
        });
        // The import ran; the compile step is the later-wave gap.
        assert_eq!(r.err(), Some(VCL_RESULT_ERROR_UNSUPPORTED_FEATURE));
        // A garbage model is rejected as InvalidIrError, not a crash.
        let bad = b"garbage".to_vec();
        let r = c.import_network(&vcl_executable_desc_t {
            model_ir_data: bad.as_ptr(),
            model_ir_size: bad.len() as u64,
            options: std::ptr::null(),
            options_size: 0,
        });
        assert_eq!(r.err(), Some(VCL_RESULT_ERROR_INVALID_ARGUMENT));
    }
}
