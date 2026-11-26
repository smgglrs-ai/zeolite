//! Command-buffer dump formatters, translated 1:1 from
//! vpu_driver/source/command/command_buffer_trace.cpp (355 lines) —
//! getCmdTypeStr, getBufferTypeStr, jsonEscape, commandBufferToJson and
//! printCommandBuffer. (The file's `#else` arm — empty stubs for
//! ENABLE_NPU_LOGGING builds, command_buffer_trace.cpp:340-353 — is the
//! Rust log gate: the level starts at QUIET so nothing prints unless
//! ZE_INTEL_NPU_LOGLEVEL/ZE_INTEL_NPU_LOGMASK are set, the same runtime
//! default as the C++. The methods are methods on VpuCommandBuffer exactly
//! as in C++; they live in this module because the C++ keeps them in a
//! separate translation unit from command_buffer.cpp.)

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_m;
use crate::vpu::buffer_object::BoType;
use crate::vpu::command::command::Command;
use crate::vpu::command::command_buffer::{VpuCommandBuffer, OFF_HEADER};
use crate::vpu::command::inference_execute::VpuInferenceExecute;
use crate::vpu::log::{get_log_level, get_log_mask, INFO, LOGM_VPU_CMD};

impl VpuCommandBuffer {
    /// command_buffer.hpp:123 printCommandBuffer / command_buffer_trace.cpp:331-336.
    pub fn print_command_buffer(&self, description: &str) {
        if get_log_level() < INFO || (LOGM_VPU_CMD & get_log_mask()) == 0 {
            return;
        }

        log_m!(
            LOGM_VPU_CMD,
            "Print command buffer: {}",
            self.command_buffer_to_json(description)
        );
    }

    /// command_buffer_trace.cpp:109-329 commandBufferToJson.
    pub fn command_buffer_to_json(&self, description: &str) -> String {
        use std::fmt::Write;

        let buffer_ptr = self.buffer.get_base_pointer();
        let cmd_header = unsafe { &*self.header_ptr() };
        let mut oss = String::new();

        let _ = writeln!(oss, "{{");
        let _ = writeln!(oss, "  \"description\": \"{}\",", json_escape(description));
        let _ = writeln!(oss, "  \"header_cpu_address\": \"{:p}\",", cmd_header);
        let _ = writeln!(
            oss,
            "  \"header_vpu_address\": \"0x{:x}\",",
            self.buffer
                .get_vpu_addr_of(cmd_header as *const VpuCmdBufferHeader as *const c_void)
        );
        let _ = writeln!(oss, "  \"header_handle\": {},", self.buffer.get_handle());
        let _ = writeln!(
            oss,
            "  \"cmd_buffer_size\": {},",
            cmd_header.cmd_buffer_size
        );
        // command_buffer_trace.cpp:123-124 — (api_version >> 16) << "."
        // << (api_version & 0xFFFF).
        let api_version_str = format!(
            "{}.{}",
            cmd_header.api_version >> 16,
            cmd_header.api_version & 0xFFFF
        );
        let _ = writeln!(oss, "  \"api_version\": \"{api_version_str}\",");
        let _ = writeln!(oss, "  \"cmd_offset\": {},", cmd_header.cmd_offset);
        let _ = writeln!(
            oss,
            "  \"context_save_area_address\": \"0x{:x}\",",
            cmd_header.context_save_area_address
        );

        let _ = write!(oss, "  \"preemption_buffer\": ");
        let preemption = self.preemption_buffer.borrow().clone();
        match preemption {
            Some(p) => {
                let _ = write!(
                    oss,
                    "{{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                    p.get_handle(),
                    p.get_vpu_addr(),
                    p.get_alloc_size()
                );
            }
            None => {
                let _ = write!(oss, "null");
            }
        }
        let _ = writeln!(oss, ",");

        let _ = write!(oss, "  \"scratch_buffers\": [");
        let scratch = self.inference_scratch_buffers.borrow().clone();
        let mut first_scratch = true;
        for (ty, scratch_bo) in &scratch {
            let _ = write!(oss, "{}", if first_scratch { "\n" } else { ",\n" });
            first_scratch = false;
            let _ = write!(
                oss,
                "    {{\"type\": \"{}\", \"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                get_buffer_type_str(*ty),
                scratch_bo.get_handle(),
                scratch_bo.get_vpu_addr(),
                scratch_bo.get_alloc_size()
            );
        }
        if !scratch.is_empty() {
            let _ = write!(oss, "\n  ]");
        } else {
            let _ = write!(oss, "]");
        }
        let _ = writeln!(oss, ",");

        let _ = writeln!(oss, "  \"commands\": [");

        let mut cmd_offset = cmd_header.cmd_offset;
        let commands: Vec<Arc<dyn Command>> = self.commands.borrow().iter().cloned().collect();
        let mut i = 0usize;
        let mut cmd_it = 0usize;
        while cmd_offset < cmd_header.cmd_buffer_size {
            if i > 0 {
                let _ = writeln!(oss, ",");
            }

            if i > commands.len() || cmd_it == commands.len() {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Command index exceeds the number of commands in the list\"\n    }}",
                    i
                );
                break;
            }

            if cmd_header.cmd_buffer_size < std::mem::size_of::<VpuCmdHeader>() as u32
                || cmd_offset
                    > cmd_header.cmd_buffer_size - std::mem::size_of::<VpuCmdHeader>() as u32
            {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Command header exceeds command buffer bounds\"\n    }}",
                    i
                );
                break;
            }

            let cmd = unsafe {
                &*(buffer_ptr.add(OFF_HEADER + cmd_offset as usize) as *const VpuCmdHeader)
            };

            if cmd.size < std::mem::size_of::<VpuCmdHeader>() as u16
                || cmd.size as u32 > cmd_header.cmd_buffer_size - cmd_offset
            {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Invalid command size: {}\"\n    }}",
                    i, cmd.size
                );
                break;
            }

            let _ = write!(
                oss,
                "    {{\n      \"index\": {},\n      \"cmd\": {{\"type\": \"{}\", \"size\": {}",
                i,
                get_cmd_type_str(cmd.type_),
                cmd.size
            );

            let mut early_continue = false;
            match cmd.type_ {
                VPU_CMD_TIMESTAMP => {
                    if cmd.size < std::mem::size_of::<VpuCmdTimestamp>() as u16 {
                        let _ = write!(
                            oss,
                            ", \"error\": \"command too short for VPU_CMD_TIMESTAMP\"}}\n    }}"
                        );
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdTimestamp) };
                        let _ = write!(
                            oss,
                            ",\n        \"timestamp_address\": \"0x{:x}\"\n      }}",
                            c.timestamp_address
                        );
                    }
                }
                VPU_CMD_FENCE_WAIT | VPU_CMD_FENCE_SIGNAL => {
                    if cmd.size < std::mem::size_of::<VpuCmdFence>() as u16 {
                        let _ = write!(
                            oss,
                            ", \"error\": \"command too short for VPU_CMD_FENCE\"}}\n    }}"
                        );
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdFence) };
                        let _ = write!(
                            oss,
                            ",\n        \"offset\": \"0x{:x}\",\n        \"value\": \"0x{:x}\"\n      }}",
                            c.offset, c.value
                        );
                    }
                }
                VPU_CMD_BARRIER | VPU_CMD_NOP => {
                    let _ = write!(oss, "}}");
                }
                VPU_CMD_METRIC_QUERY_BEGIN | VPU_CMD_METRIC_QUERY_END => {
                    if cmd.size < std::mem::size_of::<VpuCmdMetricQuery>() as u16 {
                        let _ = write!(
                            oss,
                            ", \"error\": \"command too short for VPU_CMD_METRIC_QUERY\"}}\n    }}"
                        );
                        early_continue = true;
                    } else {
                        let c =
                            unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdMetricQuery) };
                        let _ = write!(
                            oss,
                            ",\n        \"metric_group_type\": {},\n        \"metric_data_address\": \"0x{:x}\"\n      }}",
                            c.metric_group_type, c.metric_data_address
                        );
                    }
                }
                VPU_CMD_COPY => {
                    if cmd.size < std::mem::size_of::<VpuCmdCopyBuffer>() as u16 {
                        let _ = write!(
                            oss,
                            ", \"error\": \"command too short for VPU_CMD_COPY\"}}\n    }}"
                        );
                        early_continue = true;
                    } else {
                        let c =
                            unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdCopyBuffer) };
                        let _ = write!(
                            oss,
                            ",\n        \"desc_start_offset\": \"0x{:x}\",\n        \"desc_count\": {}\n      }}",
                            c.desc_start_offset, c.desc_count
                        );
                    }
                }
                VPU_CMD_INFERENCE_EXECUTE => {
                    if cmd.size < std::mem::size_of::<VpuCmdInferenceExecute>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_INFERENCE_EXECUTE\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe {
                            &*(cmd as *const VpuCmdHeader as *const VpuCmdInferenceExecute)
                        };
                        let _ = write!(
                            oss,
                            ",\n        \"inference_id\": {},\n        \"host_mapped_inference_address\": \"0x{:x}\",\n        \"host_mapped_inference_size\": \"0x{:x}\"\n      }}",
                            c.inference_id,
                            c.host_mapped_inference.address,
                            c.host_mapped_inference.width
                        );
                    }
                }
                VPU_CMD_MEMORY_FILL => {
                    if cmd.size < std::mem::size_of::<VpuCmdMemoryFill>() as u16 {
                        let _ = write!(
                            oss,
                            ", \"error\": \"command too short for VPU_CMD_MEMORY_FILL\"}}\n    }}"
                        );
                        early_continue = true;
                    } else {
                        let c =
                            unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdMemoryFill) };
                        let _ = write!(
                            oss,
                            ",\n        \"fill_pattern\": \"0x{:x}\",\n        \"start_address\": \"0x{:x}\"\n      }}",
                            c.fill_pattern, c.start_address
                        );
                    }
                }
                _ => {
                    let _ = write!(oss, ", \"error\": \"unknown command type\"}}\n    }}");
                    early_continue = true;
                }
            }

            if early_continue {
                // command_buffer_trace.cpp:205 etc. — `cmdOffset =
                // cmdHeader->cmd_buffer_size; continue;`
                cmd_offset = cmd_header.cmd_buffer_size;
                i += 1;
                cmd_it += 1;
                continue;
            }

            let _ = write!(oss, ",\n      \"buffer_objects\": [");
            let assoc = commands[cmd_it].get_associate_buffer_objects();
            if !assoc.is_empty() {
                let mut first_bo = true;
                for bo in &assoc {
                    let _ = write!(oss, "{}", if first_bo { "\n" } else { ",\n" });
                    first_bo = false;
                    let _ = write!(
                        oss,
                        "        {{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                        bo.get_handle(),
                        bo.get_vpu_addr(),
                        bo.get_alloc_size()
                    );
                }
                let _ = write!(oss, "\n      ]");
            } else {
                let _ = write!(oss, "]");
            }
            if commands[cmd_it].get_command_type() == VPU_CMD_INFERENCE_EXECUTE {
                if let Some(inference_execute) = commands[cmd_it]
                    .as_any()
                    .downcast_ref::<VpuInferenceExecute>()
                {
                    let _ = write!(
                        oss,
                        ",\n      \"blob_name\": \"{}\"",
                        json_escape(inference_execute.get_blob_name())
                    );
                    let _ = write!(oss, ",\n      \"user_arg_handles\": [");
                    let user_arg_handles = inference_execute.get_user_arg_handles();
                    let mut first_handle = true;
                    for &handle in &user_arg_handles {
                        if !first_handle {
                            let _ = write!(oss, ", ");
                        }
                        first_handle = false;
                        let _ = write!(oss, "{}", handle);
                    }
                    let _ = write!(oss, "]");
                }
            }
            let _ = write!(oss, "\n    }}");

            cmd_offset += cmd.size as u32;
            i += 1;
            cmd_it += 1;
        }

        let _ = writeln!(oss, "\n  ]\n}}");
        oss
    }
}

/// command_buffer_trace.cpp:34-53 getCmdTypeStr.
fn get_cmd_type_str(ty: u16) -> &'static str {
    match ty {
        VPU_CMD_TIMESTAMP => "VPU_CMD_TIMESTAMP",
        VPU_CMD_FENCE_WAIT => "VPU_CMD_FENCE_WAIT",
        VPU_CMD_FENCE_SIGNAL => "VPU_CMD_FENCE_SIGNAL",
        VPU_CMD_BARRIER => "VPU_CMD_BARRIER",
        VPU_CMD_METRIC_QUERY_BEGIN => "VPU_CMD_METRIC_QUERY_BEGIN",
        VPU_CMD_METRIC_QUERY_END => "VPU_CMD_METRIC_QUERY_END",
        VPU_CMD_COPY => "VPU_CMD_COPY",
        VPU_CMD_INFERENCE_EXECUTE => "VPU_CMD_INFERENCE_EXECUTE",
        VPU_CMD_MEMORY_FILL => "VPU_CMD_MEMORY_FILL",
        VPU_CMD_NOP => "VPU_CMD_NOP",
        _ => "UNKNOWN",
    }
}

/// command_buffer_trace.cpp:55-84 getBufferTypeStr.
fn get_buffer_type_str(ty: BoType) -> &'static str {
    use crate::vpu::buffer_object::BoType as T;
    if ty == T::CACHED_FW {
        "MAP"
    } else if ty == T::CACHED_SHAVE {
        "SHAVE_MAP"
    } else if ty == T::CACHED_DMA {
        "DMA_MAP"
    } else if ty == T::CACHED_DMA_UNMAPPABLE {
        "DMA"
    } else if ty == T::CACHED_DMA_UNMAPPABLE_READ_ONLY {
        "DMA_RO"
    } else if ty == T::UNCACHED_FW {
        "UC"
    } else if ty == T::UNCACHED_SHAVE {
        "SHAVE_UC"
    } else if ty == T::UNCACHED_DMA {
        "DMA_UC"
    } else if ty == T::WRITE_COMBINE_FW {
        "WC_MAP"
    } else if ty == T::WRITE_COMBINE_FW_UNMAPPABLE {
        "WC"
    } else if ty == T::WRITE_COMBINE_SHAVE {
        "SHAVE_WC_MAP"
    } else if ty == T::WRITE_COMBINE_SHAVE_UNMAPPABLE {
        "SHAVE_WC"
    } else if ty == T::WRITE_COMBINE_DMA {
        "DMA_WC_MAP"
    } else if ty == T::WRITE_COMBINE_DMA_UNMAPPABLE {
        "DMA_WC"
    } else if ty == T::IMPORTED_MEMORY {
        "IMPORTED"
    } else {
        "UNKNOWN"
    }
}

/// command_buffer_trace.cpp:93-106 jsonEscape.
fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for &b in s.as_bytes() {
        if b == b'"' || b == b'\\' || b < 0x20 || b >= 0x7F {
            out.push('_');
        } else {
            out.push(b as char);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpu::command::command::Command;
    use crate::vpu::command::command_buffer::OFF_COMMAND_LIST;
    use crate::vpu::command::copy_command::VpuCopyCommand;
    use crate::vpu::command::event_command::VpuEventCommand;
    use crate::vpu::command::test_util::TestContext;
    use crate::vpu::command::VpuDeviceContext;

    // command_buffer_trace.cpp:34-53 — getCmdTypeStr pins.
    #[test]
    fn cmd_type_str() {
        assert_eq!(get_cmd_type_str(VPU_CMD_COPY), "VPU_CMD_COPY");
        assert_eq!(get_cmd_type_str(VPU_CMD_FENCE_WAIT), "VPU_CMD_FENCE_WAIT");
        assert_eq!(
            get_cmd_type_str(VPU_CMD_FENCE_SIGNAL),
            "VPU_CMD_FENCE_SIGNAL"
        );
        assert_eq!(get_cmd_type_str(VPU_CMD_NOP), "VPU_CMD_NOP");
        assert_eq!(get_cmd_type_str(VPU_CMD_BARRIER), "VPU_CMD_BARRIER");
        assert_eq!(get_cmd_type_str(VPU_CMD_TIMESTAMP), "VPU_CMD_TIMESTAMP");
        assert_eq!(get_cmd_type_str(VPU_CMD_MEMORY_FILL), "VPU_CMD_MEMORY_FILL");
        assert_eq!(
            get_cmd_type_str(VPU_CMD_INFERENCE_EXECUTE),
            "VPU_CMD_INFERENCE_EXECUTE"
        );
        assert_eq!(get_cmd_type_str(0xbeef), "UNKNOWN");
    }

    // command_buffer_trace.cpp:55-84 — getBufferTypeStr pins (the JSON
    // "type" strings for scratch buffers).
    #[test]
    fn buffer_type_str() {
        use crate::vpu::buffer_object::BoType as T;
        assert_eq!(get_buffer_type_str(T::CACHED_FW), "MAP");
        assert_eq!(get_buffer_type_str(T::CACHED_SHAVE), "SHAVE_MAP");
        assert_eq!(get_buffer_type_str(T::CACHED_DMA), "DMA_MAP");
        assert_eq!(get_buffer_type_str(T::CACHED_DMA_UNMAPPABLE), "DMA");
        assert_eq!(
            get_buffer_type_str(T::CACHED_DMA_UNMAPPABLE_READ_ONLY),
            "DMA_RO"
        );
        assert_eq!(get_buffer_type_str(T::UNCACHED_FW), "UC");
        assert_eq!(get_buffer_type_str(T::UNCACHED_SHAVE), "SHAVE_UC");
        assert_eq!(get_buffer_type_str(T::UNCACHED_DMA), "DMA_UC");
        assert_eq!(get_buffer_type_str(T::WRITE_COMBINE_FW), "WC_MAP");
        assert_eq!(get_buffer_type_str(T::WRITE_COMBINE_FW_UNMAPPABLE), "WC");
        assert_eq!(get_buffer_type_str(T::WRITE_COMBINE_SHAVE), "SHAVE_WC_MAP");
        assert_eq!(
            get_buffer_type_str(T::WRITE_COMBINE_SHAVE_UNMAPPABLE),
            "SHAVE_WC"
        );
        assert_eq!(get_buffer_type_str(T::WRITE_COMBINE_DMA), "DMA_WC_MAP");
        assert_eq!(
            get_buffer_type_str(T::WRITE_COMBINE_DMA_UNMAPPABLE),
            "DMA_WC"
        );
        assert_eq!(get_buffer_type_str(T::IMPORTED_MEMORY), "IMPORTED");
    }

    // command_buffer_trace.cpp:93-106 jsonEscape — quotes, backslashes,
    // control chars and >= 0x7F become '_' (the blob-name sanitizer).
    #[test]
    fn json_escape_pins() {
        assert_eq!(json_escape("plain"), "plain");
        assert_eq!(json_escape("a\"b"), "a_b");
        assert_eq!(json_escape("a\\b"), "a_b");
        assert_eq!(json_escape("a\nb"), "a_b");
        assert_eq!(json_escape("\u{e9}"), "__"); // 0xC3 0xA9 -> "__"
        assert_eq!(json_escape("\u{7f}"), "_");
    }

    // command_buffer_trace.cpp:109-329 — golden JSON output from the C++
    // format strings, over the fake-context copy+signal buffer (the same
    // construction as command_buffer.rs::allocate_command_buffer_layout;
    // every field is deterministic under FakeOsInterface except
    // header_cpu_address, which is a live pointer and is checked by shape).
    #[test]
    fn command_buffer_to_json_golden() {
        use std::os::raw::c_void;
        let ctx = TestContext::new();
        let src = crate::vpu::command::test_util::make_bo(64);
        let dst = crate::vpu::command::test_util::make_bo(64);
        let copy = VpuCopyCommand::create(
            ctx.as_ref(),
            src.get_base_pointer() as *const c_void,
            &src,
            dst.get_base_pointer() as *mut c_void,
            &dst,
            64,
        )
        .unwrap();
        let heap = crate::vpu::command::test_util::make_bo(128);
        let signal =
            VpuEventCommand::create_signal(heap.get_base_pointer() as *mut u64, heap.clone())
                .unwrap();
        let cmds: Vec<Arc<dyn Command>> = vec![copy, signal];
        let cb =
            VpuCommandBuffer::allocate_command_buffer(&(ctx as Arc<dyn VpuDeviceContext>), &cmds)
                .unwrap();

        // The fake OS interface is shared across the test binary, so BO
        // addresses depend on execution order — pin the format against the
        // live BO values, not absolute constants.
        let bo = cb.get_buffer();
        let json = cb.command_buffer_to_json("gold\"en");
        let lines: Vec<&str> = json.lines().collect();
        // cpp:118 — the CPU pointer of the header.
        assert!(lines[2].starts_with("  \"header_cpu_address\": \"0x"));
        // cpp:119 — header_vpu_address = getVPUAddr(cmdHeader) = bo + 128.
        assert_eq!(
            lines[3],
            format!(
                "  \"header_vpu_address\": \"0x{:x}\",",
                bo.get_vpu_addr() + 128
            )
        );
        assert_eq!(
            lines[4],
            format!("  \"header_handle\": {},", bo.get_handle())
        );
        // cmdSize = copy(24)+signal(24)+nop(24) = 72; cmd_offset = 224-128 = 96.
        assert_eq!(lines[5], "  \"cmd_buffer_size\": 168,");
        // cpp:123-124 — "major.minor" split of api_version (4.17).
        assert_eq!(lines[6], "  \"api_version\": \"4.17\",");
        assert_eq!(lines[7], "  \"cmd_offset\": 96,");
        // cpp:126-127 — context_save_area_address = bo vpu addr + 0.
        assert_eq!(
            lines[8],
            format!(
                "  \"context_save_area_address\": \"0x{:x}\",",
                bo.get_vpu_addr()
            )
        );
        // cpp:129-137 — no preemption buffer -> null.
        assert_eq!(lines[9], "  \"preemption_buffer\": null,");
        // cpp:139-155 — empty scratch list stays on one line.
        assert_eq!(lines[10], "  \"scratch_buffers\": [],");
        assert_eq!(lines[11], "  \"commands\": [");
        // cpp:196-199 — command 0: the COPY (cpp:242-252 payload). The
        // descriptor sits at bo + 320 (align64(224+72)).
        assert_eq!(lines[12], "    {");
        assert_eq!(lines[13], "      \"index\": 0,");
        assert_eq!(
            lines[14],
            "      \"cmd\": {\"type\": \"VPU_CMD_COPY\", \"size\": 24,"
        );
        assert_eq!(
            lines[15],
            format!(
                "        \"desc_start_offset\": \"0x{:x}\",",
                bo.get_vpu_addr() + 320
            )
        );
        assert_eq!(lines[16], "        \"desc_count\": 1");
        assert_eq!(lines[17], "      },");
        // cpp:287-300 — the copy's associated BOs: src + dst.
        assert_eq!(lines[18], "      \"buffer_objects\": [");
        assert_eq!(
            lines[19],
            format!(
                "        {{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": 64}},",
                src.get_handle(),
                src.get_vpu_addr()
            )
        );
        assert_eq!(
            lines[20],
            format!(
                "        {{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": 64}}",
                dst.get_handle(),
                dst.get_vpu_addr()
            )
        );
        assert_eq!(lines[21], "      ]");
        assert_eq!(lines[22], "    },");
        // command 1: the FENCE_SIGNAL (cpp:213-223 payload: offset + value).
        assert_eq!(lines[23], "    {");
        assert_eq!(lines[24], "      \"index\": 1,");
        assert_eq!(
            lines[25],
            "      \"cmd\": {\"type\": \"VPU_CMD_FENCE_SIGNAL\", \"size\": 24,"
        );
        assert_eq!(
            lines[26],
            format!("        \"offset\": \"0x{:x}\",", heap.get_vpu_addr())
        );
        assert_eq!(lines[27], "        \"value\": \"0x4\"");
        assert_eq!(lines[28], "      },");
        assert_eq!(lines[29], "      \"buffer_objects\": [");
        assert_eq!(
            lines[30],
            format!(
                "        {{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": 128}}",
                heap.get_handle(),
                heap.get_vpu_addr()
            )
        );
        assert_eq!(lines[31], "      ]");
        assert_eq!(lines[32], "    },");
        // command 2: the trailing fence-sized NOP (cpp:225-227 — no payload,
        // the cmd object closes right after size).
        assert_eq!(lines[33], "    {");
        assert_eq!(lines[34], "      \"index\": 2,");
        assert_eq!(
            lines[35],
            "      \"cmd\": {\"type\": \"VPU_CMD_NOP\", \"size\": 24},"
        );
        assert_eq!(lines[36], "      \"buffer_objects\": []");
        assert_eq!(lines[37], "    }");
        // cpp:327 — the trailer.
        assert_eq!(lines[38], "  ]");
        assert_eq!(lines[39], "}");
        assert_eq!(lines.len(), 40);
    }

    // command_buffer_trace.cpp:167-172 — the "Command index exceeds the
    // number of commands in the list" error arm: commands deque shorter
    // than the buffer's command stream (achieved by mutating cmd_offset).
    #[test]
    fn command_buffer_to_json_errors() {
        use std::os::raw::c_void;
        let ctx = TestContext::new();
        let src = crate::vpu::command::test_util::make_bo(64);
        let dst = crate::vpu::command::test_util::make_bo(64);
        let copy = VpuCopyCommand::create(
            ctx.as_ref(),
            src.get_base_pointer() as *const c_void,
            &src,
            dst.get_base_pointer() as *mut c_void,
            &dst,
            64,
        )
        .unwrap();
        let heap = crate::vpu::command::test_util::make_bo(128);
        let signal =
            VpuEventCommand::create_signal(heap.get_base_pointer() as *mut u64, heap).unwrap();
        let cmds: Vec<Arc<dyn Command>> = vec![copy, signal];
        let cb =
            VpuCommandBuffer::allocate_command_buffer(&(ctx as Arc<dyn VpuDeviceContext>), &cmds)
                .unwrap();

        // Pretend the command stream is longer than the deque: bump
        // cmd_buffer_size so the walker runs past commands.end().
        unsafe {
            (*cb.header_ptr()).cmd_buffer_size += 24;
        }
        let json = cb.command_buffer_to_json("err");
        assert!(json
            .contains("\"error\": \"Command index exceeds the number of commands in the list\""));

        // And an invalid command size at the stream head.
        unsafe {
            (*cb.header_ptr()).cmd_buffer_size -= 24;
            let p = cb.get_buffer().get_base_pointer().add(OFF_COMMAND_LIST) as *mut VpuCmdHeader;
            (*p).size = 1;
        }
        let json = cb.command_buffer_to_json("err");
        assert!(json.contains("\"error\": \"Invalid command size: 1\""));
    }
}
