#!/usr/bin/env python3
"""zeolite#2 census probe: live-read the zes (sysman) DDI tables from the
zeolite-translated L0 driver cdylib. Evidence: which sysman memory-accounting
entry points exist (non-null) vs are nulled by design."""
import ctypes, sys

SO = "/home/fdupont/Code/github.com/smgglrs-ai/zeolite/tools/zeolite-l0/target/release/libzeolite_l0.so"
ZE_API_VERSION_CURRENT = 0x10012  # types.rs:73 (ze_api.h 1.18)
ZE_RESULT_SUCCESS = 0

lib = ctypes.CDLL(SO)

def read_table(fn_name, size, label):
    fn = getattr(lib, fn_name)
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    buf = (ctypes.c_char * size)()
    rc = fn(ZE_API_VERSION_CURRENT, ctypes.byref(buf))
    if rc != ZE_RESULT_SUCCESS:
        print(f"{label}: rc=0x{rc:08x} (NOT SUCCESS)")
        return None
    raw = bytes(buf)
    slots = [int.from_bytes(raw[i*8:(i+1)*8], "little") for i in range(size // 8)]
    return raw, slots

# --- 1. zesGetDeviceProcAddrTable (320 B = 40 slots, ddi.rs:2020) ---
r = read_table("zesGetDeviceProcAddrTable", 320, "zes_device_dditable_t")
if r:
    raw, slots = r
    filled = [i for i, v in enumerate(slots) if v != 0]
    print(f"zes_device_dditable_t: 40 slots, non-null at {filled}")
    # Slot map verified against zes_device_dditable_t (ddi.rs:2020, 40 fields).
    names = {0: "pfnGetProperties", 1: "pfnGetState", 3: "pfnProcessesGetState",
             9: "pfnEnumEngineGroups", 16: "pfnEnumMemoryModules", 29: "pfnGet"}
    for i in filled:
        print(f"  slot {i:2d} = 0x{slots[i]:012x}  {names.get(i, '?')}")
    for i in (1, 3, 16):
        if i not in filled:
            print(f"  slot {i:2d} = NULL ({names[i]})")

# --- 2. zesGetMemoryProcAddrTable (the zes_memory_dditable_t, ddi.rs:2123) ---
r = read_table("zesGetMemoryProcAddrTable", 256, "zes_memory_dditable_t")
if r:
    raw, slots = r
    nz = [i for i, v in enumerate(slots) if v != 0]
    print(f"zes_memory_dditable_t: {len(slots)} slots, non-null: {nz if nz else 'NONE — the whole table is nulled (zes.rs:311)'}")
