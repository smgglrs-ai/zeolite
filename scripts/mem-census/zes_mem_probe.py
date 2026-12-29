#!/usr/bin/env python3
"""zeolite#2 zes-mem round: live cross-check of the NEW zes memory surface
(zesDeviceEnumMemoryModules / zesMemoryGet{Properties,State} /
zesDeviceProcessesGetState / zeDeviceGetMemoryProperties) against the
kernel counters the census validated — sysfs npu_memory_utilization, DRM
fdinfo (drm-total/shared-memory) and /proc/meminfo — read independently by
this probe. The driver's numbers are verified against the kernel, never
against themselves. Any mismatch exits non-zero (fail closed).

usage: zes_mem_probe.py [workload_pid]

Emits one "OK"/"FAIL" line per check; "probe: N checks, M failures".
"""
import ctypes
import os
import sys

SO = "/home/fdupont/Code/github.com/smgglrs-ai/zeolite/tools/zeolite-l0/target/release/libzeolite_l0.so"
SYSFS = "/sys/class/accel/accel0/device/npu_memory_utilization"
ZE_API_VERSION_CURRENT = 0x10012  # types.rs:73 (ze_api.h 1.18)
ZE_RESULT_SUCCESS = 0
ZES_MEM_LOC_SYSTEM = 0
ZES_MEM_TYPE_LPDDR5X = 20
ZES_MEM_HEALTH_UNKNOWN = 0
ZES_ENGINE_TYPE_FLAG_COMPUTE = 0x2
ZE_DEVICE_MEMORY_EXT_TYPE_LPDDR5X = 26
ZE_BANDWIDTH_UNIT_UNKNOWN = 0
ZES_STRUCTURE_TYPE_MEM_PROPERTIES = 0xB
ZES_STRUCTURE_TYPE_PROCESS_STATE = 0x16
ZES_STRUCTURE_TYPE_MEM_STATE = 0x1E
ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES = 0x1000E
# ze_device_dditable_t slot map (ddi.rs:75): 0 pfnGet, 1 pfnGetSubDevices,
# 2 pfnGetProperties, 3 pfnGetComputeProperties, 4 pfnGetModuleProperties,
# 5 pfnGetCommandQueueGroupProperties, 6 pfnGetMemoryProperties.
PFN_GET_MEMORY_PROPERTIES_SLOT = 6

failures = []


def check(ok, name, detail):
    print(("OK   " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        failures.append(name)


class ZesMemProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("onSubdevice", ctypes.c_bool),
        ("subdeviceId", ctypes.c_uint32),
        ("location", ctypes.c_uint32),
        ("physicalSize", ctypes.c_uint64),
        ("busWidth", ctypes.c_int32),
        ("numChannels", ctypes.c_int32),
    ]


class ZesMemState(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("health", ctypes.c_uint32),
        ("free", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


class ZesProcessState(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("processId", ctypes.c_uint32),
        ("memSize", ctypes.c_uint64),
        ("sharedSize", ctypes.c_uint64),
        ("engines", ctypes.c_uint32),
    ]


class ZeDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("maxClockRate", ctypes.c_int32),
        ("maxBusWidth", ctypes.c_int32),
        ("totalSize", ctypes.c_uint64),
        ("name", ctypes.c_char * 256),
    ]


class ZeDeviceMemoryExtProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("physicalSize", ctypes.c_uint64),
        ("readBandwidth", ctypes.c_uint32),
        ("writeBandwidth", ctypes.c_uint32),
        ("bandwidthUnit", ctypes.c_uint32),
    ]


def read_sysfs():
    with open(SYSFS) as f:
        return int(f.read().strip())


def read_meminfo():
    total = available = None
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split()
            if parts[0] == "MemTotal:":
                total = int(parts[1]) * 1024
            elif parts[0] == "MemAvailable:":
                available = int(parts[1]) * 1024
    return total, available


def fdinfo_drm_keys(pid):
    """(total, shared) bytes over the pid's fds on any /dev/accel node —
    the census sampler's own attribution, independent of the driver."""
    total = shared = 0
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        return None
    found = False
    for fd in fds:
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if not target.startswith("/dev/accel/"):
            continue
        found = True
        try:
            with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                info = f.read()
        except OSError:
            continue
        for line in info.splitlines():
            key, _, value = line.partition(":")
            value = value.strip()
            if key == "drm-total-memory":
                total += int(value.removesuffix(" KiB")) * 1024
            elif key == "drm-shared-memory":
                shared += int(value.removesuffix(" KiB")) * 1024
    return (total, shared) if found else None


def scan_all_processes():
    out = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        keys = fdinfo_drm_keys(pid)
        if keys is not None:
            out[pid] = keys
    return out


def main():
    workload_pid = int(sys.argv[1]) if len(sys.argv) > 1 else None

    # Independent kernel reads (the oracle — same sources the census used).
    mem_total, mem_available = read_meminfo()
    sysfs_before = read_sysfs()

    lib = ctypes.CDLL(SO)
    lib.zesInit.restype = ctypes.c_uint32
    lib.zesInit.argtypes = [ctypes.c_uint32]
    check(lib.zesInit(0) == ZE_RESULT_SUCCESS, "zesInit", "flags=0")

    count = ctypes.c_uint32(0)
    h_driver = ctypes.c_void_p()
    lib.zesDriverGet.restype = ctypes.c_uint32
    lib.zesDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
    rc = lib.zesDriverGet(ctypes.byref(count), None)  # count query (*count == 0)
    check(rc == ZE_RESULT_SUCCESS and count.value >= 1, "zesDriverGet count", f"rc=0x{rc:08x} count={count.value}")
    rc = lib.zesDriverGet(ctypes.byref(count), ctypes.byref(h_driver))  # fill
    check(rc == ZE_RESULT_SUCCESS and count.value >= 1 and h_driver.value,
          "zesDriverGet fill", f"rc=0x{rc:08x} count={count.value} handle={'set' if h_driver.value else 'NULL'}")

    count = ctypes.c_uint32(0)
    h_device = ctypes.c_void_p()
    lib.zesDeviceGet.restype = ctypes.c_uint32
    lib.zesDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
    rc = lib.zesDeviceGet(h_driver, ctypes.byref(count), None)  # count query
    check(rc == ZE_RESULT_SUCCESS and count.value == 1, "zesDeviceGet count", f"rc=0x{rc:08x} count={count.value}")
    rc = lib.zesDeviceGet(h_driver, ctypes.byref(count), ctypes.byref(h_device))  # fill
    check(rc == ZE_RESULT_SUCCESS and count.value == 1 and h_device.value,
          "zesDeviceGet fill", f"rc=0x{rc:08x} count={count.value} handle={'set' if h_device.value else 'NULL'}")

    # --- zesDeviceEnumMemoryModules: count query then fill; the module
    # handle is the device handle (the UMA pool is one module).
    count = ctypes.c_uint32(0)
    h_mem = ctypes.c_void_p()
    lib.zesDeviceEnumMemoryModules.restype = ctypes.c_uint32
    lib.zesDeviceEnumMemoryModules.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
    rc = lib.zesDeviceEnumMemoryModules(h_device, ctypes.byref(count), None)
    check(rc == ZE_RESULT_SUCCESS and count.value == 1, "mem_enum count", f"rc=0x{rc:08x} count={count.value}")
    count = ctypes.c_uint32(4)
    rc = lib.zesDeviceEnumMemoryModules(h_device, ctypes.byref(count), ctypes.byref(h_mem))
    check(rc == ZE_RESULT_SUCCESS and count.value == 1 and h_mem.value == h_device.value,
          "mem_enum fill", f"rc=0x{rc:08x} count={count.value} handle==device")

    # --- zesMemoryGetProperties: the UMA fact + the shared-pool size.
    props = ZesMemProperties(stype=ZES_STRUCTURE_TYPE_MEM_PROPERTIES)
    lib.zesMemoryGetProperties.restype = ctypes.c_uint32
    lib.zesMemoryGetProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(ZesMemProperties)]
    rc = lib.zesMemoryGetProperties(h_mem, ctypes.byref(props))
    ok = (rc == ZE_RESULT_SUCCESS and props.location == ZES_MEM_LOC_SYSTEM
          and props.type == ZES_MEM_TYPE_LPDDR5X and props.physicalSize == mem_total
          and props.busWidth == -1 and props.numChannels == -1
          and not props.onSubdevice and props.subdeviceId == 0)
    check(ok, "mem_properties", f"rc=0x{rc:08x} location={props.location} type={props.type} "
          f"physicalSize={props.physicalSize} (meminfo MemTotal={mem_total}) "
          f"busWidth={props.busWidth} numChannels={props.numChannels}")

    # --- zesMemoryGetState: used = size - free must track the sysfs
    # counter within one tick (read before AND after the call).
    state = ZesMemState(stype=ZES_STRUCTURE_TYPE_MEM_STATE)
    lib.zesMemoryGetState.restype = ctypes.c_uint32
    lib.zesMemoryGetState.argtypes = [ctypes.c_void_p, ctypes.POINTER(ZesMemState)]
    rc = lib.zesMemoryGetState(h_mem, ctypes.byref(state))
    sysfs_after = read_sysfs()
    used = state.size - state.free
    ok = (rc == ZE_RESULT_SUCCESS and state.size == mem_total
          and state.health == ZES_MEM_HEALTH_UNKNOWN
          and min(sysfs_before, sysfs_after) <= used <= max(sysfs_before, sysfs_after))
    check(ok, "mem_state", f"rc=0x{rc:08x} health={state.health} size={state.size} "
          f"free={state.free} used={used} (sysfs {sysfs_before}..{sysfs_after})")

    # --- zesDeviceProcessesGetState: the per-process view must equal this
    # probe's own independent /proc scan. The fdinfo counters move during
    # staging/release (the census-declared lifetime delta, ~46 MiB steps),
    # so each pid's bytes are bracketed: one scan before the zes call, one
    # after — the zes value must equal one of them or lie between.
    own_scan_before = scan_all_processes()
    count = ctypes.c_uint32(0)
    lib.zesDeviceProcessesGetState.restype = ctypes.c_uint32
    lib.zesDeviceProcessesGetState.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ZesProcessState)]
    rc = lib.zesDeviceProcessesGetState(h_device, ctypes.byref(count), None)
    check(rc == ZE_RESULT_SUCCESS, "proc count query", f"rc=0x{rc:08x} count={count.value}")
    n = count.value
    arr = (ZesProcessState * max(n, 1))()
    count = ctypes.c_uint32(max(n, 1))
    rc = lib.zesDeviceProcessesGetState(h_device, ctypes.byref(count), arr)
    zes_list = {arr[i].processId: (arr[i].memSize, arr[i].sharedSize, arr[i].engines)
                for i in range(count.value)}
    own_scan = scan_all_processes()

    def within_bracket(pid, value, component):
        views = [s[pid][component] for s in (own_scan_before, own_scan) if pid in s]
        return bool(views) and min(views) <= value <= max(views)

    # The zes list and the probe's scans run milliseconds apart; the driver
    # opens the device node transiently (per call), so an idle consumer
    # holds no fd — the check is set equality between the two views.
    ok = rc == ZE_RESULT_SUCCESS and zes_list.keys() == own_scan.keys()
    check(ok, "proc scan equality", f"rc=0x{rc:08x} zes={sorted(zes_list)} own={sorted(own_scan)}")

    for pid, (mem, shared, engines) in zes_list.items():
        ok = within_bracket(pid, mem, 0) and within_bracket(pid, shared, 1)
        check(ok, f"proc bytes pid={pid}",
              f"zes mem={mem} shared={shared} vs bracketed own "
              f"{own_scan_before.get(pid)}..{own_scan.get(pid)}")
    if workload_pid is not None:
        own = fdinfo_drm_keys(workload_pid)
        if own is None and workload_pid not in zes_list:
            # The workload holds no accel fd yet (staging) — "a process
            # that has an open connection" excludes it; absence is correct.
            check(True, "workload listed", f"pid {workload_pid} holds no accel fd (not connected)")
        elif own is None:
            check(False, "workload listed", f"pid {workload_pid} absent from the zes process list")
        elif workload_pid not in zes_list:
            check(False, "workload listed", f"pid {workload_pid} absent from the zes process list")
        else:
            mem, shared, engines = zes_list[workload_pid]
            ok = (within_bracket(workload_pid, mem, 0)
                  and within_bracket(workload_pid, shared, 1)
                  and engines == (ZES_ENGINE_TYPE_FLAG_COMPUTE if mem > 0 else 0))
            check(ok, "workload bytes", f"pid={workload_pid} zes mem={mem} shared={shared} "
                  f"engines={engines:#x} vs bracketed fdinfo "
                  f"{own_scan_before.get(workload_pid)}..{own_scan.get(workload_pid)}")

    # --- zeDeviceGetMemoryProperties (core ze, via the DDI table): the
    # non-zero shared-pool report + the ext properties chain.
    lib.zeGetDeviceProcAddrTable.restype = ctypes.c_uint32
    lib.zeGetDeviceProcAddrTable.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    # ze_device_dditable_t is 232 B (ddi.rs:1371) — the DDI fill writes the
    # whole table, so the buffer must be full-size; slot 6 is
    # pfnGetMemoryProperties.
    ZE_DEVICE_DDI_TABLE_SIZE = 232
    buf = (ctypes.c_char * ZE_DEVICE_DDI_TABLE_SIZE)()
    rc = lib.zeGetDeviceProcAddrTable(ZE_API_VERSION_CURRENT, ctypes.byref(buf))
    raw = bytes(buf)[: 8 * (PFN_GET_MEMORY_PROPERTIES_SLOT + 1)]
    slots = [int.from_bytes(raw[i * 8:(i + 1) * 8], "little") for i in range(len(raw) // 8)]
    check(rc == ZE_RESULT_SUCCESS and slots[PFN_GET_MEMORY_PROPERTIES_SLOT] != 0,
          "core ddi table", f"rc=0x{rc:08x} pfnGetMemoryProperties=0x{slots[PFN_GET_MEMORY_PROPERTIES_SLOT]:x}")

    pfn = ctypes.CFUNCTYPE(
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ZeDeviceMemoryProperties))(
            slots[PFN_GET_MEMORY_PROPERTIES_SLOT])
    ext = ZeDeviceMemoryExtProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES)
    mprops = ZeDeviceMemoryProperties(stype=0, pNext=ctypes.cast(ctypes.byref(ext), ctypes.c_void_p))
    count = ctypes.c_uint32(2)
    rc = pfn(h_device, ctypes.byref(count), ctypes.byref(mprops))
    ok = (rc == ZE_RESULT_SUCCESS and count.value == 1 and mprops.totalSize == mem_total
          and mprops.name.rstrip(b"\0") == b"DDR"
          and ext.type == ZE_DEVICE_MEMORY_EXT_TYPE_LPDDR5X and ext.physicalSize == mem_total
          and ext.readBandwidth == 0 and ext.writeBandwidth == 0
          and ext.bandwidthUnit == ZE_BANDWIDTH_UNIT_UNKNOWN)
    check(ok, "core memory props", f"rc=0x{rc:08x} count={count.value} totalSize={mprops.totalSize} "
          f"name={mprops.name.rstrip(chr(0).encode())!r} ext(type={ext.type} physicalSize={ext.physicalSize} "
          f"readBw={ext.readBandwidth} writeBw={ext.writeBandwidth} unit={ext.bandwidthUnit})")

    n_checks = 8 + (1 if workload_pid is not None else 0) + sum(1 for pid in zes_list if pid in own_scan)
    print(f"probe: {n_checks} checks, {len(failures)} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
