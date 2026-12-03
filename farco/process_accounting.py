"""Account for CPU use and termination of the four quote workers and the coordinator."""

import ctypes
from ctypes import wintypes
from ctypes import wintypes as W
import json
import os


class FileTime(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]


class WorkerCPU:
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("The routing backend requires Windows process accounting")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FileTime)] * 4
        self.kernel.GetProcessTimes.restype = wintypes.BOOL
        self.kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self.kernel.GetExitCodeProcess.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handles = {}

    def attach_pid(self, pid):
        if pid not in self.handles:
            handle = self.kernel.OpenProcess(0x1000, False, int(pid))
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self.handles[int(pid)] = handle

    def attach(self, pool):
        executor = getattr(pool, "executor", None)
        processes = getattr(executor, "_processes", None)
        if not processes or len(processes) != 4:
            raise AssertionError("expected exactly four persistent process workers")
        for pid in processes:
            self.attach_pid(pid)

    def finish(self):
        rows = []
        try:
            for pid, handle in self.handles.items():
                created, exited, kernel, user = FileTime(), FileTime(), FileTime(), FileTime()
                if not self.kernel.GetProcessTimes(
                    handle,
                    ctypes.byref(created),
                    ctypes.byref(exited),
                    ctypes.byref(kernel),
                    ctypes.byref(user),
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                code = wintypes.DWORD()
                if not self.kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    raise ctypes.WinError(ctypes.get_last_error())
                seconds = lambda t: ((int(t.high) << 32) + int(t.low)) / 10_000_000.0
                rows.append(
                    {
                        "pid": pid,
                        "kernel_cpu_sec": seconds(kernel),
                        "user_cpu_sec": seconds(user),
                        "exit_code": int(code.value),
                    }
                )
        finally:
            for handle in self.handles.values():
                self.kernel.CloseHandle(handle)
            self.handles.clear()
        return rows


def kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = W.HANDLE
    k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    k.OpenProcess.restype = W.HANDLE
    k.CloseHandle.argtypes = [W.HANDLE]
    k.GetProcessAffinityMask.argtypes = [
        W.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k.SetProcessAffinityMask.argtypes = [W.HANDLE, ctypes.c_size_t]
    return k


def affinity(pid=None):
    k = kernel()
    handle = k.GetCurrentProcess() if pid is None else k.OpenProcess(0x400, False, int(pid))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        p = ctypes.c_size_t()
        s = ctypes.c_size_t()
        if not k.GetProcessAffinityMask(handle, ctypes.byref(p), ctypes.byref(s)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(64) if p.value >> i & 1]
    finally:
        if pid is not None:
            k.CloseHandle(handle)


def apply_environment():
    raw = os.environ.get("FARCO_R94_CPU_IDS")
    if not raw:
        return
    ids = json.loads(raw)
    assert ids and len(ids) == len(set(ids)) and all(0 <= x < 64 for x in ids)
    k = kernel()
    mask = sum(1 << x for x in ids)
    if not k.SetProcessAffinityMask(k.GetCurrentProcess(), mask):
        raise ctypes.WinError(ctypes.get_last_error())
    assert affinity() == ids
