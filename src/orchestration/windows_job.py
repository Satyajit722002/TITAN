"""Windows Job Object helper enforcing kill-on-close for training subprocess trees.

When attached to a supervisor-owned Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``, the Windows kernel guarantees that the
child process (and any DataLoader worker descendants) are terminated if the
supervisor crashes or terminates abruptly — preventing orphaned CUDA workers
from outliving the supervisor's ``OSGPULock``.
"""
from __future__ import annotations

import os
from typing import Any

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class ProcessTreeJob:
    """Assigns a child subprocess to a Windows kill-on-close Job Object (no-op on POSIX)."""

    def __init__(self) -> None:
        self._handle: Any = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign(self, pid: int) -> bool:
        """Create a kill-on-close Job Object and assign ``pid`` to it."""
        if os.name != "nt":
            return False
        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return False

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return False

        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001
        proc_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
        if not proc_handle:
            kernel32.CloseHandle(job)
            return False
        try:
            assigned = bool(kernel32.AssignProcessToJobObject(job, proc_handle))
        finally:
            kernel32.CloseHandle(proc_handle)

        if not assigned:
            kernel32.CloseHandle(job)
            return False

        self._handle = job
        return True

    def close(self) -> None:
        """Close the Job handle (terminates any still-living assigned child tree)."""
        handle = self._handle
        self._handle = None
        if handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.CloseHandle(handle)
            except Exception:
                pass
