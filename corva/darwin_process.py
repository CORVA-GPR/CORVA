"""macOS measurements scoped to the supervised job, without a system-wide ps."""
from __future__ import annotations

import ctypes
import errno
from functools import lru_cache
import os

import psutil


def birth_id(pid):
    try:
        # Retain microseconds for PID reuse. An unreadable process is not dead.
        return f"darwin-start-us:{round(psutil.Process(pid).create_time() * 1_000_000)}"
    except psutil.NoSuchProcess:
        return None
    except psutil.Error as exc:
        raise OSError(f"Cannot establish process identity for {pid}") from exc


@lru_cache(maxsize=1)
def _list_members():
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    proc_listpids = lib.proc_listpids
    proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    proc_listpids.restype = ctypes.c_int
    return proc_listpids


def group_usage(pgid):
    """Sample one process group. Fail closed on a denied or incomplete sample."""
    if type(pgid) is not int or pgid <= 0:
        raise ValueError("Expected a positive process group ID")
    proc_pgrp_only = 2  # PROC_PGRP_ONLY in macOS sys/proc_info.h
    length = 32
    while True:
        ids = (ctypes.c_int * length)()
        ctypes.set_errno(0)
        size = _list_members()(proc_pgrp_only, pgid, ids, ctypes.sizeof(ids))
        err = ctypes.get_errno()
        if size < 0 or (not size and err):
            if err == errno.ESRCH:  # Group disappeared between poll and sample.
                return []
            raise OSError(err, "Cannot sample supervised process group")
        if size % ctypes.sizeof(ctypes.c_int):
            raise OSError("Invalid process group sample")
        if size < ctypes.sizeof(ids):
            break
        length *= 2
        if length > 1_048_576:
            raise OSError("Process group listing truncated")
    rows = []
    for pid in ids[:size // ctypes.sizeof(ctypes.c_int)]:
        if pid <= 0:
            continue
        try:
            process = psutil.Process(pid)
            if os.getpgid(pid) != pgid or process.status() == psutil.STATUS_ZOMBIE:
                continue
            cpu = process.cpu_times()
            rows.append({"pid": pid, "ppid": process.ppid(), "rss_bytes": process.memory_info().rss,
                         "cpu_seconds": cpu.user + cpu.system})
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
        except psutil.Error as exc:
            raise OSError("Cannot measure a member of the supervised job") from exc
    return rows
