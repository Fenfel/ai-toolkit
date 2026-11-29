# Windows commit/RSS accounting probes for diagnosing RAM bloat.
# Commit (PagefileUsage) is what counts against the pagefile-backed limit;
# pinned (cudaHostAlloc) memory shows up in BOTH WS and commit.
import ctypes
import ctypes.wintypes


def _enable_crash_dumps():
    """Dump a Python stack on a native crash. A job that dies mid-sample with
    no traceback in the log is an access violation (or a hard CUDA fault), not
    an OOM - without this the only evidence is 'process exited unexpectedly'."""
    try:
        import faulthandler

        if not faulthandler.is_enabled():
            faulthandler.enable()
    except Exception:
        pass


_enable_crash_dumps()


def _ctypes():
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.wintypes.DWORD),
            ("dwMemoryLoad", ctypes.wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(PMC),
        ctypes.wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL

    def _probe():
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(pmc), ctypes.wintypes.DWORD(pmc.cb)
        )
        return pmc, ok

    return PMC, MEMORYSTATUSEX, kernel32, psapi, _probe


_GIG = 1024 ** 3


def _pinned_bytes(model):
    import torch

    # census: (total, pinned, pageable_cpu, on_device) bytes over all
    # module tensors, walking into quantized wrappers to the leaf storage
    stats = {"total": 0, "pinned": 0, "pageable": 0, "device": 0}

    def walk(t):
        try:
            names, _ = t.__tensor_flatten__()
        except Exception:
            try:
                nbytes = t.numel() * t.element_size()
                stats["total"] += nbytes
                if t.is_cuda:
                    stats["device"] += nbytes
                elif t.is_pinned():
                    stats["pinned"] += nbytes
                else:
                    stats["pageable"] += nbytes
            except Exception:
                pass
            return
        for name in names:
            v = getattr(t, name, None)
            if isinstance(v, torch.Tensor):
                walk(v)

    try:
        for _, p in model.named_parameters():
            walk(p.data)
        for _, b in model.named_buffers():
            walk(b)
    except Exception:
        return None
    return stats


def _census_line(model):
    stats = _pinned_bytes(model)
    if stats is None:
        return ""
    g = _GIG
    return (
        f" model_bytes={stats['total'] / g:.1f}GiB"
        f" [pinned={stats['pinned'] / g:.1f}GiB"
        f" pageable={stats['pageable'] / g:.1f}GiB"
        f" on_device={stats['device'] / g:.1f}GiB]"
    )



def _persist_line(line):
    # Append and sync every record before console output, including probe errors.
    import os
    from datetime import datetime
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "memlog-loading.txt"
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} pid={os.getpid()} {line}\n")
        f.flush()
        os.fsync(f.fileno())


def _emit(line):
    try:
        _persist_line(line)
    except Exception as exc:
        print(f"[MEMLOG] FILE WRITE FAILED: {exc}", flush=True)
    print(line, flush=True)


def memlog(tag, model=None):
    try:
        PMC, MSEX, kernel32, psapi, _probe = _ctypes()
        pmc, ok = _probe()
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        msex = MSEX()
        msex.dwLength = ctypes.sizeof(MSEX)
        kernel32.GlobalMemoryStatusEx(ctypes.byref(msex))
        line = (
            f"[MEMLOG] {tag}: ws={pmc.WorkingSetSize / _GIG:.1f}GiB "
            f"peak_ws={pmc.PeakWorkingSetSize / _GIG:.1f}GiB "
            f"private={pmc.PrivateUsage / _GIG:.1f}GiB "
            f"COMMIT={pmc.PagefileUsage / _GIG:.1f}GiB "
            f"peak_commit={pmc.PeakPagefileUsage / _GIG:.1f}GiB "
            f"commit_limit_free={msex.ullAvailPageFile / _GIG:.1f}GiB "
            f"phys_free={msex.ullAvailPhys / _GIG:.1f}GiB"
        )
        if model is not None:
            line += _census_line(model)
        _emit(line)
    except Exception as e:  # never let diagnostics kill the job
        _emit(f"[MEMLOG] {tag}: probe failed: {e}")
