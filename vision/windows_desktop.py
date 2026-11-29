"""Determine whether this process can see its own unlocked, interactive Windows desktop."""

import ctypes
import sys
from ctypes import wintypes


class _SessionState(ctypes.Structure):
    _fields_ = [
        ("session_id", ctypes.c_uint32),
        ("connection", ctypes.c_int32),
        ("lock_state", ctypes.c_int32),
    ]


class _SessionData(ctypes.Union):
    # WTSINFOEX_LEVEL_W is aligned for LARGE_INTEGER fields later in LEVEL1.
    # Only the state prefix is needed. No account or station strings are read.
    _fields_ = [("state", _SessionState), ("alignment", ctypes.c_int64)]


class _SessionInfo(ctypes.Structure):
    _fields_ = [("level", ctypes.c_uint32), ("data", _SessionData)]


def _session_unlocked(wts):
    query = wts.WTSQuerySessionInformationW
    query.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.DWORD),
    ]
    query.restype = wintypes.BOOL
    free = wts.WTSFreeMemory
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    buffer = ctypes.c_void_p()
    size = wintypes.DWORD()
    # Local server, current process session, WTSSessionInfoEx.
    if not query(None, 0xFFFFFFFF, 25, ctypes.byref(buffer), ctypes.byref(size)):
        return False
    try:
        if not buffer.value or size.value < ctypes.sizeof(_SessionInfo):
            return False
        info = ctypes.cast(buffer, ctypes.POINTER(_SessionInfo)).contents
        state = info.data.state
        return (
            info.level == 1
            and state.session_id != 0
            and state.connection == 0
            and state.lock_state == 1
        )  # WTSActive, UNLOCK
    finally:
        if buffer.value:
            free(buffer)


def interactive_desktop_available():
    if sys.platform != "win32" or sys.getwindowsversion().major < 10:
        return False
    if not _session_unlocked(ctypes.WinDLL("wtsapi32")):
        return False
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentThreadId.argtypes = []
    kernel.GetCurrentThreadId.restype = wintypes.DWORD
    user = ctypes.WinDLL("user32")
    user.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user.GetThreadDesktop.restype = wintypes.HANDLE
    # GetThreadDesktop returns a borrowed handle, which must not be closed.
    desktop = user.GetThreadDesktop(kernel.GetCurrentThreadId())
    if not desktop:
        return False
    get_info = user.GetUserObjectInformationW
    get_info.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    get_info.restype = wintypes.BOOL
    size = wintypes.DWORD()
    name = ctypes.create_unicode_buffer(64)
    receives_input = wintypes.BOOL()
    # UOI_NAME identifies the ordinary desktop; UOI_IO rejects a secure desktop switch.
    return bool(
        get_info(desktop, 2, name, ctypes.sizeof(name), ctypes.byref(size))
        and name.value.casefold() == "default"
        and get_info(
            desktop,
            6,
            ctypes.byref(receives_input),
            ctypes.sizeof(receives_input),
            ctypes.byref(size),
        )
        and receives_input.value
    )
