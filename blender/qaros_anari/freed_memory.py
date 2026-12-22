# SPDX-License-Identifier: MIT
"""Hands memory the add-on freed back to the system (Quaternar/Quaternar#854).

Blender on Windows replaces malloc with TBB's scalable allocator (tbbmalloc_proxy). It keeps freed
large blocks, such as a sent image's texels, cached in the process: the memory is reused by later
allocations but stays in Blender's private bytes, so dropping the texels showed no saving. Asking TBB
to clean its buffers returns them. Elsewhere (no tbbmalloc loaded) this does nothing."""
import ctypes
import sys

TBBMALLOC_CLEAN_ALL_BUFFERS = 0
TBBMALLOC_OK = 0

_command = None  # scalable_allocation_command, once found; False when there is none


def _find_command():
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    if not kernel32.GetModuleHandleW("tbbmalloc.dll"):
        return False  # not loaded: never load it here, it would not be the allocator in use
    try:
        command = ctypes.CDLL("tbbmalloc.dll").scalable_allocation_command
    except (OSError, AttributeError):
        return False
    command.argtypes = [ctypes.c_int, ctypes.c_void_p]
    command.restype = ctypes.c_int
    return command


def release():
    """Returns the allocator's cached free memory to the system. True when it did."""
    global _command
    if _command is None:
        _command = _find_command()
    if not _command:
        return False
    return _command(TBBMALLOC_CLEAN_ALL_BUFFERS, None) == TBBMALLOC_OK
