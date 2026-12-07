"""Low-level ctypes bindings to the Proxicord C ABI (include/proxicord.h)."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Optional

_LIB_DIR = Path(__file__).resolve().parent / "lib"


class ProxicordError(RuntimeError):
    """Base error raised by Proxicord bindings."""


class ProxicordLoadError(ProxicordError):
    """Raised when opening a Proxicord index fails."""


class ProxicordSearchError(ProxicordError):
    """Raised when a Proxicord search call returns an error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def resolve_library_path() -> Path:
    """Resolve the compiled native Proxicord shared library for the current OS."""
    override = os.environ.get("PROXICORD_LIB_PATH")
    if override:
        p = Path(override)
        if not p.is_file():
            raise ProxicordLoadError(f"PROXICORD_LIB_PATH does not exist: {p}")
        return p

    system = platform.system().lower()
    if system == "windows":
        filename = "proxicord.dll"
    elif system == "linux":
        filename = "libproxicord.so"
    elif system == "darwin":
        filename = "libproxicord.dylib"
    else:
        raise ProxicordLoadError(f"Unsupported operating system: {system}")

    candidates = [
        _LIB_DIR / filename,
        _LIB_DIR.parent.parent / "target" / "release" / filename,
    ]
    for lib_path in candidates:
        if lib_path.is_file():
            return lib_path

    raise ProxicordLoadError(
        f"Compiled Proxicord library '{filename}' not found in {_LIB_DIR} or target/release. "
        "Run `cargo build --release --lib` or reinstall the package."
    )


_cached_lib: Optional[ctypes.CDLL] = None


def load_library() -> ctypes.CDLL:
    """Load and configure the Proxicord C ABI shared library (singleton)."""
    global _cached_lib
    if _cached_lib is not None:
        return _cached_lib

    lib_path = resolve_library_path()
    lib = ctypes.CDLL(str(lib_path))

    # Legacy lane
    lib.proxicord_open.argtypes = [ctypes.c_char_p]
    lib.proxicord_open.restype = ctypes.c_void_p

    lib.proxicord_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.proxicord_search.restype = ctypes.c_int

    lib.proxicord_close.argtypes = [ctypes.c_void_p]
    lib.proxicord_close.restype = None

    # Verified lane (12-check provably-safe loader)
    lib.proxicord_open_verified.argtypes = [ctypes.c_char_p]
    lib.proxicord_open_verified.restype = ctypes.c_void_p

    lib.proxicord_search_verified.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.proxicord_search_verified.restype = ctypes.c_int

    lib.proxicord_close_verified.argtypes = [ctypes.c_void_p]
    lib.proxicord_close_verified.restype = None

    # Embedded CLI entry
    lib.proxicord_cli_run.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.proxicord_cli_run.restype = ctypes.c_int

    _cached_lib = lib
    return lib


def map_search_error(code: int) -> ProxicordSearchError:
    """Map C ABI negative return codes to descriptive exceptions."""
    messages = {
        -1: "null argument or closed index handle (-1)",
        -2: "query dimension mismatch (-2)",
        -3: "search failed (-3)",
        -4: "invalid k <= 0 (-4)",
    }
    return ProxicordSearchError(code, messages.get(code, f"search error ({code})"))
