"""Proxicord 2.0 Python package — CPU-first semantic retrieval engine."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ._ffi import (
    ProxicordError,
    ProxicordLoadError,
    ProxicordSearchError,
    load_library,
    map_search_error,
    resolve_library_path,
)
from .embed import (
    DEFAULT_EMBED_ENDPOINT,
    DEFAULT_EMBED_MODEL,
    Embedder,
    EmbeddingConfig,
    ProxicordEmbedError,
    configure_embedding,
    embed,
    get_embedder,
)

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_EMBED_ENDPOINT",
    "Index",
    "VerifiedIndex",
    "Embedder",
    "EmbeddingConfig",
    "ProxicordError",
    "ProxicordLoadError",
    "ProxicordSearchError",
    "ProxicordEmbedError",
    "open",
    "open_verified",
    "configure_embedding",
    "get_embedder",
    "embed",
    "cli_run",
    "stats",
    "version",
    "resolve_library_path",
]

PathLike = Union[str, os.PathLike]


class _BaseIndex:
    """Shared wrapper around an opaque Proxicord index handle."""

    def __init__(self, path: PathLike, verified: bool) -> None:
        self._lib = load_library()
        self._verified = verified
        raw_path = os.fspath(path)
        path_bytes = raw_path.encode("utf-8") if isinstance(raw_path, str) else raw_path
        open_fn = (
            self._lib.proxicord_open_verified if verified else self._lib.proxicord_open
        )
        handle = open_fn(path_bytes)
        if not handle:
            lane = "verified" if verified else "legacy"
            raise ProxicordLoadError(
                f"Failed to open Proxicord index ({lane} lane): {path}"
            )
        self._handle: Optional[int] = int(handle)

    def search(self, query: Sequence[float], k: int = 10) -> List[Tuple[int, float]]:
        """Run a k-NN query and return ``[(id, squared_l2_distance), ...]``."""
        if self._handle is None:
            raise ProxicordSearchError(-1, "index handle is closed (-1)")
        if k <= 0:
            raise map_search_error(-4)

        dim = len(query)
        q_arr = (ctypes.c_float * dim)(*query)
        out_ids = (ctypes.c_uint32 * k)()
        out_dists = (ctypes.c_float * k)()

        search_fn = (
            self._lib.proxicord_search_verified
            if self._verified
            else self._lib.proxicord_search
        )
        n = search_fn(
            ctypes.c_void_p(self._handle),
            q_arr,
            ctypes.c_int(dim),
            ctypes.c_int(k),
            out_ids,
            out_dists,
        )
        if n < 0:
            raise map_search_error(n)

        return [(int(out_ids[i]), float(out_dists[i])) for i in range(n)]

    def search_batch(
        self, queries: Sequence[Sequence[float]], k: int = 10
    ) -> List[List[Tuple[int, float]]]:
        """Run a sequence of vector queries and return results per query."""
        return [self.search(q, k=k) for q in queries]

    def search_text(
        self,
        text: str,
        k: int = 10,
        *,
        embedder: Optional[Embedder] = None,
    ) -> List[Tuple[int, float]]:
        """Embed `text` via the configured/passed Embedder and run k-NN search."""
        client = embedder or get_embedder()
        vec = client.embed(text)
        return self.search(vec, k=k)

    def close(self) -> None:
        """Free the native index handle (idempotent)."""
        if self._handle is not None:
            close_fn = (
                self._lib.proxicord_close_verified
                if self._verified
                else self._lib.proxicord_close
            )
            close_fn(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> "_BaseIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Index(_BaseIndex):
    """Legacy Proxicord index handle (`proxicord_open` / `proxicord_search`)."""

    def __init__(self, path: PathLike) -> None:
        super().__init__(path, verified=False)


class VerifiedIndex(_BaseIndex):
    """Verified Proxicord index handle (`proxicord_open_verified` / `proxicord_search_verified`)."""

    def __init__(self, path: PathLike) -> None:
        super().__init__(path, verified=True)


def open(path: PathLike) -> Index:
    """Open a Proxicord index on the legacy lane."""
    return Index(path)


def open_verified(path: PathLike) -> VerifiedIndex:
    """Open a Proxicord index on the 12-check verified lane."""
    return VerifiedIndex(path)


def cli_run(args: Optional[Sequence[str]] = None) -> int:
    """Invoke the embedded `proxicord` CLI (`proxicord_cli_run`) and return its exit code."""
    lib = load_library()
    argv_list = ["proxicord", *(list(args) if args is not None else [])]
    c_args = (ctypes.c_char_p * len(argv_list))(
        *(a.encode("utf-8") for a in argv_list)
    )
    return int(lib.proxicord_cli_run(ctypes.c_int(len(argv_list)), c_args))


def _capture_cli(*args: str) -> str:
    exe = sys.executable or "python"
    proc = subprocess.run(
        [exe, "-m", "proxicord.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ProxicordError(
            f"proxicord {' '.join(args)} exited with {proc.returncode}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def version() -> str:
    """Return the native Proxicord engine version string."""
    return _capture_cli("--version")


def stats() -> Dict[str, Any]:
    """Return parsed JSON from `proxicord --stats --json`."""
    return json.loads(_capture_cli("--stats", "--json"))
