"""ANN-Benchmarks adapter for Proxicord (candidate integration).

The adapter builds a fresh Proxicord index from the framework-provided
training vectors and executes retrieval through the real Proxicord Rust
engine via `proxicord_ann_helper` (a thin CLI over IvfIndex::build and
ExecutionEngine). No prebuilt dataset-specific index is used.

Metric handling:
  * euclidean: vectors and queries are used as provided (squared L2 order).
  * angular: base rows and queries are L2-normalized before indexing/search;
    on normalized vectors squared-L2 order equals cosine similarity order.

Parameter handling:
  * constructor args set build-time geometry (nlist, spill, subdim);
  * `set_query_arguments(nprobe, rerank)` sets per-query search budgets and
    is forwarded to the helper for every query.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy

from ..base.module import BaseANN


def _write_fvecs(path: str, X: numpy.ndarray) -> None:
    X = numpy.ascontiguousarray(X, dtype=numpy.float32)
    n, dim = X.shape
    header = numpy.full((n, 1), dim, dtype=numpy.int32)
    rec = numpy.hstack([header, X.view(numpy.int32)]).astype(numpy.int32)
    rec.tofile(path)


class Proxicord(BaseANN):
    def __init__(self, metric: str, nlist: int = 2048, spill: int = 1, subdim: int = 0):
        if metric not in ("euclidean", "angular"):
            raise ValueError(f"Proxicord adapter: unsupported metric {metric!r}")
        self._metric = metric
        self._nlist = int(nlist)
        self._spill = int(spill)
        self._subdim = int(subdim)
        self._nprobe = 96
        self._rerank = 2000
        self._helper = os.environ.get("PROXICORD_ANN_HELPER", "proxicord_ann_helper")
        self._tmpdir: str | None = None
        self._index_path: str | None = None
        self._proc: subprocess.Popen | None = None
        self.name = f"Proxicord(nlist={self._nlist}, spill={self._spill})"

    # -- lifecycle ---------------------------------------------------------
    def fit(self, X: numpy.ndarray) -> None:
        X = numpy.asarray(X, dtype=numpy.float32)
        if X.ndim != 2:
            raise ValueError(f"Proxicord adapter: expected 2-D training array, got {X.shape}")
        if self._metric == "angular":
            norms = numpy.linalg.norm(X, axis=1, keepdims=True)
            X = X / numpy.maximum(norms, 1e-12)
        self._tmpdir = tempfile.mkdtemp(prefix="proxicord_ann_")
        fvecs_path = os.path.join(self._tmpdir, "train.fvecs")
        self._index_path = os.path.join(self._tmpdir, "index.bin")
        _write_fvecs(fvecs_path, X)
        build_cmd = [
            self._helper,
            "build",
            "--fvecs",
            fvecs_path,
            "--out",
            self._index_path,
            "--nlist",
            str(self._nlist),
            "--spill",
            str(self._spill),
        ]
        if self._subdim > 0:
            build_cmd += ["--subdim", str(self._subdim)]
        res = subprocess.run(build_cmd, capture_output=True, text=True)
        os.remove(fvecs_path)
        if res.returncode != 0:
            raise RuntimeError(f"Proxicord index build failed: {res.stderr.strip()}")
        self._proc = subprocess.Popen(
            [self._helper, "serve", "--index", self._index_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def set_query_arguments(self, nprobe: int, rerank: int) -> None:
        self._nprobe = int(nprobe)
        self._rerank = int(rerank)
        self.name = (
            f"Proxicord(nlist={self._nlist}, spill={self._spill}, "
            f"nprobe={self._nprobe}, rerank={self._rerank})"
        )

    def done(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._tmpdir and os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        self._tmpdir = None
        self._index_path = None

    # -- retrieval ---------------------------------------------------------
    def query(self, v: numpy.ndarray, n: int) -> numpy.ndarray:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Proxicord adapter: query() called before fit()")
        q = numpy.asarray(v, dtype=numpy.float32).reshape(-1)
        if self._metric == "angular":
            norm = float(numpy.linalg.norm(q))
            if norm > 0.0:
                q = q / norm
        payload = (
            f"{int(n)} {self._nprobe} {self._rerank} "
            + " ".join(repr(float(x)) for x in q)
            + "\n"
        )
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()
        line = self._proc.stdout.readline().strip()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Proxicord helper closed the pipe: {err.strip()}")
        if line.startswith("ERR "):
            raise RuntimeError(f"Proxicord search failed: {line[4:]}")
        ids = [int(tok) for tok in line.split()] if line else []
        return numpy.asarray(ids[:n], dtype=numpy.int32)

    def batch_query(self, X: numpy.ndarray, n: int) -> None:
        # One persistent helper pipe: issue queries sequentially (the default
        # BaseANN ThreadPool would interleave writes on the same pipe).
        self.res = [self.query(q, n) for q in X]

    def get_batch_results(self):
        return self.res
