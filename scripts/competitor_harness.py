#!/usr/bin/env python3
"""Minimal reproducible competitor harness (Phase 06 P06-07/P06-08).

Controls dataset, held-out query set, ground truth, recall definition,
thread count, timing boundary, and memory reporting across:
  * proxicord (real Rust engine via target/release/proxicord_ann_helper)
  * faiss_hnsw (FAISS HNSWFlat)
  * faiss_ivfpq (FAISS IVF-PQ, memory-compressed)
  * faiss_ivfpq_refine (FAISS IVF-PQ + IndexRefineFlat, memory-optimized refined)

Timing boundary: single-threaded per-query wall clock around the engine call.
Proxicord is timed inside the Rust helper around ExecutionEngine::execute;
FAISS is timed in Python around Index.search. The difference in call-boundary
overhead (~tens of microseconds) is disclosed and makes this a screening
comparison, not a certified matched-recall benchmark.

Ground truth: exact squared-L2 top-k computed over the selected base and query
subset with numpy (or the staged .ivecs when the full dataset is used).

If FAISS is not importable, the FAISS lanes are reported BLOCKED and the
script exits non-zero after printing the reason. Requires
`target/release/proxicord_ann_helper.exe` (cargo build --release --bin
proxicord_ann_helper) and the staged SIFT-1M fvecs files.

Example screening run:
  python scripts/competitor_harness.py \
      --dataset datasets/sift1m --max-base 50000 --max-queries 200 \
      --k 100 --threads 1 \
      --out artifacts/benchmark-credibility/competitor-screening.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_fvecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size < 1:
        raise ValueError(f"empty fvecs: {path}")
    dim = int(raw[0])
    rec = dim + 1
    if raw.size % rec != 0:
        raise ValueError(f"{path}: size is not a whole number of records")
    rows = raw.reshape(-1, rec)
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows[:, 1:].copy().view(np.float32)


def read_ivecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    dim = int(raw[0])
    rec = dim + 1
    rows = raw.reshape(-1, rec)
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows[:, 1:].copy()


def write_fvecs(path: Path, x: np.ndarray) -> None:
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, dim = x.shape
    hdr = np.full((n, 1), dim, dtype=np.int32)
    rec = np.hstack([hdr, x.view(np.int32)]).astype(np.int32)
    rec.tofile(path)


def exact_l2_gt(base: np.ndarray, queries: np.ndarray, k: int, chunk: int = 32) -> np.ndarray:
    out = np.empty((queries.shape[0], k), dtype=np.int32)
    base_f = base.astype(np.float32)
    bsq = np.sum(base_f * base_f, axis=1)
    for start in range(0, queries.shape[0], chunk):
        q = queries[start : start + chunk].astype(np.float32)
        qsq = np.sum(q * q, axis=1, keepdims=True)
        d = qsq + bsq[None, :] - 2.0 * (q @ base_f.T)
        idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(idx.shape[0])[:, None]
        order = np.argsort(d[rows, idx], axis=1)
        out[start : start + idx.shape[0]] = idx[rows, order]
    return out


def recall_at(ids: list[int], gt: np.ndarray, k: int) -> float:
    got = set(int(i) for i in ids[:k] if int(i) >= 0)
    want = set(int(i) for i in gt[:k])
    return len(got & want) / float(k)


def percentiles(lats_us: list[float]) -> dict:
    a = np.asarray(lats_us, dtype=np.float64)
    return {
        "p50_us": float(np.percentile(a, 50)),
        "p95_us": float(np.percentile(a, 95)),
        "p99_us": float(np.percentile(a, 99)),
        "max_us": float(np.max(a)),
    }


def current_rss_mib() -> float | None:
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def summarize(
    engine: str,
    config: dict,
    lats_us: list[float],
    results_ids: list[list[int]],
    gt: np.ndarray,
    wall_sec: float,
    rss_mib: float | None,
) -> dict:
    n = len(lats_us)
    r10 = sum(recall_at(ids, gt[i], 10) for i, ids in enumerate(results_ids)) / n
    r100 = sum(recall_at(ids, gt[i], 100) for i, ids in enumerate(results_ids)) / n
    out = {
        "engine": engine,
        "config": config,
        "queries": n,
        "qps": n / wall_sec if wall_sec > 0 else 0.0,
        "recall@10": r10,
        "recall@100": r100,
        "rss_mib": rss_mib,
        "wall_sec": wall_sec,
    }
    out.update(percentiles(lats_us))
    return out


def run_proxicord(args, base: np.ndarray, queries: np.ndarray, tmp: Path, work_index: Path | None) -> dict:
    helper = REPO_ROOT / "target" / "release" / ("proxicord_ann_helper.exe" if os.name == "nt" else "proxicord_ann_helper")
    if not helper.is_file():
        raise RuntimeError(
            f"helper missing: {helper} (run: cargo build --release --bin proxicord_ann_helper)"
        )
    index_path = work_index if work_index is not None else tmp / "proxicord.index"
    build_meta = {}
    if work_index is not None:
        # Existing index: confirm the shape matches the requested base.
        if base.shape[0] != 1_000_000:
            raise SystemExit(
                "--proxicord-index was built on the full base; do not combine with --max-base"
            )
    else:
        bf = tmp / "base.fvecs"
        write_fvecs(bf, base)
        nlist = min(2048, max(16, int(round(2.0 * np.sqrt(base.shape[0])))))
        subdim = 8 if base.shape[1] % 8 == 0 else 0
        cmd = [str(helper), "build", "--fvecs", str(bf), "--out", str(index_path), "--nlist", str(nlist), "--spill", "2"]
        if subdim:
            cmd += ["--subdim", str(subdim)]
        build = subprocess.run(cmd, capture_output=True, text=True)
        if build.returncode != 0:
            raise RuntimeError(f"proxicord build failed: {build.stderr.strip()}")
        try:
            build_meta = json.loads(build.stdout.strip().splitlines()[-1])
        except Exception:
            build_meta = {"nlist": nlist, "spill": 2, "subdim": subdim}
    qf = tmp / "queries.fvecs"
    write_fvecs(qf, queries)
    cmd = [
        str(helper), "bench", "--index", str(index_path), "--queries", str(qf),
        "--nprobe", str(args.proxicord_nprobe), "--rerank", str(args.proxicord_rerank),
        "--k", str(args.k),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"proxicord bench failed: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    if data.get("errors"):
        raise RuntimeError(f"proxicord query failures: {data['errors'][:3]}")
    data["build_meta"] = build_meta
    return data


def run_faiss(args, engine: str, base: np.ndarray, queries: np.ndarray) -> tuple[list[float], list[list[int]], dict, float]:
    import faiss  # type: ignore

    faiss.omp_set_num_threads(args.threads)
    dim = base.shape[1]
    n = base.shape[0]
    t_build = time.perf_counter()
    if engine == "faiss_hnsw":
        cfg = {"M": 32, "efConstruction": 256, "efSearch": args.faiss_ef}
        index = faiss.IndexHNSWFlat(dim, cfg["M"], faiss.METRIC_L2)
        index.hnsw.efConstruction = cfg["efConstruction"]
        index.add(np.ascontiguousarray(base, dtype=np.float32))
        index.hnsw.efSearch = cfg["efSearch"]
    elif engine in ("faiss_ivfpq", "faiss_ivfpq_refine"):
        nlist = min(2048, max(16, int(round(2.0 * np.sqrt(n)))))
        m = 16 if dim % 16 == 0 else (8 if dim % 8 == 0 else 4)
        cfg = {"nlist": nlist, "m": m, "nbits": 8, "nprobe": args.faiss_nprobe}
        quantizer = faiss.IndexFlatL2(dim)
        ivf = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8, faiss.METRIC_L2)
        ivf.nprobe = cfg["nprobe"]
        if engine == "faiss_ivfpq_refine":
            cfg["k_factor"] = 16
            index = faiss.IndexRefineFlat(ivf)
            index.k_factor = cfg["k_factor"]
            index.train(np.ascontiguousarray(base, dtype=np.float32))
            index.add(np.ascontiguousarray(base, dtype=np.float32))
        else:
            ivf.train(np.ascontiguousarray(base, dtype=np.float32))
            ivf.add(np.ascontiguousarray(base, dtype=np.float32))
            index = ivf
    else:
        raise ValueError(engine)
    build_sec = time.perf_counter() - t_build
    q = np.ascontiguousarray(queries, dtype=np.float32)
    lats: list[float] = []
    ids: list[list[int]] = []
    start = time.perf_counter()
    for i in range(q.shape[0]):
        t = time.perf_counter()
        _, I = index.search(q[i : i + 1], args.k)
        lats.append((time.perf_counter() - t) * 1e6)
        ids.append([int(x) for x in I[0] if int(x) >= 0])
    wall = time.perf_counter() - start
    cfg["build_sec"] = build_sec
    return lats, ids, cfg, wall


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(REPO_ROOT / "datasets" / "sift1m"))
    ap.add_argument("--max-base", type=int, default=None)
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--engines", default="proxicord,faiss_hnsw,faiss_ivfpq,faiss_ivfpq_refine")
    ap.add_argument("--proxicord-index", default=None)
    ap.add_argument("--proxicord-nprobe", type=int, default=96)
    ap.add_argument("--proxicord-rerank", type=int, default=2000)
    ap.add_argument("--faiss-ef", type=int, default=200)
    ap.add_argument("--faiss-nprobe", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = Path(args.dataset)
    base_path = ds / "sift_base.fvecs"
    query_path = ds / "sift_query.fvecs"
    gt_path = ds / "sift_groundtruth.ivecs"
    if not base_path.is_file():
        # Generic names for other staged folders.
        cands = sorted(ds.glob("*base*.fvecs"))
        if not cands:
            raise SystemExit(f"no base fvecs found under {ds}")
        base_path = cands[0]
        qc = sorted(ds.glob("*query*.fvecs"))
        if not qc:
            raise SystemExit(f"no query fvecs found under {ds}")
        query_path = qc[0]
        gt_path = Path("")  # recompute

    base = read_fvecs(base_path, args.max_base)
    queries = read_fvecs(query_path, args.max_queries)
    n_base_total = (base_path.stat().st_size) // (4 + base.shape[1] * 4)
    subset = args.max_base is not None and args.max_base < n_base_total
    if gt_path.is_file() and not subset:
        gt = read_ivecs(gt_path, args.max_queries)[:, : max(args.k, 100)]
    else:
        print("computing exact L2 ground truth for the selected base/query subset ...")
        gt = exact_l2_gt(base, queries, max(args.k, 100))

    requested = [e.strip() for e in args.engines.split(",") if e.strip()]
    results = []
    blockers = {}
    have_faiss = True
    try:
        import faiss  # noqa: F401
    except Exception as e:
        have_faiss = False
        for e_name in requested:
            if e_name.startswith("faiss"):
                blockers[e_name] = f"faiss not importable: {e}"

    with tempfile.TemporaryDirectory(prefix="px_comp_") as td:
        tmp = Path(td)
        if "proxicord" in requested:
            try:
                wi = Path(args.proxicord_index) if args.proxicord_index else None
                data = run_proxicord(args, base, queries, tmp, wi)
                lats = [float(x) for x in data["latencies_us"]]
                ids = [[int(v) for v in row] for row in data["ids"]]
                bm = data.get("build_meta") or {}
                cfg = {
                    "nprobe": data["nprobe"],
                    "rerank": data["rerank"],
                    "nlist": bm.get("nlist"),
                    "subdim": bm.get("subdim"),
                    "spill": bm.get("spill"),
                    "threads": 1,
                    "timing": "inside Rust helper (ExecutionEngine::execute)",
                }
                results.append(
                    summarize("proxicord", cfg, lats, ids, gt, data["wall_sec"], data["rss_mib"])
                )
            except Exception as e:
                blockers["proxicord"] = str(e)
        for e_name in requested:
            if e_name == "proxicord":
                continue
            if e_name.startswith("faiss") and not have_faiss:
                continue
            try:
                lats, ids, cfg, wall = run_faiss(args, e_name, base, queries)
                results.append(
                    summarize(
                        e_name,
                        {**cfg, "threads": args.threads, "timing": "Python around Index.search"},
                        lats,
                        ids,
                        gt,
                        wall,
                        current_rss_mib(),
                    )
                )
            except Exception as e:
                blockers[e_name] = str(e)

    record = {
        "harness": "scripts/competitor_harness.py",
        "screening": bool(subset or args.max_queries < 1000),
        "dataset": str(ds),
        "base_vectors_used": int(base.shape[0]),
        "base_vectors_total": int(n_base_total),
        "queries_used": int(queries.shape[0]),
        "dim": int(base.shape[1]),
        "k": args.k,
        "metric": "squared L2 (recall intersection against exact L2 GT)",
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "faiss": __import__("faiss").__version__ if have_faiss else None,
        },
        "results": results,
        "blocked": blockers,
        "note": (
            "Screening comparison only. Single-threaded, per-query timing boundary "
            "differs slightly between engines (documented in script header). "
            "Do not present as a certified matched-recall benchmark."
        ),
    }
    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {outp}")
    for r in results:
        print(
            f"{r['engine']:<20} qps={r['qps']:>8.1f} p50={r['p50_us']:>7.0f}us "
            f"p99={r['p99_us']:>8.0f}us r10={r['recall@10']:.4f} r100={r['recall@100']:.4f} "
            f"rss={r['rss_mib']}MiB"
        )
    for k, v in blockers.items():
        print(f"BLOCKED {k}: {v}")
    return 0 if not blockers else 2


if __name__ == "__main__":
    sys.exit(main())
