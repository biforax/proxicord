#!/usr/bin/env python3
"""Brute-force dense ground truth for the dbpedia-openai test lane.

Computes, for each of the 1000 held-out queries, the exact top-100 cosine
neighbors over the 114,386-doc base corpus, chunked numpy (float32 accumulates
in float32 BLAS; norms are verified ~1.0 first so dot == cosine ranking), and
writes datasets/dbpedia-openai-100k/dbpedia_openai_gt.ivecs (1000 x 100 int32,
the format the engine harness and dataset_files() expect).

Usage:  python scripts/dbpedia_gt.py
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "datasets" / "dbpedia-openai-100k"
DIM = 1536
TOPK = 100
CHUNK_QUERIES = 128


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])
    assert d == DIM, f"{path}: dim {d} != {DIM}"
    n = raw.size // (d + 1)
    rec = raw.reshape(n, d + 1)
    assert (rec[:, 0] == d).all(), "inconsistent dims"
    return rec[:, 1:].copy().view(np.float32)


def main() -> int:
    base = read_fvecs(DS / "dbpedia_openai_base.fvecs")
    queries = read_fvecs(DS / "dbpedia_openai_query.fvecs")
    n, d = base.shape
    qn = queries.shape[0]
    print(f"[gt] base {n} x {d}, queries {qn} x {queries.shape[1]}")

    # Norm verification: cosine == dot only on (near-)unit vectors.
    bn = np.linalg.norm(base.astype(np.float64), axis=1)
    qn_norm = np.linalg.norm(queries.astype(np.float64), axis=1)
    print(f"[gt] base norms [{bn.min():.9f}, {bn.max():.9f}], "
          f"query norms [{qn_norm.min():.9f}, {qn_norm.max():.9f}]")
    assert bn.min() > 0.99 and bn.max() < 1.01, "base vectors not unit norm"

    gt = np.empty((qn, TOPK), dtype=np.int32)
    # Cosine similarity: dot on unit vectors. L2 ranking is identical.
    for s in range(0, qn, CHUNK_QUERIES):
        e = min(s + CHUNK_QUERIES, qn)
        sims = queries[s:e] @ base.T  # (chunk, n) float32
        idx = np.argpartition(-sims, TOPK, axis=1)[:, :TOPK]
        # Exact ordering inside the top-k (harness reads rank-ordered rows).
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1)
        gt[s:e] = np.take_along_axis(idx, order, axis=1).astype(np.int32)
        if (s // CHUNK_QUERIES) % 2 == 0:
            print(f"[gt] queries {s}..{e} done")

    out = DS / "dbpedia_openai_gt.ivecs"
    # Interleaved [int32 dim][dim int32 ids] per record (ivecs layout).
    hdr_f32 = np.full((qn, 1), TOPK, dtype=np.int32).view(np.float32)
    rec = np.concatenate([hdr_f32, gt.astype("<i4").view(np.float32)], axis=1)
    with open(out, "wb") as f:
        f.write(rec.astype("<f4", copy=False).tobytes())
    print(f"[gt] wrote {out} ({qn} x {TOPK})")

    # Layout verification: every record header == TOPK.
    raw = np.fromfile(out, dtype=np.int32)
    assert raw.size % (TOPK + 1) == 0
    recs = raw.reshape(-1, TOPK + 1)
    assert (recs[:, 0] == TOPK).all(), "gt ivecs headers corrupted"
    assert np.array_equal(recs[:, 1:], gt.astype(np.int32)), "gt payload mismatch"

    receipt = {
        "gt_file": out.name,
        "queries": qn,
        "topk": TOPK,
        "metric": "cosine (dot; norms verified ~1.0)",
        "chunk_queries": CHUNK_QUERIES,
        "gt_head_query0": gt[0, :10].tolist(),
    }
    with open(DS / "gt_receipt.json", "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print("[gt] receipt:", json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
