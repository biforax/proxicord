#!/usr/bin/env python3
"""dbpedia-openai-100k test-lane conversion (hybrid retrieval test lane).

Reads the 3 parquet shards in datasets/dbpedia-openai-100k/ and writes, in the
same directory:

  dbpedia_openai_base.fvecs      dense corpus, 1536-d float32, one row per doc
  dbpedia_docs.jsonl             doc_id -> {"_id", "title", "text"} in base-row
                                 order (doc_id == fvecs row index == jsonl line)
  dbpedia_openai_query.fvecs     1000 held-out query vectors (same 1536-d space)
  dbpedia_query_texts.json       per-query {"qid", "src_row", "title", "text"}
  conversion_receipt.json        counts, norm stats, sizes (the receipt)

Design decisions (disclosed in docs/hybrid_test_lane.md):
  * 1000 query docs are HELD OUT of the base corpus (seeded, without
    replacement) so the dense ground truth never contains the query itself and
    BM25 cannot win by returning the source document.
  * Vectors are written verbatim (float32 cast of the parquet float64 values,
    no renormalization); the receipt reports the norm range so "cosine == dot"
    ground-truth semantics are checked, not assumed.
  * doc_id is the base-row index; the BM25 postings and the dense index share
    this space by construction.

Usage:  python scripts/dbpedia_convert.py
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "datasets" / "dbpedia-openai-100k"
SHARDS = [DS / f"train-0000{i}.parquet" for i in range(3)]
DIM = 1536
N_QUERIES = 1000
SEED = 42


def fvecs_append(path: Path, block: np.ndarray, first_write: bool) -> None:
    """Append an (n, dim) float32 block in fvecs format ([int32 dim][vec] per
    record, interleaved). The int32 dim header is written as its float32 bit
    pattern so one contiguous record array can be emitted."""
    n, d = block.shape
    hdr_f32 = np.full((n, 1), d, dtype=np.int32).view(np.float32)
    rec = np.concatenate([hdr_f32, block.astype("<f4", copy=False)], axis=1)
    payload = rec.astype("<f4", copy=False).tobytes()
    mode = "wb" if first_write else "ab"
    with open(path, mode) as f:
        f.write(payload)


def main() -> int:
    rng = np.random.default_rng(SEED)

    # Pass 0: total row count (metadata only, no data decode).
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in SHARDS)
    print(f"[convert] total rows across {len(SHARDS)} shards: {total}")

    # Seeded query holdout: 1000 row indices, without replacement.
    q_rows = np.sort(rng.choice(total, size=N_QUERIES, replace=False))
    q_set = set(int(r) for r in q_rows)
    print(f"[convert] held-out query rows: {N_QUERIES} (seed {SEED})")

    base_path = DS / "dbpedia_openai_base.fvecs"
    query_path = DS / "dbpedia_openai_query.fvecs"
    docs_path = DS / "dbpedia_docs.jsonl"
    qtext_path = DS / "dbpedia_query_texts.json"

    norms_min, norms_max = 1e9, 0.0
    n_base = 0
    doc_counter = 0
    q_texts: list[dict] = []
    shard_rows_done = 0
    first_base_block = True
    first_query_block = True
    docs_f = open(docs_path, "w", encoding="utf-8")

    for si, shard in enumerate(SHARDS):
        t = pq.read_table(shard, columns=["_id", "title", "text", "openai"])
        n = t.num_rows
        assert n == pq.ParquetFile(shard).metadata.num_rows
        # openai: list<double> -> (n, 1536) float32
        arr = t.column("openai").combine_chunks()
        flat = np.asarray(arr.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        assert flat.size == n * DIM, f"shard {si}: {flat.size} != {n}*{DIM}"
        vecs = flat.reshape(n, DIM)
        # Norm check on the float32 data actually written.
        nrm = np.sqrt((vecs.astype(np.float64) ** 2).sum(axis=1))
        norms_min = min(norms_min, float(nrm.min()))
        norms_max = max(norms_max, float(nrm.max()))

        ids = t.column("_id").to_pylist()
        titles = t.column("title").to_pylist()
        texts = t.column("text").to_pylist()

        base_mask = np.ones(n, dtype=bool)
        # Single sequential scan: base rows keep corpus order (doc_id order),
        # query rows are gathered in ascending corpus-row order (== qid order
        # because q_rows is sorted and shards are processed in order).
        for r in range(n):
            global_row = shard_rows_done + r
            if global_row in q_set:
                base_mask[r] = False
        base_rows_local = np.flatnonzero(base_mask)
        query_rows_local = np.flatnonzero(~base_mask)

        fvecs_append(base_path, vecs[base_rows_local], first_base_block)
        first_base_block = False
        # Stream base docs to jsonl in doc_id order (running counter).
        for r in base_rows_local:
            rec = {
                # doc_id is the running base-row counter == fvecs row index
                # (n_base + doc_counter would double-count across shards).
                "doc_id": doc_counter,
                "_id": ids[r],
                "title": titles[r],
                "text": texts[r],
            }
            doc_counter += 1
            docs_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # Query vectors in corpus-row order (qid 0..999 ascending src_row).
        for qi, r in enumerate(query_rows_local):
            global_row = shard_rows_done + int(r)
            q_texts.append(
                {
                    "qid": int(np.searchsorted(q_rows, global_row)),
                    "src_row": int(global_row),
                    "title": titles[int(r)],
                    "text": texts[int(r)],
                }
            )
        if query_rows_local.size:
            fvecs_append(query_path, vecs[query_rows_local], first_query_block)
            first_query_block = False

        n_base += len(base_rows_local)
        shard_rows_done += n
        del t, arr, flat, vecs
        print(f"[convert] shard {si}: {n} rows -> {len(base_rows_local)} base, "
              f"{len(query_rows_local)} queries (base total {n_base})")

    docs_f.close()
    # q_texts were appended shard-locally; sort by qid (query vectors were
    # written per shard in ascending corpus-row order, and shards are
    # processed in order, so global corpus-row order == file order; sorting by
    # qid is a no-op safety net).
    q_texts.sort(key=lambda d: d["qid"])
    with open(qtext_path, "w", encoding="utf-8") as f:
        json.dump(q_texts, f, ensure_ascii=False)
    assert [d["qid"] for d in q_texts] == list(range(N_QUERIES)), "qid sequence broken"

    # Verify the query fvecs row count and dim.
    qbytes = query_path.stat().st_size
    q_check_n, q_check_d = qbytes // (4 + DIM * 4), DIM

    # Layout verification (the writer bug this check exists for): scan every
    # record header and round-trip row 0 / last row against the parquet values.
    raw = np.fromfile(base_path, dtype=np.int32)
    assert raw.size % (DIM + 1) == 0, "base fvecs size is not whole records"
    recs = raw.reshape(-1, DIM + 1)
    assert (recs[:, 0] == DIM).all(), "base fvecs headers corrupted"
    row0 = recs[0, 1:].view(np.float32)
    row_last = recs[-1, 1:].view(np.float32)
    t0 = pq.read_table(SHARDS[0], columns=["openai"])
    v0 = np.asarray(t0.column("openai").combine_chunks().values.to_numpy(zero_copy_only=False),
                    dtype=np.float32)[:DIM]
    assert np.array_equal(row0, v0), "fvecs row 0 does not match parquet row 0"
    tlast = pq.read_table(SHARDS[-1], columns=["openai"])
    vlast_all = np.asarray(
        tlast.column("openai").combine_chunks().values.to_numpy(zero_copy_only=False),
        dtype=np.float32).reshape(-1, DIM)
    assert np.array_equal(row_last, vlast_all[-1]), "fvecs last row does not match parquet last row"
    print(f"[convert] layout verified: {recs.shape[0]} records, headers OK, "
          f"row 0 and last row round-trip match parquet")
    del raw, recs
    receipt = {
        "dataset": "dbpedia-openai-100k",
        "parquet_shards": [str(p.name) for p in SHARDS],
        "parquet_rows_total": total,
        "dim": DIM,
        "base_docs": n_base,
        "held_out_queries": N_QUERIES,
        "seed": SEED,
        "norm_min_f32": norms_min,
        "norm_max_f32": norms_max,
        "base_fvecs_bytes": base_path.stat().st_size,
        "query_fvecs_bytes": qbytes,
        "query_fvecs_rows": q_check_n,
        "docs_jsonl_bytes": docs_path.stat().st_size,
        "note": "vectors written verbatim as float32 casts of parquet float64; no renormalization",
    }
    with open(DS / "conversion_receipt.json", "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print("[convert] receipt:")
    for k, v in receipt.items():
        print(f"    {k}: {v}")
    assert q_check_n == N_QUERIES, f"query fvecs has {q_check_n} rows"
    assert n_base + N_QUERIES == total, "row accounting mismatch"
    print("[convert] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
