#!/usr/bin/env python3
"""Lightweight local integration smoke test for the Proxicord ANN adapter.

Run from a checkout of ann-benchmarks that has the adapter copied into
ann_benchmarks/algorithms/proxicord and the helper binary available at
target/release/proxicord_ann_helper (or on PATH / PROXICORD_ANN_HELPER).

It builds a tiny real Proxicord index from synthetic vectors, runs queries
with two different nprobe/rerank settings, and checks that:
  * IDs returned are valid indices into the training set,
  * recall against exact numpy ground truth is sane,
  * both euclidean and angular metric paths run,
  * done() releases resources and removes temp files.

This is an integration smoke test, not a benchmark result.
"""

from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    helper_name = "proxicord_ann_helper.exe" if os.name == "nt" else "proxicord_ann_helper"
    helper = os.environ.get("PROXICORD_ANN_HELPER") or os.path.join(
        os.getcwd(), "target", "release", helper_name
    )
    if not os.path.isfile(helper):
        print(
            f"BLOCKED: helper not built at {helper}; set PROXICORD_ANN_HELPER "
            f"to the built {helper_name}"
        )
        return 2
    os.environ["PROXICORD_ANN_HELPER"] = helper

    try:
        from ann_benchmarks.algorithms.proxicord import Proxicord
    except Exception as e:
        print(f"BLOCKED: adapter import failed ({e}); copy ann_benchmarks/algorithms/proxicord into an ann-benchmarks checkout first")
        return 2

    rng = np.random.default_rng(7)
    x = rng.normal(size=(2000, 32)).astype(np.float32)
    q = rng.normal(size=(10, 32)).astype(np.float32)

    # Exact L2 ground truth for the 10 queries.
    d = ((q[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    gt = np.argsort(d, axis=1)[:, :10]

    for metric in ("euclidean", "angular"):
        if metric == "angular":
            xn = x / np.linalg.norm(x, axis=1, keepdims=True)
            qn = q / np.linalg.norm(q, axis=1, keepdims=True)
            dd = ((qn[:, None, :] - xn[None, :, :]) ** 2).sum(axis=2)
            g = np.argsort(dd, axis=1)[:, :10]
        else:
            g = gt
        ann = Proxicord(metric, nlist=64, spill=1, subdim=8)
        ann.fit(x)
        try:
            hits_total = 0.0
            for nprobe, rerank in ((32, 400), (64, 1000)):
                ann.set_query_arguments(nprobe, rerank)
                recalls = []
                for i in range(q.shape[0]):
                    ids = ann.query(q[i], 10)
                    assert ids.shape == (10,), ids
                    assert np.all((ids >= 0) & (ids < x.shape[0])), ids
                    recalls.append(len(set(int(v) for v in ids) & set(int(v) for v in g[i])) / 10.0)
                mean_recall = float(np.mean(recalls))
                print(f"{metric} nprobe={nprobe} rerank={rerank}: recall@10={mean_recall:.3f} name={ann.name}")
                assert mean_recall >= 0.2, f"recall unexpectedly low: {mean_recall}"
                hits_total += mean_recall
            assert hits_total > 0
        finally:
            ann.done()
        assert ann._proc is None
        assert ann._tmpdir is None
    print("ADAPTER SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
