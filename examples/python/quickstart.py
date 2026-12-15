"""Proxicord Python quickstart — no API key, no GPU, no source checkout.

Run from a directory that contains sample.index and query.json:
    python quickstart.py

Prerequisites:
    pip install proxicord
    Download sample.index and query.json (see docs/GETTING_STARTED.md).
"""

import json
import os
import sys

import proxicord

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(HERE, "sample.index")
QUERY_PATH = os.path.join(HERE, "query.json")
EXPECTED_PATH = os.path.join(HERE, "expected-results.json")


def main() -> int:
    if not os.path.isfile(INDEX_PATH):
        print(f"Missing {INDEX_PATH}. Download sample.index first.", file=sys.stderr)
        return 1
    if not os.path.isfile(QUERY_PATH):
        print(f"Missing {QUERY_PATH}. Download query.json first.", file=sys.stderr)
        return 1

    with open(QUERY_PATH, encoding="utf-8") as f:
        query = json.load(f)["query"]

    # Open, search, close via context manager.
    with proxicord.open(INDEX_PATH) as index:
        hits = index.search(query, k=10)

    print("Proxicord Python search results:")
    for rank, (row_id, distance) in enumerate(hits, start=1):
        print(f"rank {rank:2d}  row {row_id:4d}  distance {distance}")

    # Verify against expected results if present.
    if os.path.isfile(EXPECTED_PATH):
        with open(EXPECTED_PATH, encoding="utf-8") as f:
            expected = json.load(f)["results"]
        ok = True
        for got, exp in zip(hits, expected):
            if got[0] != exp["row"] or abs(got[1] - exp["distance"]) > 1e-6:
                ok = False
                break
        print("verification:", "PASS" if ok else "FAIL")
        if not ok:
            return 2

    # Representative error handling.
    try:
        with proxicord.open(INDEX_PATH) as index:
            index.search([0.0] * 4, k=10)
    except proxicord.ProxicordSearchError as exc:
        print(f"expected error handled: {exc} (code={exc.code})")

    print(f"proxicord version: {proxicord.version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
