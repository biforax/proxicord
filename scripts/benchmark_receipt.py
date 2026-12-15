#!/usr/bin/env python3
"""Append-only benchmark receipt tool (Phase 06 evidence preservation).

Creates one immutable receipt JSON per benchmark run under
`artifacts/benchmark-credibility/receipts/<run_id>.json` and appends the
receipt's SHA-256 to `receipts/SHA256SUMS`. An existing receipt is NEVER
overwritten (the tool exits non-zero); a new run needs a new run id.

Each receipt records:
  * SHA-256 + byte size for every public evidence file (raw directory copy),
  * SHA-256 + byte size for the audit-layer logs and index artifact,
  * source revision, working-tree status, compiler version,
  * dataset fingerprint/checksums and run configuration from manifest.json,
  * the measured values read from summary.json and benchmark_result.json.

`create` also cross-checks the extracted values against an expected-results
JSON (for example `artifacts/benchmark-credibility/phase06-results.json`) so a
receipt can only be issued when the stored raw files match the reported
summary. `verify` re-hashes every receipt file and fails on any mismatch.

Usage:
  python scripts/benchmark_receipt.py create \
      --run-id rep1 \
      --raw-dir artifacts/benchmark-credibility/raw/reps-20261214/rep1 \
      --audit-dir results/reps/rep1/sift1m/audit_dir/20261214-200330 \
      --expected-rep 1 \
      --expected artifacts/benchmark-credibility/phase06-results.json

  python scripts/benchmark_receipt.py verify
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_DIR = REPO_ROOT / "artifacts" / "benchmark-credibility" / "receipts"
SCHEMA = "benchmark-receipt/1"
READ_CHUNK = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(READ_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def digest_entry(path: Path) -> dict:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def collect_tree(root: Path, *, exclude_names: set[str] | None = None) -> dict[str, dict]:
    """Hash every regular file under root; paths are repo-relative POSIX paths."""
    out: dict[str, dict] = {}
    if not root.is_dir():
        return out
    exclude_names = exclude_names or set()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in exclude_names:
            continue
        rel = p.resolve().relative_to(REPO_ROOT).as_posix()
        out[rel] = digest_entry(p)
    return out


def git_output(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def compiler_version() -> str:
    try:
        return subprocess.check_output(
            ["rustc", "--version"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def extract_measured(summary: dict, board: dict) -> dict:
    search = summary.get("search", {})
    # Older artifact copies carry system memory in the board JSON only.
    system = search.get("system_metrics") or board.get(
        "system_and_memory_resource_consumption", {}
    )
    recall = summary.get("recall", {})
    # summary.json does not carry a top-level max_us; the median pass row does.
    # Identify the median pass as the pass whose qps equals the carried qps.
    passes = search.get("passes") or []
    median_pass = None
    if passes and search.get("qps") is not None:
        median_pass = min(
            passes, key=lambda p: abs(float(p.get("qps", 0.0)) - float(search["qps"]))
        )
    med = {
        "qps": search.get("qps"),
        "p50_us": search.get("p50_us"),
        "p95_us": search.get("p95_us"),
        "p99_us": search.get("p99_us"),
        "max_us": search.get("max_us", median_pass.get("max_us") if median_pass else None),
        "rss_final_mb": system.get("rss_final_mb"),
        "rss_peak_mb": system.get("rss_peak_mb"),
        "recall1": recall.get("recall1"),
        "recall10": recall.get("recall10"),
        "recall100": recall.get("recall100"),
        "verification": (summary.get("verification") or {}).get("status"),
    }
    # Cross-check summary.json against the independently rendered board JSON.
    agg = board.get("search_and_retrieval_latency_profiles", {}).get("aggregated_median", {})
    board_checks = {
        "qps": (med["qps"], agg.get("throughput_qps")),
        "p50_us": (med["p50_us"], agg.get("p50_latency_us")),
        "p95_us": (med["p95_us"], agg.get("p95_latency_us")),
        "p99_us": (med["p99_us"], agg.get("p99_latency_us")),
    }
    for key, (a, b) in board_checks.items():
        if b is not None and a is not None and abs(float(a) - float(b)) > 1e-6:
            raise SystemExit(
                f"receipt check failed: summary {key}={a} != board {key}={b}"
            )
    return med


def check_expected(measured: dict, expected_path: Path, rep_no: int) -> None:
    expected = load_json(expected_path)
    matches = [r for r in expected.get("repetitions", []) if r.get("rep") == rep_no]
    if not matches:
        raise SystemExit(f"expected-results has no entry for rep {rep_no}")
    exp = matches[0]
    checks = [
        ("qps", exp["qps"], float(measured["qps"]), 0.11),
        ("p50_us", exp["p50_us"], measured["p50_us"], 0),
        ("p95_us", exp["p95_us"], measured["p95_us"], 0),
        ("p99_us", exp["p99_us"], measured["p99_us"], 0),
        ("max_us", exp["max_us"], measured["max_us"], 0),
        ("rss_final_mb", exp["rss_final_mb"], measured["rss_final_mb"], 0.006),
        ("rss_peak_mb", exp["rss_peak_mb"], measured["rss_peak_mb"], 0.006),
    ]
    for name, want, got, tol in checks:
        if got is None or abs(float(got) - float(want)) > tol:
            raise SystemExit(
                f"receipt check failed for rep {rep_no}: {name} summary={got} != reported {want}"
            )
    if measured.get("verification") != exp.get("verification"):
        raise SystemExit(
            f"receipt check failed for rep {rep_no}: verification "
            f"{measured.get('verification')} != {exp.get('verification')}"
        )
    for rkey in ("recall1", "recall10", "recall100"):
        want = expected.get("recall_identical_all_reps", {}).get(rkey)
        got = measured.get(rkey)
        if want is not None and (got is None or abs(float(got) - float(want)) > 5e-5):
            raise SystemExit(
                f"receipt check failed for rep {rep_no}: {rkey} {got} != {want}"
            )


def cmd_create(args: argparse.Namespace) -> int:
    raw_dir = (REPO_ROOT / args.raw_dir).resolve() if not Path(args.raw_dir).is_absolute() else Path(args.raw_dir)
    audit_dir = (REPO_ROOT / args.audit_dir).resolve() if not Path(args.audit_dir).is_absolute() else Path(args.audit_dir)
    receipts_dir = (REPO_ROOT / args.receipts_dir).resolve() if not Path(args.receipts_dir).is_absolute() else Path(args.receipts_dir)
    receipt_path = receipts_dir / f"{args.run_id}.json"
    if receipt_path.exists():
        raise SystemExit(
            f"refusing to overwrite existing receipt {receipt_path} (append-only evidence)"
        )
    for required in (raw_dir / "summary.json", raw_dir / "manifest.json", raw_dir / "benchmark_result.json"):
        if not required.is_file():
            raise SystemExit(f"missing required evidence file: {required}")

    raw_files = collect_tree(raw_dir)
    # Audit-layer evidence: logs, artifact descriptor, and index artifact hash.
    audit_files: dict[str, dict] = {}
    for name in ("events.jsonl", "execution.log", "metrics.csv", "summary.json", "manifest.json"):
        p = audit_dir / name
        if p.is_file():
            rel = p.resolve().relative_to(REPO_ROOT).as_posix()
            audit_files[rel] = digest_entry(p)
    artifact_info = None
    art_dir = audit_dir / "artifacts"
    if art_dir.is_dir():
        for p in sorted(art_dir.glob("*.index")):
            rel = p.resolve().relative_to(REPO_ROOT).as_posix()
            e = digest_entry(p)
            e["path"] = rel
            audit_files[rel] = {"sha256": e["sha256"], "bytes": e["bytes"]}
            artifact_info = {"path": rel, "sha256": e["sha256"], "bytes": e["bytes"]}

    summary = load_json(raw_dir / "summary.json")
    manifest = load_json(raw_dir / "manifest.json")
    board = load_json(raw_dir / "benchmark_result.json")
    measured = extract_measured(summary, board)
    if args.expected and args.expected_rep is not None:
        expected_path = (REPO_ROOT / args.expected).resolve() if not Path(args.expected).is_absolute() else Path(args.expected)
        check_expected(measured, expected_path, args.expected_rep)

    receipt = {
        "schema": SCHEMA,
        "run_id": args.run_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "source_revision": git_output("rev-parse", "HEAD"),
            "working_tree_dirty": bool(git_output("status", "--porcelain")),
            "compiler": compiler_version(),
        },
        "config": {
            "operating_point": (summary.get("operating_points") or {}).get("executed"),
            "workers": (summary.get("operating_points") or {}).get("workers"),
            "protocol": (summary.get("search") or {}).get("protocol"),
            "burst_passes": (summary.get("search") or {}).get("burst_passes"),
            "dataset": summary.get("dataset"),
            "shape": summary.get("shape"),
        },
        "dataset_fingerprint": (manifest.get("dataset") or {}).get("fingerprint"),
        "measured_summary": measured,
        "raw_files": raw_files,
        "audit_evidence_files": audit_files,
        "index_artifact": artifact_info,
        "note": "Receipt is append-only. Raw evidence files are immutable once written.",
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    # x mode: atomic append-only create; fails if the path appeared meanwhile.
    with receipt_path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    receipt_sha = sha256_file(receipt_path)
    sums_path = receipts_dir / "SHA256SUMS"
    appended = False
    if sums_path.exists():
        existing = sums_path.read_text(encoding="utf-8")
        if f"{receipt_sha}  {receipt_path.name}" not in existing:
            with sums_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(f"{receipt_sha}  {receipt_path.name}\n")
            appended = True
    else:
        with sums_path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(f"{receipt_sha}  {receipt_path.name}\n")
        appended = True
    print(
        f"receipt {args.run_id}: {receipt_sha} "
        f"({len(raw_files)} raw files, {len(audit_files)} audit files, "
        f"artifact={'yes' if artifact_info else 'no'}, SHA256SUMS {'appended' if appended else 'unchanged'})"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    receipts_dir = (REPO_ROOT / args.receipts_dir).resolve() if not Path(args.receipts_dir).is_absolute() else Path(args.receipts_dir)
    receipts = sorted(
        p for p in receipts_dir.glob("*.json") if p.name != "SHA256SUMS"
    )
    if not receipts:
        raise SystemExit(f"no receipts found under {receipts_dir}")
    bad = 0
    for rp in receipts:
        receipt = load_json(rp)
        checked = 0
        for section in ("raw_files", "audit_evidence_files"):
            for rel, entry in (receipt.get(section) or {}).items():
                p = REPO_ROOT / rel
                if not p.is_file():
                    print(f"MISSING {rp.name}: {rel}")
                    bad += 1
                    continue
                if sha256_file(p) != entry["sha256"] or p.stat().st_size != entry["bytes"]:
                    print(f"MISMATCH {rp.name}: {rel}")
                    bad += 1
                checked += 1
        print(f"verified {rp.name}: {checked} files")
    # Verify SHA256SUMS entries.
    sums_path = receipts_dir / "SHA256SUMS"
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            p = receipts_dir / name
            if not p.is_file() or sha256_file(p) != digest:
                print(f"SHA256SUMS MISMATCH: {name}")
                bad += 1
    if bad:
        print(f"FAILED: {bad} receipt verification error(s)")
        return 1
    print("all receipts verified")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="create one append-only receipt")
    c.add_argument("--run-id", required=True)
    c.add_argument("--raw-dir", required=True)
    c.add_argument("--audit-dir", required=True)
    c.add_argument("--receipts-dir", default=str(RECEIPTS_DIR))
    c.add_argument("--expected", help="expected-results JSON to cross-check against")
    c.add_argument("--expected-rep", type=int, help="rep number inside --expected")
    c.set_defaults(func=cmd_create)

    v = sub.add_parser("verify", help="re-hash all receipts")
    v.add_argument("--receipts-dir", default=str(RECEIPTS_DIR))
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
