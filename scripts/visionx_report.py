#!/usr/bin/env python3
"""Artifacts benchmark report generator for Proxicord."""
import csv
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts"
SRC_CSV = OUT / "raw" / "real_vector_system_competition_rows.csv"

DATASETS = ("sift1m", "deep1m")
WORKERS = (1, 8, 16)
NA = "n/a"

SCHEMA = [
    "engine", "dataset", "config", "workers", "reps",
    "recall@1", "recall@10", "recall@20", "recall@50", "recall@100",
    "qps", "qps_min", "qps_max",
    "p50_ms", "p95_ms", "p99_ms", "max_ms",
    "rss_mb", "index_mb", "build_s", "fallback_rate",
    "scan_vectors_per_query", "scan_mb_per_query",
    "rerank_candidates_per_query",
    "allocs_per_query", "alloc_kb_per_query",
    "cpu_clock_mhz", "system_load_pct",
    "qps_definition",
]


def f(x):
    try:
        if x is None or str(x).strip() == "":
            return None
        v = float(x)
        return v if not math.isnan(v) and not math.isinf(v) else None
    except (TypeError, ValueError):
        return None


def cell(v):
    if v is None:
        return NA
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def clean_row(r):
    return {k: cell(v) for k, v in r.items()}


def run_ts(run_id):
    try:
        return int(str(run_id).split("-")[0])
    except Exception:
        return 0


def load_rows():
    with open(SRC_CSV, newline="", encoding="utf-8") as fh:
        rows = []
        for r in csv.DictReader(fh):
            w = str(r.get("workers", "")).strip()
            reps = str(r.get("reps", "")).strip()
            qps = str(r.get("qps", "")).strip()
            if w in ("", "-") or reps in ("", "0") or qps == "":
                continue
            rows.append(r)
        return rows


def select_latest(rows):
    latest = {}
    for r in rows:
        key = (r["engine"], r["dataset"], r["config"], int(r["workers"]))
        prev = latest.get(key)
        if prev is None or run_ts(r.get("run_id")) >= run_ts(prev.get("run_id")):
            latest[key] = r
    return [latest[k] for k in sorted(latest.keys())]


def build_row(r):
    engine, dataset, config = r["engine"], r["dataset"], r["config"]
    w = int(r["workers"])
    reps = int(float(r.get("reps") or 1))
    row = {k: NA for k in SCHEMA}
    row.update({"engine": engine, "dataset": dataset, "config": config, "workers": w, "reps": reps})
    for k_out, k_in in [("recall@1", "recall@1_raw"), ("recall@10", "recall@10_raw"),
                        ("recall@20", "recall@20_raw"), ("recall@50", "recall@50_raw"), ("recall@100", "recall@100_raw")]:
        row[k_out] = f(r.get(k_in))
    for k in ("qps", "qps_min", "qps_max", "p50_ms", "p95_ms", "p99_ms", "max_ms", "rss_mb", "fallback_rate"):
        row[k] = f(r.get(k))
    ib = f(r.get("index_bytes"))
    row["index_mb"] = (ib / 1e6) if (ib is not None and ib > 0) else None
    row["build_s"] = f(r.get("build_seconds"))
    row["qps_definition"] = r.get("qps_definition") or "real_wall_clock_only"
    row["cpu_clock_mhz"] = f(r.get("cpu_clock_before_mhz"))
    row["system_load_pct"] = f(r.get("system_load_before"))
    if engine in ("faiss_ivfpq", "faiss_ivfpq_refine"):
        m = re.search(r"nprobe=(\d+)", config)
        if m:
            scan = int(m.group(1)) * (1_000_000 / 2048)
            bpv = 16 if dataset == "sift1m" else 12
            row["scan_vectors_per_query"] = scan
            row["scan_mb_per_query"] = scan * bpv / 1e6
            row["rerank_candidates_per_query"] = 1600 if engine == "faiss_ivfpq_refine" else 0
        else:
            row["scan_vectors_per_query"] = row["scan_mb_per_query"] = row["rerank_candidates_per_query"] = None
    else:
        row["scan_vectors_per_query"] = row["scan_mb_per_query"] = row["rerank_candidates_per_query"] = None
    row["allocs_per_query"] = row["alloc_kb_per_query"] = None
    return row


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: cell(v) for k, v in r.items()})


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def write_md(path, title, meta, rows, group_by=None):
    lines = [f"# {title}", "", f"- generated_at: `{meta['generated_at']}`", f"- machine: {meta.get('machine', 'n/a')}",
             f"- source: `{meta['source']}`", f"- method: {meta['method']}", ""]
    if group_by:
        for ds in DATASETS:
            ds_rows = [r for r in rows if r["dataset"] == ds]
            if not ds_rows:
                continue
            hdr = [c for c in SCHEMA if c != "dataset"]
            lines += [f"## {ds} ({group_by})", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            for r in ds_rows:
                lines.append("| " + " | ".join(cell(r[c]) for c in hdr) + " |")
            lines.append("")
    else:
        lines += ["| " + " | ".join(SCHEMA) + " |", "|" + "---|" * len(SCHEMA)]
        for r in rows:
            lines.append("| " + " | ".join(cell(r[c]) for c in SCHEMA) + " |")
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_raw_derived(agg, raw_count, deduped_count):
    raw_dir = OUT / "raw"
    by_eng = defaultdict(list)
    for r in agg:
        by_eng[r["engine"]].append({k: r[k] for k in ("engine", "dataset", "config", "workers", "reps",
            "recall@1", "recall@10", "recall@20", "recall@50", "recall@100", "qps", "qps_min", "qps_max",
            "p50_ms", "p95_ms", "p99_ms", "max_ms", "rss_mb", "index_mb")} | {"build_seconds": r["build_s"]})
    write_json(raw_dir / "engine_results.json", dict(sorted(by_eng.items())))

    summary = {"meta": {"rows_raw": raw_count, "rows_deduped": deduped_count}}
    for w in (16, 8, 1):
        wkey = f"best_w{w}"
        summary[wkey] = {}
        for ds in DATASETS:
            summary[wkey][ds] = {}
            for eng in sorted({r["engine"] for r in agg if r["dataset"] == ds and r["workers"] == w}):
                cand = [r for r in agg if r["dataset"] == ds and r["workers"] == w and r["engine"] == eng]
                best = max(cand, key=lambda r: r["qps"] or 0.0)
                summary[wkey][ds][eng] = {k: best[k] for k in ("config", "recall@1", "recall@10", "recall@20", "recall@50",
                    "recall@100", "qps", "qps_min", "qps_max", "p50_ms", "p95_ms", "p99_ms", "rss_mb", "index_mb")}
    write_json(raw_dir / "final_summary.json", summary)

    pareto = {}
    for ds in DATASETS:
        for w in WORKERS:
            rs = [r for r in agg if r["dataset"] == ds and r["workers"] == w]
            pts = []
            for r in sorted(rs, key=lambda x: (x["engine"], -(x["recall@100"] or 0), -(x["qps"] or 0))):
                r100, q = r["recall@100"] or 0.0, r["qps"] or 0.0
                if not any(o["engine"] == r["engine"] and (o["recall@100"] or 0) >= r100 and (o["qps"] or 0) >= q
                           and ((o["recall@100"] or 0) > r100 or (o["qps"] or 0) > q) for o in rs):
                    pts.append({k: r[k] for k in ("engine", "config", "recall@100", "qps", "p95_ms", "p99_ms", "rss_mb")})
            pareto[f"{ds}_w{w}"] = pts
    write_json(raw_dir / "pareto.json", pareto)

    lines = ["# Proxicord Artifacts - Best Config Summary", ""]
    for w in (16, 8, 1):
        lines += [f"## Workers = {w}", ""]
        for ds in DATASETS:
            lines += [f"### {ds}", "", "| engine | config | recall@1 | recall@10 | recall@100 | qps | p50_ms | p95_ms | p99_ms | rss_mb | index_mb |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for eng, v in summary[f"best_w{w}"][ds].items():
                lines.append(f"| {eng} | {v['config']} | {cell(v['recall@1'])} | {cell(v['recall@10'])} | {cell(v['recall@100'])} | "
                             f"{cell(v['qps'])} | {cell(v['p50_ms'])} | {cell(v['p95_ms'])} | {cell(v['p99_ms'])} | {cell(v['rss_mb'])} | {cell(v['index_mb'])} |")
            lines.append("")
    (raw_dir / "final_table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    if not SRC_CSV.exists():
        print(f"[artifacts] ERROR: source CSV missing: {SRC_CSV}")
        sys.exit(1)
    raw = load_rows()
    agg = [build_row(r) for r in select_latest(raw)]
    ts = time.strftime("%Y%m%d_%H%M%S")
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generated_ts": ts,
        "source": "raw/real_vector_system_competition_rows.csv",
        "method": "real wall-clock concurrent execution only; same dataset/query/ground-truth; unified metric schema for every engine; 'n/a' = not exposed by that engine",
        "engines": sorted({r["engine"] for r in agg}),
        "datasets": list(DATASETS),
        "workers": sorted({r["workers"] for r in agg}),
        "schema": SCHEMA,
        "rows_raw": len(raw),
        "rows_deduped": len(agg),
        "rows_aggregated": len(agg),
        "machine": "Intel(R) Core(TM) Ultra 7 255H · avx2 · 16 cores",
    }
    cmp_dir = OUT / "comparison"; cmp_dir.mkdir(parents=True, exist_ok=True)
    write_csv(cmp_dir / "comparison_results.csv", agg)
    write_json(cmp_dir / "comparison_results.json", {"meta": meta, "rows": [clean_row(r) for r in agg]})
    write_md(cmp_dir / "comparison_results.md", "Proxicord — Engine Comparison", meta, agg, group_by="workers 1/8/16")

    for w in WORKERS:
        wdir = OUT / "workers" / f"{w}_worker"; wdir.mkdir(parents=True, exist_ok=True)
        for ds in DATASETS:
            ds_rows = [r for r in agg if r["workers"] == w and r["dataset"] == ds]
            write_csv(wdir / f"{ds}.csv", ds_rows)
            write_json(wdir / f"{ds}.json", {"meta": meta, "rows": [clean_row(r) for r in ds_rows]})
            write_md(wdir / f"{ds}.md", f"{ds} @ {w} worker{'s' if w != 1 else ''}", meta, ds_rows)

    for ds in DATASETS:
        ddir = OUT / ds; ddir.mkdir(parents=True, exist_ok=True)
        all_rows = [r for r in agg if r["dataset"] == ds]
        write_csv(ddir / f"{ds}_all.csv", all_rows)
        write_json(ddir / f"{ds}_all.json", {"meta": meta, "rows": [clean_row(r) for r in all_rows]})
        write_md(ddir / f"{ds}_all.md", f"{ds} — Full Benchmarks", meta, all_rows)
        for w in WORKERS:
            wdir = ddir / f"{w}_worker"; wdir.mkdir(parents=True, exist_ok=True)
            ds_rows = [r for r in all_rows if r["workers"] == w]
            write_csv(wdir / f"{ds}_{w}w.csv", ds_rows)
            write_json(wdir / f"{ds}_{w}w.json", {"meta": meta, "rows": [clean_row(r) for r in ds_rows]})
            write_md(wdir / f"{ds}_{w}w.md", f"{ds} @ {w} worker{'s' if w != 1 else ''}", meta, ds_rows)

    update_raw_derived(agg, len(raw), len(agg))
    snaps_root = OUT / "snapshots"
    if snaps_root.exists():
        for child in snaps_root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
    snap_dir = snaps_root / ts; snap_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_CSV, snap_dir / SRC_CSV.name)
    meta["snapshots"] = [f"snapshots/{ts}/{SRC_CSV.name}"]
    meta["charts"] = sorted(p.name for p in (OUT / "charts").glob("*.png")) if (OUT / "charts").exists() else []
    (OUT / "README.md").write_text("# artifacts — Proxicord benchmark & validation report\n", encoding="utf-8")
    write_json(OUT / "manifest.json", meta)
    print(f"[artifacts] report written -> {OUT} (raw={len(raw)}, agg={len(agg)})")


if __name__ == "__main__":
    main()
