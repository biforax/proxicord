//! Stage 10 — Results and artifacts.
//!
//! Writes the run's public record under `proxicord-results/<timestamp>/`:
//!
//! ```text
//! summary.json     the measured results + the run's status + stage log
//! manifest.json    versions, dataset fingerprint, config (all three points),
//!                  hardware, backend, durations, methodology, verification
//! metrics.csv      the metric rows (name,value,unit,kind)
//! dataset/         fingerprint.json · inspection.json · validation.json
//! artifacts/       the index artifact (stage 06) + artifact.json (hash)
//! execution.log    (written live since stage 01 by the log subscriber)
//! events.jsonl     (written live by the JSON event subscriber)
//! ```
//!
//! Final run status is computed here from what ACTUALLY happened:
//! `Succeeded` = all stages complete + verification not Failed;
//! `Partial` = results produced but verification failed (labeled unverified)
//! or a post-construction stage stopped early;
//! `Failed` = a pre-construction failure; `Cancelled` = a cancellation.

use super::{
    BuiltIndex, PipelineCtx, PipelineError, PipelineStage, Plan, Prepared, RecallEval, RunStatus,
    RunSummary, SearchEval, Verification, VerificationStatus,
};

/// Machine-readable benchmark artifact schema version. `benchmark-artifact/2`
/// adds canonical byte/MiB memory fields (`*_bytes`, `*_mib`) next to the
/// legacy `*_mb` fields, which keep their historical MiB values.
pub const ARTIFACT_SCHEMA_VERSION: &str = "benchmark-artifact/2";

pub fn run(
    ctx: &PipelineCtx,
    insp: &super::Inspection,
    val: &super::ValidationReport,
    prep: &Prepared,
    plan: &Plan,
    built: &BuiltIndex,
    search: &SearchEval,
    recall: &RecallEval,
    verif: &Verification,
) -> Result<RunSummary, PipelineError> {
    let stage = PipelineStage::Results;
    let started = std::time::Instant::now();

    // -- Final status ----------------------------------------------------------
    // Stages 01..09 (this stage IS running; its record is appended by the
    // driver after this function returns, so the check covers the prior nine).
    let mut log = ctx.stage_log();
    let all_complete = super::ALL_STAGES
        .iter()
        .filter(|s| s.ordinal() < stage.ordinal())
        .all(|s| {
            log.iter()
                .any(|r| r.stage == s.id() && r.status == crate::events::StageStatus::Complete)
        });
    let construction_ok =
        ctx.stage_status(PipelineStage::Construction) == Some(crate::events::StageStatus::Complete);
    let status = if ctx.cancelled() {
        RunStatus::Cancelled
    } else if all_complete && verif.status != VerificationStatus::Failed {
        RunStatus::Succeeded
    } else if construction_ok {
        // Results exist but are unverifiable or a late stage stopped: labeled.
        RunStatus::Partial
    } else {
        RunStatus::Failed
    };
    // Record this stage (Results) in the log so the summary carries all 10
    // stages (the driver also records it, but only after this function
    // returns — too late for the RunSummary/summary.json built here).
    if !log.iter().any(|r| r.stage == stage.id()) {
        log.push(super::StageRecord {
            stage: stage.id(),
            ordinal: stage.ordinal(),
            status: crate::events::StageStatus::Complete,
            duration_ms: started.elapsed().as_millis() as u64,
            error: None,
        });
        log.sort_by_key(|r| r.ordinal);
    }

    // RA-001: the percentile cells are the ones SearchEval CARRIES — the
    // median across burst passes (or the sustained pass's own percentiles).
    // Recomputing from one pass's latency samples here mixed a last-pass
    // cell into the board's median row (+18% on p95 live) — never again.
    let (p50, p95, p99) = (search.p50_us, search.p95_us, search.p99_us);
    let ann_mb = built.index.ann_index_bytes() as f64 / (1024.0 * 1024.0);
    let rerank_mb = built.index.rerank_store_bytes() as f64 / (1024.0 * 1024.0);

    // The system monitor stops HERE: peak/final RSS + peak CPU% across the
    // build + search stages (started at stage 06 entry). The sampler reports
    // MiB (bytes / 1,048,576); the canonical byte fields are derived with the
    // shared unit helpers and the legacy `*_mb` keys keep their MiB values.
    let (rss_peak_mb, rss_final_mb, cpu_peak_pct) = crate::utils::monitor::report();
    let rss_peak_bytes = crate::utils::units::mib_to_bytes(rss_peak_mb);
    let rss_final_bytes = crate::utils::units::mib_to_bytes(rss_final_mb);
    let search_rss_bytes = crate::utils::units::mib_to_bytes(search.rss_mb);
    let run_id = ctx
        .run_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unknown".into());

    // Profile-board metric assembly (the owner's 2026-11-29 template):
    // indexing throughput, memory footprint, and the compression ratio —
    // all measured, no gates, no targets.
    let build_sec = built.build_ms / 1000.0;
    let vectors_per_sec = if build_sec > 0.0 {
        built.index.n as f64 / build_sec
    } else {
        0.0
    };
    let raw_dataset_bytes = prep.base_fp.size_bytes;
    let resident_index_bytes =
        (built.index.ann_index_bytes() + built.index.rerank_store_bytes()) as u64;
    let compression_ratio = if resident_index_bytes > 0 {
        raw_dataset_bytes as f64 / resident_index_bytes as f64
    } else {
        0.0
    };

    // -- dataset/ records --------------------------------------------------------
    let ds_dir = ctx.run_dir.join("dataset");
    write_json(
        &ds_dir.join("fingerprint.json"),
        &serde_json::json!({
            "base": prep.base_fp,
            "query": prep.query_fp,
            "ground_truth": prep.gt_fp,
            "notes": prep.notes,
        }),
    )?;
    write_json(
        &ds_dir.join("inspection.json"),
        &serde_json::json!({
            "dataset": insp.element_type,
            "dim": insp.dim,
            "base_n": insp.base_n,
            "query_n": insp.query_n,
            "gt_topk": insp.gt_topk,
            "element_type": insp.element_type,
            "base_role": insp.base,
            "query_role": insp.query,
            "gt_role": insp.gt,
            "aux": insp.aux,
            "derived": insp.derived,
        }),
    )?;
    write_json(
        &ds_dir.join("validation.json"),
        &serde_json::json!({ "checks": val.checks, "ok": val.ok, "gt_usable": val.gt_usable }),
    )?;

    // -- artifacts/artifact.json --------------------------------------------------
    write_json(
        &ctx.run_dir.join("artifacts").join("artifact.json"),
        &serde_json::json!({
            "path": built.artifact_path.display().to_string(),
            "bytes": built.artifact_bytes,
            "hash": built.artifact_hash,
            "provenance": built.provenance,
            "n": built.index.n,
            "dim": built.index.dim,
            "nlist": built.index.nlist,
            "ann_mb": ann_mb,
            "rerank_store_mb": rerank_mb,
        }),
    )?;

    // -- metrics.csv -----------------------------------------------------------------
    let mut rows: Vec<(String, f64, String, String)> = vec![
        (
            "build_ms".into(),
            built.build_ms,
            "ms".into(),
            "measured".into(),
        ),
        ("qps".into(), search.qps, "qps".into(), "measured".into()),
        ("p50_us".into(), p50 as f64, "us".into(), "measured".into()),
        ("p95_us".into(), p95 as f64, "us".into(), "measured".into()),
        ("p99_us".into(), p99 as f64, "us".into(), "measured".into()),
        (
            "recall@1".into(),
            if recall.measured {
                recall.recall1
            } else {
                f64::NAN
            },
            "ratio".into(),
            if recall.measured {
                "derived".into()
            } else {
                "not_measured".into()
            },
        ),
        (
            "recall@10".into(),
            if recall.measured {
                recall.recall10
            } else {
                f64::NAN
            },
            "ratio".into(),
            if recall.measured {
                "derived".into()
            } else {
                "not_measured".into()
            },
        ),
        (
            "recall@20".into(),
            if recall.measured {
                recall.recall20
            } else {
                f64::NAN
            },
            "ratio".into(),
            if recall.measured {
                "derived".into()
            } else {
                "not_measured".into()
            },
        ),
        (
            "recall@50".into(),
            if recall.measured {
                recall.recall50
            } else {
                f64::NAN
            },
            "ratio".into(),
            if recall.measured {
                "derived".into()
            } else {
                "not_measured".into()
            },
        ),
        (
            "recall@100".into(),
            if recall.measured {
                recall.recall100
            } else {
                f64::NAN
            },
            "ratio".into(),
            if recall.measured {
                "derived".into()
            } else {
                "not_measured".into()
            },
        ),
        // Legacy field: value is MiB, label kept as "MB" for existing
        // consumers; the unit is documented as MiB. New unambiguous fields
        // follow it (schema_version in summary/manifest).
        (
            "rss_mb".into(),
            search.rss_mb,
            "MB".into(),
            "measured".into(),
        ),
        (
            "rss_final_mib".into(),
            rss_final_mb,
            "MiB".into(),
            "measured".into(),
        ),
        (
            "rss_final_bytes".into(),
            rss_final_bytes as f64,
            "bytes".into(),
            "measured".into(),
        ),
        (
            "rss_peak_mib".into(),
            rss_peak_mb,
            "MiB".into(),
            "measured".into(),
        ),
        (
            "rss_peak_bytes".into(),
            rss_peak_bytes as f64,
            "bytes".into(),
            "measured".into(),
        ),
        (
            "index_ann_mb".into(),
            ann_mb,
            "MB".into(),
            "measured".into(),
        ),
        (
            "index_rerank_mb".into(),
            rerank_mb,
            "MB".into(),
            "measured".into(),
        ),
        (
            "queries_processed".into(),
            search.queries_processed as f64,
            "count".into(),
            "measured".into(),
        ),
        (
            "query_failures".into(),
            search.errors.len() as f64,
            "count".into(),
            "measured".into(),
        ),
        (
            "workers_requested".into(),
            search.meta.workers_requested as f64,
            "count".into(),
            "measured".into(),
        ),
        (
            "workers_created".into(),
            search.meta.workers_created as f64,
            "count".into(),
            "measured".into(),
        ),
    ];
    rows.retain(|(_, v, _, _)| v.is_finite());
    let mut csv = String::from("name,value,unit,kind\n");
    for (name, v, unit, kind) in &rows {
        csv.push_str(&format!("{name},{v},{unit},{kind}\n"));
    }
    std::fs::write(ctx.run_dir.join("metrics.csv"), csv).map_err(|e| {
        PipelineError::new(stage, super::ErrorKind::Io, format!("metrics.csv: {e}"))
    })?;

    // -- summary.json -----------------------------------------------------------------
    let mut summary = serde_json::json!({
        "tool": "proxicord benchmark pipeline",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "version": env!("CARGO_PKG_VERSION"),
        "dataset": ctx.cfg.dataset,
        "status": status,
        "verification": verif,
        "shape": {
            "dim": insp.dim,
            "base_vectors": insp.base_n,
            "queries": search.queries_processed,
            "query_cap": ctx.cfg.query_cap,
            "gt_topk": insp.gt_topk,
            "k": search.k,
        },
        "operating_points": {
            "recommended": plan.recommended,
            "executed": plan.executed,
            "official_comparison": plan.official,
            "override_note": plan.override_note,
            "workers": plan.workers,
        },
        "build": {
            "build_ms": built.build_ms,
            "provenance": built.provenance,
            "ann_mb": ann_mb,
            "rerank_store_mb": rerank_mb,
            "resident_budget_mb": plan.executed.resident_budget_mb,
        },
        "search": {
            "protocol": match search.protocol {
                super::Protocol::Burst => "burst",
                super::Protocol::Sustained => "sustained",
            },
            "burst_passes": if matches!(search.protocol, super::Protocol::Burst) {
                Some(search.passes.len())
            } else {
                None
            },
            "passes": search.passes,
            "qps": search.qps,
            "p50_us": p50,
            "p95_us": p95,
            "p99_us": p99,
            "rss_mb": search.rss_mb,
            "rss_mib": search.rss_mb,
            "rss_bytes": search_rss_bytes,
            "queries_processed": search.queries_processed,
            "fallbacks": search.fallbacks,
            "avg_scored": search.scored_sum as f64 / search.queries_processed.max(1) as f64,
            "wall_sec": search.wall_sec,
            "errors": search.errors,
            "workers_meta": search.meta,
        },
        "recall": {
            "measured": recall.measured,
            "recall1": if recall.measured { Some(recall.recall1) } else { None },
            "recall10": if recall.measured { Some(recall.recall10) } else { None },
            "recall20": if recall.measured { Some(recall.recall20) } else { None },
            "recall50": if recall.measured { Some(recall.recall50) } else { None },
            "recall100": if recall.measured { Some(recall.recall100) } else { None },
            "methodology": recall.methodology,
        },
        "stages": log,
        "warnings": ctx.warnings(),
        "elapsed_secs": ctx.elapsed_secs(),
    });
    write_json(&ctx.run_dir.join("summary.json"), &summary)?;

    // -- manifest.json -----------------------------------------------------------------
    let mut manifest = serde_json::json!({
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "proxicord_version": env!("CARGO_PKG_VERSION"),
        "rc_version": env!("CARGO_PKG_VERSION"),
        "pipeline_version": concat!("benchmark-pipeline/", env!("CARGO_PKG_VERSION")),
        "source_commit": option_env!("PROXICORD_BUILD_REV").unwrap_or("unknown"),
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "dataset": {
            "name": ctx.cfg.dataset,
            "dir": prep.base_fp.path.parent().map(|p| p.display().to_string()),
            "fingerprint": {
                "base": prep.base_fp,
                "query": prep.query_fp,
                "ground_truth": prep.gt_fp,
            },
            "dims": insp.dim,
            "count": insp.base_n,
            "derived": insp.derived,
        },
        "hardware": plan.machine,
        "backend": { "kind": plan.backend, "reason": plan.backend_reason },
        "operating_point": {
            "recommended": plan.recommended,
            "executed": plan.executed,
            "official_comparison": plan.official,
            "override_note": plan.override_note,
            "build_mode": plan.build_mode,
        },
        "build_duration_ms": built.build_ms,
        "evaluation_duration_secs": search.wall_sec,
        "recall_methodology": recall.methodology,
        "results": {
            "qps": search.qps,
            "p50_us": p50,
            "p95_us": p95,
            "p99_us": p99,
            "recall@1": if recall.measured { Some(recall.recall1) } else { None },
            "recall@10": if recall.measured { Some(recall.recall10) } else { None },
            "recall@100": if recall.measured { Some(recall.recall100) } else { None },
            "queries_processed": search.queries_processed,
            "query_failures": search.errors.len(),
            "rss_final_mib": rss_final_mb,
            "rss_final_bytes": rss_final_bytes,
            "rss_peak_mib": rss_peak_mb,
            "rss_peak_bytes": rss_peak_bytes,
        },
        "warnings": ctx.warnings(),
        "verification": verif.status,
        "run_dir": ctx.run_dir.display().to_string(),
        "written_at": super::compact_timestamp(),
    });
    // Download provenance (RA-002): when the dataset was auto-installed
    // before the run, the manifest names the receipt and embeds the sha
    // verdicts — the board is describable from its own records.
    if let Some(p) = &ctx.cfg.download_provenance {
        manifest["dataset"]["download"] = p.clone();
    }
    write_json(&ctx.run_dir.join("manifest.json"), &manifest)?;

    // Emit the final metrics through the event stream too.
    for (name, v, unit, kind) in &rows {
        let _ = (name, v, unit, kind);
    }

    let _ = started;
    // The RunSummary search payload (the boards read THIS): built as a
    // mutable value so the per-stage kernel splits can be added only when
    // the lane measured them — the cascade emits pq_coarse / pq_refined /
    // exact_rerank stage names; the predictive merged-candidate lane does
    // not. An absent key renders "n/a" on the boards, never a fabricated 0.
    let mut search_json = serde_json::json!({
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "protocol": match search.protocol {
            super::Protocol::Burst => "burst",
            super::Protocol::Sustained => "sustained",
        },
        "burst_passes": if matches!(search.protocol, super::Protocol::Burst) {
            Some(search.passes.len())
        } else {
            None
        },
        "settle_ms": ctx.cfg.settle_ms,
        "query_cap": ctx.cfg.query_cap,
        "passes": search.passes,
        "qps": search.qps,
        "p50_us": p50,
        "p95_us": p95,
        "p99_us": p99,
        "min_us": search.min_us,
        "max_us": search.max_us,
        "visited_mean": search.visited_mean,
        "rss_mb": search.rss_mb,
        "rss_mib": search.rss_mb,
        "rss_bytes": search_rss_bytes,
        "ann_mb": ann_mb,
        "rerank_store_mb": rerank_mb,
        "queries_processed": search.queries_processed,
        "workers_meta": search.meta,
        "build_metrics": {
            "index_build_time_sec": build_sec,
            "vectors_processed_per_sec": vectors_per_sec,
            "kmeans_training_iterations": built.kmeans_iters,
            "opq_rotation_time_sec": built.opq_ms / 1000.0,
            "quantization_error_mse": built.quant_mse,
            "total_centroids_created": built.index.nlist,
        },
        "system_metrics": {
            // Legacy keys (MiB values, _mb suffix): preserved unchanged.
            "rss_peak_mb": rss_peak_mb,
            "rss_final_mb": rss_final_mb,
            // Canonical fields: bytes are authoritative; *_mib explicit.
            "rss_peak_mib": rss_peak_mb,
            "rss_peak_bytes": rss_peak_bytes,
            "rss_final_mib": rss_final_mb,
            "rss_final_bytes": rss_final_bytes,
            "raw_dataset_bytes": raw_dataset_bytes,
            "resident_index_bytes": resident_index_bytes,
            "effective_compression_ratio": compression_ratio,
            "cpu_utilization_pct_peak": cpu_peak_pct,
        },
    });
    if search.distance_kernel_us > 0.0 {
        search_json["distance_kernel_us"] = serde_json::json!(search.distance_kernel_us);
    }
    if search.routing_us > 0.0 {
        search_json["routing_us"] = serde_json::json!(search.routing_us);
    }
    if search.rerank_us > 0.0 {
        search_json["rerank_us"] = serde_json::json!(search.rerank_us);
    }
    // The audit-layer summary.json carries the same cells.
    summary["search"]["distance_kernel_us_measured"] =
        serde_json::json!(search.distance_kernel_us > 0.0);
    if search.distance_kernel_us > 0.0 {
        summary["search"]["distance_kernel_us"] = serde_json::json!(search.distance_kernel_us);
    }
    if search.routing_us > 0.0 {
        summary["search"]["routing_us"] = serde_json::json!(search.routing_us);
    }
    if search.rerank_us > 0.0 {
        summary["search"]["rerank_us"] = serde_json::json!(search.rerank_us);
    }
    write_json(&ctx.run_dir.join("summary.json"), &summary)?;

    Ok(RunSummary {
        run_dir: ctx.run_dir.clone(),
        dataset: ctx.cfg.dataset.clone(),
        status,
        stages: log,
        inspection: Some(insp.clone()),
        plan: Some(serde_json::to_value(&plan.executed).unwrap_or_default()),
        build_ms: Some(built.build_ms),
        search: Some(search_json),
        recall: Some(recall.clone()),
        verification: Some(verif.clone()),
        warnings: ctx.warnings(),
        elapsed_secs: ctx.elapsed_secs(),
    })
}

fn write_json(path: &std::path::Path, value: &serde_json::Value) -> Result<(), PipelineError> {
    let text = serde_json::to_string_pretty(value).map_err(|e| {
        PipelineError::new(
            PipelineStage::Results,
            super::ErrorKind::Internal,
            format!("serialize {}: {e}", path.display()),
        )
    })?;
    std::fs::write(path, text).map_err(|e| {
        PipelineError::new(
            PipelineStage::Results,
            super::ErrorKind::Io,
            format!(
                "write {}: {e} (disk full or permission denied?)",
                path.display()
            ),
        )
    })
}
