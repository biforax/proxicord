//! Stage 09 — Benchmark verification (the pre-publication gate).
//!
//! Every check is individually reported; a FAILED check prevents the
//! `fully_verified` label (the results may still be written — labeled by
//! their verification status, never silently promoted). Checks:
//!
//! 1. `all_queries_processed` — the measured pass covered the loaded
//!    workload and no query failed (a failed query is an incomplete
//!    measurement, not a rounding detail).
//! 2. `result_shapes` — one result row per processed query, each ≤ k.
//! 3. `latency_samples` — one latency sample per processed query.
//! 4. `recall_calculation` — measured recalls ∈ [0, 1] with a methodology
//!    string; absent GT → WARN (recall "Not measured", disclosed).
//! 5. `config_recorded` — the executed point + full engine config recorded;
//!    any env override is named.
//! 6. `dataset_fingerprint` — base (and query/GT where used) fingerprints
//!    present.
//! 7. `index_artifact_integrity` — the artifact exists, is non-empty, and
//!    its re-computed fingerprint matches the recorded one.
//! 8. `stage_completion` — every prior stage ran to Complete (no skipped,
//!    failed or cancelled stage hides behind a pretty summary).
//! 9. `not_cancelled` — the run did not end in a cancellation.

use super::{
    BuiltIndex, ErrorKind, Inspection, PipelineCtx, PipelineError, PipelineStage, Plan, Prepared,
    RecallEval, SearchEval, Verification, VerificationStatus, ALL_STAGES,
};
use crate::events::CheckStatus;

pub fn run(
    ctx: &PipelineCtx,
    insp: &Inspection,
    prep: &Prepared,
    plan: &Plan,
    built: &BuiltIndex,
    search: &SearchEval,
    recall: &RecallEval,
) -> Result<Verification, PipelineError> {
    let stage = PipelineStage::Verification;
    let _ = insp;

    let mut checks: Vec<super::CheckOutcome> = Vec::new();
    let mut any_fail = false;

    // GT-validity spot-check (P1, the reviewer's recommendation): re-derive
    // the exact top-10 for a SAMPLE of queries and compare vs the GT file.
    // A mismatch is a named refusal — it catches ANY GT/base mismatch class
    // (shipped-GT corruption, a frankenstein dataset, a stale derived GT)
    // structurally, before results can be published.
    if prep.query_path.is_some() && prep.gt_path.is_some() {
        match gt_spot_check(prep) {
            Ok(detail) => {
                checks.push(super::CheckOutcome {
                    name: "gt_validity_spot_check",
                    status: super::CheckStatus::Pass,
                    detail,
                });
            }
            Err(e) => {
                checks.push(super::CheckOutcome {
                    name: "gt_validity_spot_check",
                    status: super::CheckStatus::Fail,
                    detail: e.clone(),
                });
                // A GT that does not describe the measured pair can never
                // back a publishable result. Continue collecting checks so
                // independent provenance failures are reported as well.
                any_fail = true;
            }
        }
    }
    let mut any_warn = false;

    let mut push = |name: &'static str, status: CheckStatus, detail: String| {
        crate::events::emit(crate::events::Event::Check {
            name: name.into(),
            status,
            detail: Some(detail.clone()),
        });
        checks.push(super::CheckOutcome {
            name,
            status,
            detail,
        });
    };

    // 1. all_queries_processed ------------------------------------------------
    let no_errors = search.errors.is_empty();
    let (q_status, q_detail) = if no_errors && search.queries_processed > 0 {
        (
            CheckStatus::Pass,
            format!("{} queries processed, 0 failures", search.queries_processed),
        )
    } else if search.queries_processed == 0 {
        (CheckStatus::Fail, "no queries processed".into())
    } else {
        (
            CheckStatus::Fail,
            format!(
                "{} of {} queries failed in the measured pass",
                search.errors.len(),
                search.queries_processed
            ),
        )
    };
    if q_status == CheckStatus::Fail {
        any_fail = true;
    }
    push("all_queries_processed", q_status, q_detail);

    // 2. result_shapes ----------------------------------------------------------
    let shapes_ok = search.results.len() == search.queries_processed
        && search.results.iter().all(|r| r.len() <= search.k);
    if !shapes_ok {
        any_fail = true;
    }
    push(
        "result_shapes",
        if shapes_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        format!(
            "{} result rows for {} queries, rows ≤ k={}",
            search.results.len(),
            search.queries_processed,
            search.k
        ),
    );

    // 3. latency_samples ----------------------------------------------------------
    let lat_ok = search.lats_us.len() == search.queries_processed;
    if !lat_ok {
        any_fail = true;
    }
    push(
        "latency_samples",
        if lat_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        format!(
            "{} latency samples for {} queries",
            search.lats_us.len(),
            search.queries_processed
        ),
    );

    // 4. recall_calculation ---------------------------------------------------------
    if recall.measured {
        let vals = [
            recall.recall1,
            recall.recall10,
            recall.recall20,
            recall.recall50,
            recall.recall100,
        ];
        let in_range = vals.iter().all(|v| (0.0..=1.0).contains(v));
        if !in_range {
            any_fail = true;
        }
        push(
            "recall_calculation",
            if in_range {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            },
            format!("measured recalls ∈ [0,1]; {}", recall.methodology),
        );
    } else {
        any_warn = true;
        push(
            "recall_calculation",
            CheckStatus::Warn,
            format!("recall not measurable: {}", recall.methodology),
        );
    }

    // 5. config_recorded ---------------------------------------------------------------
    let cfg_ok = plan.executed.balanced_nprobe > 0 && serde_json::to_string(&plan.config).is_ok();
    if !cfg_ok {
        any_fail = true;
    }
    push(
        "config_recorded",
        if cfg_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        match &plan.override_note {
            Some(o) => format!(
                "executed point np{}/rr{} with overrides: {o}",
                plan.executed.balanced_nprobe, plan.executed.balanced_rerank
            ),
            None => format!(
                "executed point np{}/rr{} (no overrides)",
                plan.executed.balanced_nprobe, plan.executed.balanced_rerank
            ),
        },
    );

    // 6. dataset_fingerprint ------------------------------------------------------------
    // F-PX-2 closure (2026-11-18): this check no longer only confirms the
    // RECORDED hashes are present — it re-computes the base corpus
    // fingerprint NOW (the established fnv1a64 size+head1MB+tail1MB method,
    // one pass over at most ~2 MB) and FAILS when the file no longer matches
    // what stage 04 recorded. A mutation landing after construction's entry
    // check (e.g. mid-build) therefore cannot pass verification over
    // silently mutated data; the detail names the mismatch.
    let base_fp_now = crate::report::dataset_fingerprint(&prep.base_fp.path)
        .map(|(h64, _, m)| format!("{m}:{h64:016x}"));
    let base_still_matches = base_fp_now.as_deref() == Some(prep.base_fp.hash.as_str());
    let fp_ok = !prep.base_fp.hash.is_empty()
        && prep.base_fp.hash != "unavailable"
        && base_still_matches
        && prep
            .query_fp
            .as_ref()
            .map(|f| !f.hash.is_empty())
            .unwrap_or(true)
        && prep
            .gt_fp
            .as_ref()
            .map(|f| !f.hash.is_empty())
            .unwrap_or(true);
    if !fp_ok {
        any_fail = true;
    }
    push(
        "dataset_fingerprint",
        if fp_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        // The FULL hash string is shown (method included): truncating from
        // the head once rendered a size+head1MB+tail1MB fingerprint as
        // "fnv1a64(size" — readable as a size-only hash, which it is not.
        format!(
            "base {} ({} B, hash {}{}), query {}, gt {}",
            prep.base_fp.path.display(),
            prep.base_fp.size_bytes,
            prep.base_fp.hash,
            if base_still_matches {
                ", re-verified at stage 09".to_string()
            } else {
                format!(
                    ", CORPUS MUTATED SINCE STAGE 04: re-read {}",
                    base_fp_now.unwrap_or_else(|| "unavailable".into())
                )
            },
            prep.query_fp
                .as_ref()
                .map(|f| f.path.display().to_string())
                .unwrap_or_else(|| "none".into()),
            prep.gt_fp
                .as_ref()
                .map(|f| f.path.display().to_string())
                .unwrap_or_else(|| "none".into()),
        ),
    );

    // 7. index_artifact_integrity ----------------------------------------------------------
    let art_exists = built.artifact_path.is_file();
    let art_bytes = std::fs::metadata(&built.artifact_path)
        .map(|m| m.len())
        .unwrap_or(0);
    let art_hash_now = if art_exists {
        // dataset_fingerprint returns (hash, size, method); format the hash
        // the same way stage 04 records it.
        crate::report::dataset_fingerprint(&built.artifact_path)
            .map(|(h64, _, m)| format!("{m}:{h64:016x}"))
    } else {
        None
    };
    let art_ok = art_exists
        && art_bytes > 0
        && art_hash_now.as_deref() == Some(built.artifact_hash.as_str());
    if !art_ok {
        any_fail = true;
    }
    push(
        "index_artifact_integrity",
        if art_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        format!(
            "{} ({} B, {}), provenance: {}",
            built.artifact_path.display(),
            built.artifact_bytes,
            built.artifact_hash,
            built.provenance,
        ),
    );

    // 8. stage_completion ---------------------------------------------------------------------
    let log = ctx.stage_log();
    let prior: Vec<_> = ALL_STAGES
        .iter()
        .filter(|s| s.ordinal() < stage.ordinal())
        .collect();
    let incomplete: Vec<&str> = prior
        .iter()
        .filter(|s| match log.iter().find(|r| r.stage == s.id()) {
            Some(r) => r.status != crate::events::StageStatus::Complete,
            None => true, // a prior stage that never ran is incomplete
        })
        .map(|s| s.id())
        .collect();
    if !incomplete.is_empty() {
        any_fail = true;
    }
    push(
        "stage_completion",
        if incomplete.is_empty() {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        if incomplete.is_empty() {
            format!("all {} prior stages complete", prior.len())
        } else {
            format!("incomplete stages: {}", incomplete.join(", "))
        },
    );

    // 9. not_cancelled ---------------------------------------------------------------------------
    if ctx.cancelled() {
        any_fail = true;
        push(
            "not_cancelled",
            CheckStatus::Fail,
            "a cancellation was requested during the run".into(),
        );
    } else {
        push(
            "not_cancelled",
            CheckStatus::Pass,
            "no cancellation was requested".into(),
        );
    }

    // Reused indexes can never claim a fresh-build verification.
    if built.provenance == "reused" {
        any_warn = true;
        push(
            "fresh_build",
            CheckStatus::Warn,
            "index was REUSED (L2_BENCH_REUSE_INDEX=1): build duration is not measured \
             in this run and the artifact predates it"
                .into(),
        );
    }

    let status = if any_fail {
        VerificationStatus::Failed
    } else if any_warn {
        VerificationStatus::Partial
    } else {
        VerificationStatus::FullyVerified
    };

    // A FAILED verification is an OUTPUT, not a stage crash: the results are
    // still written (stage 10) and labeled unverified — never silently
    // promoted, never silently dropped.
    if status == VerificationStatus::Failed {
        let failed: Vec<&str> = checks
            .iter()
            .filter(|c| c.status == CheckStatus::Fail)
            .map(|c| c.name)
            .collect();
        ctx.warn(format!(
            "verification FAILED: {} — results will be written with status 'failed' \
             and must not be published as verified",
            failed.join(", ")
        ));
    }

    let _ = ErrorKind::VerificationFailed; // reserved for stage-internal crashes
    Ok(Verification { status, checks })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::super::FileFingerprint;
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    fn fixtures(
        g: &TempDir,
    ) -> (
        PipelineCtx,
        Prepared,
        Plan,
        BuiltIndex,
        SearchEval,
        RecallEval,
    ) {
        let ctx = make_ctx(PipelineConfig::default(), &g.dir.join("run"));
        std::fs::create_dir_all(ctx.run_dir.join("artifacts")).unwrap();
        let art = ctx.run_dir.join("artifacts").join("x.index");
        std::fs::write(&art, b"PROXICORD-TEST-ARTIFACT").unwrap();
        let (h64, _sz, method) = crate::report::dataset_fingerprint(&art).unwrap();
        let hash = format!("{method}:{h64:016x}");
        // The base fingerprint must be REAL: check 6 (dataset_fingerprint)
        // re-verifies the base corpus file at stage 09 (F-PX-2 closure), so a
        // stub path/hash would fail the healthy-run fixture honestly.
        let base_path = g.dir.join("b");
        std::fs::write(&base_path, b"PROXICORD-TEST-BASE").unwrap();
        let (bh64, _bsz, bmethod) = crate::report::dataset_fingerprint(&base_path).unwrap();
        let base_fp = FileFingerprint {
            path: base_path.clone(),
            size_bytes: b"PROXICORD-TEST-BASE".len() as u64,
            hash: format!("{bmethod}:{bh64:016x}"),
        };
        let prep = Prepared {
            base_path,
            query_path: None,
            gt_path: None,
            base_fp,
            query_fp: None,
            gt_fp: None,
            converted: false,
            notes: vec![],
        };
        let plan = Plan {
            recommended: crate::engines::benchmark::resolve_operating_point("x", 10, 8, 1000.0),
            executed: crate::engines::benchmark::resolve_operating_point("x", 10, 8, 1000.0),
            official: None,
            config: crate::engines::config::L2Config::default(),
            workers: 2,
            available_ram_mb: 1000.0,
            backend: "cpu".into(),
            backend_reason: "test".into(),
            machine: serde_json::json!({}),
            override_note: None,
            build_mode: "auto-scaled",
        };
        let built = BuiltIndex {
            index: {
                // A tiny real index so the struct is honest.
                let mut v = Vec::new();
                for i in 0..64usize {
                    for j in 0..8usize {
                        v.push(((i + j) % 13) as f32);
                    }
                }
                crate::engines::index::IvfIndex::build(
                    &v,
                    8,
                    &crate::engines::config::L2Config::default(),
                    crate::engines::config::RerankPrecision::Auto,
                )
                .unwrap()
            },
            build_ms: 1.0,
            artifact_path: art,
            artifact_bytes: 22,
            artifact_hash: hash,
            provenance: "fresh",
            kmeans_iters: 6,
            opq_ms: 0.0,
            quant_mse: 0.0,
        };
        let search = SearchEval {
            protocol: crate::pipeline::benchmark::Protocol::Sustained,
            passes: Vec::new(),
            p50_us: 0,
            p95_us: 0,
            p99_us: 0,
            qps: 10.0,
            min_us: 50,
            max_us: 50,
            distance_kernel_us: 0.0,
            routing_us: 0.0,
            rerank_us: 0.0,
            visited_mean: 0.0,
            lats_us: vec![50; 8],
            results: (0..8)
                .map(|i| {
                    vec![
                        crate::core::types::Candidate {
                            id: i as u32,
                            distance: 0.1,
                        },
                        crate::core::types::Candidate {
                            id: (i + 1) as u32,
                            distance: 0.2,
                        },
                    ]
                })
                .collect(),
            fallbacks: 0,
            scored_sum: 8,
            rss_mb: 10.0,
            wall_sec: 0.8,
            queries_processed: 8,
            errors: vec![],
            k: 100,
            meta: crate::engines::benchmark::PassMeta::from_allocation(
                &crate::engines::benchmark::WorkerAllocation {
                    workers_requested: 2,
                    pinning_requested: false,
                    pinning_applied: false,
                    affinity_mask: 0,
                    affinity_cores: 0,
                    pool_capacity: 2,
                    workers_created: 2,
                    clamp_reason: None,
                },
                0,
            ),
        };
        let recall = RecallEval::not_measured("test: no gt");
        (ctx, prep, plan, built, search, recall)
    }

    #[test]
    fn verification_of_a_healthy_but_gtless_run_is_partial() {
        let g = TempDir::new("px_stage09");
        // Stages 01..08 must be complete in the log for stage_completion.
        let (ctx, prep, plan, built, search, recall) = fixtures(&g);
        for s in ALL_STAGES.iter().filter(|s| s.ordinal() < 9) {
            ctx.record_stage_test(s, crate::events::StageStatus::Complete);
        }
        // No GT → recall check warns → Partial (never FullyVerified).
        let v = run(
            &ctx,
            &InspectionStub::stub(),
            &prep,
            &plan,
            &built,
            &search,
            &recall,
        )
        .unwrap();
        assert_eq!(v.status, VerificationStatus::Partial);
    }

    #[test]
    fn failed_query_blocks_fully_verified() {
        let g = TempDir::new("px_stage09_fail");
        let (ctx, prep, plan, built, mut search, recall) = fixtures(&g);
        for s in ALL_STAGES.iter().filter(|s| s.ordinal() < 9) {
            ctx.record_stage_test(s, crate::events::StageStatus::Complete);
        }
        search.errors = vec![(3, "boom".into())];
        let v = run(
            &ctx,
            &InspectionStub::stub(),
            &prep,
            &plan,
            &built,
            &search,
            &recall,
        )
        .unwrap();
        assert_eq!(v.status, VerificationStatus::Failed);
        assert!(v
            .checks
            .iter()
            .any(|c| c.name == "all_queries_processed" && c.status == CheckStatus::Fail));
        // The failed-verification warning rode through.
        assert!(ctx
            .warnings()
            .iter()
            .any(|w| w.contains("verification FAILED")));
    }

    #[test]
    fn tampered_artifact_fails_integrity() {
        let g = TempDir::new("px_stage09_tamper");
        let (ctx, prep, plan, mut built, search, recall) = fixtures(&g);
        for s in ALL_STAGES.iter().filter(|s| s.ordinal() < 9) {
            ctx.record_stage_test(s, crate::events::StageStatus::Complete);
        }
        // Rewrite the artifact after the recorded hash: integrity must fail.
        std::fs::write(&built.artifact_path, b"TAMPERED-CONTENT").unwrap();
        let v = run(
            &ctx,
            &InspectionStub::stub(),
            &prep,
            &plan,
            &built,
            &search,
            &recall,
        )
        .unwrap();
        assert_eq!(v.status, VerificationStatus::Failed);
        assert!(v
            .checks
            .iter()
            .any(|c| c.name == "index_artifact_integrity" && c.status == CheckStatus::Fail));
        let _ = &mut built;
    }

    #[test]
    fn incomplete_stage_log_blocks_fully_verified() {
        let g = TempDir::new("px_stage09_skip");
        let (ctx, prep, plan, built, search, recall) = fixtures(&g);
        // Stages 02..08 complete but stage 01 never recorded: incomplete.
        for s in ALL_STAGES
            .iter()
            .filter(|s| s.ordinal() >= 2 && s.ordinal() < 9)
        {
            ctx.record_stage_test(s, crate::events::StageStatus::Complete);
        }
        let v = run(
            &ctx,
            &InspectionStub::stub(),
            &prep,
            &plan,
            &built,
            &search,
            &recall,
        )
        .unwrap();
        assert_eq!(v.status, VerificationStatus::Failed);
        assert!(v
            .checks
            .iter()
            .any(|c| c.name == "stage_completion" && c.status == CheckStatus::Fail));
    }

    /// The spot-check structurally refuses a GT/base mismatch class: a tiny
    /// exact fixture passes, a corrupted GT row fails with the named refusal,
    /// and a dim-mismatched pair is caught before any base scan.
    #[test]
    fn gt_spot_check_accepts_true_gt_and_refuses_corruption() {
        fn write_fvecs(path: &std::path::Path, rows: &[Vec<f32>]) {
            let mut out = Vec::new();
            for r in rows {
                out.extend_from_slice(&(r.len() as i32).to_le_bytes());
                for v in r {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(path, &out).unwrap();
        }
        fn write_ivecs(path: &std::path::Path, rows: &[Vec<i32>]) {
            let mut out = Vec::new();
            for r in rows {
                out.extend_from_slice(&(r.len() as i32).to_le_bytes());
                for v in r {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(path, &out).unwrap();
        }
        // 20 super-distinct base rows; 10 queries each nearest to its own row.
        let _dim = 4usize;
        let base: Vec<Vec<f32>> = (0..20)
            .map(|i| vec![1000.0 + i as f32, 0.0, 0.0, 0.0])
            .collect();
        let queries: Vec<Vec<f32>> = (0..10)
            .map(|j| vec![1000.0 + j as f32 + 0.5, 0.0, 0.0, 0.0])
            .collect();
        let sq =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let true_gt: Vec<Vec<i32>> = queries
            .iter()
            .map(|q| {
                let mut ids: Vec<(f32, i32)> = base
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (sq(q, b), i as i32))
                    .collect();
                ids.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                ids.into_iter().take(20).map(|(_, i)| i).collect()
            })
            .collect();

        let g = TempDir::new("px_stage09_gtspot");
        let base_path = g.dir.join("base.fvecs");
        let query_path = g.dir.join("query.fvecs");
        let gt_path = g.dir.join("gt.ivecs");
        write_fvecs(&base_path, &base);
        write_fvecs(&query_path, &queries);
        write_ivecs(&gt_path, &true_gt);
        let fp = |p: &std::path::Path| super::super::FileFingerprint {
            path: p.to_path_buf(),
            size_bytes: std::fs::metadata(p).unwrap().len(),
            hash: "test".into(),
        };
        let prep = Prepared {
            base_path: base_path.clone(),
            query_path: Some(query_path.clone()),
            gt_path: Some(gt_path.clone()),
            base_fp: fp(&base_path),
            query_fp: Some(fp(&query_path)),
            gt_fp: Some(fp(&gt_path)),
            converted: false,
            notes: vec![],
        };

        // (a) the true GT passes.
        let ok = super::gt_spot_check(&prep).unwrap();
        assert!(ok.contains("matches the GT file"), "{ok}");

        // (b) one corrupted GT row is a named refusal.
        let mut corrupt = true_gt.clone();
        corrupt[2] = vec![99; 20];
        write_ivecs(&gt_path, &corrupt);
        let err = super::gt_spot_check(&prep).unwrap_err();
        assert!(err.contains("GT spot-check FAILED"), "{err}");
        assert!(err.contains("does not describe"), "{err}");

        // (c) a dim-mismatched pair (frankenstein dataset) — caught before
        // any base scan.
        let bad_base = g.dir.join("base_bad.fvecs");
        let rows8: Vec<Vec<f32>> = base
            .iter()
            .map(|r| [r.as_slice(), &[1.0, 2.0, 3.0, 4.0]].concat())
            .collect();
        write_fvecs(&bad_base, &rows8);
        let prep8 = Prepared {
            base_path: bad_base,
            query_path: Some(query_path),
            gt_path: Some(gt_path),
            base_fp: fp(&g.dir.join("base_bad.fvecs")),
            query_fp: None,
            gt_fp: None,
            converted: false,
            notes: vec![],
        };
        let err8 = super::gt_spot_check(&prep8).unwrap_err();
        assert!(err8.contains("frankenstein"), "{err8}");
    }

    /// A minimal Inspection (verification reads none of it today).
    struct InspectionStub;
    impl InspectionStub {
        fn stub() -> Inspection {
            Inspection {
                base: super::super::event::RoleReport {
                    file: "base.fvecs".into(),
                    role: "base".into(),
                    format: "fvecs (float32)".into(),
                    dim: Some(8),
                    records: Some(64),
                    ambiguous: false,
                    note: None,
                },
                query: None,
                gt: None,
                aux: vec![],
                dim: Some(8),
                base_n: Some(64),
                query_n: None,
                gt_topk: None,
                element_type: "fvecs (float32)".into(),
                derived: None,
            }
        }
    }
}

/// The GT-validity spot check: 5 sampled queries, exact top-10 by streaming
/// squared-L2 over the ACTUAL indexed base, compared (as id sets) against the
/// GT file's rows. Bounded memory (row-at-a-time streaming); a mismatch is a
/// named refusal.
fn gt_spot_check(prep: &Prepared) -> Result<String, String> {
    use super::derive::{sq_l2, Near};
    use std::collections::BinaryHeap;
    use std::io::{Read, Seek};
    const SAMPLE: usize = 5;
    const K: usize = 10;

    let read_dim = |path: &std::path::Path| -> Result<usize, String> {
        let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut b = [0u8; 4];
        f.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(i32::from_le_bytes(b) as usize)
    };
    let qdim = read_dim(prep.query_path.as_ref().unwrap())?;
    let bdim = read_dim(&prep.base_path)?;
    if qdim != bdim {
        return Err(format!(
            "GT spot-check: query dim {qdim} != base dim {bdim} — the GT cannot describe \
             this base (frankenstein dataset)"
        ));
    }

    // The sampled query ids: evenly spaced across the workload.
    let qcount = {
        let meta =
            std::fs::metadata(prep.query_path.as_ref().unwrap()).map_err(|e| e.to_string())?;
        let rec_len = (4 + qdim * 4) as u64;
        (meta.len() / rec_len) as usize
    };
    if qcount == 0 {
        return Err("GT spot-check: the workload has no queries".into());
    }
    let sample_count = qcount.min(SAMPLE);
    let sample_ids: Vec<usize> = (0..sample_count)
        .map(|i| (i * qcount) / sample_count)
        .collect();

    // The GT rows for the sampled ids (the ivecs stream: skip-to-read).
    let gt_path = prep.gt_path.as_ref().unwrap();
    let gt_dim = read_dim(gt_path)?;
    if gt_dim == 0 {
        return Err("GT spot-check: GT rows contain no neighbor ids".into());
    }
    let k = gt_dim.min(K);
    let gt_len = {
        let meta = std::fs::metadata(gt_path).map_err(|e| e.to_string())?;
        let rec_len = (4 + gt_dim * 4) as u64;
        (meta.len() / rec_len) as usize
    };
    if gt_len < qcount {
        return Err(format!(
            "GT spot-check: the GT has {gt_len} rows but the workload has {qcount} queries — \
             the GT cannot describe this workload"
        ));
    }
    let mut gt_file = std::fs::File::open(gt_path).map_err(|e| e.to_string())?;
    let mut expected: Vec<Vec<i32>> = Vec::with_capacity(SAMPLE);
    for &qi in &sample_ids {
        let offset = (qi as u64) * (4 + gt_dim as u64 * 4);
        gt_file
            .seek(std::io::SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        let mut hdr = [0u8; 4];
        gt_file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let d = i32::from_le_bytes(hdr) as usize;
        if d != gt_dim {
            return Err(format!("GT spot-check: GT row {qi} dim {d} != {gt_dim}"));
        }
        let mut buf = vec![0u8; d * 4];
        gt_file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        expected.push(
            buf.chunks_exact(4)
                .take(k)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
    }

    // The sampled query vectors.
    let mut q_file =
        std::fs::File::open(prep.query_path.as_ref().unwrap()).map_err(|e| e.to_string())?;
    let mut sampled: Vec<Vec<f32>> = Vec::with_capacity(sample_count);
    for &qi in &sample_ids {
        let offset = (qi as u64) * (4 + qdim as u64 * 4);
        q_file
            .seek(std::io::SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        let mut hdr = [0u8; 4];
        q_file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let d = i32::from_le_bytes(hdr) as usize;
        if d != qdim {
            return Err(format!("GT spot-check: query row {qi} dim {d} != {qdim}"));
        }
        let mut buf = vec![0u8; d * 4];
        q_file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        sampled.push(
            buf.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
    }

    // Stream the base: exact squared-L2 top-K per sampled query (bounded
    // max-heap per query, one pass over the rows).
    let mut heaps: Vec<BinaryHeap<Near>> = (0..sample_count)
        .map(|_| BinaryHeap::with_capacity(k + 1))
        .collect();
    let mut b_file = std::fs::File::open(&prep.base_path).map_err(|e| e.to_string())?;
    let mut row_bytes = vec![0u8; 4 + bdim * 4];
    let mut id: u64 = 0;
    loop {
        match b_file.read_exact(&mut row_bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("GT spot-check: base read: {e}")),
        }
        let d =
            i32::from_le_bytes([row_bytes[0], row_bytes[1], row_bytes[2], row_bytes[3]]) as usize;
        if d != bdim {
            return Err(format!("GT spot-check: base row {id} dim {d} != {bdim}"));
        }
        let vec_f: Vec<f32> = row_bytes[4..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (si, q) in sampled.iter().enumerate() {
            let dist = sq_l2(q, &vec_f);
            let heap = &mut heaps[si];
            if heap.len() < k {
                heap.push(Near {
                    dist,
                    id: id as u32,
                });
            } else if let Some(worst) = heap.peek() {
                if dist < worst.dist {
                    heap.pop();
                    heap.push(Near {
                        dist,
                        id: id as u32,
                    });
                }
            }
        }
        id += 1;
    }
    if (id as usize) < bdim.min(1) {
        return Err("GT spot-check: the base file ended early (truncated)".into());
    }

    // Compare: id SETS (distance ties may reorder within the top-k).
    for (si, heap) in heaps.iter().enumerate() {
        let mut got: Vec<i32> = heap
            .clone()
            .into_sorted_vec()
            .iter()
            .map(|n| n.id as i32)
            .collect();
        got.sort_unstable();
        let mut want = expected[si].clone();
        want.sort_unstable();
        if got != want {
            return Err(format!(
                "GT spot-check FAILED for sampled query {} (workload row {}): the exact top-{k} \
                 over the indexed base does not match the GT row — the GT does not describe \
                 this base/workload pair (got {:?}, want {:?})",
                si + 1,
                sample_ids[si],
                &got[..3.min(got.len())],
                &want[..3.min(want.len())]
            ));
        }
    }
    Ok(format!(
        "GT validity spot-check: exact top-{k} re-derived for {sample_count} sampled queries matches \
         the GT file (ids compared as sets; base {} rows)",
        id
    ))
}
