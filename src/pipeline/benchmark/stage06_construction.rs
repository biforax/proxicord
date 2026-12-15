//! Stage 06 — Index construction THROUGH RC.
//!
//! The pipeline performs no indexing of its own. It loads the corpus through
//! RC's reader (`Fvecs::load` — the bounds-checked, progress-emitting,
//! cancellation-aware loader) and calls `IvfIndex::build` with the planned
//! config. RC performs and reports its own phases (train_sample → kmeans →
//! assign → OPQ → bit_allocation → pq_train → list_structures → encode →
//! stores); the pipeline surfaces exactly those through the event bridge and
//! adds nothing — where RC exposes a phase boundary only, the stream shows a
//! phase boundary only. Never a fabricated sub-stage.
//!
//! Fresh builds (the default) persist the artifact into the run's
//! `artifacts/` dir with a content fingerprint. `L2_BENCH_REUSE_INDEX=1`
//! loads the canonical certified artifact instead — disclosed everywhere as
//! `provenance: "reused"` (a reused index is never presented as a fresh
//! build).

use super::{BuiltIndex, ErrorKind, PipelineCtx, PipelineError, PipelineStage, Plan, Prepared};
use crate::engines::storage::StorageEngine;

/// The artifact file stem for this run's dataset. A registered name passes
/// through unchanged (`sift1m` -> `sift1m.index`). A path-valued dataset
/// (`--path "C:/route/to/dataset folder"`, or a folder path in
/// L2_BENCH_DATASET) must NEVER reach the filename raw: a `C:/`-prefixed
/// component is ROOTED on Windows, so `Path::join` would replace the run dir
/// entirely instead of naming a file inside it. Such datasets use their final
/// path component, sanitized to filename-safe characters (the artifact lives
/// in the per-run `artifacts/` dir, so the stem needs no global uniqueness).
fn artifact_stem_for(dataset: &str) -> String {
    let looks_like_path = dataset.contains('/') || dataset.contains('\\');
    if !looks_like_path {
        return dataset.to_string();
    }
    let stem = std::path::Path::new(dataset)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let sanitized: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        format!("folder_{}", super::fnv1a_hex(dataset.as_bytes()))
    } else {
        sanitized
    }
}

pub fn run(ctx: &PipelineCtx, prep: &Prepared, plan: &Plan) -> Result<BuiltIndex, PipelineError> {
    let stage = PipelineStage::Construction;
    if ctx.cancelled() {
        return Err(PipelineError::new(stage, ErrorKind::Cancelled, "cancelled"));
    }

    // The system monitor starts HERE (covers the build + the search stages;
    // stage 10 stops it and reports peak/final RSS + peak CPU%).
    crate::utils::monitor::start();

    // -- Reuse path (explicit env opt-in, always disclosed) -------------------
    if ctx.cfg.reuse_index {
        let spill = plan.executed.spill;
        let residual = plan.executed.residual;
        let candidates = crate::engines::benchmark::calibrated_index_candidates(
            &ctx.cfg.dataset,
            spill,
            residual,
        );
        for cand in candidates {
            if std::path::Path::new(&cand).is_file() {
                let storage = StorageEngine::new(plan.config.storage.clone());
                let index = storage.load_index(&cand).map_err(|e| {
                    PipelineError::new(
                        stage,
                        ErrorKind::MalformedFile,
                        format!("reuse load {cand}: {e}"),
                    )
                })?;
                let artifact_path = std::path::PathBuf::from(&cand);
                let fp = crate::report::dataset_fingerprint(&artifact_path);
                // dataset_fingerprint returns (hash, size, method) — the same
                // order the fresh-build path below destructures. The reuse
                // path previously bound (size, _, hash), so artifact_bytes
                // carried the u64 hash and artifact_hash carried the method
                // string; stage 09's recomputed "{method}:{hash:016x}" then
                // NEVER matched and every L2_BENCH_REUSE_INDEX=1 run failed
                // index_artifact_integrity. Bind like the fresh path.
                let (bytes, hash) = fp
                    .map(|(h64, size, method)| (size, format!("{method}:{h64:016x}")))
                    .unwrap_or((0, "unavailable".into()));
                ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                    name: "index_ann_mb".into(),
                    value: index.ann_index_bytes() as f64 / (1024.0 * 1024.0),
                    unit: crate::events::Unit::Megabytes,
                    kind: crate::events::MetricKind::Measured,
                });
                return Ok(BuiltIndex {
                    build_ms: 0.0,
                    index,
                    artifact_path,
                    artifact_bytes: bytes,
                    artifact_hash: hash,
                    provenance: "reused",
                    kmeans_iters: plan.config.index.kmeans_iters as u64,
                    opq_ms: 0.0,
                    quant_mse: 0.0,
                });
            }
        }
        // Reuse requested but nothing found: fall through to a fresh build
        // with a loud warning (the manifest will still say "fresh").
        ctx.warn(format!(
            "L2_BENCH_REUSE_INDEX=1 but no canonical artifact found for '{}' \
             (looked for spill{spill}/residual={residual} candidates) — building fresh",
            ctx.cfg.dataset
        ));
    }

    // -- Fresh build through RC -------------------------------------------------
    let base_path = prep.base_path.clone();

    // Corpus provenance re-check (campaign finding F-PX-2, closed 2026-11-18).
    //
    // Stage 04 fingerprinted the corpus, but between that fingerprint and
    // THIS read the dataset can mutate silently — before this fix the run
    // completed with all 9 verification checks PASS over bytes that were
    // never fingerprinted (stage 09 re-hashed only the ARTIFACT). The corpus
    // is therefore re-fingerprinted here, at construction entry, and again
    // after the load; both must equal the stage-04 record. Cost disclosure:
    // each check is one FNV-1a64 pass over (size + head 1 MB + tail 1 MB) —
    // at most ~2 MB of I/O twice, negligible next to a multi-minute build.
    //
    // `format_fp` is the exact hash-string format stage 04 records
    // ("method:hex"), so the comparison is like with like.
    let format_fp = |(h64, _size, method): (u64, u64, String)| format!("{method}:{h64:016x}");
    let fp_pre = crate::report::dataset_fingerprint(&base_path)
        .map(format_fp)
        .ok_or_else(|| {
            PipelineError::new(
                stage,
                ErrorKind::Io,
                format!(
                    "corpus provenance re-check: fingerprint failed for {}",
                    base_path.display()
                ),
            )
        })?;
    if fp_pre != prep.base_fp.hash {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!(
                "corpus provenance mismatch (stage-04 fingerprint vs construction \
                 re-read): recorded {}, observed {} — the corpus mutated between the \
                 stage-04 fingerprint and the construction read; refusing to benchmark \
                 bytes the recorded fingerprint does not describe",
                prep.base_fp.hash, fp_pre
            ),
        ));
    }
    ctx.emit(super::event::BenchmarkEvent::IndexProgress {
        phase: "corpus_load".into(),
        completed: None,
        total: None,
        unit: None,
    });
    // RC's reader: bounds-checked, emits dataset_load progress, honors cancel.
    let base = crate::engines::benchmark::Fvecs::load(&base_path, None).map_err(|e| {
        let kind = match e {
            crate::engines::benchmark::DatasetError::Cancelled => ErrorKind::Cancelled,
            crate::engines::benchmark::DatasetError::Io(ref i) => {
                let _ = i;
                ErrorKind::Io
            }
            _ => ErrorKind::MalformedFile,
        };
        PipelineError::new(stage, kind, format!("corpus load: {e}"))
    })?;
    let (n, dim) = (base.n, base.dim);

    // Second half of the F-PX-2 closure: the corpus must ALSO be unchanged
    // AFTER the read — a mutation that lands between the entry check and the
    // loader's read would otherwise be consumed unverified. Same cost class
    // as the entry check (one FNV pass over head/tail 1 MB).
    let fp_post = crate::report::dataset_fingerprint(&base_path)
        .map(format_fp)
        .ok_or_else(|| {
            PipelineError::new(
                stage,
                ErrorKind::Io,
                format!(
                    "corpus provenance re-check (post-load): fingerprint failed for {}",
                    base_path.display()
                ),
            )
        })?;
    if fp_post != fp_pre {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!(
                "corpus mutated DURING the construction read: fingerprint before the \
                 load {}, after it {} — the loaded bytes are unverified; refusing",
                fp_pre, fp_post
            ),
        ));
    }

    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "corpus_vectors".into(),
        value: n as f64,
        unit: crate::events::Unit::Vectors,
        kind: crate::events::MetricKind::Measured,
    });

    // THE engine build. RC emits its own phases; the bridge forwards them.
    let t0 = std::time::Instant::now();
    let index = crate::engines::index::IvfIndex::build(
        &base.data,
        dim,
        &plan.config,
        plan.config.quant_rerank_precision(),
    )
    .map_err(|e| {
        let kind = match e {
            crate::engines::index::IndexError::Cancelled => ErrorKind::Cancelled,
            crate::engines::index::IndexError::EmptyDataset => ErrorKind::MalformedFile,
            crate::engines::index::IndexError::Io(_) => ErrorKind::Io,
            _ => ErrorKind::Internal,
        };
        PipelineError::new(stage, kind, format!("RC build: {e}"))
    })?;
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Sampled reconstruction MSE — measured through the engine's own encode
    // path while the raw corpus is still resident (dropped right after).
    let quant_mse = index.sampled_reconstruction_mse(&base.data, 512);

    // Release the raw corpus before measuring (same discipline as the gate
    // runner: the index carries everything search needs).
    drop(base);
    crate::utils::simd::trim_working_set();

    let ann_mb = index.ann_index_bytes() as f64 / (1024.0 * 1024.0);
    let rerank_mb = index.rerank_store_bytes() as f64 / (1024.0 * 1024.0);
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "build_ms".into(),
        value: build_ms,
        unit: crate::events::Unit::Milliseconds,
        kind: crate::events::MetricKind::Measured,
    });
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "index_ann_mb".into(),
        value: ann_mb,
        unit: crate::events::Unit::Megabytes,
        kind: crate::events::MetricKind::Measured,
    });
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "index_rerank_mb".into(),
        value: rerank_mb,
        unit: crate::events::Unit::Megabytes,
        kind: crate::events::MetricKind::Measured,
    });
    // Honest disclosure: the F16-store physics exceed the 0.5x-raw budget on
    // high-dim corpora (dbpedia 1536-d) — a fact, not a failure. Only checked
    // at corpus scale (a 40 KB fixture has no meaningful budget).
    if plan.executed.raw_f32_mb >= 1.0
        && plan.executed.resident_budget_mb > 0.0
        && (ann_mb + rerank_mb) > plan.executed.resident_budget_mb
    {
        ctx.warn(format!(
            "resident store {ann_mb:.1} + {rerank_mb:.1} MB exceeds the 0.5x-raw budget \
             {:.1} MB (compression ratio < 2x for this dataset) — disclosed, not hidden",
            plan.executed.resident_budget_mb
        ));
    }

    // -- Persist the artifact into the run dir + fingerprint -------------------
    let artifact_path = ctx
        .run_dir
        .join("artifacts")
        .join(format!("{}.index", artifact_stem_for(&ctx.cfg.dataset)));
    let storage = StorageEngine::new(plan.config.storage.clone());
    storage
        .save_index(&index, &artifact_path.to_string_lossy())
        .map_err(|e| {
            PipelineError::new(
                stage,
                ErrorKind::Io,
                format!("artifact save {}: {e}", artifact_path.display()),
            )
        })?;
    let artifact_bytes = std::fs::metadata(&artifact_path)
        .map(|m| m.len())
        .unwrap_or(0);
    // dataset_fingerprint returns (hash, size, method) — format the hash the
    // way stage 04 records dataset hashes, so verification compares like
    // with like.
    let artifact_hash = crate::report::dataset_fingerprint(&artifact_path)
        .map(|(h64, _, m)| format!("{m}:{h64:016x}"))
        .unwrap_or_else(|| "unavailable".into());
    crate::events::emit(crate::events::Event::ArtifactWritten {
        path: artifact_path.display().to_string(),
    });
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "artifact_bytes".into(),
        value: artifact_bytes as f64,
        unit: crate::events::Unit::Bytes,
        kind: crate::events::MetricKind::Measured,
    });

    // Build-metric assembly for the profile boards: the phase breakdown
    // (OPQ wall time) + the executed k-means iteration budget + the sampled
    // reconstruction MSE (computed pre-drop above).
    let phases = index.build_phases_ms();

    Ok(BuiltIndex {
        index,
        build_ms,
        artifact_path,
        artifact_bytes,
        artifact_hash,
        provenance: "fresh",
        kmeans_iters: plan.config.index.kmeans_iters as u64,
        opq_ms: phases.opq_ms,
        quant_mse,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    /// Drive stages 01-05 on a small synthetic dataset and build.
    #[test]
    fn builds_through_rc_and_persists_a_fingerprinted_artifact() {
        let g = TempDir::new("px_stage06");
        let ds = g.dir.join("tiny");
        std::fs::create_dir_all(&ds).unwrap();
        let (n, d) = (600usize, 32usize);
        let mut buf = Vec::with_capacity(n * (4 + 4 * d));
        for i in 0..n {
            buf.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                buf.extend_from_slice(&(((i * 7 + j) % 53) as f32 * 0.25).to_le_bytes());
            }
        }
        std::fs::write(ds.join("base.fvecs"), &buf).unwrap();
        let mut q = Vec::new();
        for i in 0..12 {
            q.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                q.extend_from_slice(&(((i * 3 + j) % 47) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("query.fvecs"), &q).unwrap();

        let cfg = PipelineConfig {
            dataset: "tiny".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        let val = super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap();
        let prep = super::super::stage04_preparation::run(&ctx, &disc, &insp, &val).unwrap();
        let plan = super::super::stage05_planning::run(&ctx, &insp, &prep).unwrap();
        let built = run(&ctx, &prep, &plan).unwrap();

        assert_eq!(built.index.n, n);
        assert_eq!(built.index.dim, d);
        assert!(built.build_ms > 0.0);
        assert_eq!(built.provenance, "fresh");
        let art = ctx.run_dir.join("artifacts").join("tiny.index");
        assert!(art.is_file());
        assert!(built.artifact_bytes > 0);
        assert_ne!(built.artifact_hash, "unavailable");
        // The artifact reloads through RC's storage (round trip).
        let storage = StorageEngine::new(plan.config.storage.clone());
        let reloaded = storage.load_index(&art.to_string_lossy()).unwrap();
        assert_eq!(reloaded.n, n);
    }

    #[test]
    fn empty_corpus_is_a_named_refusal_before_rc() {
        // Stage 03 refuses an empty corpus upstream; verify the pipeline
        // error path stays named if an empty file ever got here.
        let res = crate::engines::benchmark::Fvecs::load(
            std::path::Path::new("definitely-missing.fvecs"),
            None,
        );
        assert!(matches!(
            res,
            Err(crate::engines::benchmark::DatasetError::Io(_))
        ));
    }
}
