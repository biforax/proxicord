//! The verified load path (P3) — the 12 checks between a calibration header
//! on disk and an `Index<Verified>` in memory.
//!
//! # The law this implements
//!
//! A calibration is a CLAIM made on one machine at one moment. The load path
//! re-derives every part of that claim it can, on THIS machine, at load
//! time — and refuses the moment any part fails, naming the check. A loaded
//! index reaches `Index<Verified>` (the only queryable state) only through
//! all 12.
//!
//! # The 12 checks
//!
//! | # | check | refuses |
//! |---|---|---|
//! | 1 | `magic` | not a PRXCAL02 sidecar (framing, truncation, missing sidecar) |
//! | 2 | `schema` | header schema != 2 (past/future format) |
//! | 3 | `semver` | engine major.minor != header's (contract drift) |
//! | 4 | `header_hash` | canonical SHA-256 mismatch (tampered header) |
//! | 5 | `hmac` | key configured but the seal missing/mismatched (forgery); non-strict fallback when no key (see src/header.rs) |
//! | 6 | `index_hash` | SHA-256 of the loaded index bytes mismatch (wrong/edited artifact) |
//! | 7 | `shape` | loaded n/dim != header's (artifact/calibration mismatch) |
//! | 8 | `geometry` | the BUILT facts read off the loaded index (nlist, subdim, spill, residual, opq, rerank precision) != the header fingerprint (silent geometry swap) |
//! | 9 | `floor_recorded` | the header's OWN recall_lb < its floor (a stored header must never carry a failing measurement) |
//! | 10 | `sample_gate` | header.queries < min_n_for_confidence(floor, confidence) (thin-sample certification) |
//! | 11 | `re_measure` | the operating point re-measured on THIS machine fails the floor (the transfer check) |
//! | 12 | `latency_budget` | the re-measured latency exceeds the header's budget (when one was set) |
//!
//! Checks 8 reads the loaded INDEX (never the header) for the built facts —
//! a header describing a different geometry is caught even when its own
//! hash chain is internally consistent.
//!
//! # Safety
//!
//! Pure orchestration + hashing + statistics — `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::calibration::{
    build_protocol, measure_point, min_n_for_confidence, CostModel, GtMode, WilsonInterval,
};
use crate::core::types::ExecutionPath;
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::RetrievalEngine;
use crate::header::{CalibrationHeader, GeometryFingerprint, HMAC_KEY_ENV};
use crate::index_state::{Index, VerifyError};
use std::path::Path;

/// The 12 check ids, in execution order. P4 pins one refusal test each.
pub const CHECK_IDS: [&str; 12] = [
    "magic",
    "schema",
    "semver",
    "header_hash",
    "hmac",
    "index_hash",
    "shape",
    "geometry",
    "floor_recorded",
    "sample_gate",
    "re_measure",
    "latency_budget",
];

/// The full verification evidence (what `proxicord verify` prints).
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationOutcome {
    /// The checks that passed, in order (all 12 on success).
    pub passed: Vec<&'static str>,
    /// Non-fatal notes: the non-strict HMAC fallback, semver patch drift,
    /// the re-measured numbers vs the stored ones.
    pub notes: Vec<String>,
    /// The re-measured Wilson lower bound (the transfer check's evidence).
    pub re_measured_lb: f64,
    /// The re-measured per-query latency (ms).
    pub re_measured_latency_ms: f64,
}

fn refuse(check: &'static str, detail: String) -> VerifyError {
    VerifyError::Failed { check, detail }
}

/// The geometry fingerprint READ OFF THE LOADED INDEX (the built facts).
pub fn geometry_of_index(index: &IvfIndex) -> GeometryFingerprint {
    GeometryFingerprint {
        nlist_built: index.nlist,
        subdim: index.quant.subdim,
        spill: index.spill,
        residual: index.residual,
        opq_enabled: index.opq_rotation().is_some(),
        rerank_precision: format!("{:?}", index.rerank_precision()).to_lowercase(),
    }
}

/// The static checks (1-10): everything provable from the bytes on disk and
/// the loaded index, before any measurement.
pub fn verify_static(
    header: &CalibrationHeader,
    index_bytes: &[u8],
    index: &IvfIndex,
) -> Result<VerificationOutcome, VerifyError> {
    let mut passed = Vec::with_capacity(12);
    let mut notes = Vec::new();

    // 1. magic + framing — the sidecar parsed, so the magic held.
    passed.push("magic");

    // 2. schema.
    if header.schema != crate::header::HEADER_SCHEMA {
        return Err(refuse(
            "schema",
            format!(
                "header schema {} != supported {}",
                header.schema,
                crate::header::HEADER_SCHEMA
            ),
        ));
    }
    passed.push("schema");

    // 3. semver pin: major.minor must match; patch drift is a note.
    let engine_semver = env!("CARGO_PKG_VERSION");
    let parse = |s: &str| -> (u64, u64, u64) {
        let parts: Vec<u64> = s
            .split('.')
            .filter_map(|p| p.split('-').next().and_then(|x| x.parse().ok()))
            .collect();
        (
            parts.first().copied().unwrap_or(0),
            parts.get(1).copied().unwrap_or(0),
            parts.get(2).copied().unwrap_or(0),
        )
    };
    let (emaj, emin, epatch) = parse(engine_semver);
    let (hmaj, hmin, hpatch) = parse(&header.engine_semver);
    if emaj != hmaj || emin != hmin {
        return Err(refuse(
            "semver",
            format!(
                "engine {engine_semver} vs header {} (major.minor pin)",
                header.engine_semver
            ),
        ));
    }
    if epatch != hpatch {
        notes.push(format!(
            "semver patch drift: engine {engine_semver}, header {}",
            header.engine_semver
        ));
    }
    passed.push("semver");

    // 4. header_hash: recompute over the canonical form.
    let recomputed = header.clone().with_hash().header_hash;
    if recomputed != header.header_hash {
        return Err(refuse(
            "header_hash",
            format!(
                "canonical hash mismatch: stored {}, recomputed {} (tampered or corrupted header)",
                header.header_hash, recomputed
            ),
        ));
    }
    passed.push("header_hash");

    // 5. hmac (the documented non-strict fallback).
    match std::env::var(HMAC_KEY_ENV) {
        Ok(key) if !key.is_empty() => {
            let expected = header.compute_hmac(key.as_bytes());
            match &header.hmac {
                Some(mac) if *mac == expected => passed.push("hmac"),
                Some(mac) => {
                    return Err(refuse(
                        "hmac",
                        format!("seal mismatch: stored {mac}, expected {expected} (forged or re-sealed header)"),
                    ))
                }
                None => {
                    return Err(refuse(
                        "hmac",
                        "PROXICORD_HMAC_KEY is configured but the header is UNSIGNED".to_string(),
                    ))
                }
            }
        }
        _ => {
            if header.hmac.is_some() {
                notes.push(
                    "non-strict fallback: the header carries an HMAC seal but \
                     PROXICORD_HMAC_KEY is not set — integrity holds via the \
                     SHA-256 chain, the seal itself is unchecked"
                        .to_string(),
                );
            }
            passed.push("hmac");
        }
    }

    // 6. index_hash: SHA-256 of the exact bytes loaded.
    let index_hash = crate::header::sha256_hex(index_bytes);
    if index_hash != header.index_hash {
        return Err(refuse(
            "index_hash",
            format!(
                "index bytes mismatch: header {}, file {} (wrong or edited artifact)",
                &header.index_hash[..16.min(header.index_hash.len())],
                &index_hash[..16.min(index_hash.len())]
            ),
        ));
    }
    passed.push("index_hash");

    // 7. shape.
    if index.n != header.corpus_n || index.dim != header.dim {
        return Err(refuse(
            "shape",
            format!(
                "loaded {}x{} vs header {}x{}",
                index.n, index.dim, header.corpus_n, header.dim
            ),
        ));
    }
    passed.push("shape");

    // 8. geometry: the header's fingerprint vs the BUILT facts of the index.
    let actual = geometry_of_index(index);
    if actual != header.geometry {
        return Err(refuse(
            "geometry",
            format!(
                "built geometry {actual:?} != header fingerprint {:?} (silent geometry swap)",
                header.geometry
            ),
        ));
    }
    passed.push("geometry");

    // 9. the header's own evidence must have been feasible.
    // Fail closed: a NaN stored bound refuses too.
    if header.recall_lb.is_nan() || header.recall_lb < header.floor {
        return Err(refuse(
            "floor_recorded",
            format!(
                "header carries recall_lb {:.4} < floor {:.4} — a stored header \
                 must never record a failing measurement",
                header.recall_lb, header.floor
            ),
        ));
    }
    passed.push("floor_recorded");

    // 10. the Wilson sample gate on the stored calibration.
    let min_q = min_n_for_confidence(header.floor, header.confidence);
    if header.queries < min_q {
        return Err(refuse(
            "sample_gate",
            format!(
                "header records {} queries < min {min_q} for floor {:.2} at \
                 confidence {:.2} (thin-sample certification)",
                header.queries, header.floor, header.confidence
            ),
        ));
    }
    if matches!(header.gt_mode, GtMode::Sampled { .. }) {
        notes.push(
            "the stored calibration ran in sample-GT mode (an estimate; the \
             re-measure below is the binding check on this machine)"
                .to_string(),
        );
    }
    passed.push("sample_gate");

    Ok(VerificationOutcome {
        passed,
        notes,
        re_measured_lb: f64::NAN,
        re_measured_latency_ms: f64::NAN,
    })
}

/// The load-time re-measure (checks 11-12): rebuild the measurement protocol
/// on THIS machine and run the header's operating point against exact GT.
/// The binding evidence: `recall_lb >= max(header.floor, required_floor)`.
/// `outcome` is the [`verify_static`] result — its passed list + notes carry.
pub fn re_measure(
    index: &IvfIndex,
    header: &CalibrationHeader,
    required_floor: f64,
    pool_cap: usize,
    mut outcome: VerificationOutcome,
) -> Result<VerificationOutcome, VerifyError> {
    // The pipeline the calibration ran with (default pipeline + the header's
    // operating point — the re-measure must exercise the same pipeline lane).
    let mut config = reconstruct_config(header);
    config.paths.balanced_nprobe = header.chosen.nprobe;
    config.paths.balanced_rerank = header.chosen.rerank;
    // Serve what was certified: the global exact-rerank cap must not
    // silently truncate the chosen point's depth during the re-measure
    // (the same truncation the sweep fix removes — a capped re-measure
    // would refuse a perfectly good artifact).
    config.pipeline.exact_rerank_top = config.pipeline.exact_rerank_top.max(header.chosen.rerank);
    let retrieval = RetrievalEngine::new(config.pipeline.clone());
    let protocol =
        build_protocol(index, header.queries.max(16), header.k, pool_cap).map_err(|e| {
            refuse(
                "re_measure",
                format!("cannot build the re-measure protocol: {e}"),
            )
        })?;
    // The SAME estimator the calibration used: in sample-GT mode the
    // re-measure runs on the evidence index over the pool universe (exact,
    // uncensored — see run_calibration). The evidence index is rebuilt from
    // the LOADED index's stored rows with the header's geometry: the same
    // deterministic build the calibration ran, on this machine, now.
    let point = header.chosen;
    let measurement = match protocol.gt_mode {
        crate::calibration::GtMode::FullCorpus => {
            let mut base_budget = config.path_budget(ExecutionPath::Balanced);
            base_budget.candidate_top = base_budget.candidate_top.max(protocol.k_search);
            let point = header.chosen;
            measure_point(
                &protocol,
                index,
                &retrieval,
                base_budget.candidate_top,
                base_budget.max_scored_vectors,
                point,
                header.k,
                CostModel::work_of(
                    point.nprobe,
                    point.rerank,
                    index.n,
                    header.geometry.nlist_built.max(1),
                ),
            )
        }
        crate::calibration::GtMode::Sampled { pool_rows } => {
            let evidence = IvfIndex::build(
                &protocol.pool_flat,
                index.dim,
                &config,
                crate::engines::config::RerankPrecision::F32,
            )
            .map_err(|e| {
                refuse(
                    "re_measure",
                    format!("cannot rebuild the evidence index over the {pool_rows}-row pool: {e}"),
                )
            })?;
            evidence.prewarm_f16();
            let ev_protocol =
                build_protocol(&evidence, header.queries.max(16), header.k, pool_rows).map_err(
                    |e| {
                        refuse(
                            "re_measure",
                            format!("cannot build the evidence protocol: {e}"),
                        )
                    },
                )?;
            let mut base_budget = config.path_budget(ExecutionPath::Balanced);
            base_budget.candidate_top = base_budget.candidate_top.max(ev_protocol.k_search);
            let point = header.chosen;
            measure_point(
                &ev_protocol,
                &evidence,
                &retrieval,
                base_budget.candidate_top,
                base_budget.max_scored_vectors,
                point,
                header.k,
                CostModel::work_of(
                    point.nprobe,
                    point.rerank,
                    index.n,
                    header.geometry.nlist_built.max(1),
                ),
            )
        }
    };
    let lb = WilsonInterval::at(measurement.successes, measurement.trials, header.confidence).lower;
    let target = header.floor.max(required_floor);
    outcome.notes.push(format!(
        "re-measured on this machine: recall {:.4} (Wilson lb {:.4}) vs required {:.4} at {} queries / {} trials",
        measurement.recall_point(),
        lb,
        target,
        protocol.q_positions.len(),
        measurement.trials
    ));
    // Fail closed: a NaN re-measure refuses too.
    if lb.is_nan() || lb < target {
        return Err(refuse(
            "re_measure",
            format!(
                "this machine measures Wilson lb {lb:.4} < required {target:.4} \
                 at nprobe {} rerank {} — the calibration does not transfer",
                point.nprobe, point.rerank
            ),
        ));
    }
    outcome.passed.push("re_measure");

    // 12. the latency budget. No budget configured (budget_ms == 0) is a
    // pass with a recorded note — the check stays in the ledger either way.
    if header.budget_ms > 0.0 {
        if measurement.latency_ms > header.budget_ms {
            return Err(refuse(
                "latency_budget",
                format!(
                    "re-measured {:.3} ms/query > header budget {:.3} ms/query",
                    measurement.latency_ms, header.budget_ms
                ),
            ));
        }
        outcome.notes.push(format!(
            "latency budget held: re-measured {:.3} ms/query <= {:.3} ms/query",
            measurement.latency_ms, header.budget_ms
        ));
    } else {
        outcome
            .notes
            .push("no latency budget configured (budget_ms = 0) — check 12 vacuous".to_string());
    }
    outcome.passed.push("latency_budget");
    outcome.re_measured_lb = lb;
    outcome.re_measured_latency_ms = measurement.latency_ms;
    Ok(outcome)
}

/// The sidecar path convention: `<index_path>.calib`.
pub fn sidecar_path(index_path: &Path) -> std::path::PathBuf {
    let mut s = index_path.as_os_str().to_os_string();
    s.push(".calib");
    std::path::PathBuf::from(s)
}

/// Write the calibration sidecar for the index file at `index_path`,
/// reading the geometry fingerprint off the built index (the same index
/// whose bytes are at `index_path`). Returns the header (for reporting).
pub fn write_header_sidecar_for(
    index_path: &Path,
    dataset: &str,
    built: &IvfIndex,
    report: &crate::calibration::CalibrationReport,
) -> Result<CalibrationHeader, String> {
    let index_bytes = std::fs::read(index_path).map_err(|e| {
        format!(
            "cannot read the index artifact {}: {e}",
            index_path.display()
        )
    })?;
    let geometry = geometry_of_index(built);
    let mut cfg = crate::engines::config::L2Config::from_shape(report.corpus_n, report.dim);
    cfg.paths.balanced_nprobe = report.chosen.nprobe;
    cfg.paths.balanced_rerank = report.chosen.rerank;
    let header = CalibrationHeader::build(dataset, &index_bytes, geometry, report, &cfg);
    let sidecar = sidecar_path(index_path);
    std::fs::write(&sidecar, header.to_framed())
        .map_err(|e| format!("cannot write {}: {e}", sidecar.display()))?;
    Ok(header)
}

/// THE verified load path: load an index + its calibration sidecar, run the
/// 12 checks (re-measuring on this machine), and return the queryable index.
/// `floor` is the caller's contract — the binding floor is the stricter of
/// the header's and this one.
///
/// Every refusal names its check (`VerifyError::Failed { check, detail }`).
/// A missing sidecar is a `magic` refusal: an uncalibrated artifact is not a
/// verified artifact.
pub fn load_verified(
    index_path: &Path,
    floor: f64,
    pool_cap: usize,
) -> Result<
    (
        Index<crate::index_state::Verified>,
        CalibrationHeader,
        VerificationOutcome,
    ),
    VerifyError,
> {
    let index_bytes = std::fs::read(index_path).map_err(|e| {
        refuse(
            "index_hash",
            format!(
                "cannot read the index artifact {}: {e}",
                index_path.display()
            ),
        )
    })?;
    let sidecar = sidecar_path(index_path);
    let sidecar_bytes = std::fs::read(&sidecar).map_err(|e| {
        refuse(
            "magic",
            format!(
                "no calibration sidecar at {} ({e}) — an uncalibrated artifact \
                 is not a verified artifact",
                sidecar.display()
            ),
        )
    })?;
    let header = CalibrationHeader::from_framed(&sidecar_bytes).map_err(|e| refuse("magic", e))?;

    let index = IvfIndex::from_bytes(&index_bytes).map_err(|e| {
        refuse(
            "index_hash",
            format!("the artifact does not parse as an index: {e}"),
        )
    })?;

    // The 12 checks. Nothing reconstructed from the header is trusted until
    // its check passes; the geometry facts are read off the index itself.
    let outcome = verify_static(&header, &index_bytes, &index)?;
    let outcome = re_measure(&index, &header, floor, pool_cap, outcome)?;

    // The in-memory evidence the Verified state carries.
    let report = crate::calibration::CalibrationReport {
        chosen: header.chosen,
        recall_point: header.recall_point,
        recall_lb: header.recall_lb,
        latency_ms: header.latency_ms,
        trials: header.trials,
        queries: header.queries,
        k: header.k,
        floor: header.floor,
        confidence: header.confidence,
        budget_ms: header.budget_ms,
        grid_total: 0,
        measured_total: 0,
        pruned_by_cost_model: 0,
        gt_mode: header.gt_mode,
        corpus_n: header.corpus_n,
        dim: header.dim,
        nlist_built: header.geometry.nlist_built,
        cost_model: None,
    };
    let config = reconstruct_config(&header);
    let verified = Index::from_verified_load(index, config, report);
    Ok((verified, header, outcome))
}

/// The config the header's operating point implies for the loaded index
/// (the re-measure pipeline + the Verified state's query budget).
fn reconstruct_config(header: &CalibrationHeader) -> L2Config {
    let mut cfg = crate::engines::config::L2Config::from_shape(header.corpus_n, header.dim);
    cfg.index.nlist = header.geometry.nlist_built;
    cfg.quant.subdim = header.geometry.subdim;
    cfg.index.spill = header.geometry.spill;
    cfg.quant.pq_residual = header.geometry.residual;
    cfg.opq.enabled = header.geometry.opq_enabled;
    cfg.paths.balanced_nprobe = header.chosen.nprobe;
    cfg.paths.balanced_rerank = header.chosen.rerank;
    // The certified-harness convention (cap == rerank): the Verified state
    // must serve the operating point the header certifies, not a cap-truncated
    // shadow of it.
    cfg.pipeline.exact_rerank_top = cfg.pipeline.exact_rerank_top.max(header.chosen.rerank);
    cfg
}

// ---------------------------------------------------------------------------
// CLI plumbing (`proxicord inspect <index>` / `proxicord verify <index>`):
// printable, human-honest renderings of the header + the 12-check verdict.
// ---------------------------------------------------------------------------

/// `proxicord inspect <index>`: read the calibration sidecar and render it.
/// Does NOT run the checks (that is `verify`) — this is the "what does this
/// artifact CLAIM" view. Refuses when there is no sidecar (an uncalibrated
/// artifact has nothing to inspect).
pub fn inspect_header(index_path: &Path) -> Result<String, String> {
    let sidecar = sidecar_path(index_path);
    let bytes = std::fs::read(&sidecar)
        .map_err(|e| format!("no calibration sidecar at {}: {e}", sidecar.display()))?;
    let header =
        CalibrationHeader::from_framed(&bytes).map_err(|e| format!("unreadable sidecar: {e}"))?;
    let hmac_status = match (&header.hmac, std::env::var(HMAC_KEY_ENV)) {
        (Some(_), Ok(_)) => "sealed; key present (verified on load)",
        (Some(_), Err(_)) => "sealed; key ABSENT (non-strict fallback — seal unchecked on load)",
        (None, Ok(_)) => "UNSIGNED; key present (load will REFUSE)",
        (None, Err(_)) => "unsigned (integrity via the SHA-256 chain only)",
    };
    Ok(format!(
        "calibration header: {}\n  schema: {} (supported {})\n  engine: {} (this engine {})\n  dataset: {}\n  corpus: {} x {}d, nlist built {}\n  geometry: subdim {} spill {} residual {} opq {} rerank {}\n  operating point: nprobe {} rerank {}\n  floor: {:.4} @ k={} confidence {:.2} (budget {} ms)\n  evidence: recall {:.4} point / {:.4} Wilson lb over {} queries ({} trials), gt {:?}\n  index_hash: {}\n  header_hash: {}\n  hmac: {}",
        index_path.display(),
        header.schema,
        crate::header::HEADER_SCHEMA,
        header.engine_semver,
        env!("CARGO_PKG_VERSION"),
        header.dataset,
        header.corpus_n,
        header.dim,
        header.geometry.nlist_built,
        header.geometry.subdim,
        header.geometry.spill,
        header.geometry.residual,
        header.geometry.opq_enabled,
        header.geometry.rerank_precision,
        header.chosen.nprobe,
        header.chosen.rerank,
        header.floor,
        header.k,
        header.confidence,
        if header.budget_ms > 0.0 { format!("{:.1}", header.budget_ms) } else { "none".into() },
        header.recall_point,
        header.recall_lb,
        header.queries,
        header.trials,
        header.gt_mode,
        header.index_hash,
        header.header_hash,
        hmac_status,
    ))
}

/// `proxicord verify <index> [--floor F]`: run the FULL 12-check load path
/// (including the on-this-machine re-measure) and render the verdict. The
/// index is loaded, verified, and dropped — verify does not hand the index
/// to the caller; it answers "can this artifact be trusted at this floor".
pub fn verify_cli(index_path: &Path, floor: f64) -> Result<String, String> {
    match load_verified(index_path, floor, crate::calibration::CalibrationSpec::default().pool_cap)
    {
        Ok((_verified, header, outcome)) => {
            let mut out = format!(
                "VERIFIED: {}\n  dataset {} ({} x {}d)\n  operating point nprobe {} rerank {}\n  stored evidence: Wilson lb {:.4} >= floor {:.4} over {} queries\n  re-measured here: Wilson lb {:.4} ({:.3} ms/query) — floor {:.4}\n  checks passed: {} / {}\n",
                index_path.display(),
                header.dataset,
                header.corpus_n,
                header.dim,
                header.chosen.nprobe,
                header.chosen.rerank,
                header.recall_lb,
                header.floor,
                header.queries,
                outcome.re_measured_lb,
                outcome.re_measured_latency_ms,
                header.floor.max(floor),
                outcome.passed.len(),
                CHECK_IDS.len(),
            );
            for note in &outcome.notes {
                out.push_str(&format!("  note: {note}\n"));
            }
            Ok(out)
        }
        Err(VerifyError::Failed { check, detail }) => {
            Ok(format!("REFUSED at check '{check}': {detail}\n  the artifact is NOT verified; it must not serve queries at this floor"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `PROXICORD_HMAC_KEY` is process-global. The strict-HMAC test sets it;
    /// every other load test must not observe it. Serialize the two tests that
    /// depend on the key state so the suite is deterministic under the default
    /// parallel test runner.
    static HMAC_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use crate::calibration::CalibrationSpec;
    use crate::engines::config::RerankPrecision;

    fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut v = Vec::with_capacity(n * d);
        for _ in 0..n * d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            v.push(((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5);
        }
        v
    }

    /// Shared fixture: build a small index, calibrate it, persist the
    /// artifact + sidecar. Returns (dir, index_path).
    fn fixture(
        dir: &Path,
        name: &str,
        floor: f64,
    ) -> (std::path::PathBuf, crate::calibration::CalibrationReport) {
        let index_path = dir.join(format!("{name}.index"));
        let d = 16;
        let n = 4000;
        let cfg = L2Config::from_shape(n, d);
        let built =
            IvfIndex::build(&corpus(n, d, 21), d, &cfg, RerankPrecision::F32).expect("build");
        std::fs::write(&index_path, built.to_bytes()).expect("write index");
        let spec = CalibrationSpec {
            floor,
            k: 10,
            max_queries: 60,
            ..CalibrationSpec::default()
        };
        let cal = Index::build(&corpus(n, d, 21), d, &cfg, RerankPrecision::F32)
            .expect("build")
            .calibrate(&spec)
            .expect("feasible calibration");
        let report = cal.calibration().expect("report").clone();
        write_header_sidecar_for(&index_path, name, &built, &report).expect("sidecar");
        (index_path, report)
    }

    /// End-to-end: build → calibrate → save sidecar → load_verified → query
    /// through the ONLY queryable state. The full loop, in temp files.
    #[test]
    fn the_full_lifecycle_roundtrip() {
        let dir = tempfile::tempdir().expect("tmp");
        let (index_path, _report) = fixture(dir.path(), "roundtrip", 0.90);
        let (verified, _header, outcome) =
            load_verified(&index_path, 0.85, 20_000).expect("the full load path must pass");
        assert_eq!(outcome.passed.len(), 12, "{:?}", outcome.passed);
        assert!(outcome.re_measured_lb >= 0.85);
        assert_eq!(verified.state(), "Verified");
        assert_eq!(verified.n(), 4000);
        // And it queries.
        let q = &corpus(4000, 16, 99)[0..16];
        let hits = verified.query(q, 10).expect("query on Verified");
        assert_eq!(hits.len(), 10);
    }

    /// A tampered sidecar (recall_lb silently raised, old hash kept) refuses
    /// at header_hash — the tamper-evidence check.
    #[test]
    fn a_tampered_header_refuses() {
        let dir = tempfile::tempdir().expect("tmp");
        let (index_path, report) = fixture(dir.path(), "tampered", 0.90);
        let sidecar = sidecar_path(&index_path);
        let original = CalibrationHeader::from_framed(&std::fs::read(&sidecar).unwrap()).unwrap();
        let mut evil = original.clone();
        evil.recall_lb = report.recall_lb.max(0.90) + 0.09; // the silent upgrade
        evil.header_hash = original.header_hash.clone(); // the old hash kept
        std::fs::write(&sidecar, evil.to_framed()).unwrap();

        let err = load_verified(&index_path, 0.0, 20_000).expect_err("tamper must refuse");
        let VerifyError::Failed { check, .. } = err;
        assert_eq!(check, "header_hash", "{err}");
    }

    /// A missing sidecar refuses at `magic` — an uncalibrated artifact is
    /// not a verified artifact.
    #[test]
    fn a_missing_sidecar_refuses() {
        let dir = tempfile::tempdir().expect("tmp");
        let index_path = dir.path().join("bare.index");
        let d = 16;
        let cfg = L2Config::from_shape(500, d);
        let built =
            IvfIndex::build(&corpus(500, d, 3), d, &cfg, RerankPrecision::F32).expect("build");
        std::fs::write(&index_path, built.to_bytes()).expect("write index");
        let err = load_verified(&index_path, 0.0, 20_000).expect_err("no sidecar");
        let VerifyError::Failed { check, .. } = err;
        assert_eq!(check, "magic", "{err}");
    }

    /// The strict-HMAC gate: a key configured + an unsigned header refuses.
    #[test]
    fn strict_hmac_refuses_unsigned_headers() {
        let _guard = HMAC_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().expect("tmp");
        let (index_path, _report) = fixture(dir.path(), "unsigned", 0.90);

        std::env::set_var(HMAC_KEY_ENV, "strict-key-1234567890");
        let result = load_verified(&index_path, 0.0, 20_000);
        std::env::remove_var(HMAC_KEY_ENV);
        let err = result.expect_err("unsigned header under a strict key must refuse");
        let VerifyError::Failed { check, .. } = err;
        assert_eq!(check, "hmac", "{err}");
    }

    /// An unreachable load floor refuses at re_measure: the caller demands
    /// more than the artifact can measure on this machine.
    #[test]
    fn an_impossible_load_floor_refuses() {
        let _guard = HMAC_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().expect("tmp");
        let (index_path, _report) = fixture(dir.path(), "floor", 0.90);
        // The header certified 0.90; the loader demands 1.0 - epsilon.
        let err = load_verified(&index_path, 0.9999999, 20_000)
            .expect_err("impossible load floor must refuse");
        let VerifyError::Failed { check, .. } = err;
        assert_eq!(check, "re_measure", "{err}");
    }

    /// A wrong-artifact load (index bytes from a DIFFERENT corpus) refuses
    /// at index_hash.
    #[test]
    fn a_wrong_artifact_refuses_at_index_hash() {
        let dir = tempfile::tempdir().expect("tmp");
        let (index_path, _report) = fixture(dir.path(), "swap", 0.90);
        // Overwrite the artifact with a different index (different seed).
        let d = 16;
        let cfg = L2Config::from_shape(4000, d);
        let other =
            IvfIndex::build(&corpus(4000, d, 777), d, &cfg, RerankPrecision::F32).expect("build");
        std::fs::write(&index_path, other.to_bytes()).unwrap();
        let err = load_verified(&index_path, 0.0, 20_000).expect_err("wrong artifact");
        let VerifyError::Failed { check, .. } = err;
        assert_eq!(check, "index_hash", "{err}");
    }
}
