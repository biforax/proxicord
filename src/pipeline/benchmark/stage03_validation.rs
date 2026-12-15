//! Stage 03 — Dataset validation.
//!
//! The 7 checks, each individually reported (a `Check` event per check, the
//! full outcome list in the run's validation record):
//!
//! 1. `base_present_readable`   (hard) — base opens, header sane, ≥ 1 record.
//! 2. `records_size_consistent` (hard) — every used file's size is a whole
//!    number of records (truncated/corrupt tails are named here).
//! 3. `dimensions_consistent`   (hard) — query dim == base dim; GT topk ≥ 1.
//! 4. `gt_ids_in_domain`        (hard when GT present) — EVERY GT id (full
//!    scan, GT files are small) lands in [0, base_n). No fabricated or
//!    out-of-range ground truth passes silently.
//! 5. `gt_row_coverage`         (hard when both present) — GT rows ≥ query
//!    rows. GT missing → WARN + `gt_usable = false` (recall "Not measured").
//! 6. `vector_values_finite`    (hard) — bounded sample scan (first 1000 base
//!    rows + every query row): no NaN/Inf (the engine refuses them at search
//!    time; catching it here names the file).
//! 7. `query_workload_present`  (hard) — a query file exists (without a
//!    workload there is nothing to evaluate).
//!
//! A hard-fail stops the pipeline with a stage-specific error; warnings never
//! stop it but are recorded and surface in the manifest.

use super::{
    CheckOutcome, Discovery, ErrorKind, Inspection, PipelineCtx, PipelineError, PipelineStage,
    ValidationReport,
};
use crate::events::{CheckStatus, Unit};
use std::io::Read;

/// The bounded sample size for the finiteness scan of the base corpus.
const SAMPLE_ROWS: u64 = 1000;

pub fn run(
    ctx: &PipelineCtx,
    disc: &Discovery,
    insp: &Inspection,
) -> Result<ValidationReport, PipelineError> {
    let stage = PipelineStage::Validation;
    let mut checks: Vec<CheckOutcome> = Vec::new();
    let mut hard_ok = true;

    let check = |ctx: &PipelineCtx,
                 checks: &mut Vec<CheckOutcome>,
                 hard_ok: &mut bool,
                 name: &'static str,
                 status: CheckStatus,
                 detail: String| {
        if status == CheckStatus::Fail {
            *hard_ok = false;
        }
        crate::events::emit(crate::events::Event::Check {
            name: name.into(),
            status,
            detail: Some(detail.clone()),
        });
        checks.push(CheckOutcome {
            name,
            status,
            detail,
        });
        let _ = ctx;
    };

    // -- 1. base_present_readable ------------------------------------------
    let base_path = disc.dir.join(&insp.base.file);
    let base_meta = std::fs::metadata(&base_path);
    let base_records = insp.base.records.unwrap_or(0);
    let base_dim = insp.base.dim.unwrap_or(0);
    let base_readable = base_meta.is_ok()
        && base_records > 0
        && base_dim > 0
        && insp.base.format.starts_with("fvecs");
    // An ambiguous role (content-derived base whose name disagrees) is a
    // disclosure, not a refusal — it warns and the manifest carries it.
    let base_status = if !base_readable {
        CheckStatus::Fail
    } else if insp.base.ambiguous {
        CheckStatus::Warn
    } else {
        CheckStatus::Pass
    };
    check(
        ctx,
        &mut checks,
        &mut hard_ok,
        "base_present_readable",
        base_status,
        format!(
            "{}: {} records x {} dims ({}){}",
            insp.base.file,
            base_records,
            base_dim,
            insp.base.format,
            insp.base
                .note
                .as_deref()
                .map(|n| format!(" — {n}"))
                .unwrap_or_default()
        ),
    );

    // -- 2. records_size_consistent ----------------------------------------
    // Re-derive divisibility from the bytes on disk for every role file.
    let mut size_ok = base_readable;
    let mut size_detail = String::new();
    for r in std::iter::once(&insp.base)
        .chain(insp.query.iter())
        .chain(insp.gt.iter())
    {
        let path = disc.dir.join(&r.file);
        let sz = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let d = r.dim.unwrap_or(0) as u64;
        if d == 0 {
            size_ok = false;
            size_detail.push_str(&format!("; {}: no dim header", r.file));
            continue;
        }
        let row = 4 + 4 * d;
        if sz % row != 0 {
            size_ok = false;
            size_detail.push_str(&format!(
                "; {}: {} bytes is not a whole number of {row}-byte records (truncated?)",
                r.file, sz
            ));
        }
    }
    if size_detail.is_empty() {
        size_detail = "all role files divide into whole records".into();
    }
    check(
        ctx,
        &mut checks,
        &mut hard_ok,
        "records_size_consistent",
        if size_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        size_detail,
    );

    // -- 3. dimensions_consistent ------------------------------------------
    let dim_mismatch = insp
        .query
        .as_ref()
        .map(|q| q.dim != insp.base.dim)
        .unwrap_or(false);
    let dims_ok = base_dim > 0 && !dim_mismatch;
    check(
        ctx,
        &mut checks,
        &mut hard_ok,
        "dimensions_consistent",
        if dims_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        if dim_mismatch {
            format!(
                "query dim {:?} != base dim {base_dim}",
                insp.query.as_ref().and_then(|q| q.dim)
            )
        } else {
            format!(
                "base {base_dim}d; query {:?}d; gt {:?}d(topk)",
                insp.query.as_ref().and_then(|q| q.dim),
                insp.gt.as_ref().and_then(|g| g.dim)
            )
        },
    );

    // -- 4. gt_ids_in_domain ------------------------------------------------
    let gt_usable = match &insp.gt {
        Some(g) => {
            let path = disc.dir.join(&g.file);
            let base_n = base_records;
            match scan_gt_domain(&path, base_n) {
                Ok(()) => {
                    check(
                        ctx,
                        &mut checks,
                        &mut hard_ok,
                        "gt_ids_in_domain",
                        CheckStatus::Pass,
                        format!("all ids in {} within [0, {base_n}) (full scan)", g.file),
                    );
                    true
                }
                Err(e) => {
                    check(
                        ctx,
                        &mut checks,
                        &mut hard_ok,
                        "gt_ids_in_domain",
                        CheckStatus::Fail,
                        format!("{}: {e}", g.file),
                    );
                    false
                }
            }
        }
        None => {
            check(
                ctx,
                &mut checks,
                &mut hard_ok,
                "gt_ids_in_domain",
                CheckStatus::Warn,
                "no ground truth file: recall will be reported as Not measured \
                 (never invented)"
                    .into(),
            );
            false
        }
    };

    // -- 5. gt_row_coverage --------------------------------------------------
    let query_n = insp.query.as_ref().map(|q| q.records.unwrap_or(0));
    match (&insp.gt, query_n) {
        (Some(g), Some(qn)) => {
            let gtn = g.records.unwrap_or(0);
            let ok = gtn >= qn;
            check(
                ctx,
                &mut checks,
                &mut hard_ok,
                "gt_row_coverage",
                if ok {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Fail
                },
                format!("gt rows {gtn} vs queries {qn}"),
            );
        }
        (Some(_), None) => {
            check(
                ctx,
                &mut checks,
                &mut hard_ok,
                "gt_row_coverage",
                CheckStatus::Warn,
                "gt present but no query workload to cover".into(),
            );
        }
        (None, _) => {
            check(
                ctx,
                &mut checks,
                &mut hard_ok,
                "gt_row_coverage",
                CheckStatus::Warn,
                "no ground truth: recall not measurable".into(),
            );
        }
    }

    // -- 6. vector_values_finite ---------------------------------------------
    let mut finite_ok = true;
    let mut finite_detail = String::new();
    match scan_finite(&base_path, base_dim, SAMPLE_ROWS) {
        Ok(()) => {}
        Err(e) => {
            finite_ok = false;
            finite_detail.push_str(&format!("base: {e}; "));
        }
    }
    if let Some(q) = &insp.query {
        let qpath = disc.dir.join(&q.file);
        if let Err(e) = scan_finite(&qpath, q.dim.unwrap_or(0), u64::MAX) {
            finite_ok = false;
            finite_detail.push_str(&format!("query: {e}"));
        }
    }
    if finite_detail.is_empty() {
        finite_detail =
            format!("no NaN/Inf in the first {SAMPLE_ROWS} base rows and every query row");
    }
    check(
        ctx,
        &mut checks,
        &mut hard_ok,
        "vector_values_finite",
        if finite_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        finite_detail,
    );

    // -- 7. query_workload_present -------------------------------------------
    let has_query = insp.query.is_some() && insp.query.as_ref().unwrap().records.unwrap_or(0) > 0;
    check(
        ctx,
        &mut checks,
        &mut hard_ok,
        "query_workload_present",
        if has_query {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        match &insp.query {
            Some(q) => format!("{}: {} queries", q.file, q.records.unwrap_or(0)),
            None => "no query workload file identified".into(),
        },
    );

    if !hard_ok {
        let failed: Vec<&str> = checks
            .iter()
            .filter(|c| c.status == CheckStatus::Fail)
            .map(|c| c.name)
            .collect();
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!("validation failed: {}", failed.join(", ")),
        ));
    }

    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "validation_checks".into(),
        value: checks.len() as f64,
        unit: Unit::Count,
        kind: crate::events::MetricKind::Measured,
    });

    Ok(ValidationReport {
        checks,
        ok: true,
        gt_usable,
    })
}

/// Full scan of a GT file: every id must be < base_n. GT files are small
/// (queries × topk × 4 bytes — 400 KB for dbpedia); an unbounded corpus of
/// GT does not exist, but the scan is still chunked and bounds-checked.
fn scan_gt_domain(path: &std::path::Path, base_n: u64) -> Result<(), String> {
    use std::io::Seek;
    let mut f = std::fs::File::open(path).map_err(|e| format!("open: {e}"))?;
    let size = f.metadata().map_err(|e| format!("meta: {e}"))?.len();
    let mut hdr = [0u8; 4];
    f.read_exact(&mut hdr).map_err(|e| format!("header: {e}"))?;
    let topk = i32::from_le_bytes(hdr) as u64;
    if topk == 0 || topk > 100_000 {
        return Err(format!("implausible topk header {topk}"));
    }
    let row = 4 + 4 * topk;
    if size < row || size % row != 0 {
        return Err(format!("size {size} not whole {row}-byte records"));
    }
    // Per-row scan: the ivecs layout interleaves [dim header][ids] per row —
    // the headers are NOT ids (the old flat scan read each row's header as an
    // id; it passed silently on the certified boards only because topk <<
    // base_n — a latent bug this fixture exposed).
    f.seek(std::io::SeekFrom::Start(0))
        .map_err(|e| e.to_string())?;
    let rows = size / row;
    let mut row_buf = vec![0u8; row as usize];
    for r in 0..rows {
        f.read_exact(&mut row_buf)
            .map_err(|e| format!("read row {r}: {e}"))?;
        let hdr = i32::from_le_bytes([row_buf[0], row_buf[1], row_buf[2], row_buf[3]]);
        if hdr as u64 != topk {
            return Err(format!(
                "row {r}: dim header {hdr} != {topk} (corrupted GT)"
            ));
        }
        for (i, c) in row_buf[4..].chunks_exact(4).enumerate() {
            let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if id < 0 || (id as u64) >= base_n {
                return Err(format!(
                    "gt id {id} out of domain [0, {base_n}) at row {r} slot {i} (corrupted or fabricated ground truth)"
                ));
            }
        }
    }
    Ok(())
}

/// Bounded finiteness scan: first `rows` records of a fvecs file.
fn scan_finite(path: &std::path::Path, dim: usize, rows: u64) -> Result<(), String> {
    use std::io::Seek;
    if dim == 0 {
        return Err("dim 0".into());
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("open: {e}"))?;
    let size = f.metadata().map_err(|e| format!("meta: {e}"))?.len();
    let row = 4 + 4 * dim as u64;
    if size < row {
        return Err(format!("size {size} < one {row}-byte record"));
    }
    let scan_rows = rows.min(size / row);
    f.seek(std::io::SeekFrom::Start(4))
        .map_err(|e| e.to_string())?;
    let mut val = [0u8; 4];
    let mut i = 0u64;
    while i < scan_rows {
        for _ in 0..dim {
            if let Err(e) = f.read_exact(&mut val) {
                return Err(format!("read row {i}: {e}"));
            }
            let v = f32::from_le_bytes(val);
            if !v.is_finite() {
                return Err(format!(
                    "non-finite value (NaN/Inf) at row {i} (file {})",
                    path.display()
                ));
            }
        }
        // Skip the next record header.
        if i + 1 < scan_rows {
            let mut hdr = [0u8; 4];
            if let Err(e) = f.read_exact(&mut hdr) {
                return Err(format!("read header at row {}: {e}", i + 1));
            }
            let d = i32::from_le_bytes(hdr);
            if d as usize != dim {
                return Err(format!(
                    "dim header changed mid-file: {d} != {dim} at row {}",
                    i + 1
                ));
            }
        }
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::{FileCandidate, PipelineConfig};

    fn write_fvecs(path: &std::path::Path, n: usize, dim: usize, fill: f32) {
        let mut buf = Vec::new();
        for _ in 0..n {
            buf.extend_from_slice(&(dim as i32).to_le_bytes());
            for j in 0..dim {
                buf.extend_from_slice(&(fill + j as f32 * 0.25).to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    fn write_ivecs(path: &std::path::Path, n: usize, topk: usize, base_n: i32) {
        let mut buf = Vec::new();
        for i in 0..n {
            buf.extend_from_slice(&(topk as i32).to_le_bytes());
            for j in 0..topk {
                let id = ((i * 7 + j * 13) % base_n as usize) as i32;
                buf.extend_from_slice(&id.to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    fn discovery_for(dir: &std::path::Path, names: &[&str], dataset: &str) -> Discovery {
        let mut files = Vec::new();
        for name in names {
            let p = dir.join(name);
            files.push(FileCandidate {
                name: (*name).into(),
                path: p,
                size_bytes: std::fs::metadata(dir.join(name)).unwrap().len(),
                ext: "fvecs".into(),
            });
        }
        Discovery {
            dataset: dataset.into(),
            dir: dir.to_path_buf(),
            files,
        }
    }

    fn inspection_of(dir: &std::path::Path, names: &[&str], dataset: &str) -> Inspection {
        let disc = discovery_for(dir, names, dataset);
        // These unit tests exercise validation of datasets AS SUPPLIED.
        // Disable companion derivation so a missing GT stays missing.
        super::super::stage02_inspection::run(
            &make_ctx(
                PipelineConfig {
                    derive_missing: false,
                    ..Default::default()
                },
                &dir.join("run"),
            ),
            &disc,
        )
        .unwrap()
    }

    #[test]
    fn seven_checks_all_pass_on_a_good_dataset() {
        let g = TempDir::new("px_stage03_good");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 200, 8, 0.5);
        write_fvecs(&ds.join("query.fvecs"), 10, 8, 0.25);
        write_ivecs(&ds.join("gt.ivecs"), 10, 10, 200);
        let insp = inspection_of(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        let val = run(&ctx, &disc, &insp).unwrap();
        assert_eq!(val.checks.len(), 7);
        assert!(val.ok);
        assert!(val.gt_usable);
        assert!(val.checks.iter().all(|c| c.status == CheckStatus::Pass));
    }

    #[test]
    fn corrupt_gt_id_fails_the_domain_check() {
        let g = TempDir::new("px_stage03_gtbad");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 100, 8, 0.5);
        write_fvecs(&ds.join("query.fvecs"), 5, 8, 0.25);
        // GT with an out-of-domain id (base_n = 100, id = 4096).
        let mut buf = Vec::new();
        buf.extend_from_slice(&4i32.to_le_bytes());
        for id in [1i32, 2, 3, 4096, 5] {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        std::fs::write(ds.join("gt.ivecs"), buf).unwrap();
        let insp = inspection_of(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        let err = run(&ctx, &disc, &insp).unwrap_err();
        assert!(err.message.contains("gt_ids_in_domain"), "{err}");
    }

    #[test]
    fn missing_gt_warns_and_flags_not_measured() {
        let g = TempDir::new("px_stage03_nogt");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 100, 8, 0.5);
        write_fvecs(&ds.join("query.fvecs"), 5, 8, 0.25);
        let insp = inspection_of(&ds, &["base.fvecs", "query.fvecs"], "set");
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs"], "set");
        let val = run(&ctx, &disc, &insp).unwrap();
        assert!(!val.gt_usable);
        let gt_checks: Vec<_> = val
            .checks
            .iter()
            .filter(|c| c.name.contains("gt"))
            .collect();
        assert!(gt_checks.iter().all(|c| c.status == CheckStatus::Warn));
    }

    #[test]
    fn dim_mismatch_fails() {
        let g = TempDir::new("px_stage03_dims");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 100, 8, 0.5);
        write_fvecs(&ds.join("query.fvecs"), 5, 16, 0.25);
        let insp = inspection_of(&ds, &["base.fvecs", "query.fvecs"], "set");
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs"], "set");
        let err = run(&ctx, &disc, &insp).unwrap_err();
        assert!(err.message.contains("dimensions_consistent"), "{err}");
    }

    #[test]
    fn truncated_base_is_refused_by_inspection() {
        let g = TempDir::new("px_stage03_trunc");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        // 8-dim records = 36 bytes; write 2.5 records.
        let mut buf = Vec::new();
        for _ in 0..2 {
            buf.extend_from_slice(&8i32.to_le_bytes());
            buf.extend_from_slice(&[0f32.to_le_bytes(); 8].concat());
        }
        buf.extend_from_slice(&8i32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 10]);
        std::fs::write(ds.join("base.fvecs"), buf).unwrap();
        write_fvecs(&ds.join("query.fvecs"), 5, 8, 0.25);
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs"], "set");
        let ctx = make_ctx(PipelineConfig::default(), &ds.join("run"));
        // Inspection keeps the truncated base in play under its claimed role;
        // VALIDATION refuses it with the named size check.
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        assert_eq!(insp.base.file, "base.fvecs");
        let err = run(&ctx, &disc, &insp).unwrap_err();
        assert!(err.message.contains("records_size_consistent"), "{err}");
    }

    #[test]
    fn truncated_gt_fails_size_consistency_in_validation() {
        let g = TempDir::new("px_stage03_gttrunc");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 100, 8, 0.5);
        write_fvecs(&ds.join("query.fvecs"), 5, 8, 0.25);
        // GT: one 10-id record plus 3 stray bytes.
        let mut buf = Vec::new();
        buf.extend_from_slice(&10i32.to_le_bytes());
        for id in 0..10i32 {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        buf.extend_from_slice(&[0u8; 3]);
        std::fs::write(ds.join("gt.ivecs"), buf).unwrap();
        let insp = inspection_of(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs", "gt.ivecs"], "set");
        // The truncated GT cannot prove a topk dim it cannot honor: the GT
        // probe is ambiguous -> it stays a role candidate but validation's
        // size check must refuse it.
        let err = run(&ctx, &disc, &insp).unwrap_err();
        assert!(err.message.contains("records_size_consistent"), "{err}");
    }

    #[test]
    fn empty_base_fails_readability() {
        let g = TempDir::new("px_stage03_empty");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("base.fvecs"), Vec::<u8>::new()).unwrap();
        std::fs::write(ds.join("query.fvecs"), Vec::<u8>::new()).unwrap();
        // Inspection itself refuses an empty dir listing? No — files exist but
        // probe as empty; no base role -> inspection error. Drive inspection
        // directly to confirm the failure names the problem.
        let disc = discovery_for(&ds, &["base.fvecs", "query.fvecs"], "set");
        let ctx = make_ctx(PipelineConfig::default(), &ds.join("run"));
        let err = super::super::stage02_inspection::run(&ctx, &disc).unwrap_err();
        assert_eq!(err.kind, ErrorKind::MalformedFile);
    }
}
