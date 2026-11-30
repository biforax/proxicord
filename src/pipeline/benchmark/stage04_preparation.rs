//! Stage 04 — Adaptive data preparation.
//!
//! Adapts to what inspection found:
//!
//! - Engine-format corpus (fvecs/ivecs): pass-through. The ORIGINALS are used
//!   in place, read-only — the pipeline never modifies or moves source data.
//!   Every used file gets a content fingerprint (size + FNV-1a head/tail,
//!   the same scheme as `report::dataset_fingerprint`) recorded in the run's
//!   dataset record for reproducibility.
//! - Conversion receipt present (e.g. dbpedia's `conversion_receipt.json`):
//!   cross-check the receipt's recorded byte counts against the files on
//!   disk. A mismatch warns loudly (the corpus may be stale relative to its
//!   receipt).
//! - Convertible-but-unconverted sources (parquet/hdf5 shards next to the
//!   corpus): disclosed in the notes — the pipeline consumed the CONVERTED
//!   artifacts, never the shards (and never re-implements parquet readers).
//! - Any prepared/work file the pipeline ever produces lands under
//!   `run_dir/dataset/prepared/` — never next to the originals (temp
//!   separation).

use super::{
    Discovery, ErrorKind, FileFingerprint, Inspection, PipelineCtx, PipelineError,
    PipelineStage, Prepared, ValidationReport,
};

pub fn run(
    ctx: &PipelineCtx,
    disc: &Discovery,
    insp: &Inspection,
    val: &ValidationReport,
) -> Result<Prepared, PipelineError> {
    let stage = PipelineStage::Preparation;
    if ctx.cancelled() {
        return Err(PipelineError::new(stage, ErrorKind::Cancelled, "cancelled"));
    }

    let base_path = disc.dir.join(&insp.base.file);
    let mut base_fp = fingerprint(&base_path)?;

    let query_fp = match &insp.query {
        Some(q) => Some(fingerprint(&disc.dir.join(&q.file))?),
        None => None,
    };
    let gt_fp = match &insp.gt {
        Some(g) => Some(fingerprint(&disc.dir.join(&g.file))?),
        None => None,
    };

    // Receipt cross-check (dbpedia-style conversion receipts).
    let mut notes = Vec::new();
    let receipt = disc.dir.join("conversion_receipt.json");
    if receipt.is_file() {
        match cross_check_receipt(&receipt, &base_path) {
            Ok(()) => notes.push("conversion receipt cross-check passed".into()),
            Err(e) => ctx.warn(format!("conversion receipt mismatch: {e}")),
        }
    }

    // Conversion-rule disclosure: raw shards present next to a prepared corpus
    // are noted (the pipeline consumed the CONVERTED artifacts, not shards).
    let has_raw_shards = disc
        .files
        .iter()
        .any(|f| f.name.ends_with(".parquet") || f.name.ends_with(".hdf5"));
    if has_raw_shards {
        notes.push(
            "raw source shards present in the dataset dir; the benchmark ran on the \
             converted engine-format corpus (see the conversion receipt)"
                .into(),
        );
    }
    if !val.gt_usable {
        notes.push(
            "no usable ground truth: recall will be reported as Not measured, never \
             invented"
                .into(),
        );
    }
    if let Some(d) = &insp.derived {
        notes.push(format!(
            "auto-derived companions: queries={} ground_truth={} topk={} — {}",
            d.queries_derived,
            d.ground_truth_derived,
            d.gt_topk,
            d.receipt.display()
        ));
    }

    // Prepared-work separation: the directory exists for any prepared
    // artifacts; nothing touches the original dataset tree.
    let prepared_dir = ctx.run_dir.join("dataset").join("prepared");
    std::fs::create_dir_all(&prepared_dir).map_err(|e| {
        PipelineError::new(stage, ErrorKind::Io, format!("prepared dir: {e}"))
    })?;
    notes.push(format!(
        "originals used in place (read-only); prepared work dir: {}",
        prepared_dir.display()
    ));

    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "prepared_base_bytes".into(),
        value: base_fp.size_bytes as f64,
        unit: crate::events::Unit::Bytes,
        kind: crate::events::MetricKind::Measured,
    });

    // P1 held-out derive: when the workload was DERIVED from the corpus's
    // tail, the index must be built over the REDUCED base (the held-out rows
    // excluded) — the prepared file the derive wrote. The original corpus is
    // never modified; the disclosure rides in the notes.
    let base_path = match insp
        .derived
        .as_ref()
        .and_then(|d| d.prepared_base.clone())
    {
        Some(reduced) => {
            let fp = fingerprint(&reduced)?;
            notes.push(format!(
                "held-out derive: the index is built over the REDUCED base {} ({} rows, the \
                 corpus tail rows excluded) — the ann-benchmarks holdout standard",
                reduced.display(),
                insp
                    .derived
                    .as_ref()
                    .and_then(|d| d.base_rows)
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "?".into())
            ));
            base_fp = fp;
            reduced
        }
        None => base_path,
    };

    // P1 held-out derive: when the workload was DERIVED from the corpus's
    // tail, the index must be built over the REDUCED base (the held-out rows
    // excluded) — the prepared file the derive wrote. The original corpus is
    // never modified; the disclosure rides in the notes.
    let base_path = match insp
        .derived
        .as_ref()
        .and_then(|d| d.prepared_base.clone())
    {
        Some(reduced) => {
            let fp = fingerprint(&reduced)?;
            notes.push(format!(
                "held-out derive: the index is built over the REDUCED base {} ({} rows, the \
                 corpus tail rows excluded) — the ann-benchmarks holdout standard",
                reduced.display(),
                insp
                    .derived
                    .as_ref()
                    .and_then(|d| d.base_rows)
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "?".into())
            ));
            base_fp = fp;
            reduced
        }
        None => base_path,
    };

    Ok(Prepared {
        base_path,
        query_path: query_fp.as_ref().map(|f| f.path.clone()),
        gt_path: gt_fp.as_ref().map(|f| f.path.clone()),
        base_fp,
        query_fp,
        gt_fp,
        converted: insp.derived.is_some(),
        notes,
    })
}

/// Size + FNV-1a head/tail fingerprint (the report module's scheme — the SAME
/// numbers every other artifact records).
fn fingerprint(path: &std::path::Path) -> Result<FileFingerprint, PipelineError> {
    // `dataset_fingerprint` returns (fnv1a64 hash, size bytes, method).
    let (hash64, size, method) = crate::report::dataset_fingerprint(path).ok_or_else(|| {
        PipelineError::new(
            stage_err(),
            ErrorKind::Io,
            format!("fingerprint failed: {}", path.display()),
        )
    })?;
    Ok(FileFingerprint {
        path: path.to_path_buf(),
        size_bytes: size,
        hash: format!("{method}:{hash64:016x}"),
    })
}

fn stage_err() -> PipelineStage {
    PipelineStage::Preparation
}

/// Cross-check a conversion receipt's byte counts against the files on disk.
fn cross_check_receipt(receipt: &std::path::Path, base: &std::path::Path) -> Result<(), String> {
    let text = std::fs::read_to_string(receipt).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("parse: {e}"))?;
    let claimed = v
        .get("base_fvecs_bytes")
        .and_then(|b| b.as_u64())
        .ok_or("receipt has no base_fvecs_bytes")?;
    let actual = std::fs::metadata(base).map_err(|e| format!("meta: {e}"))?.len();
    if claimed != actual {
        return Err(format!(
            "receipt claims base {claimed} bytes, on disk {actual} bytes (stale receipt \
             or modified corpus)"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    fn write_fvecs(path: &std::path::Path, n: usize, dim: usize) -> usize {
        let mut buf = Vec::new();
        for _ in 0..n {
            buf.extend_from_slice(&(dim as i32).to_le_bytes());
            for j in 0..dim {
                buf.extend_from_slice(&(j as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(path, &buf).unwrap();
        buf.len()
    }

    /// Drive stages 01-03 to get a real Inspection + ValidationReport.
    fn drive_upstream(g: &TempDir, dataset: &str, with_gt: bool) -> (PipelineCtx, Discovery, Inspection, ValidationReport) {
        let ds = g.dir.join(dataset);
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("base.fvecs"), 100, 8);
        write_fvecs(&ds.join("query.fvecs"), 5, 8);
        if with_gt {
            let mut buf = Vec::new();
            for i in 0..5 {
                buf.extend_from_slice(&4i32.to_le_bytes());
                for j in 0..4i32 {
                    buf.extend_from_slice(&((i * 4 + j) % 100).to_le_bytes());
                }
            }
            std::fs::write(ds.join("gt.ivecs"), buf).unwrap();
        }
        let cfg = PipelineConfig {
            dataset: dataset.into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        let val =
            super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap();
        (ctx, disc, insp, val)
    }

    #[test]
    fn fingerprints_originals_and_crosschecks_receipt() {
        let g = TempDir::new("px_stage04_full");
        let (ctx, disc, insp, val) = drive_upstream(&g, "set", true);
        let expected_bytes = std::fs::metadata(disc.dir.join("base.fvecs")).unwrap().len();
        std::fs::write(
            disc.dir.join("conversion_receipt.json"),
            format!(r#"{{"base_fvecs_bytes": {expected_bytes}}}"#),
        )
        .unwrap();
        let prep = run(&ctx, &disc, &insp, &val).unwrap();
        assert_eq!(prep.base_fp.size_bytes, expected_bytes);
        assert!(!prep.base_fp.hash.is_empty());
        assert!(prep.query_fp.is_some() && prep.gt_fp.is_some());
        assert!(!prep.converted);
        assert!(prep
            .notes
            .iter()
            .any(|n| n.contains("receipt cross-check passed")));
        // The prepared work dir exists under the RUN dir, not the dataset dir.
        assert!(ctx
            .run_dir
            .join("dataset")
            .join("prepared")
            .is_dir());
    }

    #[test]
    fn stale_receipt_warns_not_fails() {
        let g = TempDir::new("px_stage04_stale");
        let (ctx, disc, insp, val) = drive_upstream(&g, "set", false);
        std::fs::write(
            disc.dir.join("conversion_receipt.json"),
            r#"{"base_fvecs_bytes": 1}"#,
        )
        .unwrap();
        let prep = run(&ctx, &disc, &insp, &val).unwrap();
        assert!(ctx
            .warnings()
            .iter()
            .any(|w| w.contains("receipt mismatch")));
        let _ = prep;
    }
}
