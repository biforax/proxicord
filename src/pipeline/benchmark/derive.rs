//! Companion derivation for datasets that ship only a base corpus.
//!
//! A dataset folder may contain just one `.fvecs` file. Instead of refusing
//! the run, stage 02 derives what is missing:
//!
//! - **No query workload** — `derive_queries` rows are sampled deterministically
//!   from the base (evenly spaced across the corpus). Those rows become the
//!   workload and their own ids are excluded from their ground-truth rows.
//! - **No ground truth** — exact squared-L2 top-k over every base row,
//!   computed by brute force. This is the same definition stage 08 scores
//!   against: no approximation, no oracle sampling, no invented recall.
//!
//! Everything written lands in `<run_dir>/dataset/prepared/` with a
//! `derivation_receipt.json` recording the method, counts and source files.
//! The source dataset tree is never modified. The inspection record carries
//! [`super::DerivedInfo`], so validation, the manifest and the run summary
//! disclose exactly what was synthesized.
//!
//! Limits: fvecs/ivecs are the pipeline's formats. The engine has no bvecs
//! reader, so a `.bvecs`-only source is not converted here; a `.fvecs` base
//! corpus is required.

use super::event::RoleReport;
use super::{
    DerivedInfo, Discovery, ErrorKind, Inspection, PipelineCtx, PipelineError, PipelineStage,
};
use crate::engines::benchmark::load_fvecs;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DERIVED_QUERY_FILE: &str = "derived_query.fvecs";
pub const DERIVED_GT_FILE: &str = "derived_groundtruth.ivecs";
pub const DERIVED_RECEIPT_FILE: &str = "derivation_receipt.json";
/// The REDUCED base (the corpus minus the held-out query rows) — the file the
/// index is built over, so held-out queries are disjoint from the indexed
/// corpus by construction (the ann-benchmarks holdout standard; P1 fix).
pub const DERIVED_REDUCED_BASE_FILE: &str = "derived_base.fvecs";
/// The binary twin of the indexed corpus (1 bit per dimension at the
/// per-dim corpus mean — the engine's BinaryQuantizer threshold semantics),
/// generated alongside the derive so a base-only dataset yields the FULL
/// companion set: queries + GT ivecs + bvecs, all from the fvecs source of
/// truth.
pub const DERIVED_BVECS_FILE: &str = "derived_base.bvecs";
/// The derivation semantics VERSION. v1 sampled queries from the base and
/// only excluded each query's own id from its GT row — the INDEXED base still
/// contained the query rows, so the engine's self-row handling disagreed with
/// the GT (the live @1=0.0000 self-match signature). v2 = held-out tail rows
/// + the GT over the REDUCED base (disjoint by construction). Old boards
/// carry receipts without this version and are identifiable by that.
pub const DERIVATION_VERSION: u32 = 2;

/// Upper bounds for deliberate synthesis (misconfigured env cannot ask the
/// pipeline to allocate an unbounded oracle).
const MAX_DERIVE_QUERIES: usize = 100_000;
const MAX_DERIVE_TOPK: usize = 1_000;

/// Derive missing companions into the run's prepared workspace. Returns
/// `Some(info)` only when at least one file was synthesized.
pub fn run(
    ctx: &PipelineCtx,
    disc: &Discovery,
    insp: &mut Inspection,
) -> Result<Option<DerivedInfo>, PipelineError> {
    if !ctx.cfg.derive_missing {
        return Ok(None);
    }
    let stage = PipelineStage::Inspection;
    let (Some(dim), Some(base_n)) = (insp.base.dim, insp.base.records) else {
        return Ok(None);
    };
    if dim == 0 || base_n < 2 || insp.base.role.contains("truncated") {
        return Ok(None);
    }

    // Derive only when the role is genuinely absent. A present-but-corrupt
    // file must reach validation and be named there, never papered over.
    let query_present = match &insp.query {
        None => false,
        Some(q) if q.records == Some(0) => false,
        Some(q) if q.records.is_none() => return Ok(None),
        Some(q) if q.dim != Some(dim) => return Ok(None),
        Some(_) => true,
    };
    let need_query = !query_present;
    let need_gt = insp.gt.is_none();
    if !need_query && !need_gt {
        return Ok(None);
    }

    // If we must synthesize the workload, an existing GT cannot describe it.
    if need_query {
        if let Some(mut old) = insp.gt.take() {
            old.role = "gt (unused: queries were derived)".into();
            old.ambiguous = true;
            old.note =
                Some("existing ground truth does not correspond to the derived query set".into());
            insp.aux.push(old);
        }
    }

    let base_path = disc.dir.join(&insp.base.file);
    let prepared_dir = ctx.run_dir.join("dataset").join("prepared");
    std::fs::create_dir_all(&prepared_dir).map_err(|e| {
        PipelineError::new(
            stage,
            ErrorKind::Io,
            format!("prepared dir {}: {e}", prepared_dir.display()),
        )
    })?;

    let base = load_fvecs(&base_path, None).map_err(|e| {
        PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!("derive: load base {}: {e}", base_path.display()),
        )
    })?;
    if base.dim != dim || base.n as u64 != base_n {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!(
                "derive: base shape changed while inspecting ({}x{} vs {}x{})",
                base.n, base.dim, base_n, dim
            ),
        ));
    }

    // Query rows + their source ids (None = external query, no self exclusion).
    // HELD-OUT PATTERN (P1, v2): when the workload must be synthesized, the
    // queries are the corpus's TAIL rows and those rows are EXCLUDED from the
    // indexed base (the reduced base below) — disjointness by construction,
    // so the derived GT is the true top-k over the reduced base and can never
    // contain a self-match.
    let mut reduced_base_rows: Option<usize> = None;
    let (queries, self_ids, selection) = if need_query {
        let qn = ctx
            .cfg
            .derive_queries
            .clamp(1, MAX_DERIVE_QUERIES)
            .min(base.n.saturating_sub(1).max(1));
        let first_query_row = base.n - qn; // the held-out TAIL: rows [N-q, N)
        let rows = (first_query_row..base.n)
            .map(|id| base.row(id).to_vec())
            .collect::<Vec<_>>();
        reduced_base_rows = Some(first_query_row);
        (
            rows,
            vec![None; qn],
            format!(
                "held-out tail rows [{first_query_row}, {n}) of the corpus (v{DERIVATION_VERSION} \
                 semantics); the indexed base is the REDUCED corpus [0, {first_query_row})",
                n = base.n
            ),
        )
    } else {
        let q = insp.query.as_ref().expect("query present");
        let qpath = disc.dir.join(&q.file);
        let qf = load_fvecs(&qpath, None).map_err(|e| {
            PipelineError::new(
                stage,
                ErrorKind::MalformedFile,
                format!("derive: load query {}: {e}", qpath.display()),
            )
        })?;
        if qf.dim != dim || qf.n as u64 != q.records.unwrap_or(0) {
            return Err(PipelineError::new(
                stage,
                ErrorKind::MalformedFile,
                format!(
                    "derive: query shape changed while inspecting ({}x{} vs {:?}x{})",
                    qf.n, qf.dim, q.records, dim
                ),
            ));
        }
        let rows = (0..qf.n).map(|i| qf.row(i).to_vec()).collect::<Vec<_>>();
        (
            rows,
            vec![None; qf.n],
            format!("existing query workload ({})", qpath.display()),
        )
    };

    let qn = queries.len();
    let gt_topk_bound = match reduced_base_rows {
        Some(first_query_row) => first_query_row, // the reduced base holds [0, first_query_row)
        None => base.n,
    };
    let topk = ctx
        .cfg
        .derive_topk
        .clamp(1, MAX_DERIVE_TOPK)
        .min(gt_topk_bound.max(1));

    // Exact brute-force oracle. A bounded max-heap keeps the top-k per query
    // without materializing an n-distance vector. The search space is the
    // REDUCED base when the queries are held-out tail rows (v2: disjoint by
    // construction — no self exclusion needed); otherwise the full base with
    // the v1 self-id exclusion.
    let mut gt_rows: Vec<Vec<i32>> = Vec::with_capacity(qn);
    for (qi, query) in queries.iter().enumerate() {
        if qi % 8 == 0 && ctx.cancelled() {
            return Err(PipelineError::new(
                stage,
                ErrorKind::Cancelled,
                "cancelled while deriving exact ground truth",
            ));
        }
        let mut heap: BinaryHeap<Near> = BinaryHeap::with_capacity(topk + 1);
        for id in 0..gt_topk_bound {
            if self_ids[qi] == Some(id as u32) {
                continue;
            }
            let dist = sq_l2(query, base.row(id));
            if heap.len() < topk {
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
        let mut items = heap.into_vec();
        items.sort_by(|a, b| a.dist.total_cmp(&b.dist).then(a.id.cmp(&b.id)));
        gt_rows.push(items.iter().map(|n| n.id as i32).collect());
        if qi % 16 == 0 {
            ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                name: "derived_gt_queries".into(),
                value: (qi + 1) as f64,
                unit: crate::events::Unit::Count,
                kind: crate::events::MetricKind::Measured,
            });
        }
    }

    // Absolute paths matter: downstream stages join role files against the
    // dataset directory, and Path::join replaces the base only for absolute
    // paths. The results root may itself be relative (the CLI default is).
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let query_path = abs(&prepared_dir.join(DERIVED_QUERY_FILE));
    let gt_path = abs(&prepared_dir.join(DERIVED_GT_FILE));
    let receipt_path = abs(&prepared_dir.join(DERIVED_RECEIPT_FILE));
    let reduced_base_path = abs(&prepared_dir.join(DERIVED_REDUCED_BASE_FILE));
    let mut written_query: Option<PathBuf> = None;
    let mut written_reduced_base: Option<PathBuf> = None;
    if need_query {
        write_fvecs(&query_path, &queries)
            .map_err(|e| io_err(stage, "derived query", &query_path, e))?;
        written_query = Some(query_path.clone());
        // The REDUCED base: rows [0, first_query_row) — the file the index is
        // built over (stage04 points the build at it; the original is never
        // modified).
        let reduced_rows: Vec<Vec<f32>> = (0..reduced_base_rows.unwrap_or(0))
            .map(|id| base.row(id).to_vec())
            .collect();
        write_fvecs(&reduced_base_path, &reduced_rows)
            .map_err(|e| io_err(stage, "reduced base", &reduced_base_path, e))?;
        written_reduced_base = Some(reduced_base_path.clone());
    }
    write_ivecs(&gt_path, &gt_rows).map_err(|e| io_err(stage, "derived GT", &gt_path, e))?;

    // The binary twin (bvecs): the rows the INDEX will cover (the reduced
    // base under held-out derive, the full corpus otherwise), 1 bit per
    // dimension at the per-dim corpus mean — the same threshold semantics
    // as the engine's BinaryQuantizer::train.
    let indexed_rows: Vec<Vec<f32>> = if need_query {
        (0..reduced_base_rows.unwrap_or(0))
            .map(|id| base.row(id).to_vec())
            .collect()
    } else {
        (0..base.n).map(|id| base.row(id).to_vec()).collect()
    };
    let bvecs_path = abs(&prepared_dir.join(DERIVED_BVECS_FILE));
    write_bvecs(&bvecs_path, &indexed_rows, dim)
        .map_err(|e| io_err(stage, "derived binary twin", &bvecs_path, e))?;
    let dim_padded = dim.div_ceil(8) * 8;

    let method = if need_query {
        // v2 held-out semantics (P1).
        "held-out tail rows, exact brute-force L2 over the reduced base"
    } else {
        "exact squared-L2 top-k brute force over the base corpus"
    };
    let receipt = serde_json::json!({
        "generated_by": concat!("proxicord-benchmark-pipeline/", env!("CARGO_PKG_VERSION")),
        "derivation_version": DERIVATION_VERSION,
        "method": method,
        "queries_derived": need_query,
        "ground_truth_derived": true,
        "query_count": qn,
        "gt_topk": topk,
        // v2 held-out semantics: the corpus size, the base size (the REDUCED
        // corpus the index is built over), the query count.
        "corpus_rows": base.n,
        "base_rows": reduced_base_rows.unwrap_or(base.n),
        "held_out_queries": if need_query { Some(qn as u64) } else { None },
        "dim": dim,
        "query_selection": selection,
        "base_file": base_path.display().to_string(),
        "reduced_base_file": written_reduced_base.as_ref().map(|p| p.display().to_string()),
        "query_file": written_query.as_ref().map(|p| p.display().to_string()),
        "ground_truth_file": gt_path.display().to_string(),
        "binary_twin_file": bvecs_path.display().to_string(),
        "binary_twin_method": "1 bit per dimension at the per-dim corpus mean (the engine's BinaryQuantizer threshold)",
        "binary_twin_dim_padded": dim_padded,
        "binary_twin_rows": indexed_rows.len(),
        "created_at": super::compact_timestamp(),
    });
    let text = serde_json::to_string_pretty(&receipt).map_err(|e| {
        PipelineError::new(
            stage,
            ErrorKind::Internal,
            format!("serialize derivation receipt: {e}"),
        )
    })?;
    std::fs::write(&receipt_path, text)
        .map_err(|e| io_err(stage, "derivation receipt", &receipt_path, e))?;

    if need_query {
        insp.query = Some(RoleReport {
            file: query_path.display().to_string(),
            role: "query (derived)".into(),
            format: "fvecs (float32, derived)".into(),
            dim: Some(dim),
            records: Some(qn as u64),
            ambiguous: false,
            note: Some(format!(
                "derived from the base corpus ({}); receipt {}",
                base_path.display(),
                receipt_path.display()
            )),
        });
    }
    insp.query_n = Some(qn as u64);
    if need_gt {
        insp.gt = Some(RoleReport {
            file: gt_path.display().to_string(),
            role: "gt (derived)".into(),
            format: "ivecs (int32 ids, derived)".into(),
            dim: Some(topk),
            records: Some(qn as u64),
            ambiguous: false,
            note: Some(format!(
                "exact brute-force top-{topk}; receipt {}",
                receipt_path.display()
            )),
        });
    }
    insp.gt_topk = Some(topk);

    let info = DerivedInfo {
        queries_derived: need_query,
        ground_truth_derived: true,
        query_count: qn,
        gt_topk: topk,
        method: method.into(),
        receipt: receipt_path.clone(),
        derivation_version: Some(DERIVATION_VERSION),
        corpus_rows: Some(base.n as u64),
        base_rows: Some(reduced_base_rows.unwrap_or(base.n) as u64),
        prepared_base: written_reduced_base,
    };
    insp.derived = Some(info.clone());

    if need_query {
        ctx.warn(format!(
            "no query workload found: HELD-OUT derive (v{DERIVATION_VERSION}) — {qn} queries \
             are the corpus tail rows, the indexed base is the REDUCED corpus \
             ({} rows), and the exact top-{topk} L2 ground truth is computed over that \
             reduced base (self-free by disjointness); receipt {}",
            reduced_base_rows.unwrap_or(base.n),
            receipt_path.display()
        ));
    } else {
        ctx.warn(format!(
            "no ground truth found: derived exact top-{topk} L2 ground truth for {qn} existing \
             queries by brute force; receipt {}",
            receipt_path.display()
        ));
    }
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "derived_query_count".into(),
        value: qn as f64,
        unit: crate::events::Unit::Count,
        kind: crate::events::MetricKind::Measured,
    });
    ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
        name: "derived_gt_topk".into(),
        value: topk as f64,
        unit: crate::events::Unit::Count,
        kind: crate::events::MetricKind::Measured,
    });

    Ok(Some(info))
}

fn io_err(stage: PipelineStage, what: &str, path: &Path, e: std::io::Error) -> PipelineError {
    PipelineError::new(
        stage,
        ErrorKind::Io,
        format!("write {what} {}: {e}", path.display()),
    )
}

/// Exact squared-L2 distance, accumulated in f64 so the oracle is not
/// precision-limited by f32 summation.
pub(crate) fn sq_l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x as f64 - *y as f64;
            d * d
        })
        .sum()
}

/// Max-heap by distance (ties broken by larger id being "worse" so the
/// final ascending order is deterministic).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Near {
    pub(crate) dist: f64,
    pub(crate) id: u32,
}

impl PartialEq for Near {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Near {}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.id.cmp(&other.id))
    }
}

fn write_fvecs(path: &Path, rows: &[Vec<f32>]) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut out = std::io::BufWriter::new(file);
    for row in rows {
        out.write_all(&(row.len() as i32).to_le_bytes())?;
        for v in row {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()
}

fn write_ivecs(path: &Path, rows: &[Vec<i32>]) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut out = std::io::BufWriter::new(file);
    for row in rows {
        out.write_all(&(row.len() as i32).to_le_bytes())?;
        for id in row {
            out.write_all(&id.to_le_bytes())?;
        }
    }
    out.flush()
}

#[cfg(test)]
mod heldout_tests {
    use super::*;
    use crate::pipeline::benchmark::test_support::{make_ctx, TempDir};
    use crate::pipeline::benchmark::PipelineConfig;

    /// A 32-d toy corpus with a KNOWN true 1-NN by construction: row 0 is the
    /// odd one out; rows 1..N are near-duplicates of a single direction with
    /// decreasing perturbations — so the true 1-NN of the LAST row (row N-1)
    /// over the reduced base is row N-2 by construction, never the query's
    /// own row (disjointness).
    fn toy_corpus(n: usize) -> Vec<Vec<f32>> {
        let dim = 32;
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut v = vec![0.0f32; dim];
            if i == 0 {
                // the odd row (a different direction entirely)
                for c in 0..dim {
                    v[c] = if c % 2 == 0 { -1.0 } else { 1.0 };
                }
            } else {
                for c in 0..dim {
                    v[c] = 1.0 + 0.001 * (i as f32);
                }
            }
            rows.push(v);
        }
        rows
    }

    fn write_corpus(dir: &std::path::Path, rows: &[Vec<f32>]) -> PathBuf {
        let p = dir.join("base.fvecs");
        write_fvecs(&p, rows).unwrap();
        p
    }

    /// (a)+(b): the derived queries are the corpus TAIL rows, the reduced
    /// base excludes them (disjoint by row identity), and the GT rank-1 for
    /// the last query is its true neighbor (row N-2), never the query itself.
    #[test]
    fn derive_writes_the_bvecs_binary_twin() {
        // The owner's derive-chain ask: a base-only fvecs dataset yields
        // queries + GT ivecs + the bvecs binary twin, all receipted.
        let g = TempDir::new("px_derive_bvec");
        let n = 12usize;
        let corpus = toy_corpus(n);
        let base_path = write_corpus(&g.dir, &corpus);
        let cfg = PipelineConfig {
            dataset: base_path.display().to_string(),
            derive_queries: 3,
            derive_topk: 5,
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let mut insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        // stage02 runs the derive internally — the info rides in the
        // inspection (a second run() here would be a no-op: nothing left).
        let info = insp.derived.as_ref().expect("stage02 must derive").clone();
        let prepared = ctx.run_dir.join("dataset").join("prepared");
        let bvecs = prepared.join(DERIVED_BVECS_FILE);
        assert!(bvecs.is_file(), "the binary twin must exist");
        // The record layout: [i32 dim_padded][dim_padded/8 bytes] per row,
        // rows = the REDUCED base (n - derive_queries).
        let raw = std::fs::read(&bvecs).unwrap();
        let dim_padded = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        assert_eq!(dim_padded % 8, 0, "the padded dim is a byte multiple");
        let row_len = 4 + dim_padded / 8;
        assert_eq!(raw.len(), (n - 3) * row_len, "one record per indexed row");
        // The receipt names the twin.
        let receipt: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(prepared.join(DERIVED_RECEIPT_FILE)).unwrap(),
        )
        .unwrap();
        assert!(receipt["binary_twin_file"]
            .as_str()
            .unwrap()
            .ends_with("derived_base.bvecs"));
        assert_eq!(
            receipt["binary_twin_rows"].as_u64().unwrap(),
            (n - 3) as u64
        );
        let _ = info;
    }

    #[test]
    fn held_out_derive_is_disjoint_and_self_free() {
        let g = TempDir::new("px_derive_heldout");
        let n = 12usize;
        let corpus = toy_corpus(n);
        let base_path = write_corpus(&g.dir, &corpus);
        let cfg = PipelineConfig {
            dataset: base_path.display().to_string(),
            derive_queries: 3,
            derive_topk: 5,
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        // The discovery must see the base as a base (role probing by content).
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        // stage02 runs the derive internally — the info rides in the inspection.
        let info = insp.derived.as_ref().expect("derived").clone();

        // (a) disjointness by construction: the reduced base holds exactly
        // rows [0, N-q) and the queries are rows [N-q, N).
        assert_eq!(info.derivation_version, Some(DERIVATION_VERSION));
        assert_eq!(info.corpus_rows, Some(n as u64));
        assert_eq!(info.base_rows, Some((n - 3) as u64));
        let reduced = info.prepared_base.as_ref().expect("prepared reduced base");
        let rb = load_fvecs(reduced, None).unwrap();
        assert_eq!(rb.n, n - 3);
        let q = load_fvecs(
            &ctx.run_dir
                .join("dataset/prepared")
                .join(DERIVED_QUERY_FILE),
            None,
        )
        .unwrap();
        assert_eq!(q.n, 3);
        // row identity: the FIRST reduced row == corpus row 0; the LAST
        // reduced row == corpus row N-q-1; the queries == corpus rows N-q..N.
        for i in 0..rb.n {
            assert_eq!(rb.row(i), corpus[i].as_slice(), "reduced row {i}");
        }
        assert_eq!(rb.row(rb.n - 1), corpus[n - 4].as_slice());
        for (qi, qrow) in q.data.chunks(q.dim).enumerate() {
            assert_eq!(qrow, corpus[n - 3 + qi].as_slice(), "query {qi}");
        }

        // (b) the GT rank-1 for the LAST held-out query (corpus row N-1) is
        // the LAST REDUCED row (corpus row N-q-1 — the nearest surviving
        // neighbor by construction) — NOT the query's own row (which is not
        // in the reduced base at all).
        let gt = crate::engines::benchmark::load_ivecs(
            &ctx.run_dir.join("dataset/prepared").join(DERIVED_GT_FILE),
            None,
        )
        .unwrap();
        let last_gt: Vec<i32> = gt.data[(gt.n - 1) * gt.dim..gt.n * gt.dim].to_vec();
        assert_eq!(
            last_gt[0],
            (n - 4) as i32,
            "true 1-NN over the reduced base by construction"
        );
        assert!(
            !last_gt.contains(&((n - 1) as i32)),
            "the query's own row must never appear (it is not in the reduced base)"
        );
        // The receipt carries the v2 held-out semantics.
        let receipt = std::fs::read_to_string(info.receipt).unwrap();
        assert!(receipt.contains(r#""derivation_version": 2"#), "{receipt}");
        assert!(receipt.contains("held-out tail rows"), "{receipt}");
    }
}

/// Write a bvecs file: per row [i32 dim_padded][dim_padded/8 bytes], bit d
/// of byte b = dimension 8*b + d, set when the value exceeds the per-dim
/// corpus mean. `dim` below a byte multiple is padded with zero bits and
/// the PADDED dim is the record header (disclosed in the receipt).
fn write_bvecs(path: &Path, rows: &[Vec<f32>], dim: usize) -> std::io::Result<()> {
    let mut mean = vec![0.0f64; dim];
    for r in rows {
        for (d, v) in r.iter().enumerate().take(dim) {
            mean[d] += *v as f64;
        }
    }
    let n = rows.len().max(1) as f64;
    for m in mean.iter_mut() {
        *m /= n;
    }
    let dim_padded = dim.div_ceil(8) * 8;
    let bytes_per_row = dim_padded / 8;
    let mut out = Vec::with_capacity(rows.len() * (4 + bytes_per_row));
    for r in rows {
        out.extend_from_slice(&(dim_padded as i32).to_le_bytes());
        let mut packed = vec![0u8; bytes_per_row];
        for (d, v) in r.iter().enumerate().take(dim) {
            if (*v as f64) > mean[d] {
                packed[d / 8] |= 1 << (d % 8);
            }
        }
        out.extend_from_slice(&packed);
    }
    std::fs::write(path, &out)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::engines::benchmark::{load_fvecs, Ivecs};
    use crate::pipeline::benchmark::{
        stage01_discovery, stage02_inspection, stage03_validation, PipelineConfig,
    };

    fn write_fvecs_rows(path: &Path, rows: &[Vec<f32>]) {
        write_fvecs(path, rows).unwrap();
    }

    fn write_ivecs_rows(path: &Path, rows: &[Vec<i32>]) {
        write_ivecs(path, rows).unwrap();
    }

    fn brute(rows: &[Vec<f32>], query: &[f32], k: usize, skip: Option<usize>) -> Vec<i32> {
        let mut d: Vec<(f64, usize)> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != skip)
            .map(|(i, r)| (sq_l2(r, query), i))
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        d.into_iter().take(k).map(|(_, i)| i as i32).collect()
    }

    fn base_rows(n: usize, dim: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| (i as f32 * 0.5) + j as f32 * 0.25)
                    .collect()
            })
            .collect()
    }

    fn context(g: &TempDir, dataset: &str, queries: usize, topk: usize) -> PipelineCtx {
        make_ctx(
            PipelineConfig {
                dataset: dataset.into(),
                dataset_root: g.dir.clone(),
                derive_queries: queries,
                derive_topk: topk,
                default_subscribers: false,
                ..Default::default()
            },
            &g.dir.join("run"),
        )
    }

    #[test]
    fn base_only_dataset_gets_queries_and_exact_gt() {
        let g = TempDir::new("px_derive_baseonly");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        let rows = base_rows(20, 2);
        write_fvecs_rows(&ds.join("corpus.fvecs"), &rows);

        let ctx = context(&g, "set", 4, 3);
        let disc = stage01_discovery::run(&ctx).unwrap();
        let insp = stage02_inspection::run(&ctx, &disc).unwrap();
        let derived = insp.derived.as_ref().expect("companions derived");
        assert!(derived.queries_derived && derived.ground_truth_derived);
        assert_eq!(insp.query_n, Some(4));
        assert_eq!(insp.gt_topk, Some(3));
        assert!(derived.receipt.is_file());

        // The source dataset tree is untouched: still exactly one file.
        let names: Vec<String> = std::fs::read_dir(&ds)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["corpus.fvecs".to_string()]);

        // v2 held-out semantics: the queries are the corpus TAIL rows
        // [N-q, N) = rows 16..20 (q=4 of 20), and the GT is the exact oracle
        // over the REDUCED base (rows 0..16 — the held-out rows excluded).
        let q_path = PathBuf::from(&insp.query.as_ref().unwrap().file);
        let qf = load_fvecs(&q_path, None).unwrap();
        assert_eq!(qf.n, 4);
        for (i, id) in [16usize, 17, 18, 19].iter().enumerate() {
            assert_eq!(qf.row(i), rows[*id].as_slice(), "derived query {i}");
        }
        // The reduced base lands in the prepared workspace and is disjoint
        // from the queries by row identity.
        let rb_path = PathBuf::from(
            insp.derived
                .as_ref()
                .unwrap()
                .prepared_base
                .as_ref()
                .unwrap(),
        );
        let rb = load_fvecs(&rb_path, None).unwrap();
        assert_eq!(rb.n, 16);
        for (i, id) in (0..16usize).enumerate() {
            assert_eq!(rb.row(i), rows[id].as_slice(), "reduced row {i}");
        }

        // GT is the exact oracle over the REDUCED base (self-free by
        // disjointness — no self exclusion needed).
        let gt_path = PathBuf::from(&insp.gt.as_ref().unwrap().file);
        let gt = Ivecs::load(&gt_path, None).unwrap();
        assert_eq!(gt.dim, 3);
        assert_eq!(gt.n, 4);
        for (i, id) in [16usize, 17, 18, 19].iter().enumerate() {
            assert_eq!(
                gt.row(i),
                brute(&rows[..16], &rows[*id], 3, None).as_slice(),
                "gt row {i}"
            );
        }

        // Validation accepts the derived companions and recall is measurable.
        let val = stage03_validation::run(&ctx, &disc, &insp).unwrap();
        assert!(val.gt_usable);
        assert!(val
            .checks
            .iter()
            .all(|c| c.status != crate::events::CheckStatus::Fail));
    }

    #[test]
    fn existing_queries_get_exact_gt_without_being_rewritten() {
        let g = TempDir::new("px_derive_gt");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        let rows = base_rows(30, 3);
        write_fvecs_rows(&ds.join("base.fvecs"), &rows);
        // Non-zero first record: stage 02 classifies record files by their
        // first payload, and an all-zero vector is legitimately ambiguous.
        let queries = vec![
            vec![0.05, 0.1, 0.15],
            vec![3.25, 3.25, 3.25],
            vec![7.0, 7.25, 7.5],
        ];
        write_fvecs_rows(&ds.join("query.fvecs"), &queries);

        let ctx = context(&g, "set", 50, 5);
        let disc = stage01_discovery::run(&ctx).unwrap();
        let insp = stage02_inspection::run(&ctx, &disc).unwrap();
        let derived = insp.derived.as_ref().expect("GT derived");
        assert!(!derived.queries_derived, "existing queries must be kept");
        assert!(derived.ground_truth_derived);
        assert_eq!(insp.query.as_ref().unwrap().file, "query.fvecs");
        assert_eq!(insp.query_n, Some(3));

        let gt = Ivecs::load(&PathBuf::from(&insp.gt.as_ref().unwrap().file), None).unwrap();
        for (i, q) in queries.iter().enumerate() {
            assert_eq!(gt.row(i), brute(&rows, q, 5, None).as_slice());
        }
    }

    #[test]
    fn complete_dataset_is_not_touched() {
        let g = TempDir::new("px_derive_complete");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        let rows = base_rows(10, 2);
        write_fvecs_rows(&ds.join("base.fvecs"), &rows);
        write_fvecs_rows(&ds.join("query.fvecs"), &rows[0..2]);
        write_ivecs_rows(
            &ds.join("groundtruth.ivecs"),
            &vec![vec![0i32, 1], vec![1, 2]],
        );

        let ctx = context(&g, "set", 4, 2);
        let disc = stage01_discovery::run(&ctx).unwrap();
        let insp = stage02_inspection::run(&ctx, &disc).unwrap();
        assert!(insp.derived.is_none());
        assert!(!ctx.run_dir.join("dataset").join("prepared").exists());
    }

    #[test]
    fn derivation_can_be_disabled() {
        let g = TempDir::new("px_derive_off");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs_rows(&ds.join("corpus.fvecs"), &base_rows(8, 2));

        let mut cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        cfg.derive_missing = false;
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = stage01_discovery::run(&ctx).unwrap();
        let insp = stage02_inspection::run(&ctx, &disc).unwrap();
        assert!(insp.derived.is_none());
        assert!(insp.query.is_none());
    }
}
