//! Stage 02 — Dataset structure analysis.
//!
//! Probes every candidate file's RECORD STRUCTURE (headers, element types,
//! divisibility) — role detection NEVER comes from the extension alone. The
//! classic ambiguity is real: fvecs and ivecs share the same `[i32 dim][payload]`
//! framing and the same `.fvecs`/`.ivecs` spellings are used loosely in the
//! wild, so the inspector classifies by element semantics (float bits vs index
//! bits) and cross-checks roles against the corpus (a GT row is int ids inside
//! [0, base_n); a query block has the base's dim and a fraction of its rows).
//! When structure alone cannot decide, the role report says `ambiguous: true`
//! and why — it never guesses silently.

use super::{
    event::RoleReport, ErrorKind, FileCandidate, Inspection, PipelineCtx, PipelineError,
    PipelineStage,
};
use std::io::Read;

/// The record-header dim sanity bound (mirrors the engine's `fvecs_shape`):
/// a dim outside (0, 100_000] is not a vector record header.
const MAX_DIM: usize = 100_000;

pub fn run(ctx: &PipelineCtx, disc: &super::Discovery) -> Result<Inspection, PipelineError> {
    let stage = PipelineStage::Inspection;

    let mut reports: Vec<(String, RoleReport)> = Vec::new();
    for f in &disc.files {
        if f.ext.is_empty() && f.name.ends_with('/') {
            // A directory entry from discovery: not probeable, list as aux.
            reports.push((
                "aux".into(),
                RoleReport {
                    file: f.name.clone(),
                    role: "directory (not probed)".into(),
                    format: "directory".into(),
                    dim: None,
                    records: None,
                    ambiguous: false,
                    note: Some("subdirectories are not part of a dataset inventory".into()),
                },
            ));
            continue;
        }
        let probe = probe_file(f);
        let hint = probe.role.clone();
        reports.push((hint, probe));
    }

    // Role assignment: base = the record-structured float file with the most
    // records (content first, name hint as corroboration); query = same-dim
    // float file with fewer records; gt = int-index file whose ids fit in
    // [0, base_n). Everything else is aux.
    assign_roles(&mut reports);

    let mut base: Option<RoleReport> = None;
    let mut query: Option<RoleReport> = None;
    let mut gt: Option<RoleReport> = None;
    let mut aux = Vec::new();
    for (role, r) in reports {
        match role.as_str() {
            "base" => {
                if base.is_some() {
                    aux.push(dup_role(r, "base"));
                } else {
                    base = Some(r);
                }
            }
            "query" => {
                if query.is_some() {
                    aux.push(dup_role(r, "query"));
                } else {
                    query = Some(r);
                }
            }
            "gt" => {
                if gt.is_some() {
                    aux.push(dup_role(r, "gt"));
                } else {
                    gt = Some(r);
                }
            }
            _ => aux.push(r),
        }
    }

    let base = base.ok_or_else(|| {
        PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            format!(
                "no base vector corpus identified in {} (no record-structured float \
                 file with a sane header; see the per-file role reports)",
                disc.dir.display()
            ),
        )
    })?;

    let mut insp = Inspection {
        dim: base.dim,
        base_n: base.records,
        query_n: query.as_ref().and_then(|q| q.records),
        gt_topk: gt.as_ref().and_then(|g| g.dim),
        element_type: base.format.clone(),
        base,
        query,
        gt,
        aux,
        derived: None,
    };

    // A folder holding only a base corpus is a valid benchmark input: derive
    // the missing workload / exact ground truth into the run's prepared
    // workspace (disclosed in `insp.derived`). Complete datasets are untouched.
    super::derive::run(ctx, disc, &mut insp)?;

    Ok(insp)
}

/// One file's structural probe.
fn probe_file(f: &FileCandidate) -> RoleReport {
    if f.size_bytes == 0 {
        return RoleReport {
            file: f.name.clone(),
            role: "unknown".into(),
            format: "empty".into(),
            dim: None,
            records: None,
            ambiguous: true,
            note: Some("empty file".into()),
        };
    }

    // Magic-number formats first (structure, not extension).
    let mut head = [0u8; 8];
    let mut file = match std::fs::File::open(&f.path) {
        Ok(fh) => fh,
        Err(e) => {
            return RoleReport {
                file: f.name.clone(),
                role: "unknown".into(),
                format: "unreadable".into(),
                dim: None,
                records: None,
                ambiguous: true,
                note: Some(format!("open failed: {e}")),
            }
        }
    };
    let got = file.read(&mut head).unwrap_or(0);

    if got >= 4 && &head[0..4] == b"PAR1" {
        return RoleReport {
            file: f.name.clone(),
            role: "aux".into(),
            format: "parquet".into(),
            dim: None,
            records: None,
            ambiguous: false,
            note: Some(
                "columnar source shard; vector extraction goes through the conversion \
                 scripts (Rust pipeline does not re-implement parquet readers)"
                    .into(),
            ),
        };
    }
    if got >= 8 && head[0..4] == [0x89, b'H', b'D', b'F'] {
        return RoleReport {
            file: f.name.clone(),
            role: "aux".into(),
            format: "hdf5".into(),
            dim: None,
            records: None,
            ambiguous: false,
            note: Some("HDF5 container; the engine's readers consume fvecs/ivecs".into()),
        };
    }

    // Record-structured probe: [i32 dim][payload] framing.
    if got >= 4 {
        let hdr = i32::from_le_bytes([head[0], head[1], head[2], head[3]]);
        if hdr > 0 && (hdr as usize) <= MAX_DIM {
            let dim = hdr as usize;
            let row = 4 + 4 * dim as u64;
            if f.size_bytes >= row && f.size_bytes % row == 0 {
                let records = f.size_bytes / row;
                return probe_record_file(f, dim, records);
            }
            // Truncated/corrupt: keep the file in play as its name-claimed
            // role with the breakage disclosed, so VALIDATION refuses it by
            // name instead of the file silently degrading to "no GT".
            let lname = f.name.to_ascii_lowercase();
            let claimed = if lname.contains("gt")
                || lname.contains("groundtruth")
                || lname.contains("ground_truth")
            {
                "int-index (truncated)"
            } else if lname.contains("base") {
                "float-corpus (truncated)"
            } else {
                "unknown"
            };
            return RoleReport {
                file: f.name.clone(),
                role: claimed.into(),
                format: format!(
                    "record-structured? dim-hdr {dim} but size {} is not a whole number \
                     of {row}-byte records (truncated or corrupt)",
                    f.size_bytes
                ),
                dim: Some(dim),
                records: None,
                ambiguous: true,
                note: Some("size/record mismatch".into()),
            };
        }
    }

    // Text-ish probe: a JSON object/array start.
    if head[0] == b'{' || head[0] == b'[' {
        let fmt = match f.ext.as_str() {
            "jsonl" | "json" => f.ext.clone(),
            _ => "json-like".into(),
        };
        return RoleReport {
            file: f.name.clone(),
            role: "aux".into(),
            format: fmt,
            dim: None,
            records: None,
            ambiguous: false,
            note: Some("text/json content (docs, receipts, metadata)".into()),
        };
    }

    // Nothing structural matched: extension is a HINT but never a decision.
    RoleReport {
        file: f.name.clone(),
        role: "aux".into(),
        format: if f.ext.is_empty() {
            "opaque".into()
        } else {
            format!(".{} (unprobed)", f.ext)
        },
        dim: None,
        records: None,
        ambiguous: true,
        note: Some("no known record structure; extension alone does not assign a role".into()),
    }
}

/// Classify a record-structured file by element semantics.
fn probe_record_file(f: &FileCandidate, dim: usize, records: u64) -> RoleReport {
    // Read the first record's payload and interpret it both ways.
    let mut rec = vec![0u8; 4 + 4 * dim];
    let ok = std::fs::File::open(&f.path)
        .and_then(|mut fh| fh.read_exact(&mut rec))
        .is_ok();
    if !ok {
        return RoleReport {
            file: f.name.clone(),
            role: "unknown".into(),
            format: "record-structured (unreadable)".into(),
            dim: Some(dim),
            records: Some(records),
            ambiguous: true,
            note: Some("first record unreadable".into()),
        };
    }
    let payload = &rec[4..];
    let as_f32: Vec<f32> = payload
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let as_i32: Vec<i32> = payload
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    // Float evidence: finite AND in a physically sane magnitude band
    // (|v| > 1e-30 excludes int-bit patterns, which are denormals).
    let float_evidence = as_f32
        .iter()
        .all(|v| v.is_finite() && (v.abs() > 1e-30 || *v == 0.0));
    let tiny_or_zero = as_f32.iter().all(|v| v.abs() < 1e-30);
    // Int-index evidence: non-negative, and not absurdly large for an id.
    let int_evidence = as_i32.iter().all(|v| *v >= 0) && as_i32.iter().any(|v| *v > 0);

    if float_evidence && !tiny_or_zero {
        RoleReport {
            file: f.name.clone(),
            role: "float-corpus".into(),
            format: "fvecs (float32)".into(),
            dim: Some(dim),
            records: Some(records),
            ambiguous: false,
            note: None,
        }
    } else if tiny_or_zero && int_evidence {
        RoleReport {
            file: f.name.clone(),
            role: "int-index".into(),
            format: "ivecs (int32 ids)".into(),
            dim: Some(dim),
            records: Some(records),
            ambiguous: false,
            note: None,
        }
    } else {
        RoleReport {
            file: f.name.clone(),
            role: "unknown".into(),
            format: "record-structured (mixed evidence)".into(),
            dim: Some(dim),
            records: Some(records),
            ambiguous: true,
            note: Some(format!(
                "float-evidence={float_evidence} int-evidence={int_evidence}; \
                 element semantics unclear from the first record"
            )),
        }
    }
}

/// Content-first role assignment with name corroboration and disclosed
/// ambiguity. The largest float corpus is the base; a smaller same-dim float
/// file is the query workload; an int-index file with a plausible topk dim is
/// GT (ids validated against [0, base_n) in stage 03).
///
/// Priority rule: when several same-dim smaller float corpora exist (e.g. a
/// `sift_learn.fvecs` calibration block next to the real query file), the file
/// whose NAME says 'query' wins; a content-only inference is taken last and
/// always marked ambiguous. A name hint alone never wins over content — a
/// file named `query` with base-scale record count stays aux with a note.
fn assign_roles(reports: &mut Vec<(String, RoleReport)>) {
    // The base: most records among float corpora.
    let base_idx = reports
        .iter()
        .enumerate()
        .filter(|(_, (_, r))| {
            r.format.starts_with("fvecs") && r.records.is_some() && r.records.unwrap_or(0) > 0
        })
        .max_by_key(|(_, (_, r))| r.records.unwrap_or(0))
        .map(|(i, _)| i);
    // A structurally-truncated file that CLAIMS the base role outranks the
    // healthy largest corpus: the corruption must be surfaced by validation,
    // never buried under a healthy stand-in.
    let claimed_base = reports
        .iter()
        .position(|(_, r)| r.role.contains("float-corpus (truncated)"));
    let base_idx = claimed_base.or(base_idx);

    if let Some(bi) = base_idx {
        let base_dim = reports[bi].1.dim.unwrap_or(0);
        let base_n = reports[bi].1.records.unwrap_or(0);
        let base_name = reports[bi].1.file.to_ascii_lowercase();
        reports[bi].0 = "base".into();
        // Keep the truncation marker visible in the role itself (validation
        // and the manifest read this field).
        let was_truncated = reports[bi].1.role.contains("truncated");
        reports[bi].1.role = if was_truncated {
            "base (truncated)".into()
        } else {
            "base".into()
        };
        // Ambiguity disclosure: a base whose NAME disagrees with its content.
        if !base_name.contains("base") {
            reports[bi].1.ambiguous = true;
            reports[bi].1.note = Some(format!(
                "largest float corpus became the base, but its name does not say 'base' ({})",
                reports[bi].1.file
            ));
        }

        // Query candidates: same-dim, fewer records, float content.
        let named_query = reports.iter().position(|(_, r)| {
            r.format.starts_with("fvecs")
                && r.dim == Some(base_dim)
                && r.records.unwrap_or(0) < base_n
                && r.file.to_ascii_lowercase().contains("query")
        });
        let mut query_assigned = false;
        for (i, (hint, r)) in reports.iter_mut().enumerate() {
            if !r.format.starts_with("fvecs") || r.records.is_none() || i == bi {
                continue;
            }
            let same_dim = r.dim == Some(base_dim);
            let fewer = r.records.unwrap_or(0) < base_n;
            if !(same_dim && fewer) {
                continue;
            }
            let is_named = named_query == Some(i);
            if !query_assigned && (is_named || named_query.is_none()) {
                *hint = "query".into();
                r.role = "query".into();
                query_assigned = true;
                if !is_named {
                    r.ambiguous = true;
                    r.note = Some(format!(
                        "same-dim smaller float corpus -> query workload, but the name does \
                         not say 'query' ({})",
                        r.file
                    ));
                }
            } else {
                if !r.ambiguous {
                    r.ambiguous = true;
                    r.note = Some(format!(
                        "same-dim smaller float corpus, but another file holds the query \
                         role ({})",
                        r.file
                    ));
                }
            }
        }

        // A float corpus NAMED 'query' wins the role even when its dim
        // disagrees with the base (validation names the mismatch — check 3).
        if !query_assigned {
            if let Some(qi) = reports.iter().position(|(_, r)| {
                r.format.starts_with("fvecs")
                    && r.file.to_ascii_lowercase().contains("query")
                    && r.records.unwrap_or(0) > 0
            }) {
                reports[qi].0 = "query".into();
                reports[qi].1.role = "query".into();
                reports[qi].1.ambiguous = true;
                reports[qi].1.note = Some(
                    "named 'query' but its dim differs from the base — validation must rule \
                     on the mismatch"
                        .into(),
                );
            }
        }

        // GT: int-index files (including structurally-truncated ones that
        // claim the role — validation refuses those by name; see stage 03).
        for (hint, r) in reports.iter_mut() {
            let was_truncated = r.role.contains("truncated");
            let claimed_gt = was_truncated
                && (r.file.to_ascii_lowercase().contains("gt")
                    || r.file.to_ascii_lowercase().contains("groundtruth")
                    || r.file.to_ascii_lowercase().contains("ground_truth"));
            if r.format.starts_with("ivecs") || claimed_gt {
                let name = r.file.to_ascii_lowercase();
                if name.contains("gt")
                    || name.contains("groundtruth")
                    || name.contains("ground_truth")
                {
                    *hint = "gt".into();
                    r.role = if was_truncated && !r.format.starts_with("ivecs") {
                        "gt (truncated)".into()
                    } else {
                        "gt".into()
                    };
                } else {
                    // Content alone: an int-index file next to a corpus is the
                    // GT by elimination, but say the name did not confirm.
                    *hint = "gt".into();
                    r.role = "gt".into();
                    r.ambiguous = true;
                    r.note = Some(format!(
                        "int-index file -> ground truth by elimination, but the name does not \
                         say 'gt' ({})",
                        r.file
                    ));
                }
            }
        }
    }
}

/// Duplicate-role demotion (two base-shaped files: the second becomes aux).
fn dup_role(r: RoleReport, role: &str) -> RoleReport {
    RoleReport {
        ambiguous: true,
        note: Some(format!(
            "a second candidate claimed the '{role}' role; the first (largest) won — \
             this file is aux until disambiguated"
        )),
        ..r
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    /// Write a fvecs file: n records of [i32 dim][f32 x dim].
    fn write_fvecs(path: &std::path::Path, n: usize, dim: usize, fill: f32) {
        let mut buf = Vec::with_capacity(n * (4 + 4 * dim));
        for _ in 0..n {
            buf.extend_from_slice(&(dim as i32).to_le_bytes());
            for j in 0..dim {
                buf.extend_from_slice(&(fill + j as f32 * 0.25).to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    /// Write an ivecs file: n records of [i32 dim][i32 x dim].
    fn write_ivecs(path: &std::path::Path, n: usize, topk: usize, max_id: i32) {
        let mut buf = Vec::with_capacity(n * (4 + 4 * topk));
        for i in 0..n {
            buf.extend_from_slice(&(topk as i32).to_le_bytes());
            for j in 0..topk {
                let id = ((i * 7 + j * 13) % max_id.max(1) as usize) as i32;
                buf.extend_from_slice(&id.to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    fn discover(dir: &std::path::Path, dataset: &str) -> super::super::Discovery {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            let p = e.path();
            let meta = e.metadata().unwrap();
            files.push(FileCandidate {
                name: e.file_name().to_string_lossy().into_owned(),
                path: p.clone(),
                size_bytes: meta.len(),
                ext: p
                    .extension()
                    .map(|x| x.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default(),
            });
        }
        files.sort_by(|a, b| a.name.cmp(&b.name));
        super::super::Discovery {
            dataset: dataset.into(),
            dir: dir.to_path_buf(),
            files,
        }
    }

    #[test]
    fn classifies_a_complete_dataset_by_content() {
        let g = TempDir::new("px_stage02");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("corpus_base.fvecs"), 500, 16, 0.5);
        write_fvecs(&ds.join("corpus_query.fvecs"), 20, 16, 0.25);
        write_ivecs(&ds.join("corpus_gt.ivecs"), 20, 10, 500);
        std::fs::write(ds.join("receipt.json"), b"{\"ok\":true}").unwrap();

        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let insp = run(&ctx, &discover(&ds, "set")).unwrap();
        assert_eq!(insp.base.role, "base");
        assert_eq!(insp.dim, Some(16));
        assert_eq!(insp.base_n, Some(500));
        assert_eq!(insp.query_n, Some(20));
        assert_eq!(insp.gt_topk, Some(10));
        assert!(insp.query.is_some());
        assert!(insp.gt.is_some());
        assert_eq!(insp.gt.as_ref().unwrap().format, "ivecs (int32 ids)");
        // The json receipt is aux, not guessed into a vector role.
        assert!(insp.aux.iter().any(|r| r.format.contains("json")));
    }

    #[test]
    fn missing_base_is_a_named_error() {
        let g = TempDir::new("px_stage02_nobase");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("notes.txt"), b"not a vector file at all").unwrap();
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let err = run(&ctx, &discover(&ds, "set")).unwrap_err();
        assert_eq!(err.kind, ErrorKind::MalformedFile);
    }

    #[test]
    fn truncated_record_is_reported_not_guessed() {
        let g = TempDir::new("px_stage02_trunc");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        // 4-dim records would be 20 bytes; write 23 (truncated).
        let mut buf = Vec::new();
        buf.extend_from_slice(&4i32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 16]);
        buf.extend_from_slice(&[0u8; 3]);
        std::fs::write(ds.join("base.fvecs"), buf).unwrap();
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        // Inspection keeps the truncated base IN PLAY under its claimed role
        // (so validation refuses it BY NAME instead of the file silently
        // degrading into "no corpus"): the role report is ambiguous with the
        // truncation note.
        let insp = run(&ctx, &discover(&ds, "set")).unwrap();
        assert_eq!(insp.base.file, "base.fvecs");
        assert!(insp.base.ambiguous);
        assert!(insp.base.role.contains("truncated"));
        // And validation refuses it with the named size check.
        let disc = discover(&ds, "set");
        let err = super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap_err();
        assert!(err.message.contains("records_size_consistent"), "{err}");
    }

    #[test]
    fn named_query_beats_same_dim_learn_block() {
        // The sift1m shape: base 1M, a learn block (same dim, 1024 rows) and
        // the real query file. The learn block must NOT take the query role.
        let g = TempDir::new("px_stage02_learn");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        write_fvecs(&ds.join("sift_base.fvecs"), 2000, 128, 0.5);
        write_fvecs(&ds.join("sift_learn.fvecs"), 100, 128, 0.4);
        write_fvecs(&ds.join("sift_query.fvecs"), 10, 128, 0.3);
        write_ivecs(&ds.join("sift_groundtruth.ivecs"), 10, 100, 2000);
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let insp = run(&ctx, &discover(&ds, "set")).unwrap();
        let q = insp.query.unwrap();
        assert_eq!(q.file, "sift_query.fvecs");
        assert!(!q.ambiguous);
        // The learn block stays aux with a disclosure note.
        assert!(insp
            .aux
            .iter()
            .any(|r| r.file == "sift_learn.fvecs" && r.ambiguous));
    }

    #[test]
    fn huge_dim_header_is_not_a_vector_record() {
        let g = TempDir::new("px_stage02_huge");
        let ds = g.dir.join("set");
        std::fs::create_dir_all(&ds).unwrap();
        // Header claims dim 2_000_000 (> MAX_DIM): not a record file.
        let mut buf = Vec::new();
        buf.extend_from_slice(&2_000_000i32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 64]);
        std::fs::write(ds.join("weird.bin"), buf).unwrap();
        std::fs::write(ds.join("base.fvecs"), {
            let mut b = Vec::new();
            b.extend_from_slice(&4i32.to_le_bytes());
            for j in 0..4i32 {
                b.extend_from_slice(&(j as f32 * 0.5).to_le_bytes());
            }
            b
        })
        .unwrap();
        let cfg = PipelineConfig {
            dataset: "set".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let insp = run(&ctx, &discover(&ds, "set")).unwrap();
        // The weird file is aux/unknown, NOT a role candidate.
        assert!(insp
            .aux
            .iter()
            .any(|r| r.file == "weird.bin" && r.ambiguous));
        assert_eq!(insp.dim, Some(4));
    }
}
