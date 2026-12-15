//! Benchmark Engine (blueprint §10.10 / §26).
//!
//! Loads real ANN datasets (fvecs/ivecs), builds the index, and measures the
//! blueprint's validation gates (blueprint §30.2 / §32): recall@10/@100,
//! QPS with `workers` threads, p50/p95/p99 latency, index size, and RSS —
//! compared against the stretch targets.

use crate::core::types::Query;
use crate::engines::execution::ExecutionEngine;
use crate::engines::index::IvfIndex;
use crate::engines::routing::RoutingEngine;
use crate::engines::validation::recall_at;
use crate::events::StageGuard;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Dataset loaders (fvecs / ivecs)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum DatasetError {
    Io(std::io::Error),
    InvalidFormat(&'static str),
    /// Cancellation was requested; loading stopped at a record boundary.
    Cancelled,
}

impl std::fmt::Display for DatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DatasetError::Io(e) => write!(f, "dataset io: {e}"),
            DatasetError::InvalidFormat(m) => write!(f, "invalid dataset: {m}"),
            DatasetError::Cancelled => write!(f, "cancelled at a record boundary"),
        }
    }
}

impl std::error::Error for DatasetError {}

impl From<std::io::Error> for DatasetError {
    fn from(e: std::io::Error) -> Self {
        DatasetError::Io(e)
    }
}

pub struct Fvecs {
    pub dim: usize,
    pub data: Vec<f32>,
    pub n: usize,
}

impl Fvecs {
    pub fn load(path: &Path, max_vectors: Option<usize>) -> Result<Self, DatasetError> {
        let file_size = std::fs::metadata(path).map_err(DatasetError::Io)?.len();
        if file_size < 4 {
            return Err(DatasetError::InvalidFormat("empty fvecs file"));
        }
        let mut file = File::open(path)?;
        let mut r = BufReader::with_capacity(8 * 1024 * 1024, &mut file);
        let mut dim: Option<usize> = None;
        let mut data: Vec<f32> = Vec::new();
        let mut n = 0usize;
        let mut header = [0u8; 4];
        loop {
            if let Some(limit) = max_vectors {
                if n >= limit {
                    break;
                }
            }
            match r.read_exact(&mut header) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let d = i32::from_le_bytes(header);
            if d <= 0 {
                return Err(DatasetError::InvalidFormat("non-positive vector dim"));
            }
            let d = d as usize;
            if let Some(exp) = dim {
                if d != exp {
                    return Err(DatasetError::InvalidFormat(
                        "inconsistent dim across records",
                    ));
                }
            } else {
                dim = Some(d);
            }
            let mut buf = vec![0u8; d * 4];
            r.read_exact(&mut buf)?;
            for chunk in buf.chunks_exact(4) {
                data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            n += 1;
            if n.is_multiple_of(65536) {
                if crate::events::check_cancel() {
                    return Err(DatasetError::Cancelled);
                }
                crate::events::emit(crate::events::Event::Progress {
                    stage: crate::events::stages::DATASET_LOAD.into(),
                    completed: n as u64,
                    total: max_vectors.map(|m| m as u64),
                    unit: Some(crate::events::Unit::Vectors),
                });
            }
        }
        let dim = dim.ok_or(DatasetError::InvalidFormat("empty fvecs file"))?;
        Ok(Self { dim, data, n })
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

pub struct Ivecs {
    pub dim: usize,
    pub data: Vec<i32>,
    pub n: usize,
}

impl Ivecs {
    pub fn load(path: &Path, max_vectors: Option<usize>) -> Result<Self, DatasetError> {
        let mut file = File::open(path)?;
        let mut r = BufReader::with_capacity(8 * 1024 * 1024, &mut file);
        let mut dim: Option<usize> = None;
        let mut data: Vec<i32> = Vec::new();
        let mut n = 0usize;
        let mut header = [0u8; 4];
        loop {
            if let Some(limit) = max_vectors {
                if n >= limit {
                    break;
                }
            }
            match r.read_exact(&mut header) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let d = i32::from_le_bytes(header);
            if d <= 0 {
                return Err(DatasetError::InvalidFormat("non-positive dim"));
            }
            let d = d as usize;
            if let Some(exp) = dim {
                if d != exp {
                    return Err(DatasetError::InvalidFormat("inconsistent dim"));
                }
            } else {
                dim = Some(d);
            }
            let mut buf = vec![0u8; d * 4];
            r.read_exact(&mut buf)?;
            for chunk in buf.chunks_exact(4) {
                data.push(i32::from_le_bytes(chunk.try_into().unwrap()));
            }
            n += 1;
            if n.is_multiple_of(65536) {
                if crate::events::check_cancel() {
                    return Err(DatasetError::Cancelled);
                }
                crate::events::emit(crate::events::Event::Progress {
                    stage: crate::events::stages::GROUND_TRUTH_LOAD.into(),
                    completed: n as u64,
                    total: max_vectors.map(|m| m as u64),
                    unit: Some(crate::events::Unit::Vectors),
                });
            }
        }
        let dim = dim.ok_or(DatasetError::InvalidFormat("empty ivecs file"))?;
        Ok(Self { dim, data, n })
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[i32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

// ---------------------------------------------------------------------------
// M8-P5: mmap-backed dataset readers (64-bit offsets, zero-copy row views)
// ---------------------------------------------------------------------------

/// M8-P5: `L2_MMAP=1` routes the harness dataset loaders through the mmap
/// readers (materialized rows). Default stays the proven in-memory path
/// (rollback contract from the plan).
pub fn mmap_loader_enabled() -> bool {
    std::env::var("L2_MMAP")
        .map(|v| v == "1" || v == "true" || v == "on")
        .unwrap_or(false)
}

/// Read-only mmap view of an fvecs file (uniform-dimension records:
/// `[i32 dim][dim f32]` repeated).
///
/// Follows the faiss fvecs convention: `dim` is read from the FIRST record
/// and `n` is derived from the file size (`len / stride`), NOT validated per
/// record — this is what makes a sparse >4 GiB file (zero-filled interior
/// records) a valid input and keeps open() O(1) in file size. All offsets are
/// computed in `u64` so files beyond the 4 GiB u32 boundary are fully
/// addressable (`record_offset`). Row views are zero-copy on little-endian
/// targets (fvecs is little-endian; all supported hardware is LE);
/// big-endian targets must use `read_row_owned`/`read_rows` which swap.
pub struct MappedFvecs {
    map: crate::utils::mmap::Mmap,
    dim: usize,
    stride: u64,
    n: usize,
}

impl MappedFvecs {
    pub fn open(path: &Path) -> Result<Self, DatasetError> {
        let file = File::open(path)?;
        let len = file.metadata().map_err(DatasetError::Io)?.len();
        if len < 4 {
            return Err(DatasetError::InvalidFormat("empty fvecs file"));
        }
        let map = crate::utils::mmap::Mmap::map_readonly(file).map_err(DatasetError::Io)?;
        let d = i32::from_le_bytes(map.as_bytes()[..4].try_into().unwrap());
        if d <= 0 {
            return Err(DatasetError::InvalidFormat("non-positive vector dim"));
        }
        let dim = d as usize;
        let stride = 4u64 + (dim as u64) * 4;
        if len % stride != 0 {
            return Err(DatasetError::InvalidFormat(
                "file length is not a whole number of fvecs records",
            ));
        }
        let n = (len / stride) as usize;
        Ok(Self {
            map,
            dim,
            stride,
            n,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }

    /// Byte offset of record `i` in the file, in `u64` (the M8-P5 64-bit
    /// offset surface: files past the 4 GiB boundary must never truncate
    /// here).
    pub fn record_offset(&self, i: usize) -> u64 {
        4 + (i as u64) * self.stride
    }

    /// Zero-copy row view (little-endian targets; the byte layout of an
    /// fvecs record matches f32 memory order on LE).
    #[cfg(target_endian = "little")]
    pub fn row(&self, i: usize) -> &[f32] {
        assert!(i < self.n, "row {i} out of range (n={})", self.n);
        let off = self.record_offset(i) as usize;
        // SAFETY: `off` is 4-aligned (stride is a multiple of 4), the region
        // `off..off + dim*4` is inside the mapping (i < n and n = len/stride),
        // and the mapping is alive for `self`. f32 alignment (4) holds.
        unsafe {
            std::slice::from_raw_parts(
                self.map.as_bytes().as_ptr().add(off) as *const f32,
                self.dim,
            )
        }
    }

    /// Copy one row, byte-order-correct on every target.
    pub fn read_row_owned(&self, i: usize) -> Result<Vec<f32>, DatasetError> {
        if i >= self.n {
            return Err(DatasetError::InvalidFormat("row index out of range"));
        }
        #[cfg(target_endian = "little")]
        {
            Ok(self.row(i).to_vec())
        }
        #[cfg(not(target_endian = "little"))]
        {
            let off = self.record_offset(i) as usize;
            let bytes = &self.map.as_bytes()[off..off + self.dim * 4];
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
    }

    /// Copy `count` rows starting at `start` (chunked access for streaming
    /// consumers; byte-order-correct everywhere).
    pub fn read_rows(&self, start: usize, count: usize) -> Result<Vec<f32>, DatasetError> {
        let end = start.saturating_add(count).min(self.n);
        let mut out = Vec::with_capacity(end.saturating_sub(start) * self.dim);
        for i in start..end {
            out.extend_from_slice(&self.read_row_owned(i)?);
        }
        Ok(out)
    }

    /// Materialize into the owned `Fvecs` layout (used by the `L2_MMAP=1`
    /// harness path and by the mmap equivalence mode).
    pub fn materialize(&self, max_vectors: Option<usize>) -> Result<Fvecs, DatasetError> {
        let n = max_vectors.map(|m| m.min(self.n)).unwrap_or(self.n);
        let data = self.read_rows(0, n)?;
        Ok(Fvecs {
            dim: self.dim,
            data,
            n,
        })
    }
}

/// Read-only mmap view of an ivecs file (`[i32 dim][dim i32]` records); same
/// conventions and 64-bit offset rules as `MappedFvecs`.
pub struct MappedIvecs {
    map: crate::utils::mmap::Mmap,
    dim: usize,
    stride: u64,
    n: usize,
}

impl MappedIvecs {
    pub fn open(path: &Path) -> Result<Self, DatasetError> {
        let file = File::open(path)?;
        let len = file.metadata().map_err(DatasetError::Io)?.len();
        if len < 4 {
            return Err(DatasetError::InvalidFormat("empty ivecs file"));
        }
        let map = crate::utils::mmap::Mmap::map_readonly(file).map_err(DatasetError::Io)?;
        let d = i32::from_le_bytes(map.as_bytes()[..4].try_into().unwrap());
        if d <= 0 {
            return Err(DatasetError::InvalidFormat("non-positive vector dim"));
        }
        let dim = d as usize;
        let stride = 4u64 + (dim as u64) * 4;
        if len % stride != 0 {
            return Err(DatasetError::InvalidFormat(
                "file length is not a whole number of ivecs records",
            ));
        }
        let n = (len / stride) as usize;
        Ok(Self {
            map,
            dim,
            stride,
            n,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn record_offset(&self, i: usize) -> u64 {
        4 + (i as u64) * self.stride
    }

    #[cfg(target_endian = "little")]
    pub fn row(&self, i: usize) -> &[i32] {
        assert!(i < self.n, "row {i} out of range (n={})", self.n);
        let off = self.record_offset(i) as usize;
        // SAFETY: as MappedFvecs::row (stride multiple of 4, i32 alignment 4,
        // region inside the mapping, alive for `self`).
        unsafe {
            std::slice::from_raw_parts(
                self.map.as_bytes().as_ptr().add(off) as *const i32,
                self.dim,
            )
        }
    }

    pub fn read_row_owned(&self, i: usize) -> Result<Vec<i32>, DatasetError> {
        if i >= self.n {
            return Err(DatasetError::InvalidFormat("row index out of range"));
        }
        #[cfg(target_endian = "little")]
        {
            Ok(self.row(i).to_vec())
        }
        #[cfg(not(target_endian = "little"))]
        {
            let off = self.record_offset(i) as usize;
            let bytes = &self.map.as_bytes()[off..off + self.dim * 4];
            Ok(bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
    }

    pub fn materialize(&self, max_vectors: Option<usize>) -> Result<Ivecs, DatasetError> {
        let n = max_vectors.map(|m| m.min(self.n)).unwrap_or(self.n);
        let mut data = Vec::with_capacity(n * self.dim);
        for i in 0..n {
            data.extend_from_slice(&self.read_row_owned(i)?);
        }
        Ok(Ivecs {
            dim: self.dim,
            data,
            n,
        })
    }
}

/// `L2_MMAP=1`-aware fvecs loader: mmap + materialize when enabled, the
/// proven in-memory path otherwise.
pub fn load_fvecs(path: &Path, max_vectors: Option<usize>) -> Result<Fvecs, DatasetError> {
    let fv = if mmap_loader_enabled() {
        MappedFvecs::open(path)?.materialize(max_vectors)?
    } else {
        Fvecs::load(path, max_vectors)?
    };
    Ok(pad_fvecs_for_subdim(fv))
}

/// `L2_SUBDIM`-aware zero-padding: when the vector dim is not a multiple of
/// the PQ subdim (100-d glove at subdim 8, for example), pad every vector
/// with zeros to the next multiple. Zero dims contribute exactly 0 to L2
/// distances and to unit-normalised cosine rankings, so recall semantics are
/// unchanged; the PQ gains all-zero subvectors that compress to a single
/// codeword. Without this, dim % subdim != 0 cannot tile the quantizer.
fn pad_fvecs_for_subdim(mut fv: Fvecs) -> Fvecs {
    let Some(sub) = std::env::var("L2_SUBDIM")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    else {
        return fv;
    };
    let rem = fv.dim % sub;
    if rem == 0 || fv.dim == 0 || fv.n == 0 {
        return fv;
    }
    let pad = sub - rem;
    let new_dim = fv.dim + pad;
    let mut data = Vec::with_capacity(fv.n * new_dim);
    for row in fv.data.chunks(fv.dim) {
        data.extend_from_slice(row);
        data.extend(std::iter::repeat_n(0.0f32, pad));
    }
    fv.data = data;
    fv.dim = new_dim;
    fv
}

/// `L2_MMAP=1`-aware ivecs loader.
pub fn load_ivecs(path: &Path, max_vectors: Option<usize>) -> Result<Ivecs, DatasetError> {
    if mmap_loader_enabled() {
        return MappedIvecs::open(path)?.materialize(max_vectors);
    }
    Ivecs::load(path, max_vectors)
}

/// Resolve a dataset directory: local `datasets/<name>` is the canonical tree.
/// Dataset-name -> directory aliases (the hybrid test lane's dataset key
/// `dbpedia-openai` lives in the HuggingFace directory `dbpedia-openai-100k`).
pub fn resolve_dataset_dir(dataset_dir: &str, name: &str) -> PathBuf {
    let dir_name = match name {
        "dbpedia-openai" => "dbpedia-openai-100k",
        other => other,
    };
    let local = Path::new(dataset_dir).join(dir_name);
    if local.join("base.fvecs").exists() || local.join("sift_base.fvecs").exists() {
        return local;
    }
    local
}

/// (base, query, groundtruth) file names for a KNOWN dataset.
fn named_dataset_files(name: &str) -> (String, String, String) {
    if name == "sift1m" {
        (
            "sift_base.fvecs".to_string(),
            "sift_query.fvecs".to_string(),
            "sift_groundtruth.ivecs".to_string(),
        )
    } else if name == "glove" {
        (
            "glove_base.fvecs".to_string(),
            "glove_query.fvecs".to_string(),
            "glove_groundtruth.ivecs".to_string(),
        )
    } else if name == "deep1b" {
        (
            "deep_base.fvecs".to_string(),
            "deep_query.fvecs".to_string(),
            "deep_groundtruth_k100.ivecs".to_string(),
        )
    } else if name == "gist1m" {
        (
            "gist_base.fvecs".to_string(),
            "gist_query.fvecs".to_string(),
            "gist_groundtruth.ivecs".to_string(),
        )
    } else if name == "glove-norm" {
        (
            "glove_base.fvecs".to_string(),
            "glove_query.fvecs".to_string(),
            "glove_groundtruth.ivecs".to_string(),
        )
    } else if name == "glove-1m" {
        (
            "glove1m_base.fvecs".to_string(),
            "glove1m_query.fvecs".to_string(),
            "glove1m_groundtruth.ivecs".to_string(),
        )
    } else if name == "dbpedia-openai" {
        // Hybrid retrieval test lane (docs/hybrid_test_lane.md): OpenAI 1536-d
        // embeddings on the DBpedia entity corpus. The ground truth is the
        // brute-force cosine top-100 over the base corpus (1000 held-out
        // queries, self excluded; generated by scripts/dbpedia_gt.py). The
        // sibling dbpedia_docs.jsonl carries the BM25 lane's texts in the same
        // doc-id space.
        (
            "dbpedia_openai_base.fvecs".to_string(),
            "dbpedia_openai_query.fvecs".to_string(),
            "dbpedia_openai_gt.ivecs".to_string(),
        )
    } else {
        (
            "base.fvecs".to_string(),
            "query.fvecs".to_string(),
            "groundtruth.ivecs".to_string(),
        )
    }
}

/// (base, query, groundtruth) file names for a dataset.
///
/// Known boards keep their exact historical names and are never second-guessed.
/// An UNKNOWN dataset uses the documented `base.fvecs` / `query.fvecs` /
/// `groundtruth.ivecs` convention, but a directory holding those files under a
/// real-world prefix (a conversion writing `acme_base.fvecs`, say) is resolved
/// by role instead of being reported as "nothing to auto-scale from" while the
/// corpus sits in the directory. Resolution is read-only and deterministic
/// (sorted first match).
pub fn dataset_files(name: &str) -> (String, String, String) {
    let named = named_dataset_files(name);
    // A known board: never guess, never scan.
    if named.0 != "base.fvecs" {
        return named;
    }
    resolve_unknown_dataset_files(&resolve_dataset_dir("datasets", name))
}

/// Role-based file resolution inside one directory: canonical names win,
/// otherwise the first (sorted) `*base*.fvecs` / `*query*.fvecs` / `*gt*.ivecs`.
/// When nothing matches, the canonical names come back unchanged so the
/// caller's "no readable base fvecs" refusal stays accurate.
pub fn resolve_unknown_dataset_files(dir: &Path) -> (String, String, String) {
    let pick = |canonical: &str, needle: &str, ext: &str| -> String {
        if dir.join(canonical).is_file() {
            return canonical.to_string();
        }
        let mut hits: Vec<String> = std::fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|f| {
                        let l = f.to_ascii_lowercase();
                        l.ends_with(ext) && l.contains(needle)
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        hits.sort();
        hits.into_iter()
            .next()
            .unwrap_or_else(|| canonical.to_string())
    };
    (
        pick("base.fvecs", "base", ".fvecs"),
        pick("query.fvecs", "query", ".fvecs"),
        pick("groundtruth.ivecs", "gt", ".ivecs"),
    )
}

// ---------------------------------------------------------------------------
// Per-dataset calibrated defaults (2026-11-11 default flip)
//
// The certified 8/9 boards (docs/proxicord_kernels.md §6/§7b,
// artifacts/pitch/*.json) are the ENGINE'S DEFAULT configuration, per
// dataset: when the dataset is known and no explicit override exists, its
// certified operating point applies. Explicit env/CLI overrides
// (L2_BALANCED_NPROBE / L2_BALANCED_RERANK / L2_SUBDIM / L2_SPILL /
// L2_RESIDUAL / --np / --rr) applied by the caller AFTER
// `apply_calibrated_defaults` always win — the calibrated point is the BASE,
// never a lock.
// ---------------------------------------------------------------------------

/// One dataset's certified operating point (search + build knobs).
///
/// The values are measured certification results, not guesses: every row is
/// the board in docs/proxicord_kernels.md §6/§7b with its artifact receipt
/// (`artifacts/pitch/<name>.json`). The `spill`/`residual` fields are
/// BUILD-time defaults; `balanced_nprobe`/`balanced_rerank` are search-time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalibratedDefaults {
    /// Balanced-path probe depth (nprobe) of the certified board.
    pub balanced_nprobe: usize,
    /// Balanced-path exact-rerank budget of the certified board.
    pub balanced_rerank: usize,
    /// PQ sub-dimensionality the certified index was built with.
    pub subdim: usize,
    /// Build-time IVF list-spilling factor (1 = OFF / top-1 assignment).
    /// SIFT1M's certified board is the `L2_SPILL=2` build.
    pub spill: usize,
    /// True when the certified lane is the residual (centroid-subtracted)
    /// PQ coding (glove-1m).
    pub residual: bool,
}

/// The certified operating point of a dataset, or `None` when the dataset is
/// not one of the certified boards (unknown datasets keep the global engine
/// defaults — a calibrated table must never silently guess).
/// The calibrated-table NAME from a name-or-path input: a registry-resolved
/// run carries an ABSOLUTE staging dir (the installed binary cannot rely on
/// the repo tree), so the final path component is the dataset name — and the
/// HF directory alias `dbpedia-openai-100k` maps to its calibrated key.
fn calibrated_name(input: &str) -> &str {
    let last = input
        .rsplit(['/', char::from_u32(92).unwrap()])
        .next()
        .unwrap_or(input);
    match last {
        "dbpedia-openai-100k" => "dbpedia-openai",
        other => other,
    }
}

pub fn calibrated_defaults(name: &str) -> Option<CalibratedDefaults> {
    let cal = match calibrated_name(name) {
        // DEEP1M cert board (np192/rr4000 + A2 index + kernels), re-anchored
        // 2026-11-14: 0.997 / 0.9957 / 0.99173 (the reproducible triple —
        // see CHANGELOG) at ~11.4k QPS in quiet 16 W windows.
        "deep1m" => CalibratedDefaults {
            balanced_nprobe: 192,
            balanced_rerank: 4000,
            subdim: 8,
            spill: 1,
            residual: false,
        },
        // SIFT1M 8/9 cert board (np96/rr2000 + spill 2 — F11: the certified
        // artifact is `sift1m_spill2.index`, NOT the unspilled build):
        // 0.99 / 0.9983 / 0.99213 at ~12.6-13.6k QPS.
        "sift1m" => CalibratedDefaults {
            balanced_nprobe: 96,
            balanced_rerank: 2000,
            subdim: 8,
            spill: 2,
            residual: false,
        },
        // DBPEDIA-OPENAI: re-certified 2026-11-18 to np320/rr5000, subdim 24
        // (the owner's recall@k >= 0.99 requirement: measured 0.995/0.9957/
        // 0.99198 at this point vs 0.9881@100 at np256/rr4000 — the ~2.3%
        // QPS and +0.74 ms p50 cost measured and accepted; 1536-d physics
        // walls on memory/throughput remain disclosed, not chased).
        "dbpedia-openai" => CalibratedDefaults {
            balanced_nprobe: 320,
            balanced_rerank: 5000,
            subdim: 24,
            spill: 1,
            residual: false,
        },
        // GIST1M: recall triple reached at np192/rr3000, subdim 16 (960-d).
        "gist1m" => CalibratedDefaults {
            balanced_nprobe: 192,
            balanced_rerank: 3000,
            subdim: 16,
            spill: 1,
            residual: false,
        },
        // GLOVE-NORM / DEEP1B: measured calibrated points.
        "glove-norm" => CalibratedDefaults {
            balanced_nprobe: 128,
            balanced_rerank: 2000,
            subdim: 8,
            spill: 1,
            residual: false,
        },
        "deep1b" => CalibratedDefaults {
            balanced_nprobe: 128,
            balanced_rerank: 2000,
            subdim: 8,
            spill: 1,
            residual: false,
        },
        // GLOVE-1M: the certified lane is the residual build.
        "glove-1m" => CalibratedDefaults {
            balanced_nprobe: 128,
            balanced_rerank: 2000,
            subdim: 8,
            spill: 1,
            residual: true,
        },
        _ => return None,
    };
    Some(cal)
}

/// Apply a dataset's certified operating point to `cfg` (search + build
/// knobs). No-op for an unknown dataset name (returns `false`).
///
/// This is the dataset-aware BASE of the config resolution: callers apply it
/// right after `L2Config::default()` and keep their explicit overrides
/// (named presets, env, CLI flags) downstream, so an explicit override always
/// wins by construction. Inert fields are set too (`quant.subdim`,
/// `index.spill`, `quant.pq_residual` are build-time; the search path reads
/// the loaded index's own metadata), which keeps the search config in parity
/// with the artifact the calibrated default resolves to.
pub fn apply_calibrated_defaults(cfg: &mut crate::engines::config::L2Config, name: &str) -> bool {
    match calibrated_defaults(name) {
        Some(cal) => {
            cfg.paths.balanced_nprobe = cal.balanced_nprobe;
            cfg.paths.balanced_rerank = cal.balanced_rerank;
            cfg.quant.subdim = cal.subdim;
            cfg.index.spill = cal.spill;
            cfg.quant.pq_residual = cal.residual;
            true
        }
        None => false,
    }
}

/// Index artifact candidates for a calibrated dataset, in resolution order
/// for a (spill, residual) build intent.
///
/// Identity rule (F11, now default behavior): a spilled intent only ever
/// resolves to spill-suffixed artifacts and a residual intent only to `_res`
/// artifacts — a spilled/residual build must never silently load the plain
/// top-1 artifact under the certified name (the plain `artifacts/pitch/
/// sift1m.index` is NOT the certified board). When no candidate exists the
/// caller builds fresh to its own cache-consistent path.
///
/// `spill >= 2` / `residual` are the resolved intent (calibrated default or
/// explicit override — the caller decides). Unknown datasets fall back to the
/// generic (plain) candidate pair.
pub fn calibrated_index_candidates(name: &str, spill: usize, residual: bool) -> Vec<String> {
    if spill >= 2 {
        return vec![format!("artifacts/pitch/{name}_spill{spill}.index")];
    }
    if residual {
        return vec![format!("artifacts/pitch/{name}_res.index")];
    }
    vec![
        format!("artifacts/pitch/{name}.index"),
        format!("artifacts/{name}.index"),
    ]
}

// ---------------------------------------------------------------------------
// Auto-scaled defaults (unknown datasets) + the resolution ladder
//
// `calibrated_defaults` covers the 7 certified boards. Every OTHER dataset
// (an investor's 10M-vector corpus, a 384-d embedding set, anything new)
// previously fell through to the global engine defaults — hardcoded
// nlist=2048 / subdim=8 — which over-partitions a 50k corpus (nlist 2048 on
// 50k vectors) and QPS-craters a 10M one (nprobe 144 across 2048 lists), and
// subdim=8 on a 1536-d corpus would even panic the PQ plane scan
// (m = 1536/8 = 192 > MAX_M=64).
//
// `auto_scale_params` derives the operating point from (N, D, available RAM)
// instead. It is a PURE function: no env, no I/O, no engine state — every
// value is a closed-form computation, unit-tested over the dimension matrix.
// ---------------------------------------------------------------------------

/// The auto-scaled operating point `auto_scale_params` returns for an unknown
/// dataset. `m`/`subdim` are the PQ build geometry (m = D/subdim ≤ MAX_M=64);
/// `nlist`/`nprobe`/`rerank` are the build + search knobs; the `*_mb` fields
/// carry the dynamic resident-budget arithmetic so every caller reports the
/// SAME numbers (the 0.5×-raw rule, below).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutoParams {
    /// N — the vector count the point was scaled for (carried so callers can
    /// log the scaling inputs verbatim).
    pub n: usize,
    /// PQ subquantizer count: the largest divisor of D that is
    /// ≤ min(64, max(1, D/8)). Always ≤ `quantization::MAX_M` (the kernel
    /// cap) and always an exact divisor — the engine cannot panic on this
    /// geometry for ANY dimensionality.
    pub m: usize,
    /// D / m — the per-subquantizer dimensionality the codes train on.
    pub subdim: usize,
    /// IVF list count: clamp(round(2·√N), 1, 65536). 2√N is the classic
    /// recall-friendly floor (a probed list is then ≈ √N/2 vectors);
    /// 4√N is the classic upper bound — beyond it lists shrink until PQ
    /// quantization noise, not partitioning, binds recall. Documented band:
    /// this scaler sits at the floor by default.
    pub nlist: usize,
    /// Probe depth: max(1, nlist/16) — the 6.25% coverage default, the same
    /// ratio as the certified np128/nlist2048 board.
    pub nprobe: usize,
    /// Exact-rerank pool: clamp(N/250, 200, 8000) — scales the measured
    /// rr4000 @ 1M vectors; 200 is the floor that still holds a k=100 answer
    /// with margin, 8000 the measured ceiling where deeper pools stop paying.
    pub rerank: usize,
    /// Always true: the F16 rerank store is touched once before measured
    /// traffic so the page-fault cost lands outside every statistic.
    pub f16_prewarm: bool,
    /// Raw float32 dataset size: N × D × 4 / 1e6, in MB.
    pub raw_f32_mb: f64,
    /// The dynamic resident budget: 0.5 × raw_f32_mb (the "compression ratio
    /// ≥ 2×" rule). Replaces the hardcoded 100 MB across the harness and the
    /// CLI report.
    pub resident_budget_mb: f64,
    /// Estimated index-resident size: N × (m × 1 B PQ8 codes + D × 2 B F16
    /// rerank) / 1e6, in MB. Cross-checked against the certified boards: the
    /// same formula predicts DEEP1M 204 MB (measured 206.2, 0.99×), gist
    /// 1984 MB (measured 1915.6, 1.04×), dbpedia 358.7 MB (measured 377.7,
    /// 0.95×), SIFT1M 224 MB (measured 165.5 — byte-valued SIFT keeps the
    /// lossless U8 store at 1 B/dim, so the F16 estimate is an upper bound
    /// there). Within ~5% on float corpora — honest enough for a budget
    /// warning, never quoted as a measurement.
    pub estimated_resident_mb: f64,
    /// `estimated_resident_mb <= available_ram_mb` (true when the RAM probe
    /// returned 0 = unknown — an unverifiable check must not block a build).
    pub fits_ram: bool,
}

impl AutoParams {
    /// The warn-only RAM note (v1 does NOT auto-switch precision): present
    /// when the estimated resident index exceeds the probed available RAM.
    /// The suggestion names the measured escape hatch (a P4 sub-byte rerank
    /// store at 0.5 B/dim halves the rerank residency) without applying it.
    pub fn ram_warning(&self, available_ram_mb: f64) -> Option<String> {
        if available_ram_mb <= 0.0 || self.fits_ram {
            return None;
        }
        Some(format!(
            "estimated index-resident {:.0} MB exceeds available RAM {:.0} MB \
             (PQ8 codes {:.0} MB + F16 rerank store {:.0} MB); consider a P4 \
             sub-byte rerank store (0.5 B/dim) or a smaller rerank pool — \
             precision is NOT auto-switched (v1 warns only)",
            self.estimated_resident_mb,
            available_ram_mb,
            self.n as f64 * self.m as f64 / 1e6,
            self.raw_f32_mb, // N × D × 2 B == 0.5 × raw float32
        ))
    }
}

/// The dynamic resident budget: `0.5 × N × D × 4 / 1e6` MB — the
/// "compression ratio ≥ 2×" rule. The certified boards validate it: DEEP1M
/// 206.2 MB resident vs 192.0 budget (1.07×), gist 1915.6 vs 1920.0 (0.998×),
/// dbpedia 377.7 vs 351.5 (1.07×), SIFT1M 165.5 vs 256.0 (0.65×). This
/// replaces the hardcoded 100 MB pitch budget everywhere (harness + CLI).
#[inline]
pub fn resident_budget_mb(n: usize, d: usize) -> f64 {
    0.5 * (n as f64) * (d as f64) * 4.0 / 1e6
}

/// Auto-scale the operating point for a dataset the certified table does not
/// know, from (N, D, available RAM). Pure: same inputs → same outputs, no
/// env, no I/O.
///
/// Dimensionality discipline (the MAX_M=64 kernel cap, `quantization.rs:20`):
/// `m = largest divisor of D ≤ min(64, max(1, D/8))` keeps `m ≤ 64` AND
/// `m | D` for EVERY D — 96→m12/s8, 384→m48/s8, 768→m64/s12, 960→m64/s15,
/// 1024→m64/s16, 1536→m64/s24, 3072→m64/s48, odd/prime dims → m1/sD. The
/// D/8 term keeps subdim ≥ 8 where the geometry allows (8-d subquantizers
/// are the measured sweet spot); the min-1 floor keeps prime and 1-d inputs
/// valid. `d == 0` degrades to m=1/subdim=0 (a degenerate input cannot panic
/// a pure function; the engine rejects d == 0 at build).
///
/// Size discipline: `nlist = clamp(round(2·√N), 1, 65536)`,
/// `nprobe = max(1, nlist/16)`, `rerank = clamp(N/250, 200, 8000)`.
/// The engine's build-time guard (nlist > N shrinks to √N) remains the
/// last-resort safety net for N < 4.
///
/// RAM discipline: the estimate uses the PQ8 code width (m bytes/vector) plus
/// the F16 rerank store (2 D bytes/vector) — the two components that dominate
/// residency on float corpora. Over budget ⇒ a warn-only suggestion (P4
/// rerank); v1 never silently changes precision.
pub fn auto_scale_params(n: usize, d: usize, available_ram_mb: f64) -> AutoParams {
    // Build geometry: largest divisor of D under the min(MAX_M, D/8) cap.
    // Resolved through the total geometry primitive (`src/geometry.rs`
    // `Subdim::for_dim`) so the divisor scan lives in exactly one place —
    // this delegation is bit-identical to the previous inline scan
    // (`target = max(1, D/8)`, clamped to 1..=64, min D — the same cap).
    let (subdim_dim, m) = crate::geometry::Subdim::for_dim(d, (d / 8).max(1));
    let subdim = subdim_dim.value(); // exact divisor by construction; 0 only when d == 0

    // IVF partitioning + search budgets (the 2√N..4√N classic band).
    let nlist = ((2.0 * (n as f64).sqrt()).round() as usize).clamp(1, 65536);
    let nprobe = (nlist / 16).max(1);
    let rerank = (n / 250).clamp(200, 8000);

    // Dynamic resident budget + the RAM check (warn-only).
    let raw_f32_mb = (n as f64) * (d as f64) * 4.0 / 1e6;
    let resident_budget_mb = resident_budget_mb(n, d);
    // PQ8 codes: 1 B per subquantizer per vector. F16 rerank: 2 B/dim.
    let estimated_resident_mb = (n as f64) * (m as f64 + 2.0 * d as f64) / 1e6;
    let fits_ram = available_ram_mb <= 0.0 || estimated_resident_mb <= available_ram_mb;

    AutoParams {
        n,
        m,
        subdim,
        nlist,
        nprobe,
        rerank,
        f16_prewarm: true,
        raw_f32_mb,
        resident_budget_mb,
        estimated_resident_mb,
        fits_ram,
    }
}

/// Where a resolved operating point came from (the report tier label).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointSource {
    /// `calibrated_defaults(name)` hit: a certified board, measured values.
    Certified,
    /// `auto_scale_params(n, d, ram)`: closed-form defaults for an unknown
    /// dataset — safe for any (N, D), never certified numbers.
    AutoScaled,
}

/// The operating point a dataset-aware caller (CLI bench, pitch harness)
/// should build and search with: the middle two tiers of the resolution
/// ladder
///   explicit env/CLI override  >  calibrated (known dataset)  >
///   auto-scaled (unknown dataset)  >  global engine defaults,
/// resolved here for the calibrated + auto tiers. The explicit tier stays at
/// the call sites (where the override flags live); the global-default tier is
/// `L2Config::default()`.
///
/// Certified boards keep their measured points verbatim (including spill /
/// residual — `auto_scale_params` never touches a known dataset) and their
/// nlist-2048 build geometry. Unknown datasets get the auto-scaled point with
/// a top-1 / non-residual build.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPoint {
    pub balanced_nprobe: usize,
    pub balanced_rerank: usize,
    pub subdim: usize,
    pub spill: usize,
    pub residual: bool,
    /// Build-time IVF list count: 2048 for every certified board (the cert
    /// geometry — the CLI's fresh calibrated build and artifacts/pitch/*.index
    /// agree), round(2·√N) auto-scaled for unknown datasets.
    pub nlist: usize,
    pub f16_prewarm: bool,
    pub raw_f32_mb: f64,
    pub resident_budget_mb: f64,
    pub source: PointSource,
}

/// Resolve the operating point for `name` given the dataset shape (N, D) and
/// the probed available RAM. Known datasets → certified; everything else →
/// `auto_scale_params`.
pub fn resolve_operating_point(
    name: &str,
    n: usize,
    d: usize,
    available_ram_mb: f64,
) -> ResolvedPoint {
    if let Some(cal) = calibrated_defaults(name) {
        return ResolvedPoint {
            balanced_nprobe: cal.balanced_nprobe,
            balanced_rerank: cal.balanced_rerank,
            subdim: cal.subdim,
            spill: cal.spill,
            residual: cal.residual,
            nlist: 2048,
            f16_prewarm: true,
            raw_f32_mb: (n as f64) * (d as f64) * 4.0 / 1e6,
            resident_budget_mb: resident_budget_mb(n, d),
            source: PointSource::Certified,
        };
    }
    let auto = auto_scale_params(n, d, available_ram_mb);
    ResolvedPoint {
        balanced_nprobe: auto.nprobe,
        balanced_rerank: auto.rerank,
        subdim: auto.subdim,
        spill: 1,
        residual: false,
        nlist: auto.nlist,
        f16_prewarm: auto.f16_prewarm,
        raw_f32_mb: auto.raw_f32_mb,
        resident_budget_mb: auto.resident_budget_mb,
        source: PointSource::AutoScaled,
    }
}

/// fvecs shape from the file itself: dim from the first record's i32 header,
/// count from the file size (one record = 4-byte dim header + dim × f32).
/// Reads 4 bytes — no corpus load. The cheap shape probe the auto-scaler's
/// call sites use when the dataset has not been loaded yet.
pub fn fvecs_shape(path: &Path) -> Option<(usize, usize)> {
    use std::io::Read;
    let meta = std::fs::metadata(path).ok()?;
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; 4];
    f.read_exact(&mut hdr).ok()?;
    let dim = i32::from_le_bytes(hdr) as usize;
    if dim == 0 || dim > 100_000 {
        return None;
    }
    let row = 4 + 4 * dim;
    Some((meta.len() as usize / row, dim))
}

/// The (N, D) shape of a dataset's base fvecs, via the cheap header probe —
/// the input both auto-scaling call sites need before any corpus load.
/// `None` when the dataset has no readable base file (the caller then keeps
/// the global defaults rather than guessing a shape).
pub fn dataset_auto_shape(name: &str) -> Option<(usize, usize)> {
    let (base_f, _, _) = dataset_files(name);
    let dir = resolve_dataset_dir("datasets", name);
    fvecs_shape(&dir.join(base_f))
}

// ---------------------------------------------------------------------------
// Gate report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReport {
    pub label: String,
    pub dataset: String,
    pub n_base: usize,
    pub dim: usize,
    pub n_queries: usize,
    pub k: usize,
    pub workers: usize,
    pub quant_plan: String,
    pub rerank_precision: String,
    pub build_ms: f64,
    pub qps: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub recall1: f64,
    pub recall10: f64,
    pub recall20: f64,
    pub recall50: f64,
    pub recall100: f64,
    pub fallback_rate: f64,
    pub avg_scored: f64,
    pub index_mb: f64,
    pub rerank_store_mb: f64,
    pub rss_mb: f64,
    pub deterministic: bool,
    pub stretch: Vec<GateVerdict>,
    pub timestamp: String,
    /// True when produced by a historical-methodology reproduction
    /// (easy-flood) rather than the official stretch gate, so artifact
    /// consumers can never confuse the two.
    #[serde(default)]
    pub reproduction: bool,
    /// Machine/toolchain state captured at run time (M1.4): CPU name,
    /// topology, SIMD level, current clock/load, rustc, source/binary
    /// fingerprints. Lets consumers separate algorithmic deltas from
    /// environmental noise (measured same-binary envelope ~1.9x).
    #[serde(default)]
    pub machine: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateVerdict {
    pub metric: String,
    pub measured: f64,
    pub stretch_target: f64,
    /// "PASS" (meets stretch), "CLOSE" (within 50%), or "MISS".
    pub verdict: String,
}

/// Stretch targets (blueprint §32.1 / §32.2), aligned with the orbvec
/// production ship-check table (the reference implementation these numbers
/// came from): recall@10 >= 0.999 with a predictive fast path, recall@100 at
/// the production-measured 0.98 (deep recall is intentionally traded for the
/// sub-millisecond lane), qps16 in the 30-55k production band, sub-ms tails.
fn stretch_targets(dataset: &str) -> Vec<(&'static str, f64, bool)> {
    // (metric, target, higher_is_better)
    if dataset == "deep1m" {
        vec![
            ("recall@10", 0.999, true),
            ("recall@100", 0.98, true),
            ("qps", 30_000.0, true),
            ("p95_ms", 0.60, false),
            ("p99_ms", 0.70, false),
            ("index_mb", 25.0, false),
            ("rss_mb", 400.0, false),
        ]
    } else {
        vec![
            ("recall@10", 0.999, true),
            ("recall@100", 0.98, true),
            ("qps", 40_000.0, true),
            ("p95_ms", 0.50, false),
            ("p99_ms", 0.70, false),
            ("index_mb", 25.0, false),
            ("rss_mb", 400.0, false),
        ]
    }
}

fn verdict_for(measured: f64, target: f64, higher_is_better: bool) -> &'static str {
    let meets = if higher_is_better {
        measured >= target
    } else {
        measured <= target
    };
    if meets {
        return "PASS";
    }
    let close = if higher_is_better {
        measured >= target * 0.5
    } else {
        measured <= target * 1.5
    };
    if close {
        "CLOSE"
    } else {
        "MISS"
    }
}

// ---------------------------------------------------------------------------
// Gate runner
// ---------------------------------------------------------------------------

/// What one measured search pass needs from an index. The stock IVF lane and
/// the Aniso-HNSW lane (`L2_ARCH=HNSW`) both implement it, so
/// `GateRunner::search_pass_full` drives either through the identical
/// wall-clock protocol; `&IvfIndex` call sites coerce automatically and the
/// default (unset) path is untouched.
pub trait PassIndex: Send + Sync {
    fn execute_query(
        &self,
        execution: &ExecutionEngine,
        routing: &RoutingEngine,
        q: &Query,
    ) -> Result<crate::core::types::SearchResult, String>;
    /// Resident memory breakdown as (component, bytes), reported per worker
    /// row by the harness (`memory_breakdown_bytes`).
    fn pass_memory_breakdown(&self) -> Vec<(String, usize)>;
    /// Touch the F16 exact-rerank payload once, BEFORE the warm-up and the
    /// timed window. `AutoParams::f16_prewarm` is always true and
    /// `RerankStore::prewarm_f16` implements the walk; this is the hook that
    /// makes the flag mean something on the measured path (it previously had
    /// no caller anywhere). Default: no-op for implementors without a store.
    fn prewarm(&self) -> usize {
        0
    }
}

impl PassIndex for IvfIndex {
    fn prewarm(&self) -> usize {
        self.prewarm_f16()
    }

    fn execute_query(
        &self,
        execution: &ExecutionEngine,
        routing: &RoutingEngine,
        q: &Query,
    ) -> Result<crate::core::types::SearchResult, String> {
        execution.execute(self, routing, q, None)
    }

    fn pass_memory_breakdown(&self) -> Vec<(String, usize)> {
        self.memory_breakdown()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }
}

pub struct GateRunner {
    pub config: crate::engines::config::L2Config,
    pub workers: usize,
    /// Echo human-readable lines to stdout (default true). The CLI disables
    /// this in JSON mode so machine output stays clean; the same lines
    /// still flow to event sinks as `Log` events either way.
    pub echo_stdout: bool,
}

/// Explicit worker-allocation contract (M9).
///
/// `workers_requested` and `workers_actual` are **not** interchangeable. The
/// pool is capped at the usable core set (the LP tier is excluded on hybrid
/// CPUs), so a request for 16 workers legitimately runs 14 on the 255H, and a
/// request for 32 also runs 14. This struct names every step of that decision
/// instead of leaving a bare `requested -> actual` pair a reader has to guess
/// about:
///
/// - `workers_requested` — what the caller asked for.
/// - `pool_capacity` — the size the placement logic allowed
///   (`min(requested, affinity_cores)` when pinned, else `requested`).
/// - `workers_created` — threads the *built* pool actually owns
///   (`rayon::ThreadPool::current_num_threads()`). A fixed rayon pool runs at
///   most this many worker threads at once, so it is a measured upper bound on
///   concurrency — never a claim that all of them were *simultaneously*
///   executing.
/// - `clamp_reason` — `Some(..)` whenever the effective count is not the
///   requested one (a clamp, a pool-creation shortfall, or the inability to
///   apply pinning), naming the cause so the report can say *why*.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerAllocation {
    pub workers_requested: usize,
    /// Pinning was the intended mode (the default; `L2_PIN_WORKERS=0` clears it).
    pub pinning_requested: bool,
    /// The affinity mask was actually applied to the pool.
    pub pinning_applied: bool,
    /// Affinity mask the workers are restricted to (bit `c` = logical CPU `c`);
    /// 0 when unpinned.
    pub affinity_mask: usize,
    /// Popcount of `affinity_mask` — the cores the pass may run on.
    pub affinity_cores: usize,
    /// Pool size the placement logic allowed.
    pub pool_capacity: usize,
    /// Threads the built pool owns (effective concurrent execution count).
    pub workers_created: usize,
    /// Non-`None` whenever the effective count differs from the request, or a
    /// requested mode could not be applied.
    pub clamp_reason: Option<String>,
}

impl WorkerAllocation {
    /// Measured upper bound on concurrent worker threads (the pool's own thread
    /// count). Never a claim about simultaneous execution.
    pub fn effective_concurrent_threads(&self) -> usize {
        self.workers_created
    }

    /// The pool created exactly the requested number of workers.
    pub fn is_exact(&self) -> bool {
        self.workers_created == self.workers_requested
    }

    /// The effective count differs from the request (clamped or short).
    pub fn is_clamped(&self) -> bool {
        !self.is_exact()
    }
}

/// The conditions one search pass was actually measured under (M6.1/M7/M9). The
/// pool is capped at the usable core set and pinned to the *whole* usable mask
/// (total-CPU placement), so the requested worker count is not by itself enough
/// to reproduce a run: the throughput number only means something next to the
/// count that ran and the cores it was allowed on. Every artifact records this
/// block, and [`PassMeta::clamp_reason`] explains any requested-vs-actual gap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassMeta {
    /// Worker count the caller asked for (`--workers` / `L2_SCALING_WORKERS`).
    pub workers_requested: usize,
    /// Worker threads the built pool actually owns — the effective concurrent
    /// execution count. Equal to `workers_created` (kept under both names so
    /// older artifacts and readers keep working).
    pub workers_actual: usize,
    /// Threads the built pool owns, verified from the pool itself after build.
    pub workers_created: usize,
    /// Pool size the placement logic allowed (`min(requested, affinity_cores)`
    /// when pinned, else the request).
    pub pool_capacity: usize,
    /// Affinity mask the workers were restricted to (bit `c` = logical CPU
    /// `c`); 0 when unpinned.
    pub affinity_mask: usize,
    /// Popcount of `affinity_mask` — the cores the pass could run on.
    pub affinity_cores: usize,
    /// True when pinning was the intended mode (`L2_PIN_WORKERS` not `0`).
    pub pinning_requested: bool,
    /// False when pinning was disabled or unavailable (`L2_PIN_WORKERS=0`).
    pub pinning: bool,
    /// Queries executed on this pool *before* the timed window, excluded from
    /// the measured query count and from every latency statistic.
    pub warmup_queries: usize,
    /// `Some(..)` when the effective worker count is not the requested one, or
    /// a requested mode could not be applied, with the specific reason.
    pub clamp_reason: Option<String>,
}

impl PassMeta {
    /// Project a resolved allocation into the serialized pass metadata.
    pub fn from_allocation(alloc: &WorkerAllocation, warmup_queries: usize) -> Self {
        Self {
            workers_requested: alloc.workers_requested,
            workers_actual: alloc.workers_created,
            workers_created: alloc.workers_created,
            pool_capacity: alloc.pool_capacity,
            affinity_mask: alloc.affinity_mask,
            affinity_cores: alloc.affinity_cores,
            pinning_requested: alloc.pinning_requested,
            pinning: alloc.pinning_applied,
            warmup_queries,
            clamp_reason: alloc.clamp_reason.clone(),
        }
    }
}

/// One measured search pass: the metrics plus the conditions they were
/// measured under (`GateRunner::search_pass_full`).
#[derive(Debug)]
pub struct SearchPass {
    pub qps: f64,
    pub lats_us: Vec<u64>,
    pub results: Vec<Vec<crate::core::types::Candidate>>,
    pub fallbacks: usize,
    pub scored_sum: usize,
    pub rss_mb: f64,
    pub wall_sec: f64,
    pub meta: PassMeta,
    /// Sum of probed IVF lists across measured queries (`SearchStats::cells_searched`).
    /// Per-query mean = this / measured query count, i.e. the scan work that
    /// was actually performed, not the probe depth that was requested.
    pub lists_probed_sum: u64,
    /// Sum of distinct source lists among each query's returned top-k
    /// (`SearchStats::lists_used`) — a routing-spread diagnostic.
    pub lists_used_sum: u64,
    /// Sum of exact-rerank candidate counts (`SearchStats::rerank_count`).
    pub rerank_sum: u64,
    /// Per-stage wall time summed across measured queries: `(stage, total_us)`,
    /// sorted by name. Per-query stage cost = total / measured query count.
    pub stage_us: Vec<(String, u64)>,
}

/// One timed query result of a search pass: (hits, latency_us, fallback,
/// candidates_scored, full stats).
type PassRow = (
    Vec<crate::core::types::Candidate>,
    u64,
    bool,
    usize,
    Option<crate::core::types::SearchStats>,
);

impl GateRunner {
    pub fn new(config: crate::engines::config::L2Config, workers: usize) -> Self {
        Self {
            config,
            workers,
            echo_stdout: true,
        }
    }

    /// A runner that routes human-readable lines ONLY through event sinks
    /// (used by the CLI in JSON mode).
    pub fn new_silent(config: crate::engines::config::L2Config, workers: usize) -> Self {
        Self {
            config,
            workers,
            echo_stdout: false,
        }
    }

    /// Report a human-readable line: always as a `Log` event, plus stdout
    /// echo when enabled.
    fn say(&self, message: impl Into<String>) {
        let message = message.into();
        crate::events::log_info(message.clone());
        if self.echo_stdout {
            println!("{message}");
        }
    }

    /// Run one gate on a dataset and return the report.
    pub fn run_gate(
        &self,
        dataset: &str,
        label: &str,
        max_base: Option<usize>,
        max_queries: Option<usize>,
        out_path: Option<&str>,
    ) -> Result<GateReport, String> {
        let dir = resolve_dataset_dir(&self.config.bench.dataset_dir, dataset);
        let (base_name, query_name, gt_name) = dataset_files(dataset);
        let base_path = dir.join(&base_name);
        let query_path = dir.join(&query_name);
        let gt_path = dir.join(&gt_name);
        if !base_path.exists() {
            return Err(format!(
                "dataset not found: {} (looked in {:?})",
                base_path.display(),
                dir
            ));
        }

        self.say(format!(
            "[proxicord] loading base dataset {}",
            base_path.display()
        ));
        let g_base = StageGuard::begin(
            crate::events::stages::DATASET_LOAD,
            "Base vectors",
            max_base.map(|m| m as u64),
        );
        let base = Fvecs::load(&base_path, max_base).map_err(|e| e.to_string())?;
        g_base.complete();
        let dim = base.dim;
        let n_base = base.n;
        self.say(format!(
            "[proxicord] loaded {} vectors x {dim} dims ({:.1} MB raw)",
            n_base,
            n_base as f64 * dim as f64 * 4.0 / 1e6
        ));

        let g_q = StageGuard::begin(
            crate::events::stages::QUERY_LOAD,
            "Query vectors",
            max_queries.map(|m| m as u64),
        );
        let queries = Fvecs::load(&query_path, max_queries).map_err(|e| e.to_string())?;
        g_q.complete();
        let g_gt = StageGuard::begin(
            crate::events::stages::GROUND_TRUTH_LOAD,
            "Ground truth",
            max_queries.map(|m| m as u64),
        );
        let gt = Ivecs::load(&gt_path, max_queries).map_err(|e| e.to_string())?;
        g_gt.complete();
        let n_queries = queries.n.min(gt.n);
        self.say(format!("[proxicord] loaded {} queries", n_queries));
        if crate::events::check_cancel() {
            return Err("cancelled".into());
        }

        // Build.
        let build_t0 = Instant::now();
        let index = IvfIndex::build(
            &base.data,
            dim,
            &self.config,
            self.config.quant_rerank_precision(),
        )
        .map_err(|e| format!("build failed: {e}"))?;
        let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;
        // Release the raw base vectors (512 MB for SIFT1M): the index carries
        // everything needed for search, so keeping them inflates peak RSS.
        drop(base);
        crate::utils::simd::trim_working_set();
        let index_mb = index.ann_index_bytes() as f64 / (1024.0 * 1024.0);
        let rerank_mb = index.rerank_store_bytes() as f64 / (1024.0 * 1024.0);
        self.say(format!(
            "[proxicord] built index: {:.2} MB ANN + {:.2} MB rerank store in {:.0} ms (bits/vector {:?}, plan {:?})",
            index_mb, rerank_mb, build_ms, index.bits, self.config.quant.plan
        ));
        if crate::events::check_cancel() {
            return Err("cancelled".into());
        }

        // Search pass. Request k = max(configured k, 100) so recall@100 can be
        // measured from the returned hits (recall@10 reads the first 10).
        let k_req = self.config.bench.k.max(100);
        let (qps, lats_us, results, fallbacks, scored_sum, rss_after) =
            self.search_pass(&index, &queries, n_queries, k_req)?;

        let p50 = percentile(&lats_us, 50);
        let p95 = percentile(&lats_us, 95);
        let p99 = percentile(&lats_us, 99);
        let recall1: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 1))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall10: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 10))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall20: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 20))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall50: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 50))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall100: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 100))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let fallback_rate = fallbacks as f64 / n_queries.max(1) as f64;
        let avg_scored = scored_sum as f64 / n_queries.max(1) as f64;

        // Determinism: re-run the first 100 queries.
        let deterministic = {
            let first = n_queries.min(100);
            let (_, _, results2, _, _, _) = self.search_pass(&index, &queries, first, k_req)?;
            results
                .iter()
                .take(first)
                .zip(results2.iter())
                .all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.id == y.id)
                })
        };

        let stretch: Vec<GateVerdict> = stretch_targets(dataset)
            .into_iter()
            .map(|(metric, target, hib)| {
                let measured = match metric {
                    "recall@1" => recall1,
                    "recall@10" => recall10,
                    "recall@20" => recall20,
                    "recall@50" => recall50,
                    "recall@100" => recall100,
                    "qps" => qps,
                    "p95_ms" => p95 as f64 / 1000.0,
                    "p99_ms" => p99 as f64 / 1000.0,
                    "index_mb" => index_mb,
                    "rss_mb" => rss_after,
                    _ => 0.0,
                };
                GateVerdict {
                    metric: metric.to_string(),
                    measured,
                    stretch_target: target,
                    verdict: verdict_for(measured, target, hib).to_string(),
                }
            })
            .collect();

        let report = GateReport {
            label: label.to_string(),
            dataset: dataset.to_string(),
            n_base,
            dim,
            n_queries,
            k: self.config.bench.k,
            workers: self.workers,
            quant_plan: format!("{:?}", self.config.quant.plan),
            rerank_precision: format!("{:?}", self.config.quant.rerank_precision),
            build_ms,
            qps,
            p50_us: p50,
            p95_us: p95,
            p99_us: p99,
            recall1,
            recall10,
            recall20,
            recall50,
            recall100,
            fallback_rate,
            avg_scored,
            index_mb,
            rerank_store_mb: rerank_mb,
            rss_mb: rss_after,
            deterministic,
            stretch,
            timestamp: timestamp_iso(),
            reproduction: false,
            machine: crate::utils::fingerprint::machine_state_json(),
        };

        print_gate_report(&report, self.echo_stdout);
        emit_report_metrics(&report);
        if let Some(out) = out_path {
            write_json_artifact(out, &report)?;
            // (the ArtifactWritten event renders the path; no duplicate line)
        }
        Ok(report)
    }

    /// Run `n_queries` queries concurrently on `workers` threads.
    #[allow(clippy::type_complexity)]
    pub fn search_pass(
        &self,
        index: &IvfIndex,
        queries: &Fvecs,
        n_queries: usize,
        k: usize,
    ) -> Result<
        (
            f64,
            Vec<u64>,
            Vec<Vec<crate::core::types::Candidate>>,
            usize,
            usize,
            f64,
        ),
        String,
    > {
        let p = self.search_pass_full(index, queries, n_queries, k, 0)?;
        Ok((
            p.qps,
            p.lats_us,
            p.results,
            p.fallbacks,
            p.scored_sum,
            p.rss_mb,
        ))
    }

    /// Worker count + affinity mask for one pass (M6.1/M7). The mask is the
    /// *whole* usable core set, so a pool spreads its load over the total
    /// usable CPU and every worker can migrate away from a contended core. Only
    /// the pool *size* is a function of the requested worker count (capped at
    /// the usable set), which keeps the pass reproducible while load spreads
    /// across all good cores; the LP tier stays excluded.
    /// Returns the resolved [`WorkerAllocation`]; `workers_created` is filled
    /// in by the caller from the pool it actually built.
    fn placement(&self) -> WorkerAllocation {
        let requested = self.workers.max(1);
        let pinning_requested = crate::utils::cpu::pinning_enabled();
        if !pinning_requested {
            return WorkerAllocation {
                workers_requested: requested,
                pinning_requested: false,
                pinning_applied: false,
                affinity_mask: 0,
                affinity_cores: 0,
                pool_capacity: requested,
                workers_created: requested,
                clamp_reason: None,
            };
        }
        let (mask, usable) = crate::utils::cpu::worker_affinity_mask_for(requested);
        if mask == 0 {
            return WorkerAllocation {
                workers_requested: requested,
                pinning_requested: true,
                pinning_applied: false,
                affinity_mask: 0,
                affinity_cores: 0,
                pool_capacity: requested,
                workers_created: requested,
                clamp_reason: Some(
                    "worker affinity mask unavailable; pool ran unpinned".to_string(),
                ),
            };
        }
        // Cap at the usable set: extra threads past the mask's cores are pure
        // tail latency (measured 4-6x slower single-thread QPS on the LP tier).
        let cores = mask.count_ones() as usize;
        let capacity = requested.min(usable.min(cores));
        WorkerAllocation {
            workers_requested: requested,
            pinning_requested: true,
            pinning_applied: true,
            affinity_mask: mask,
            affinity_cores: cores,
            pool_capacity: capacity,
            workers_created: capacity,
            clamp_reason: if capacity < requested {
                // Name the tier that is actually dropped. The worker set keeps
                // every class above the ambiguous lowest one and, after the
                // per-core speed probe, the acceptable cores *inside* that
                // lowest class too; only the genuinely slow LP cores go. So
                // "efficiency cores excluded" was wrong: on the 255H the 14
                // usable cores are 6 P + 8 E and only the 2 LP cores are
                // dropped. The split is taken from the same detection that
                // produced the mask (never a hardcoded topology), and falls
                // back to a count-free sentence when detection cannot split
                // the tiers.
                let (perf_cores, _) = crate::utils::cpu::core_class_summary();
                let retained = if perf_cores > 0 && perf_cores < usable {
                    format!(
                        "LP tier excluded; {perf_cores} P-cores + {} E-cores retained",
                        usable - perf_cores
                    )
                } else {
                    "LP tier excluded; P and E cores retained".to_string()
                };
                Some(format!(
                    "requested {requested} workers but the usable core set is {usable} \
                     ({retained}); pool capped at {capacity}"
                ))
            } else {
                None
            },
        }
    }

    /// One measured search pass with an explicit warm-up (M6.1).
    ///
    /// The `warmup_queries` first queries are executed on the *same* pool
    /// before the timer starts: they absorb pool spin-up, first-touch page
    /// faults and branch/cache conflict misses, and they are excluded from
    /// both the measured query count and every latency statistic (they are
    /// never added to `lats_us`). The timed window is then `n_queries` queries
    /// only. A warm-up does not hide instability — the caller is expected to
    /// report the pre- and post-warm-up passes side by side.
    pub fn search_pass_full(
        &self,
        index: &dyn PassIndex,
        queries: &Fvecs,
        n_queries: usize,
        k: usize,
        warmup_queries: usize,
    ) -> Result<SearchPass, String> {
        let routing = RoutingEngine::new(self.config.routing.clone());
        let execution = ExecutionEngine::new(
            crate::engines::retrieval::RetrievalEngine::new(self.config.pipeline.clone()),
            self.config.clone(),
        );
        // M6/M7: the official benchmark path runs on the adaptive pool —
        // workers are restricted to the affinity mask of the *whole* usable
        // core set (efficiency-class ordered, LP tier excluded, so 16
        // requested workers become 14 on the 255H) unless `L2_PIN_WORKERS=0`
        // disables pinning or `L2_WORKER_CORES` overrides the set. Unpinned
        // 16-way on this hybrid box measured 4-5x worse p99 tails (workers
        // landing on LP cores); sizing the mask to the worker count recovered
        // the tails but left a pass pinned to a few contended cores under a
        // loaded host, so the mask is the whole usable set: workers migrate
        // across all good cores (total-CPU load) and never reach the LP tier.
        let mut alloc = self.placement();
        let mut b = rayon::ThreadPoolBuilder::new().num_threads(alloc.pool_capacity);
        if alloc.affinity_mask != 0 {
            let mask = alloc.affinity_mask;
            b = b.start_handler(move |_| {
                let _ = crate::utils::cpu::set_thread_affinity_mask(mask);
            });
        }
        // A pool that cannot be built must fail loudly with the configuration
        // that was refused, not be silently replaced by a smaller one.
        let pool = b.build().map_err(|e| {
            format!(
                "worker pool creation failed (requested {}, pool_capacity {}): {e}",
                alloc.workers_requested, alloc.pool_capacity
            )
        })?;
        // Verify the effective concurrent execution count from the pool itself
        // rather than from the number we asked for.
        let created = pool.current_num_threads();
        alloc.workers_created = created;
        if created != alloc.pool_capacity {
            let reason = format!(
                "pool built with {created} worker threads, not the requested capacity {}",
                alloc.pool_capacity
            );
            alloc.clamp_reason = Some(match alloc.clamp_reason.take() {
                Some(prev) => format!("{prev}; {reason}"),
                None => reason,
            });
        } else if alloc.clamp_reason.is_none() && created != alloc.workers_requested {
            alloc.clamp_reason = Some(format!(
                "effective worker count {created} differs from requested {}",
                alloc.workers_requested
            ));
        }
        // Explicit contract for callers that need an exact worker count (used
        // by the regression tests, and available to any benchmark that must
        // not accept a clamped pool): refuse rather than silently measure a
        // different concurrency than the one requested.
        if alloc.is_clamped()
            && std::env::var("L2_REQUIRE_EXACT_WORKERS")
                .map(|v| v == "1")
                .unwrap_or(false)
        {
            return Err(format!(
                "exact worker allocation required but unavailable: requested {}, created {} ({})",
                alloc.workers_requested,
                alloc.workers_created,
                alloc
                    .clamp_reason
                    .as_deref()
                    .unwrap_or("no reason recorded")
            ));
        }
        // Queries run 16-way across the worker pool. The fused batch path
        // (`ExecutionEngine::execute_batch`, the orbvec reference fast lane)
        // is measured ~40% slower on this compute-bound dev box than plain
        // per-query parallelism (code-byte sharing only pays on
        // memory-latency-bound machines), so the gate drives per-query.
        let run_one = |i: usize| -> PassRow {
            let t = Instant::now();
            let q = Query::new(i as u64, queries.row(i).to_vec(), k);
            let r = index.execute_query(&execution, &routing, &q);
            let us = t.elapsed().as_micros() as u64;
            match r {
                Ok(res) => (
                    res.hits,
                    us,
                    res.stats.fallback_used,
                    res.stats.candidates_scored,
                    Some(res.stats),
                ),
                // A failed query records no scan work: reporting zeros here
                // would claim the engine searched nothing rather than failed.
                Err(_) => (Vec::new(), us, true, 0, None),
            }
        };
        // Auto-scaled point's `f16_prewarm`: fault the rerank store's pages in
        // once, before the warm-up and the timed window, so the page-fault cost
        // lands outside every reported statistic. No-op for non-F16 stores.
        let _prewarmed_bytes = index.prewarm();
        // Warm-up: same pool, same query order, results discarded, untimed.
        let warmup_queries = warmup_queries.min(n_queries);
        if warmup_queries > 0 {
            pool.install(|| {
                (0..warmup_queries).into_par_iter().for_each(|i| {
                    let _ = run_one(i);
                });
            });
        }
        let start = Instant::now();
        // Live progress over the timed pass (spec section 13): one event per
        // ~0.5% of queries, never per query.
        let done = std::sync::atomic::AtomicU64::new(0);
        let emit_every = (n_queries as u64 / 200).clamp(1, 1000);
        let results: Vec<PassRow> = pool.install(|| {
            (0..n_queries)
                .into_par_iter()
                .map(|i| {
                    let out = run_one(i);
                    let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if d.is_multiple_of(emit_every) || d == n_queries as u64 {
                        crate::events::emit(crate::events::Event::Progress {
                            stage: crate::events::stages::SEARCH_PASS.into(),
                            completed: d,
                            total: Some(n_queries as u64),
                            unit: Some(crate::events::Unit::Queries),
                        });
                    }
                    out
                })
                .collect()
        });
        let total_secs = start.elapsed().as_secs_f64();
        let qps = n_queries as f64 / total_secs.max(1e-9);
        let lats: Vec<u64> = results.iter().map(|(_, us, _, _, _)| *us).collect();
        let fallbacks = results.iter().filter(|(_, _, fb, _, _)| *fb).count();
        let scored_sum: usize = results.iter().map(|(_, _, _, s, _)| *s).sum();
        let mut lists_probed_sum: u64 = 0;
        let mut lists_used_sum: u64 = 0;
        let mut rerank_sum: u64 = 0;
        let mut stage_totals: std::collections::BTreeMap<String, u64> =
            std::collections::BTreeMap::new();
        for (_, _, _, _, stats) in &results {
            let Some(st) = stats else { continue };
            lists_probed_sum += st.cells_searched as u64;
            lists_used_sum += st.lists_used as u64;
            rerank_sum += st.rerank_count as u64;
            for (name, us) in &st.stage_times_us {
                *stage_totals.entry(name.clone()).or_insert(0) += *us;
            }
        }
        let rss = crate::utils::simd::resident_memory_mb();
        Ok(SearchPass {
            qps,
            lats_us: lats,
            results: results.into_iter().map(|(hits, _, _, _, _)| hits).collect(),
            fallbacks,
            scored_sum,
            rss_mb: rss,
            wall_sec: total_secs,
            lists_probed_sum,
            lists_used_sum,
            rerank_sum,
            stage_us: stage_totals.into_iter().collect(),
            meta: PassMeta::from_allocation(&alloc, warmup_queries),
        })
    }

    // -------------------------------------------------------------------
    // Easy-flood gate (historical-methodology reproduction)
    // -------------------------------------------------------------------

    /// Historical-methodology reproduction gate: queries are the first N
    /// stored base vectors (orbvec's `--scenario easy-flood`), with exact
    /// ground truth computed by brute force. This exists ONLY for faithful
    /// same-methodology comparison with the historical orbvec artifacts; it is
    /// NOT the official stretch gate (which uses the standard sift query set)
    /// and the report is labeled as a reproduction.
    pub fn run_easyflood_gate(
        &self,
        dataset: &str,
        max_queries: usize,
        max_base: Option<usize>,
        out_path: Option<&str>,
    ) -> Result<GateReport, String> {
        let dir = resolve_dataset_dir(&self.config.bench.dataset_dir, dataset);
        let (base_name, _, _) = dataset_files(dataset);
        let base_path = dir.join(&base_name);
        if !base_path.exists() {
            return Err(format!("dataset not found: {}", base_path.display()));
        }
        self.say("[proxicord] easy-flood gate (historical methodology reproduction):");
        self.say("[proxicord]   queries = first N stored base vectors, exact GT by brute force");
        let base = Fvecs::load(&base_path, max_base).map_err(|e| e.to_string())?;
        let dim = base.dim;
        let n_base = base.n;
        let n_queries = max_queries.min(n_base);
        if n_queries == 0 {
            return Err("no easy-flood queries (dataset empty)".into());
        }
        let k_req = self.config.bench.k.max(100);

        // Query rows: copies of the first n_queries base vectors.
        let mut q_data = Vec::with_capacity(n_queries * dim);
        for i in 0..n_queries {
            q_data.extend_from_slice(base.row(i));
        }
        let queries = Fvecs {
            dim,
            data: q_data,
            n: n_queries,
        };

        // Exact ground truth (parallel over queries).
        let gt_t0 = Instant::now();
        let truths: Vec<Vec<i32>> = (0..n_queries)
            .into_par_iter()
            .map(|i| exact_topk(base.row(i), &base.data, dim, k_req))
            .collect();
        let gt_secs = gt_t0.elapsed().as_secs_f64();
        let mut gt_flat = Vec::with_capacity(n_queries * k_req);
        for t in &truths {
            gt_flat.extend_from_slice(t);
        }
        let gt = Ivecs {
            dim: k_req,
            data: gt_flat,
            n: n_queries,
        };
        println!(
            "[proxicord] exact ground truth: {n_queries} queries x top-{k_req} in {gt_secs:.1}s"
        );

        let build_t0 = Instant::now();
        let index = IvfIndex::build(
            &base.data,
            dim,
            &self.config,
            self.config.quant_rerank_precision(),
        )
        .map_err(|e| format!("build failed: {e}"))?;
        let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;
        drop(base);
        crate::utils::simd::trim_working_set();
        let index_mb = index.ann_index_bytes() as f64 / (1024.0 * 1024.0);
        let rerank_mb = index.rerank_store_bytes() as f64 / (1024.0 * 1024.0);

        let (qps, lats_us, results, fallbacks, scored_sum, rss_after) =
            self.search_pass(&index, &queries, n_queries, k_req)?;

        let p50 = percentile(&lats_us, 50);
        let p95 = percentile(&lats_us, 95);
        let p99 = percentile(&lats_us, 99);
        let recall1: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 1))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall10: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 10))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall20: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 20))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall50: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 50))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let recall100: f64 = (0..n_queries)
            .map(|i| recall_at(&results[i], gt_row(&gt, i), 100))
            .sum::<f64>()
            / n_queries.max(1) as f64;
        let fallback_rate = fallbacks as f64 / n_queries.max(1) as f64;
        let avg_scored = scored_sum as f64 / n_queries.max(1) as f64;

        let deterministic = {
            let first = n_queries.min(100);
            let (_, _, results2, _, _, _) = self.search_pass(&index, &queries, first, k_req)?;
            results
                .iter()
                .take(first)
                .zip(results2.iter())
                .all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.id == y.id)
                })
        };

        let stretch: Vec<GateVerdict> = stretch_targets(dataset)
            .into_iter()
            .map(|(metric, target, hib)| {
                let measured = match metric {
                    "recall@1" => recall1,
                    "recall@10" => recall10,
                    "recall@20" => recall20,
                    "recall@50" => recall50,
                    "recall@100" => recall100,
                    "qps" => qps,
                    "p95_ms" => p95 as f64 / 1000.0,
                    "p99_ms" => p99 as f64 / 1000.0,
                    "index_mb" => index_mb,
                    "rss_mb" => rss_after,
                    _ => 0.0,
                };
                GateVerdict {
                    metric: metric.to_string(),
                    measured,
                    stretch_target: target,
                    verdict: verdict_for(measured, target, hib).to_string(),
                }
            })
            .collect();

        let report = GateReport {
            label: "easy-flood".to_string(),
            dataset: dataset.to_string(),
            n_base,
            dim,
            n_queries,
            k: self.config.bench.k,
            workers: self.workers,
            quant_plan: format!("{:?}", self.config.quant.plan),
            rerank_precision: format!("{:?}", self.config.quant.rerank_precision),
            build_ms,
            qps,
            p50_us: p50,
            p95_us: p95,
            p99_us: p99,
            recall1,
            recall10,
            recall20,
            recall50,
            recall100,
            fallback_rate,
            avg_scored,
            index_mb,
            rerank_store_mb: rerank_mb,
            rss_mb: rss_after,
            deterministic,
            stretch,
            timestamp: timestamp_iso(),
            reproduction: true,
            machine: crate::utils::fingerprint::machine_state_json(),
        };

        println!();
        println!("==============================================================");
        println!("  Proxicord easy-flood gate (historical methodology reproduction)");
        println!("  queries are stored base vectors; exact GT by brute force");
        println!("  THIS IS NOT THE OFFICIAL STRETCH GATE (mixed sift queries)");
        println!("==============================================================");
        print_gate_report(&report, self.echo_stdout);
        emit_report_metrics(&report);
        if let Some(out) = out_path {
            write_json_artifact(out, &report)?;
            // (the ArtifactWritten event renders the path; no duplicate line)
        }
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Easy-flood exact ground truth helpers
// ---------------------------------------------------------------------------

/// Heap entry ordered by (distance, id) so the BinaryHeap root is the worst
/// kept candidate; with push + pop-over-capacity this keeps the exact k
/// smallest (distance, id) pairs, deterministically.
struct WorstFirst(f32, i32);

impl PartialEq for WorstFirst {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}
impl Eq for WorstFirst {}
impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

/// Exact top-k ids by squared L2 for one query against a contiguous base
/// matrix. Deterministic: ties broken by ascending id.
fn exact_topk(query: &[f32], base: &[f32], dim: usize, k: usize) -> Vec<i32> {
    let n = base.len() / dim;
    let mut heap = std::collections::BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        // Reuse the existing AVX2-dispatched exact-L2 kernel (utils/math).
        let d = crate::utils::math::l2_sqr(query, &base[i * dim..(i + 1) * dim]);
        heap.push(WorstFirst(d, i as i32));
        if heap.len() > k {
            heap.pop();
        }
    }
    let mut v: Vec<(f32, i32)> = heap.into_iter().map(|w| (w.0, w.1)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    v.into_iter().map(|(_, id)| id).collect()
}

fn gt_row(gt: &Ivecs, i: usize) -> &[i32] {
    &gt.data[i * gt.dim..(i + 1) * gt.dim]
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let mut v = sorted.to_vec();
    v.sort_unstable();
    // Nearest-rank percentile (1-based), clamped to the array.
    let idx = ((v.len() as f64 * pct as f64 / 100.0).ceil() as usize)
        .saturating_sub(1)
        .min(v.len() - 1);
    v[idx]
}

/// Noise-aware winner of a scaling ladder (M7.1).
///
/// A scaling run measures several worker counts of the *same* work. Picking the
/// fastest row by eye is only honest if the winner beats the runner-up by more
/// than the run's own spread, so this refuses to name a winner that is inside
/// the noise. Each sample is `(workers, qps, cv_fraction)`, where `cv_fraction`
/// is that row's coefficient of variation over its passes (`stdev / mean`).
///
/// This is the statistical core of the "clean, honest measurement" contract:
/// on a busy host a 20% CV can manufacture a 15% "win" out of scheduling luck,
/// and a number produced that way is not a win.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BestWorker {
    /// This worker count beat the runner-up by more than the noise level.
    Clear(usize),
    /// The top two rows are within noise of each other (ascending order).
    Tie(usize, usize),
    /// The run's spread is not estimable, so no winner can be separated from
    /// noise. Carries the top row and, when one exists, the runner-up.
    Undetermined(usize, Option<usize>),
    /// No usable samples.
    None,
}

impl std::fmt::Display for BestWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BestWorker::Clear(w) => write!(f, "{w} workers (clear of the runner-up)"),
            BestWorker::Tie(a, b) => write!(f, "tie between {a} and {b} workers (within noise)"),
            BestWorker::Undetermined(w, Some(r)) => write!(
                f,
                "no winner determinable: fewer than 2 measured passes per row, so the spread is unknown (highest measured {w} workers, runner-up {r})"
            ),
            BestWorker::Undetermined(w, None) => write!(
                f,
                "no winner determinable: fewer than 2 measured passes per row, so the spread is unknown (only {w} workers measured)"
            ),
            BestWorker::None => write!(f, "no measurable rows"),
        }
    }
}

/// Throughput scaling efficiency, one documented definition for the whole
/// repo: `efficiency(N) = QPS(N) / (N * QPS(1))`.
///
/// Returns `None` (rather than an invented number) when the ratio is undefined:
/// the baseline must be a finite, strictly positive QPS, `N` must be >= 1, and
/// the measured QPS must be finite and non-negative. `The ratio is 1.0 at
/// N = 1` by construction, so any value > 1 means the extra worker did more than
/// its proportional share (usually turbo/boost or a warm cache) and any value
/// < 1 means the added parallelism cost more than it bought.
pub fn scaling_efficiency(qps_n: Option<f64>, workers_n: usize, qps_1: Option<f64>) -> Option<f64> {
    let (q, b) = (qps_n?, qps_1?);
    if workers_n == 0 || !q.is_finite() || q < 0.0 || !b.is_finite() || b <= 0.0 {
        return None;
    }
    Some(q / (b * workers_n as f64))
}

/// See [`BestWorker`]. `samples` is `(workers, qps, cv_fraction)`; non-finite or
/// non-positive QPS rows are ignored. The margin must strictly exceed the
/// larger of the two rows' CVs for a winner to be declared.
///
/// `passes` is how many measured passes each row's CV was computed over. It is
/// not decoration: a CV is a *measured* spread, and with a single pass there is
/// no spread to measure — the CV comes back 0.0 by construction, not because
/// the row was quiet. Treating that 0.0 as a noise floor turns scheduling luck
/// into a "clear" win, which is the exact dishonesty this function exists to
/// prevent. So with `passes < 2` the answer is [`BestWorker::Undetermined`],
/// never `Clear`.
pub fn best_worker_count(samples: &[(usize, f64, f64)], passes: usize) -> BestWorker {
    let mut v: Vec<(usize, f64, f64)> = samples
        .iter()
        .copied()
        .filter(|(_, q, _)| q.is_finite() && *q > 0.0)
        .collect();
    if v.is_empty() {
        return BestWorker::None;
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // A single pass has no spread to compare a margin against. Refuse to name a
    // winner rather than invent a noise floor of zero.
    if passes < 2 {
        return BestWorker::Undetermined(v[0].0, v.get(1).map(|s| s.0));
    }
    if v.len() == 1 {
        return BestWorker::Clear(v[0].0);
    }
    let (w0, q0, c0) = v[0];
    let (w1, q1, c1) = v[1];
    let noise = c0.max(c1);
    let margin = if q1 > 0.0 {
        (q0 - q1) / q1
    } else {
        f64::INFINITY
    };
    if margin > noise {
        BestWorker::Clear(w0)
    } else {
        BestWorker::Tie(w0.min(w1), w0.max(w1))
    }
}

fn print_gate_report(report: &GateReport, echo_stdout: bool) {
    // Every line is a Log event (renderers show it); stdout echo only when
    // the runner is in its default plain mode.
    let line = |s: String| {
        crate::events::log_info(s.clone());
        if echo_stdout {
            println!("{s}");
        }
    };
    line(String::new());
    line("==============================================================".into());
    line(format!(
        "  Proxicord gate: {}  (dataset {})",
        report.label, report.dataset
    ));
    line("==============================================================".into());
    line(format!(
        "  build        : {:.0} ms  | index {:.2} MB ANN + {:.2} MB rerank | RSS {:.1} MB",
        report.build_ms, report.index_mb, report.rerank_store_mb, report.rss_mb
    ));
    line(format!(
        "  throughput   : {:.0} qps ({} workers) | p50 {:.0}us p95 {:.0}us p99 {:.0}us",
        report.qps, report.workers, report.p50_us, report.p95_us, report.p99_us
    ));
    line(format!(
        "  quality      : recall@1 {:.4} recall@10 {:.4} recall@20 {:.4} recall@50 {:.4} recall@100 {:.4} fallback {:.2}% deterministic {}",
        report.recall1,
        report.recall10,
        report.recall20,
        report.recall50,
        report.recall100,
        report.fallback_rate * 100.0,
        report.deterministic
    ));
    line("  stretch gates:".into());
    for g in &report.stretch {
        line(format!(
            "    [{:>5}] {:<10} measured {:>10.4}  stretch {:>10.4}",
            g.verdict, g.metric, g.measured, g.stretch_target
        ));
    }
    line("==============================================================".into());
    line(String::new());
}

/// Emit the final gate numbers as typed `Metric`/`Check` events (all
/// Measured - these come from the completed evaluation).
fn emit_report_metrics(report: &GateReport) {
    use crate::events::{emit, Event, MetricKind, Unit};
    let m = |name: &str, value: f64, unit: Unit| {
        emit(Event::Metric {
            name: name.into(),
            value,
            unit,
            kind: MetricKind::Measured,
        });
    };
    m("build_ms", report.build_ms, Unit::Milliseconds);
    m("qps", report.qps, Unit::Qps);
    m("p50_us", report.p50_us as f64, Unit::Microseconds);
    m("p95_us", report.p95_us as f64, Unit::Microseconds);
    m("p99_us", report.p99_us as f64, Unit::Microseconds);
    m("recall@1", report.recall1, Unit::Ratio);
    m("recall@10", report.recall10, Unit::Ratio);
    m("recall@20", report.recall20, Unit::Ratio);
    m("recall@50", report.recall50, Unit::Ratio);
    m("recall@100", report.recall100, Unit::Ratio);
    m("fallback_rate", report.fallback_rate, Unit::Ratio);
    m("index_mb", report.index_mb, Unit::Megabytes);
    m("rerank_store_mb", report.rerank_store_mb, Unit::Megabytes);
    m("rss_mb", report.rss_mb, Unit::Megabytes);
    emit(Event::Check {
        name: "deterministic".into(),
        status: if report.deterministic {
            crate::events::CheckStatus::Pass
        } else {
            crate::events::CheckStatus::Fail
        },
        detail: None,
    });
}

/// UTC ISO-8601 timestamp (dependency-free).
pub fn timestamp_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Write a JSON artifact atomically (temp file + rename) and report it as an
/// `ArtifactWritten` event.
pub fn write_json_artifact(path: &str, value: &impl Serialize) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let json = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    crate::engines::storage::write_atomic(Path::new(path), json.as_bytes())
        .map_err(|e| e.to_string())?;
    crate::events::emit(crate::events::Event::ArtifactWritten { path: path.into() });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::{L2Config, RerankPrecision};
    use rand::{Rng, SeedableRng};

    #[test]
    fn dataset_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.fvecs");
        let dim = 8usize;
        let n = 100usize;
        let mut bytes = Vec::new();
        for i in 0..n {
            bytes.extend_from_slice(&(dim as i32).to_le_bytes());
            for d in 0..dim {
                bytes.extend_from_slice(&(i as f32 + d as f32).to_le_bytes());
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let f = Fvecs::load(&path, None).unwrap();
        assert_eq!(f.n, n);
        assert_eq!(f.dim, dim);
        assert_eq!(f.row(3)[0], 3.0);
        let f2 = Fvecs::load(&path, Some(10)).unwrap();
        assert_eq!(f2.n, 10);
    }

    /// Write a uniform fvecs file: record i = dim header + row(i) where
    /// row(i)[d] = seed(i, d). Returns the total byte length.
    fn write_uniform_fvecs(
        path: &Path,
        dim: usize,
        n: usize,
        seed: fn(usize, usize) -> f32,
    ) -> u64 {
        let mut bytes = Vec::new();
        for i in 0..n {
            bytes.extend_from_slice(&(dim as i32).to_le_bytes());
            for d in 0..dim {
                bytes.extend_from_slice(&seed(i, d).to_le_bytes());
            }
        }
        std::fs::write(path, &bytes).unwrap();
        bytes.len() as u64
    }

    #[test]
    fn mapped_fvecs_matches_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.fvecs");
        let dim = 8usize;
        let n = 500usize;
        let seed = |i: usize, d: usize| i as f32 * 1.5 + d as f32 * 0.25 - 7.0;
        write_uniform_fvecs(&path, dim, n, seed);
        let owned = Fvecs::load(&path, None).unwrap();
        let mapped = MappedFvecs::open(&path).unwrap();
        assert_eq!(mapped.n(), n);
        assert_eq!(mapped.dim(), dim);
        assert_eq!(mapped.file_len(), (n * (4 + dim * 4)) as u64);
        // Every row is bit-identical, zero-copy vs owned.
        for i in 0..n {
            assert_eq!(mapped.row(i), owned.row(i), "row {i}");
            assert_eq!(mapped.read_row_owned(i).unwrap(), owned.row(i), "row {i}");
        }
        // read_rows chunking equals the owned flat data.
        let chunk = mapped.read_rows(10, 7).unwrap();
        assert_eq!(&chunk, &owned.data[10 * dim..17 * dim]);
        // 64-bit offset math.
        assert_eq!(mapped.record_offset(0), 4);
        assert_eq!(mapped.record_offset(1), 4 + (4 + dim * 4) as u64);
        // materialize == owned.
        let mat = mapped.materialize(Some(50)).unwrap();
        assert_eq!(mat.n, 50);
        assert_eq!(&mat.data, &owned.data[..50 * dim]);
        let mat_all = mapped.materialize(None).unwrap();
        assert_eq!(mat_all.n, n);
        assert_eq!(mat_all.data, owned.data);
    }

    #[test]
    fn mapped_ivecs_matches_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.ivecs");
        let dim = 100usize;
        let n = 120usize;
        let mut bytes = Vec::new();
        for i in 0..n {
            bytes.extend_from_slice(&(dim as i32).to_le_bytes());
            for d in 0..dim {
                bytes.extend_from_slice(&((i * 1000 + d) as i32).to_le_bytes());
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let owned = Ivecs::load(&path, None).unwrap();
        let mapped = MappedIvecs::open(&path).unwrap();
        assert_eq!(mapped.n(), n);
        assert_eq!(mapped.dim(), dim);
        for i in 0..n {
            assert_eq!(mapped.row(i), owned.row(i), "row {i}");
        }
        assert_eq!(mapped.materialize(None).unwrap().data, owned.data);
    }

    #[test]
    fn mapped_fvecs_64bit_offsets_sparse() {
        // Exercises the 64-bit offset path genuinely: a >4 GiB LOGICAL fvecs
        // file where only record 0 and a record past the u32 boundary are
        // actually written (the interior is a sparse zero region, valid fvecs
        // zero-vectors). This is an OFFSET-ARITHMETIC test, not a scale
        // measurement — it never claims millions of vectors were indexed.
        use std::io::{Seek, SeekFrom, Write};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("huge.fvecs");
        let dim = 8usize;
        let stride = (4 + dim * 4) as u64; // 36
        let r = 120_000_000u64; // record_offset(r) = 4 + r*36 = 4_320_000_004 > u32::MAX
        let logical_len = (r + 1) * stride;
        assert!(
            logical_len > u32::MAX as u64,
            "test must cross the 4 GiB boundary"
        );
        {
            let mut f = std::fs::File::create(&path).unwrap();
            // Record 0: real.
            f.write_all(&(dim as i32).to_le_bytes()).unwrap();
            for d in 0..dim {
                f.write_all(&(d as f32).to_le_bytes()).unwrap();
            }
            // Record r (past 4 GiB): real.
            f.seek(SeekFrom::Start(r * stride)).unwrap();
            f.write_all(&(dim as i32).to_le_bytes()).unwrap();
            for d in 0..dim {
                f.write_all(&(1000.0 + d as f32).to_le_bytes()).unwrap();
            }
            // Interior stays sparse (zeros); fix the logical size explicitly.
            f.set_len(logical_len).unwrap();
            f.flush().unwrap();
        }
        let m = MappedFvecs::open(&path).unwrap();
        assert_eq!(m.n(), (r + 1) as usize);
        assert_eq!(m.file_len(), logical_len);
        // The 64-bit offset math never truncates: exact u64 value and past the
        // u32 boundary (the bug class this test guards).
        assert_eq!(m.record_offset(r as usize), 4 + r * stride);
        assert!(m.record_offset(r as usize) > u32::MAX as u64);
        // Row 0 and the >4 GiB row read back exactly the written bytes.
        assert_eq!(m.row(0)[0], 0.0);
        assert_eq!(m.row(r as usize)[0], 1000.0);
        assert_eq!(m.row(r as usize)[dim - 1], 1000.0 + (dim - 1) as f32);
        // Interior (sparse zeros) reads as zero vectors.
        assert_eq!(m.row(1)[0], 0.0);
        // Sparse tail beyond the last written record also reads zeros.
        assert_eq!(m.row((r - 1) as usize)[0], 0.0);
    }

    #[test]
    fn mapped_fvecs_rejects_bad_files() {
        let dir = tempfile::tempdir().unwrap();
        // Truncated: length not a multiple of stride.
        let t = dir.path().join("trunc.fvecs");
        std::fs::write(&t, [1u8, 0, 0, 0, 0, 0, 0]).unwrap(); // dim 1 header, 3 bytes of data
        assert!(matches!(
            MappedFvecs::open(&t),
            Err(DatasetError::InvalidFormat(_))
        ));
        // Non-positive dim.
        let bad = dir.path().join("bad.fvecs");
        std::fs::write(&bad, [0xffu8; 8]).unwrap();
        assert!(matches!(
            MappedFvecs::open(&bad),
            Err(DatasetError::InvalidFormat(_))
        ));
        // Empty.
        let e = dir.path().join("empty.fvecs");
        std::fs::write(&e, []).unwrap();
        assert!(MappedFvecs::open(&e).is_err());
    }

    #[test]
    fn exact_topk_basic() {
        let dim = 8usize;
        let n = 100usize;
        let mut base = Vec::with_capacity(n * dim);
        for i in 0..n {
            for _ in 0..dim {
                base.push(i as f32);
            }
        }
        // Query = vector 42 -> exact top-1 must be 42 (distance 0).
        let q: Vec<f32> = (0..dim).map(|_| 42.0f32).collect();
        let top = exact_topk(&q, &base, dim, 5);
        // Distances from 42: 42->0; 41,43->8; 40,44->32. Ties by id.
        assert_eq!(top, vec![42, 41, 43, 40, 44]);
        // Determinism: repeated computation is byte-identical.
        let top2 = exact_topk(&q, &base, dim, 5);
        assert_eq!(top, top2);
    }

    #[test]
    fn percentiles() {
        let v = vec![100u64, 200, 300, 400, 500];
        assert_eq!(percentile(&v, 50), 300);
        assert_eq!(percentile(&v, 95), 500);
    }

    /// M7.1: a scaling winner is only reported when it clears the run's own
    /// measurement noise. A 5% QPS lead measured with a 20% CV is scheduling
    /// luck, not a win, and must come back as a tie.
    #[test]
    fn best_worker_count_respects_noise() {
        // No samples at all.
        assert_eq!(best_worker_count(&[], 5), BestWorker::None);
        // All rows invalid (zero / NaN throughput) are ignored.
        assert_eq!(
            best_worker_count(&[(1, 0.0, 0.01), (8, f64::NAN, 0.01), (16, -3.0, 0.01)], 5),
            BestWorker::None
        );
        // A single usable row always wins.
        assert_eq!(
            best_worker_count(&[(8, 5_000.0, 0.3)], 5),
            BestWorker::Clear(8)
        );
        // Clear win: 8w leads 16w by 40% with 3% spread on both.
        assert_eq!(
            best_worker_count(
                &[(1, 1_000.0, 0.01), (8, 7_000.0, 0.03), (16, 5_000.0, 0.03)],
                5
            ),
            BestWorker::Clear(8)
        );
        // Within noise: a 5% lead with a 20% CV on the runner-up is a tie.
        assert_eq!(
            best_worker_count(&[(8, 5_000.0, 0.02), (16, 4_762.0, 0.20)], 5),
            BestWorker::Tie(8, 16)
        );
        // The *larger* of the two CVs sets the bar, so a quiet winner cannot
        // claim a win over a noisy runner-up it does not really beat.
        assert_eq!(
            best_worker_count(&[(8, 5_000.0, 0.001), (16, 4_990.0, 0.25)], 5),
            BestWorker::Tie(8, 16)
        );
        // Ties are reported in ascending worker order regardless of input order.
        assert_eq!(
            best_worker_count(&[(16, 5_000.0, 0.3), (8, 5_000.0, 0.3)], 5),
            BestWorker::Tie(8, 16)
        );
    }

    /// A single measured pass has no spread, so its CV is 0.0 by construction.
    /// If that 0.0 were accepted as a noise floor every ladder would report a
    /// "clear" winner no matter how small the lead — a statistical claim with
    /// nothing behind it. The answer must be `Undetermined`, and the numbers
    /// still have to be reported (the top row and its runner-up are carried).
    #[test]
    fn best_worker_count_refuses_to_name_a_winner_from_one_pass() {
        // A 40% lead — an easy "clear" at passes >= 2 — is not a win on one pass.
        assert_eq!(
            best_worker_count(
                &[(1, 1_000.0, 0.0), (8, 7_000.0, 0.0), (16, 5_000.0, 0.0)],
                1
            ),
            BestWorker::Undetermined(8, Some(16))
        );
        // A 0.2% lead: same answer, for the same reason.
        assert_eq!(
            best_worker_count(&[(8, 5_000.0, 0.0), (16, 4_990.0, 0.0)], 1),
            BestWorker::Undetermined(8, Some(16))
        );
        // Even a lone row is not promoted to "clear of the runner-up" — there
        // is no runner-up and no spread to clear.
        assert_eq!(
            best_worker_count(&[(16, 11_000.0, 0.0)], 1),
            BestWorker::Undetermined(16, None)
        );
        // And it survives the invalid-row filter the same way.
        assert_eq!(
            best_worker_count(&[(1, f64::NAN, 0.0), (16, -3.0, 0.0)], 1),
            BestWorker::None
        );
        // The reason travels with the verdict for the report to print.
        assert!(
            best_worker_count(&[(8, 7_000.0, 0.0), (16, 5_000.0, 0.0)], 1)
                .to_string()
                .contains("no winner determinable")
        );
    }

    /// M7 total-CPU placement: the mask is the whole usable core set (LP tier
    /// excluded) and only the pool size scales with the requested count, so
    /// load spreads over the total usable CPU and a worker can migrate off a
    /// contended core. M6.1 had confined each pool to a sized prefix, which on
    /// a busy host left the pass pinned to one contended core (measured: a
    /// 1-worker pass on a single core while 12/16 cores were busy from other
    /// processes). Placement is still deterministic — only the machine's
    /// topology decides the mask. If placement regresses, this test fails.
    /// Windows-pinned: the assertions cover this machine's P/E tier contract
    /// (the 255H core map) — other platforms have no such tier contract to
    /// pin, so the test compiles only where its facts are meaningful.
    #[cfg(target_os = "windows")]
    #[test]
    fn placement_is_deterministic_and_capped() {
        let cfg = crate::engines::config::L2Config::default();
        let full = crate::utils::cpu::worker_affinity_mask();
        let cores = crate::utils::cpu::worker_cores().len();
        // Total-CPU placement: every pool's mask is the whole usable set, so
        // workers can spread across all good cores and migrate off a contended
        // one. Only the pool size scales with the requested count.
        let big_mask = GateRunner::new(cfg.clone(), cores.max(1))
            .placement()
            .affinity_mask;
        for w in [1usize, 2, 8, 16, 64] {
            let runner = GateRunner::new(cfg.clone(), w);
            let first = runner.placement();
            assert_eq!(
                first,
                runner.placement(),
                "placement must not vary between calls (w={w})"
            );
            assert_eq!(first.workers_requested, w.max(1));
            assert!(
                first.workers_created >= 1,
                "w={w}: a pool always has at least one worker"
            );
            assert!(
                first.workers_created <= first.workers_requested.min(cores.max(1)),
                "w={w}: created {} exceeds min(requested, usable)",
                first.workers_created
            );
            if first.pinning_applied && first.affinity_mask != 0 {
                assert_eq!(
                    first.affinity_mask, big_mask,
                    "w={w}: every pool gets the whole usable set"
                );
                assert_eq!(
                    first.affinity_mask.count_ones() as usize,
                    cores,
                    "w={w}: the mask must cover the whole usable set"
                );
                assert_eq!(
                    first.workers_created,
                    first.workers_requested.min(cores),
                    "w={w}: cap at the usable set"
                );
                assert_eq!(
                    first.affinity_mask & !full,
                    0,
                    "w={w}: mask escapes the usable core set"
                );
                // The contract must name the clamp, not just perform it.
                if first.workers_created < first.workers_requested {
                    let reason = first.clamp_reason.as_deref().unwrap_or("<none>");
                    assert!(
                        reason.contains("usable core set"),
                        "w={w}: clamp not explained: {reason}"
                    );
                } else {
                    assert!(
                        first.clamp_reason.is_none(),
                        "w={w}: unexpected clamp reason"
                    );
                }
            } else {
                assert_eq!(
                    (first.affinity_mask, first.workers_created),
                    (0, first.workers_requested),
                    "w={w}: an unpinned pool runs at the requested worker count"
                );
            }
        }
    }

    /// The allocation contract (M9): `is_exact`/`is_clamped` track the effective
    /// count, and the pool size actually created is what gets reported.
    #[test]
    fn worker_allocation_reports_requested_and_effective() {
        let exact = WorkerAllocation {
            workers_requested: 8,
            pinning_requested: true,
            pinning_applied: true,
            affinity_mask: 0b1111,
            affinity_cores: 4,
            pool_capacity: 4,
            workers_created: 8,
            clamp_reason: None,
        };
        assert!(exact.is_exact() && !exact.is_clamped());
        assert_eq!(exact.effective_concurrent_threads(), 8);

        let clamped = WorkerAllocation {
            workers_created: 14,
            pool_capacity: 14,
            clamp_reason: Some("requested 16 workers but the usable core set is 14".into()),
            ..exact.clone()
        };
        assert!(!clamped.is_exact() && clamped.is_clamped());
        assert_eq!(clamped.effective_concurrent_threads(), 14);
        assert!(clamped.clamp_reason.as_deref().unwrap().contains("16"));
    }

    /// The serialized meta must carry both the request and the pool's own thread
    /// count, and must surface the reason any gap exists.
    #[test]
    fn pass_meta_records_the_effective_worker_count() {
        let alloc = WorkerAllocation {
            workers_requested: 16,
            pinning_requested: true,
            pinning_applied: true,
            affinity_mask: 0b1011,
            affinity_cores: 3,
            pool_capacity: 3,
            workers_created: 3,
            clamp_reason: Some("capped at 3 usable cores".into()),
        };
        let meta = PassMeta::from_allocation(&alloc, 100);
        assert_eq!(meta.workers_requested, 16);
        assert_eq!(meta.workers_actual, 3);
        assert_eq!(meta.workers_created, 3);
        assert_eq!(meta.pool_capacity, 3);
        assert!(meta.pinning && meta.pinning_requested);
        assert_eq!(meta.warmup_queries, 100);
        assert!(meta.clamp_reason.is_some());
    }

    /// The meta block must describe the pass that ran, not the pass that was
    /// asked for: an artifact is only comparable across runs when it carries
    /// the actual worker count and the cores they were allowed on.
    #[test]
    fn pass_meta_is_serializable_and_self_consistent() {
        let meta = PassMeta {
            workers_requested: 16,
            workers_actual: 14,
            workers_created: 14,
            pool_capacity: 14,
            affinity_mask: 0b1011,
            affinity_cores: 3,
            pinning_requested: true,
            pinning: true,
            warmup_queries: 100,
            clamp_reason: Some("capped at 14 usable cores".to_string()),
        };
        let json = serde_json::to_value(&meta).expect("serialize");
        for key in [
            "workers_requested",
            "workers_actual",
            "workers_created",
            "pool_capacity",
            "affinity_mask",
            "affinity_cores",
            "pinning_requested",
            "pinning",
            "warmup_queries",
        ] {
            assert!(json.get(key).is_some(), "meta is missing {key}");
        }
        assert_eq!(json["affinity_cores"], 3);
    }

    #[test]
    fn verdicts() {
        assert_eq!(verdict_for(0.9999, 1.0, true), "CLOSE");
        assert_eq!(verdict_for(1.0, 1.0, true), "PASS");
        assert_eq!(verdict_for(0.4, 0.35, false), "CLOSE");
        assert_eq!(verdict_for(0.34, 0.35, false), "PASS");
        assert_eq!(verdict_for(0.1, 1.0, true), "MISS");
    }

    // -- Per-dataset calibrated defaults (2026-11-11 default flip) ----------

    /// Every certified board's calibrated point, pinned field by field. These
    /// are the engine's DEFAULT configuration now; a change here must be a
    /// re-certification decision, never an accident.
    #[test]
    #[test]
    fn calibrated_name_resolves_paths_and_the_hf_alias() {
        // A registry-resolved run carries an ABSOLUTE staging dir; the final
        // path component is the dataset name.
        assert!(calibrated_defaults("C:/proxicord/datasets/dbpedia-openai").is_some());
        assert!(calibrated_defaults("C:/Users/tetal/.proxicord/datasets/sift1m").is_some());
        // The HF directory alias maps to its calibrated key.
        assert!(calibrated_defaults("datasets/dbpedia-openai-100k").is_some());
        // A bare name still matches.
        assert!(calibrated_defaults("deep1m").is_some());
        // An unknown path does not silently match a calibrated board.
        assert!(calibrated_defaults("C:/data/my_corpus").is_none());
    }

    fn calibrated_defaults_match_certified_boards() {
        let cases: &[(&str, usize, usize, usize, usize, bool)] = &[
            // (name, np, rr, subdim, spill, residual) — docs/proxicord_kernels.md §6/§7b
            ("deep1m", 192, 4000, 8, 1, false),
            ("sift1m", 96, 2000, 8, 2, false),
            ("dbpedia-openai", 320, 5000, 24, 1, false),
            ("gist1m", 192, 3000, 16, 1, false),
            ("glove-norm", 128, 2000, 8, 1, false),
            ("deep1b", 128, 2000, 8, 1, false),
            ("glove-1m", 128, 2000, 8, 1, true),
        ];
        for &(name, np, rr, subdim, spill, residual) in cases {
            let cal = calibrated_defaults(name)
                .unwrap_or_else(|| panic!("calibrated_defaults('{name}') returned None"));
            assert_eq!(cal.balanced_nprobe, np, "{name}: balanced_nprobe");
            assert_eq!(cal.balanced_rerank, rr, "{name}: balanced_rerank");
            assert_eq!(cal.subdim, subdim, "{name}: subdim");
            assert_eq!(cal.spill, spill, "{name}: spill");
            assert_eq!(cal.residual, residual, "{name}: residual");
        }
        // An unknown dataset must not guess.
        assert!(calibrated_defaults("not-a-dataset").is_none());
        assert!(calibrated_defaults("").is_none());
        // `glove` (the uncalibrated 100-d lane) stays on the global defaults.
        assert!(calibrated_defaults("glove").is_none());
    }

    /// The calibrated point is the dataset-aware BASE: it replaces the global
    /// engine default, and an explicit override applied AFTER it wins.
    #[test]
    fn apply_calibrated_defaults_replaces_global_and_overrides_win() {
        use crate::engines::config::L2Config;
        // deep1m: the certified point replaces the global default (np 144 ->
        // 192, rr 1200 -> 4000) — a max() would be wrong here.
        let mut cfg = L2Config::default();
        assert!(apply_calibrated_defaults(&mut cfg, "deep1m"));
        assert_eq!(cfg.paths.balanced_nprobe, 192);
        assert_eq!(cfg.paths.balanced_rerank, 4000);
        assert_eq!(cfg.quant.subdim, 8);
        assert_eq!(cfg.index.spill, 1);
        assert!(!cfg.quant.pq_residual);
        // sift1m: the cert board is the spill-2 build at np96/rr2000 — LOWER
        // np than the global default 144 (the certified board is not a
        // budget raise, it is a different point).
        let mut cfg = L2Config::default();
        assert!(apply_calibrated_defaults(&mut cfg, "sift1m"));
        assert_eq!(cfg.paths.balanced_nprobe, 96);
        assert_eq!(cfg.paths.balanced_rerank, 2000);
        assert_eq!(cfg.index.spill, 2);
        // glove-1m: the certified lane is the residual build.
        let mut cfg = L2Config::default();
        assert!(apply_calibrated_defaults(&mut cfg, "glove-1m"));
        assert!(cfg.quant.pq_residual);
        // Unknown dataset: no-op (global defaults survive untouched).
        let mut cfg = L2Config::default();
        let before = cfg.clone();
        assert!(!apply_calibrated_defaults(&mut cfg, "not-a-dataset"));
        assert_eq!(cfg.paths.balanced_nprobe, before.paths.balanced_nprobe);
        assert_eq!(cfg.paths.balanced_rerank, before.paths.balanced_rerank);
        // Explicit override applied by the caller AFTER the calibrated base
        // always wins (the env/CLI resolution order).
        let mut cfg = L2Config::default();
        assert!(apply_calibrated_defaults(&mut cfg, "deep1m"));
        cfg.paths.balanced_nprobe = 512;
        cfg.paths.balanced_rerank = 6000;
        cfg.quant.subdim = 16;
        cfg.index.spill = 1;
        assert_eq!(cfg.paths.balanced_nprobe, 512);
        assert_eq!(cfg.paths.balanced_rerank, 6000);
        assert_eq!(cfg.quant.subdim, 16);
        assert_eq!(cfg.index.spill, 1);
    }

    /// Artifact resolution identity (F11 executable): a spill>=2 intent only
    /// ever resolves to the spill-suffixed artifact and a residual intent
    /// only to the `_res` artifact — the certified spill2 board must never
    /// silently fall back to the plain top-1 build under the certified name.
    #[test]
    fn calibrated_index_candidates_honor_identity() {
        // SIFT1M's certified board: the spill-2 artifact ONLY.
        assert_eq!(
            calibrated_index_candidates("sift1m", 2, false),
            vec!["artifacts/pitch/sift1m_spill2.index".to_string()]
        );
        // Explicit plain intent: the plain certified pair (no spill suffix).
        assert_eq!(
            calibrated_index_candidates("sift1m", 1, false),
            vec![
                "artifacts/pitch/sift1m.index".to_string(),
                "artifacts/sift1m.index".to_string(),
            ]
        );
        // glove-1m's certified lane: the residual artifact ONLY.
        assert_eq!(
            calibrated_index_candidates("glove-1m", 1, true),
            vec!["artifacts/pitch/glove-1m_res.index".to_string()]
        );
        // Plain intent for the other certified boards.
        assert_eq!(
            calibrated_index_candidates("deep1m", 1, false),
            vec![
                "artifacts/pitch/deep1m.index".to_string(),
                "artifacts/deep1m.index".to_string(),
            ]
        );
        // Unknown dataset: the generic plain pair (no calibrated knowledge).
        assert_eq!(
            calibrated_index_candidates("not-a-dataset", 1, false),
            vec![
                "artifacts/pitch/not-a-dataset.index".to_string(),
                "artifacts/not-a-dataset.index".to_string(),
            ]
        );
    }

    /// The calibrated defaults must reproduce the certified boards' artifact
    /// identity end-to-end: for every calibrated dataset the FIRST candidate
    /// for its calibrated intent is exactly the artifact the certification
    /// ran on (pitch naming), so a default-env resolution prefers it when
    /// present. Filesystem-light: asserts the names and that the certified
    /// headline artifacts exist in this repository.
    #[test]
    fn calibrated_headline_artifacts_exist() {
        // The certified indexes live in the gitignored artifacts/ tree — a
        // fresh clone or a CI runner does not have them. Skip-honest there
        // (disclosed on stdout); the gate re-arms the moment the local tree
        // carries the rebuilt certified indexes again.
        // Each certified artifact is checked independently. A missing file
        // is a loud failure ONLY when its source dataset is staged locally
        // (datasets/<name> with a base fvecs) — i.e. the artifact could and
        // must have been bootstrapped on this host. When the dataset is not
        // staged (fresh clone, CI, docs-only checkout) the artifact cannot
        // exist and its absence is disclosed, not failed.
        for name in ["deep1m", "sift1m"] {
            let cal = calibrated_defaults(name).expect("certified board");
            let cand = calibrated_index_candidates(name, cal.spill, cal.residual);
            let head = &cand[0];
            let (base_rel, _, _) = dataset_files(name);
            let dataset_dir = resolve_dataset_dir("datasets", name);
            let dataset_staged = dataset_dir.join(&base_rel).is_file();
            if std::path::Path::new(head).is_file() {
                let bytes = std::fs::metadata(head).map(|m| m.len()).unwrap_or(0);
                assert!(bytes > 0, "certified artifact {head} exists but is empty");
                continue;
            }
            assert!(
                !dataset_staged,
                "certified artifact {head} missing but dataset {name} is staged \
                 at {} — bootstrap it (scripts/bootstrap_certified_artifacts.ps1); \
                 the default-env board cannot reproduce without it",
                dataset_dir.display()
            );
            eprintln!(
                "skipped {name}: certified artifact {head} absent and dataset \
                 {name} is not staged under {} (fresh clone or CI) — the \
                 certified artifact pin only runs on a bench-equipped host",
                dataset_dir.display()
            );
        }
    }

    // -----------------------------------------------------------------------
    // Auto-scaled defaults: the subdivisibility matrix + the pure formulas
    // -----------------------------------------------------------------------

    /// The subdivisibility matrix: for EVERY tested dimensionality the
    /// auto-scaler must produce a PQ geometry the kernel can build —
    /// m ≤ MAX_M=64, m divides D exactly, subdim = D/m ≥ 1 — without
    /// panicking. Includes the diligence dims (384/768/1024/1536/3072), the
    /// certified-corpus dims (96/128/100/960), and the adversarial ones
    /// (200/50/7/13/1) that previously had no safe path at all.
    #[test]
    fn auto_scale_subdim_matrix_is_always_buildable() {
        const MAX_M: usize = crate::engines::quantization::MAX_M; // 64, kernel cap
        for d in [
            384usize, 768, 1024, 1536, 3072, 96, 100, 128, 960, 200, 50, 7, 13, 1,
        ] {
            let p = auto_scale_params(1_000_000, d, 8192.0);
            assert!(
                p.m >= 1 && p.m <= MAX_M,
                "d={d}: m={} out of [1, {MAX_M}]",
                p.m
            );
            assert_eq!(d % p.m, 0, "d={d}: m={} must divide d exactly", p.m);
            assert_eq!(p.subdim, d / p.m, "d={d}: subdim must be d/m");
            assert!(p.subdim >= 1, "d={d}: subdim must be >= 1");
            // The geometry must also satisfy the engine's own build invariant
            // (`PqQuantizer::from_bits` asserts m in [1, MAX_M] and exact
            // divisibility — reaching a constructed quantizer IS the check).
            let q = crate::engines::quantization::PqQuantizer::from_bits(d, p.subdim, vec![8; p.m]);
            assert_eq!(
                q.m, p.m,
                "d={d}: engine quantizer accepted the auto geometry"
            );
        }
    }

    /// The exact auto geometry for every documented dimensionality (the docs
    /// table pins these; a change here must be a documented change).
    #[test]
    fn auto_scale_dim_table_matches_the_documented_geometry() {
        let cases: &[(usize, usize, usize)] = &[
            // (d, m, subdim)
            (96, 12, 8),
            (128, 16, 8),
            (384, 48, 8),
            (768, 64, 12),
            (960, 64, 15),
            (1024, 64, 16),
            (1536, 64, 24),
            (3072, 64, 48),
            (100, 10, 10),
            (200, 25, 8),
            (50, 5, 10),
            (7, 1, 7),
            (13, 1, 13),
            (1, 1, 1),
        ];
        for &(d, m, subdim) in cases {
            let p = auto_scale_params(1_000_000, d, 8192.0);
            assert_eq!(p.m, m, "d={d}");
            assert_eq!(p.subdim, subdim, "d={d}");
        }
    }

    /// The size formulas: 2√N nlist, nlist/16 nprobe, N/250 rerank, the
    /// clamps, and the exact 10M / 1M / 50k points the auto-scaler exists for.
    #[test]
    fn auto_scale_size_formulas() {
        // 1M vectors (the measured rr4000 anchor): 2√1M = 2000 lists,
        // 6.25% coverage = 125 probes, rerank 1M/250 = 4000.
        let p = auto_scale_params(1_000_000, 96, 8192.0);
        assert_eq!(p.nlist, 2000);
        assert_eq!(p.nprobe, 125);
        assert_eq!(p.rerank, 4000);
        assert!(p.f16_prewarm);
        // 10M vectors (the investor demo): nlist 6325 (2·√10M = 6324.6),
        // rerank clamps at the measured 8000 ceiling.
        let p = auto_scale_params(10_000_000, 768, 8192.0);
        assert_eq!(p.nlist, 6325);
        assert_eq!(p.nprobe, 395); // 6325/16
        assert_eq!(p.rerank, 8000, "10M/250 = 40000 clamps at 8000");
        // 50k vectors: nlist 447 (2·√50k = 447.2), rerank floor 200
        // (50k/250 = 200 exactly, the clamp floor).
        let p = auto_scale_params(50_000, 96, 8192.0);
        assert_eq!(p.nlist, 447);
        assert_eq!(p.nprobe, 27); // 447/16 = 27
        assert_eq!(p.rerank, 200);
        // Tiny corpora: the floor keeps every knob >= 1.
        let p = auto_scale_params(3, 96, 8192.0);
        assert_eq!(p.nlist, 3, "round(2·√3) = 3");
        assert_eq!(p.nprobe, 1);
        assert_eq!(p.rerank, 200, "rerank floor");
        // The 65536 nlist ceiling for pathological N.
        let p = auto_scale_params(1_000_000_000_000, 96, f64::MAX);
        assert_eq!(p.nlist, 65536);
        assert_eq!(p.nprobe, 4096);
    }

    /// The dynamic resident budget (the 0.5×-raw rule) against the measured
    /// certified boards — the rule the hardcoded 100 MB budget is replaced by.
    #[test]
    fn resident_budget_matches_the_measured_boards() {
        // N×D×4/2e6, exactly.
        assert!((resident_budget_mb(1_000_000, 96) - 192.0).abs() < 1e-9);
        assert!((resident_budget_mb(1_000_000, 128) - 256.0).abs() < 1e-9);
        assert!((resident_budget_mb(1_000_000, 960) - 1920.0).abs() < 1e-9);
        // dbpedia: 114386 × 1536 × 4 = 702.79 MB raw → 351.39 MB budget.
        assert!((resident_budget_mb(114_386, 1536) - 351.393792).abs() < 1e-6);
        // The verdict arithmetic against the canonical artifact measurements
        // (artifacts/pitch/*.json): gist MET, dbpedia EXCEEDED, the honest
        // flips the dynamic budget produces.
        assert!(1915.6 <= resident_budget_mb(1_000_000, 960), "gist: met");
        assert!(
            377.7 > resident_budget_mb(114_386, 1536),
            "dbpedia: exceeded"
        );
        assert!(165.5 <= resident_budget_mb(1_000_000, 128), "sift1m: met");
    }

    /// The RAM check: warn-only, never a panic, and "unknown RAM" (probe 0)
    /// never blocks a build.
    #[test]
    fn auto_scale_ram_check_is_warn_only() {
        // 10M × 1536-d: estimate 10M × (64 + 3072) B = 31.4 GB — over an
        // 8 GB machine. Warn (the P4 suggestion), do not switch precision.
        let p = auto_scale_params(10_000_000, 1536, 8192.0);
        assert!(!p.fits_ram);
        let warn = p.ram_warning(8192.0).expect("over-RAM build must warn");
        assert!(warn.contains("P4"), "the warning names the escape hatch");
        assert!(warn.contains("NOT auto-switched"));
        // A generous RAM budget passes cleanly.
        let p = auto_scale_params(1_000_000, 96, 8192.0);
        assert!(p.fits_ram);
        assert!(p.ram_warning(8192.0).is_none());
        // Unknown RAM (probe returned 0): no verdict, no block.
        let p = auto_scale_params(10_000_000, 1536, 0.0);
        assert!(p.fits_ram, "unknown RAM must not fail the check");
        assert!(p.ram_warning(0.0).is_none());
        // The estimate formula against the certified-board measurements:
        // DEEP1M estimate 204 MB vs 206.2 measured (0.99×), gist estimate
        // 1e6×(64+1920)/1e6 = 1984 MB vs 1915.6 measured (1.04×) — the
        // estimator is honest at board scale (~4% on float corpora).
        let deep = auto_scale_params(1_000_000, 96, 0.0);
        assert!((deep.estimated_resident_mb - 204.0).abs() < 1e-9);
        let gist = auto_scale_params(1_000_000, 960, 0.0);
        assert!((gist.estimated_resident_mb - 1984.0).abs() < 1e-9);
    }

    /// The resolution ladder: the 7 certified boards KEEP their measured
    /// points verbatim (calibrated wins — never re-derived), every unknown
    /// name resolves to the pure auto point, and the two can be told apart.
    #[test]
    fn resolve_operating_point_layering() {
        // Certified wins for every known dataset, with the exact cert numbers.
        let deep = resolve_operating_point("deep1m", 1_000_000, 96, 8192.0);
        assert_eq!(deep.source, PointSource::Certified);
        assert_eq!(deep.balanced_nprobe, 192);
        assert_eq!(deep.balanced_rerank, 4000);
        assert_eq!(deep.subdim, 8);
        assert_eq!(deep.nlist, 2048);
        let sift = resolve_operating_point("sift1m", 1_000_000, 128, 8192.0);
        assert_eq!(sift.source, PointSource::Certified);
        assert_eq!(sift.balanced_nprobe, 96);
        assert_eq!(sift.spill, 2, "sift1m keeps its certified spill-2 build");
        let glove = resolve_operating_point("glove-1m", 1_184_704, 100, 8192.0);
        assert_eq!(glove.source, PointSource::Certified);
        assert!(glove.residual, "glove-1m keeps its residual lane");
        // gist1m: the auto point for the same shape would be np120/rr4000 —
        // the certified np192/rr3000/s16 must win untouched.
        let gist = resolve_operating_point("gist1m", 1_000_000, 960, 8192.0);
        assert_eq!(gist.source, PointSource::Certified);
        assert_eq!(gist.balanced_nprobe, 192);
        assert_eq!(gist.balanced_rerank, 3000);
        assert_eq!(gist.subdim, 16);
        let auto_gist = auto_scale_params(1_000_000, 960, 8192.0);
        assert_ne!(auto_gist.nprobe, gist.balanced_nprobe);
        // Unknown dataset: the auto tier, spill-1 / non-residual.
        let unknown = resolve_operating_point("investor-10m-demo", 10_000_000, 768, 8192.0);
        assert_eq!(unknown.source, PointSource::AutoScaled);
        assert_eq!(unknown.subdim, 12, "768-d auto geometry");
        assert_eq!(unknown.nlist, 6325);
        assert_eq!(unknown.balanced_rerank, 8000);
        assert_eq!(unknown.spill, 1);
        assert!(!unknown.residual);
        assert!((unknown.resident_budget_mb - 15360.0).abs() < 1e-6);
    }

    /// `fvecs_shape` reads the shape from the file header + size (4-byte
    /// read), matching a full `Fvecs::load` without the corpus I/O.
    #[test]
    fn fvecs_shape_matches_full_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shape.fvecs");
        let dim = 24usize;
        let n = 137usize;
        let seed = |i: usize, d: usize| i as f32 * 0.5 + d as f32;
        write_uniform_fvecs(&path, dim, n, seed);
        let (sn, sd) = fvecs_shape(&path).expect("valid fvecs");
        assert_eq!((sn, sd), (n, dim));
        let loaded = Fvecs::load(&path, None).unwrap();
        assert_eq!((loaded.n, loaded.dim), (sn, sd));
        // A truncated/garbage header returns None, not a panic.
        std::fs::write(&path, [0u8; 3]).unwrap();
        assert!(fvecs_shape(&path).is_none());
    }

    /// An unknown dataset whose files carry a real-world prefix still resolves
    /// by role — the auto tier must be reachable for a corpus laid out the way
    /// a conversion wrote it, not only for the documented `base.fvecs` names.
    #[test]
    fn unknown_dataset_files_resolve_by_role_when_prefixed() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        write_uniform_fvecs(&dir.join("acme_base.fvecs"), 4, 3, |i, j| (i + j) as f32);
        write_uniform_fvecs(&dir.join("acme_query.fvecs"), 4, 1, |i, j| (i * j) as f32);
        std::fs::write(dir.join("acme_gt.ivecs"), vec![0u8; 20]).unwrap();
        let (b, q, g) = resolve_unknown_dataset_files(dir);
        assert_eq!(
            (b.as_str(), q.as_str(), g.as_str()),
            ("acme_base.fvecs", "acme_query.fvecs", "acme_gt.ivecs")
        );
        // The shape probe now reaches a prefixed corpus (4-d, 3 rows).
        assert_eq!(fvecs_shape(&dir.join(&b)), Some((3, 4)));
        // Canonical names win when present; an empty dir keeps them so the
        // "nothing to auto-scale from" refusal stays accurate.
        let empty = tempfile::tempdir().unwrap();
        let (eb, eq, eg) = resolve_unknown_dataset_files(empty.path());
        assert_eq!(
            (eb.as_str(), eq.as_str(), eg.as_str()),
            ("base.fvecs", "query.fvecs", "groundtruth.ivecs")
        );
    }

    /// ONE real end-to-end smoke through the engine at an awkward dimension:
    /// a synthetic 384-d × 5k corpus (throwaway, deterministic) is scaled by
    /// the auto point, built through the REAL `IvfIndex::build` path (k-means
    /// then OPQ, then PQ train, then encode, then the rerank store) and
    /// searched through the
    /// engine's Balanced retrieval path — no panic anywhere. This is the
    /// geometry the old hardcoded subdim=8 default could not survive being
    /// asked about and the hardcoded nlist=2048 would over-partition.
    #[test]
    fn auto_scaled_unknown_dataset_builds_and_searches_at_384d() {
        use crate::core::types::ExecutionPath;
        let n = 5000usize;
        let dim = 384usize;
        // The pure-function point first (m=48/s8 for 384-d).
        let auto = auto_scale_params(n, dim, 8192.0);
        assert_eq!(auto.m, 48);
        assert_eq!(auto.subdim, 8);
        assert_eq!(auto.nlist, 141, "round(2·√5000) = 141");

        // Deterministic clustered corpus: 16 well-separated clusters.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2026);
        let mut vectors = vec![0.0f32; n * dim];
        let centers: Vec<f32> = (0..16 * dim).map(|_| rng.gen::<f32>() * 20.0).collect();
        for i in 0..n {
            let c = i % 16;
            for d in 0..dim {
                vectors[i * dim + d] = centers[c * dim + d] + (rng.gen::<f32>() - 0.5) * 2.0;
            }
        }

        // Build through the REAL engine path with the auto-scaled geometry
        // (training-iteration counts reduced for a bounded smoke; the code
        // path is identical: k-means -> OPQ -> PQ train -> encode -> stores).
        let point = resolve_operating_point("smoke-384d-5k", n, dim, 8192.0);
        assert_eq!(point.source, PointSource::AutoScaled);
        assert_eq!(point.subdim, 8);
        let mut cfg = L2Config::default();
        cfg.index.nlist = point.nlist;
        cfg.quant.subdim = point.subdim;
        cfg.index.train_sample = 1024;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.opq.train_sample = 1024;
        cfg.opq.iterations = 2;
        cfg.opq.kmeans_iters = 6;
        let index =
            crate::engines::index::IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16)
                .expect("384-d auto-scaled build must succeed");
        assert_eq!(index.n, n);
        assert_eq!(index.dim, dim);
        assert_eq!(
            index.nlist, point.nlist,
            "no shrink needed at nlist 141 << n"
        );
        assert_eq!(
            index.quant.subdim, 8,
            "the awkward dim took the auto subdim"
        );
        assert_eq!(index.quant.m, 48, "m=48 <= MAX_M=64, exact divisor of 384");
        // Build-phase accounting must cover the whole build (the phase
        // breakdown's own invariant; see BuildPhases).
        let phases = index.build_phases_ms();
        let sum = phases.kmeans_ms
            + phases.assign_ms
            + phases.opq_ms
            + phases.pq_train_ms
            + phases.encode_ms
            + phases.store_ms;
        assert!(
            (sum - index.build_ms()).abs() < 1.0,
            "phase sum {sum:.1} ms must equal build_ms {:.1} ms",
            index.build_ms()
        );

        // Search through the engine's retrieval path (not just exact_search).
        let engine = crate::engines::retrieval::RetrievalEngine::default();
        let budget = crate::core::types::PathBudget {
            nprobe: point.balanced_nprobe.max(8).min(index.nlist),
            candidate_top: 2000,
            rerank_top: point.balanced_rerank.min(1000),
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        // 20 held-out queries (fresh noise around a cluster center): the ANN
        // top-1 must agree with the index's exact search on most of them
        // (F16 rerank over a 200-deep pool; deterministic seed).
        let mut agree = 0usize;
        let queries = 20usize;
        for qi in 0..queries {
            let mut q = vec![0.0f32; dim];
            let c = qi % 16;
            for d in 0..dim {
                q[d] = centers[c * dim + d] + (rng.gen::<f32>() - 0.5) * 2.0;
            }
            let (hits, _) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .expect("search must succeed");
            assert_eq!(hits.len(), 10, "k=10 answered");
            let exact_top1 = index.exact_search(&q, 1)[0].0;
            if hits[0].0 == exact_top1 {
                agree += 1;
            }
        }
        assert!(
            agree >= queries * 3 / 4,
            "auto-scaled 384-d index top-1 agreement {agree}/{queries} — the \
             auto point must not degrade the engine below its own rerank bar"
        );
    }
}
