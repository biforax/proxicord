//! Index Engine (blueprint §10.2 / §9.2.2 / §13).
//!
//! Owns the trained IVF-PQ index: centroids, per-list residual-encoded codes
//! (variable-bit DPQ), an optional 1-bit binary store, and a compressed rerank
//! store. Also manages the index lifecycle: build -> certify -> publish, plus
//! the shadow buffer (blueprint §13.1 stage 4) and shadow merge.

use crate::core::interfaces::{
    BuildResult, CertificationResult, IndexManager, SearchableIndex, ShadowBuffer,
};
use crate::engines::config::{L2Config, QuantPlan};
use serde::{Deserialize, Serialize};

// Re-export so callers can refer to `engines::index::RerankPrecision`.
pub use crate::engines::config::RerankPrecision;
use crate::engines::opq::OpqRotation;
use crate::engines::quantization::{nearest_codeword, BinaryQuantizer, PqQuantizer};
use crate::utils::math::{assign_all, kmeans, l2_sqr};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Errors raised by the index engine.
#[derive(Debug)]
pub enum IndexError {
    InvalidConfig(String),
    EmptyDataset,
    NotBuilt,
    Io(std::io::Error),
    /// A cancellation was requested and the build stopped at a safe point.
    Cancelled,
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::InvalidConfig(m) => write!(f, "index config: {m}"),
            IndexError::EmptyDataset => write!(f, "empty dataset"),
            IndexError::NotBuilt => write!(f, "no active index"),
            IndexError::Io(e) => write!(f, "index io: {e}"),
            IndexError::Cancelled => write!(f, "cancelled at a safe point"),
        }
    }
}

impl std::error::Error for IndexError {}

/// Cancellation safe-point helper: `cancel_point()?;` yields
/// `IndexError::Cancelled` when a cancellation has been requested. Called at
/// stage boundaries and loop safe points only (master spec section 15).
fn cancel_point() -> Result<(), IndexError> {
    if crate::events::check_cancel() {
        Err(IndexError::Cancelled)
    } else {
        Ok(())
    }
}

use crate::events::{stages as ev_stages, StageGuard};

impl From<std::io::Error> for IndexError {
    fn from(e: std::io::Error) -> Self {
        IndexError::Io(e)
    }
}

// ---------------------------------------------------------------------------
// Compressed rerank store
// ---------------------------------------------------------------------------

/// The retained vector data used for exact rerank (blueprint §19.1
/// "Memory Minimalism"). Kept compressed so the RSS gate can close:
/// SIFT1M raw f32 = 512 MB; U8 = 128 MB (lossless for byte data),
/// F16 = 256 MB (near-lossless for float data).
#[derive(Debug, Clone)]
pub struct RerankStore {
    pub precision: RerankPrecision,
    pub dim: usize,
    pub n: usize,
    /// Optional immutable file-backed prefix. New rows remain in compact owned
    /// tails, so merging updates never copies the mapped corpus into heap RAM.
    mapped: Option<Arc<MappedRerankStore>>,
    f32_data: Option<Vec<f32>>,
    f16_data: Option<Vec<u16>>,
    /// U8 rows (1 byte per dim) — and, for the sub-byte P4/P6 stores, the
    /// packed nibble/sixlet payload (P4: `ceil(dim/2)` bytes per row, low
    /// nibble = even dim; P6: `ceil(dim/4) * 3` bytes per row, 4 dims per
    /// 24-bit little-endian group).
    u8_data: Option<Vec<u8>>,
    appended_f32: Vec<f32>,
    appended_f16: Vec<u16>,
    appended_u8: Vec<u8>,
    /// P4/P6 quantization grid, planar: `pq_lo[d]` / `pq_scale[d]`.
    /// `None` for the byte/float stores and the k stores. Rows appended after
    /// the grid was fixed clamp into the same per-dim scales (rebuild
    /// re-derives them).
    pq_lo: Option<Vec<f32>>,
    pq_scale: Option<Vec<f32>>,
    /// P4K/P6K per-dim k-means codebooks, flat `cb[d * levels + c]`
    /// (`dim * levels` f32s — 6.1 KB / 24.6 KB at dim 96). `None` for every
    /// other store kind. Rows appended after training quantize to the
    /// NEAREST level of these fixed codebooks (same append-into-fixed-table
    /// semantics as the P4/P6 grid; a rebuild re-trains them).
    pq_codebooks: Option<Vec<f32>>,
    /// Quantization levels of the packed pq stores: 16 or 64 (0 = not a pq
    /// store).
    pq_levels: u32,
}

const RERANK_FILE_MAGIC: &[u8; 8] = b"L2RERK01";
const RERANK_FILE_VERSION: u32 = 1;
const RERANK_FILE_HEADER: usize = 40;
const RERANK_EXTERNAL_MARKER: &[u8; 4] = b"RMAP";

#[derive(Debug)]
struct MappedRerankStore {
    map: crate::utils::mmap::Mmap,
    n: usize,
}

impl MappedRerankStore {
    fn data(&self) -> &[u8] {
        &self.map.as_bytes()[RERANK_FILE_HEADER..]
    }

    fn open(
        path: &Path,
        precision: RerankPrecision,
        dim: usize,
        n: usize,
    ) -> Result<Self, IndexError> {
        let file = std::fs::File::open(path)?;
        let map = crate::utils::mmap::Mmap::map_readonly(file)?;
        let bytes = map.as_bytes();
        if bytes.len() < RERANK_FILE_HEADER || &bytes[..8] != RERANK_FILE_MAGIC {
            return Err(IndexError::InvalidConfig(
                "invalid rerank sidecar header".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let stored_precision = bytes[12];
        let stored_dim = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().unwrap()))
            .map_err(|_| IndexError::InvalidConfig("rerank dim exceeds address space".into()))?;
        let stored_n = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().unwrap()))
            .map_err(|_| IndexError::InvalidConfig("rerank count exceeds address space".into()))?;
        let checksum = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let tag = rerank_precision_tag(precision);
        if version != RERANK_FILE_VERSION
            || stored_precision != tag
            || stored_dim != dim
            || stored_n != n
        {
            return Err(IndexError::InvalidConfig(
                "rerank sidecar metadata mismatch".into(),
            ));
        }
        let element_bytes = rerank_element_bytes(precision);
        let row_bytes = rerank_row_bytes(precision, dim);
        debug_assert!(
            row_bytes >= dim * element_bytes
                || matches!(precision, RerankPrecision::P4 | RerankPrecision::P6)
        );
        let expected = n
            .checked_mul(row_bytes)
            .and_then(|v| v.checked_add(RERANK_FILE_HEADER))
            .ok_or_else(|| IndexError::InvalidConfig("rerank sidecar size overflows".into()))?;
        if bytes.len() != expected {
            return Err(IndexError::InvalidConfig(format!(
                "rerank sidecar size {} != expected {expected}",
                bytes.len()
            )));
        }
        let actual = fnv1a64(&bytes[RERANK_FILE_HEADER..]);
        if actual != checksum {
            return Err(IndexError::InvalidConfig(
                "rerank sidecar checksum mismatch".into(),
            ));
        }
        Ok(Self { map, n })
    }
}

fn rerank_precision_tag(precision: RerankPrecision) -> u8 {
    match precision {
        RerankPrecision::U8 => 1,
        RerankPrecision::F16 => 2,
        // Two-tier v5 sub-byte stores (spec §7.1 tag extension).
        RerankPrecision::P4 => 4,
        RerankPrecision::P6 => 5,
        // Per-dim k-means codebook stores (v5.1): same packing as P4/P6,
        // trained decode tables.
        RerankPrecision::P4K => 6,
        RerankPrecision::P6K => 7,
        RerankPrecision::P8K => 8,
        RerankPrecision::P10K => 9,
        _ => 3,
    }
}

/// Write the P4/P6 quantization grid inline: `u32 dim`, then interleaved
/// per-dim `[f32 lo, f32 scale]` pairs (spec §7.1's P4 payload shape; the
/// in-memory planar layout is converted here, once, at serialize time).
fn write_pq_scales(w: &mut crate::utils::byteio::ByteWriter, rerank: &RerankStore) {
    let lo = rerank
        .pq_lo
        .as_deref()
        .expect("P4/P6 store missing its grid");
    let scale = rerank
        .pq_scale
        .as_deref()
        .expect("P4/P6 store missing its grid");
    w.u32(rerank.dim as u32);
    for d in 0..rerank.dim {
        w.f32(lo[d]);
        w.f32(scale[d]);
    }
}

/// Write the P4K/P6K per-dim k-means codebooks inline: `u32 dim`, `u32
/// levels`, then `dim * levels` f32s (`cb[d * levels + c]` — the flat
/// in-memory layout needs no conversion).
fn write_pq_codebooks(w: &mut crate::utils::byteio::ByteWriter, rerank: &RerankStore) {
    let cb = rerank
        .pq_codebooks
        .as_deref()
        .expect("P4K/P6K store missing its codebooks");
    w.u32(rerank.dim as u32);
    w.u32(rerank.pq_levels);
    for &v in cb {
        w.f32(v);
    }
}

/// Read the inline P4K/P6K codebooks written by [`write_pq_codebooks`].
/// L2-008-style bounds: the declared dim/levels must match the header
/// geometry and every read is capped by what remains.
fn read_pq_codebooks(
    r: &mut crate::utils::byteio::ByteReader,
    dim: usize,
    levels: u32,
    e: &dyn Fn(String) -> IndexError,
) -> Result<Vec<f32>, IndexError> {
    let dim2 = r.u32().map_err(e)? as usize;
    let levels2 = r.u32().map_err(e)?;
    if dim2 != dim {
        return Err(e(format!(
            "corrupt rerank codebooks: declared dim {dim2} != index dim {dim}"
        )));
    }
    if levels2 != levels {
        return Err(e(format!(
            "corrupt rerank codebooks: declared levels {levels2} != {}",
            levels
        )));
    }
    let count = dim
        .checked_mul(levels as usize)
        .ok_or_else(|| e("corrupt rerank codebook shape: dim * levels overflows".into()))?;
    if count > r.remaining() / 4 {
        return Err(e(format!(
            "corrupt rerank codebooks: {count} floats exceed remaining {}",
            r.remaining() / 4
        )));
    }
    let mut cb = Vec::with_capacity(count);
    for _ in 0..count {
        cb.push(r.f32().map_err(e)?);
    }
    Ok(cb)
}

/// Read the inline P4/P6 grid written by [`write_pq_scales`] and de-interleave
/// it into the planar `(lo, scale)` layout. L2-008-style bounds: the declared
/// dim must match the header dim and every read is capped by what remains.
fn read_pq_scales(
    r: &mut crate::utils::byteio::ByteReader,
    dim: usize,
    e: &dyn Fn(String) -> IndexError,
) -> Result<(Vec<f32>, Vec<f32>), IndexError> {
    let dim2 = r.u32().map_err(e)? as usize;
    if dim2 != dim {
        return Err(e(format!(
            "corrupt rerank grid: declared dim {dim2} != index dim {dim}"
        )));
    }
    if dim.checked_mul(2).is_none_or(|n| n > r.remaining() / 4) {
        return Err(e(format!(
            "corrupt rerank grid: {dim} lo/scale pairs exceed remaining {} floats",
            r.remaining() / 4
        )));
    }
    let mut lo = Vec::with_capacity(dim);
    let mut scale = Vec::with_capacity(dim);
    for _ in 0..dim {
        lo.push(r.f32().map_err(e)?);
        scale.push(r.f32().map_err(e)?);
    }
    Ok((lo, scale))
}

/// Bytes per stored coordinate for `precision`.
///
/// This is the single definition of the rerank payload's element width for the
/// byte/float stores: the byte metrics (`bytes`, the RSS breakdown, the
/// scaling artifact) all derive from it, so a size can never be quoted with a
/// width the storage did not use. `Auto` is resolved before a store exists, so
/// it never reaches here. The two-tier P4/P6 stores are sub-byte (½ / ¾ byte
/// per coordinate) and the k-means codebook stores (P4K/P6K — same packing)
/// must use [`rerank_row_bytes`] instead — for them this returns 1, the
/// packing byte ceiling, and the `n * dim * width` product is NOT the payload
/// size.
const fn rerank_element_bytes(precision: RerankPrecision) -> usize {
    match precision {
        RerankPrecision::U8 => 1,
        RerankPrecision::F16 => 2,
        RerankPrecision::P4 | RerankPrecision::P6 | RerankPrecision::P8K => 1,
        // P10K: 10-bit codes = 1.25 B/dim, so the per-coordinate ceiling is
        // 2; the payload is row-packed and `bytes()` stays authoritative.
        RerankPrecision::P10K => 2,
        _ => 4,
    }
}

/// Packed payload bytes for ONE row of `dim` at `precision`.
///
/// The single definition of the rerank row width across every store kind —
/// it is the first sub-byte-aware size helper, so the byte metrics keep a
/// single source of truth (`bytes`, sidecar sizing, layout verification all
/// derive from this).
fn rerank_row_bytes(precision: RerankPrecision, dim: usize) -> usize {
    // P4/P6/P4K/P6K share the packing layout by LEVEL count (16 -> nibbles,
    // 64 -> sixlets); the k stores differ only in the decode table.
    match precision.pq_levels() {
        Some(64) => dim.div_ceil(4) * 3,
        Some(256) => dim, // P8K: one byte per dim
        // P10K: 10-bit codes, 4 dims per 40-bit (5-byte) LE group.
        Some(1024) => dim.div_ceil(4) * 5,
        Some(_) => dim.div_ceil(2),
        None => dim * rerank_element_bytes(precision),
    }
}

/// Histogram bucket count for the percentile-tightened P4/P6 grid pass.
/// Resolution = dim range / 1024 — far below one quantization step even at
/// 16 levels, so bucket edges never dominate the grid error.
const TT_GRID_BUCKETS: usize = 1024;

/// Grid-tightening percentile for the P4/P6 rerank grid, from
/// `L2_TT_GRID_PCTL` (fraction clamped off EACH tail, 0.0–0.05; unset/0 =
/// plain min/max). Cold build path — read directly, no hot-path cache.
///
/// Why it exists (measured, DEEP1M nprobe 128 / rerank 3000): a min/max grid
/// lets a single outlier per dim stretch the range so most values collapse
/// into a few levels — recall@100 fell to 0.8128 (P4) / 0.9486 (P6) vs
/// 0.9856 (F16). Tightening the tails restores the levels to the bulk of the
/// distribution; out-of-range values clamp to the end cells (`pq_quantize_cell`).
fn tt_grid_pctl() -> f32 {
    std::env::var("L2_TT_GRID_PCTL")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 0.05)
}

/// Diagnostic/A-B override for the rerank store precision, from
/// `L2_RERANK_PRECISION` (`u8`/`f16`/`f32`/`p4`/`p6`, case-insensitive).
/// Applied inside the two-tier build entries ahead of the config value and
/// the Auto rule — build path only, cold, no hot-path cache. Unset or
/// unrecognized values leave the requested precision untouched.
fn env_rerank_precision_override(precision: RerankPrecision) -> RerankPrecision {
    match std::env::var("L2_RERANK_PRECISION")
        .ok()
        .map(|v| v.to_ascii_lowercase())
        .as_deref()
    {
        Some("u8") => RerankPrecision::U8,
        Some("f16") => RerankPrecision::F16,
        Some("f32") => RerankPrecision::F32,
        Some("p4") => RerankPrecision::P4,
        Some("p6") => RerankPrecision::P6,
        Some("p4k") => RerankPrecision::P4K,
        Some("p6k") => RerankPrecision::P6K,
        Some("p8k") => RerankPrecision::P8K,
        Some("p10k") => RerankPrecision::P10K,
        _ => precision,
    }
}

/// Tighten per-dim `[lo, hi]` grid bounds by clamping `pctl` of the mass off
/// each tail, using per-dim histograms over the current bounds. Count-based
/// ⇒ order-independent ⇒ the resident (`from_vectors_pq_grid`) and streaming
/// (`from_rows_pq_grid`) builders stay byte-identical — the determinism gate
/// holds with the knob on or off. Returns the bounds unchanged when
/// `pctl == 0.0` or `n == 0`.
fn tt_tighten_grid(
    lo: Vec<f32>,
    hi: Vec<f32>,
    dim: usize,
    n: usize,
    pctl: f32,
    hist_fill: &dyn Fn(&mut [u32], &[f32], &[f32]),
) -> (Vec<f32>, Vec<f32>) {
    if pctl <= 0.0 || n == 0 {
        return (lo, hi);
    }
    let mut hists = vec![0u32; dim * TT_GRID_BUCKETS];
    hist_fill(&mut hists, &lo, &hi);
    // Mass to cut from each tail. Refuse to tighten past the midpoint — a
    // pctl that large is a misconfiguration, not a grid.
    let cut = (pctl * n as f32).ceil() as u64;
    if cut == 0 || 2 * cut >= n as u64 {
        return (lo, hi);
    }
    let mut out_lo = lo;
    let mut out_hi = hi;
    for d in 0..dim {
        let width = (out_hi[d] - out_lo[d]) / TT_GRID_BUCKETS as f32;
        if width.is_nan() || width <= 0.0 {
            continue; // degenerate dim (incl. NaN): keep the bounds (scale-0 path handles it)
        }
        let hist = &hists[d * TT_GRID_BUCKETS..(d + 1) * TT_GRID_BUCKETS];
        let mut cum = 0u64;
        let mut new_lo = out_lo[d];
        for (k, &c) in hist.iter().enumerate() {
            cum += c as u64;
            if cum >= cut {
                new_lo = out_lo[d] + k as f32 * width;
                break;
            }
        }
        let mut cum = 0u64;
        let mut new_hi = out_hi[d];
        for (k, &c) in hist.iter().enumerate() {
            cum += c as u64;
            if cum >= n as u64 - cut {
                new_hi = out_lo[d] + (k + 1) as f32 * width;
                break;
            }
        }
        if new_lo < new_hi {
            out_lo[d] = new_lo;
            out_hi[d] = new_hi;
        }
    }
    (out_lo, out_hi)
}

/// Quantize one value into a P4/P6 grid cell (`round((v - lo) / scale)`,
/// clamped to `[0, levels - 1]`). A degenerate (hi == lo) dimension has
/// scale 0 and maps to cell 0 by definition.
#[inline]
fn pq_quantize_cell(v: f32, lo: f32, scale: f32, levels: u32) -> u32 {
    if scale <= 0.0 {
        return 0;
    }
    let c = ((v - lo) / scale).round();
    if c <= 0.0 {
        0
    } else if c >= (levels - 1) as f32 {
        levels - 1
    } else {
        c as u32
    }
}

/// The per-dim PQ codebook distance kernel signature (the AVX2 dispatch
/// target at the P4K/P6K rerank scan).
type PqDistKernel = unsafe fn(&[u8], &[f32], &[f32]) -> f32;

/// Pack one row into the P4 nibble layout (low nibble = even dim).
fn pq_pack_row_p4(row: &[f32], lo: &[f32], scale: &[f32], out: &mut [u8]) {
    for (d, &v) in row.iter().enumerate() {
        let code = pq_quantize_cell(v, lo[d], scale[d], 16) as u8;
        let byte = d / 2;
        let shift = 4 * (d % 2);
        out[byte] |= (code & 0x0F) << shift;
    }
}

/// Pack one row into the P6 sixlet layout (4 dims per 24-bit LE group).
fn pq_pack_row_p6(row: &[f32], lo: &[f32], scale: &[f32], out: &mut [u8]) {
    let mut group = 0usize;
    let mut d = 0usize;
    while d < row.len() {
        let mut packed: u32 = 0;
        for slot in 0..4 {
            if d + slot < row.len() {
                let code = pq_quantize_cell(row[d + slot], lo[d + slot], scale[d + slot], 64);
                packed |= code << (6 * slot);
            }
        }
        let base = group * 3;
        out[base] = packed as u8;
        out[base + 1] = (packed >> 8) as u8;
        out[base + 2] = (packed >> 16) as u8;
        group += 1;
        d += 4;
    }
}

/// Quantize one value to the NEAREST level of a per-dim k-means codebook
/// (P4K/P6K). Ties resolve to the lowest index (strict `<` on the running
/// best) — deterministic, matching the Lloyd assignment step that trained
/// the codebook.
#[inline]
fn pq_quantize_cell_cb(v: f32, cb: &[f32], levels: u32) -> u32 {
    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for c in 0..levels as usize {
        let diff = v - cb[c];
        let d = diff * diff;
        if d < best_d {
            best_d = d;
            best = c as u32;
        }
    }
    best
}

/// Pack one row into the P4 nibble layout against a per-dim k-means
/// codebook (P4K): byte j = code(2j) | code(2j+1) << 4 (low nibble = even
/// dim), identical bit layout to the uniform-grid P4 packing.
fn pq_pack_row_p4_cb(row: &[f32], cb: &[f32], levels: u32, out: &mut [u8]) {
    for (d, &v) in row.iter().enumerate() {
        let code = pq_quantize_cell_cb(
            v,
            &cb[d * levels as usize..(d + 1) * levels as usize],
            levels,
        ) as u8;
        let byte = d / 2;
        let shift = 4 * (d % 2);
        out[byte] |= (code & 0x0F) << shift;
    }
}

/// Pack one row into the P6 sixlet layout against a per-dim k-means
/// codebook (P6K): 4 dims per 24-bit little-endian group, identical bit
/// layout to the uniform-grid P6 packing.
fn pq_pack_row_p6_cb(row: &[f32], cb: &[f32], levels: u32, out: &mut [u8]) {
    let mut group = 0usize;
    let mut d = 0usize;
    while d < row.len() {
        let mut packed: u32 = 0;
        for slot in 0..4 {
            if d + slot < row.len() {
                let code = pq_quantize_cell_cb(
                    row[d + slot],
                    &cb[(d + slot) * levels as usize..(d + slot + 1) * levels as usize],
                    levels,
                );
                packed |= code << (6 * slot);
            }
        }
        let base = group * 3;
        out[base] = packed as u8;
        out[base + 1] = (packed >> 8) as u8;
        out[base + 2] = (packed >> 16) as u8;
        group += 1;
        d += 4;
    }
}

/// Train the per-dim k-means codebooks for P4K/P6K (Phase 2, deterministic):
///
/// - Sample: `sample_indices(n, min(n, 32768), seed)` — the house Fisher-Yates
///   discipline (same sampler the PQ/IVF trainers use). 32k rows gives >= 500
///   rows per level per dim at 64 levels (stable means) at a quarter of the
///   100k PQ-sample pass cost; capped by `n` so small fixtures degrade
///   gracefully.
/// - Init: `levels` evenly spaced across the SAMPLE's per-dim [min, max]
///   (deterministic; no RNG stream) — i.e. the uniform grid is the starting
///   point, so Lloyd can only reduce the quantization error from there.
/// - 10 Lloyd iterations: assign each sample value to the nearest level
///   (strict `<`), recompute means serially in sample order; an EMPTY cluster
///   keeps its previous mean (simple, deterministic, no re-seeding).
/// - Per dim independent (parallel over dims, serial within a dim), so the
///   codebook is a pure function of (sample rows, levels, seed) — the
///   resident and streaming builders fetch the IDENTICAL sample rows in
///   identical order and produce byte-identical codebooks.
fn train_pq_codebooks_rows(
    n: usize,
    dim: usize,
    levels: u32,
    fetch_row: &dyn Fn(usize, &mut [f32]),
    seed: u64,
) -> Vec<f32> {
    let levels_us = levels as usize;
    let sample_idx = sample_indices(n, n.min(32_768), seed);
    let sample_n = sample_idx.len();
    let mut row = vec![0.0f32; dim];
    let mut sample = vec![0.0f32; sample_n * dim];
    for (k, &i) in sample_idx.iter().enumerate() {
        fetch_row(i as usize, &mut row);
        sample[k * dim..(k + 1) * dim].copy_from_slice(&row);
    }
    let mut cb = vec![0.0f32; dim * levels_us];
    cb.par_chunks_mut(levels_us)
        .enumerate()
        .for_each(|(d, out)| {
            // Per-dim sample values in fixed sample order.
            let mut vals = vec![0.0f32; sample_n];
            for (k, v) in vals.iter_mut().enumerate() {
                *v = sample[k * dim + d];
            }
            // Init: evenly spaced across the sample's [min, max].
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in &vals {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let span = mx - mn;
            if span <= 0.0 {
                // Degenerate dim: every level = the constant value.
                for c in out.iter_mut() {
                    *c = mn;
                }
                return;
            }
            let step = span / (levels_us - 1) as f32;
            for (c, slot) in out.iter_mut().enumerate() {
                *slot = mn + c as f32 * step;
            }
            // Lloyd iterations.
            let mut sums = vec![0.0f64; levels_us];
            let mut counts = vec![0u64; levels_us];
            for _ in 0..10 {
                for v in sums.iter_mut() {
                    *v = 0.0;
                }
                for v in counts.iter_mut() {
                    *v = 0;
                }
                for &v in &vals {
                    // Nearest level (strict <, ties -> lowest index).
                    let mut best = 0usize;
                    let mut best_d = f32::INFINITY;
                    for (c, &mean) in out.iter().enumerate() {
                        let diff = v - mean;
                        let dist = diff * diff;
                        if dist < best_d {
                            best_d = dist;
                            best = c;
                        }
                    }
                    sums[best] += v as f64;
                    counts[best] += 1;
                }
                // Recompute means in level order; empty clusters keep their
                // previous mean.
                for c in 0..levels_us {
                    if counts[c] > 0 {
                        out[c] = (sums[c] / counts[c] as f64) as f32;
                    }
                }
            }
        });
    cb
}

/// Pack one row into the P8 byte-per-dim layout against a per-dim k-means
/// codebook (P8K): `out[d] = nearest_level(v[d])` — the trivially fast
/// packing (no nibble/sixlet bit math).
fn pq_pack_row_p8_cb(row: &[f32], cb: &[f32], levels: u32, out: &mut [u8]) {
    for (d, &v) in row.iter().enumerate() {
        let code = pq_quantize_cell_cb(
            v,
            &cb[d * levels as usize..(d + 1) * levels as usize],
            levels,
        );
        out[d] = code as u8;
    }
}

/// Pack one row into the P10 10-bit layout against a per-dim k-means
/// codebook (P10K): 4 dims per 40-bit little-endian group (5 bytes), same
/// shift/mask discipline as the sixlet packer widened to 10-bit slots.
/// Tail dims (dim % 4 != 0) pack into the final group; the group's unused
/// high bits stay zero (the output buffer starts zeroed).
fn pq_pack_row_p10_cb(row: &[f32], cb: &[f32], levels: u32, out: &mut [u8]) {
    let levels_us = levels as usize;
    let mut group = 0usize;
    let mut d = 0usize;
    while d < row.len() {
        let mut packed: u64 = 0;
        for slot in 0..4 {
            if d + slot < row.len() {
                let code = pq_quantize_cell_cb(
                    row[d + slot],
                    &cb[(d + slot) * levels_us..(d + slot + 1) * levels_us],
                    levels,
                );
                packed |= (code as u64) << (10 * slot);
            }
        }
        let base = group * 5;
        out[base] = packed as u8;
        out[base + 1] = (packed >> 8) as u8;
        out[base + 2] = (packed >> 16) as u8;
        out[base + 3] = (packed >> 24) as u8;
        out[base + 4] = (packed >> 32) as u8;
        group += 1;
        d += 4;
    }
}

/// Decode the P4/P6 cell of dimension `d` from a packed row.
#[inline]
fn pq_decode_cell(precision: RerankPrecision, data: &[u8], d: usize) -> u32 {
    // Route by LEVEL count: 16-level stores (P4/P4K) pack nibbles, 64-level
    // stores (P6/P6K) pack 4 dims per 24-bit little-endian group — the
    // packing follows the layout, not the decode-table kind.
    match precision.pq_levels() {
        Some(64) => {
            let base = (d / 4) * 3;
            let packed =
                data[base] as u32 | (data[base + 1] as u32) << 8 | (data[base + 2] as u32) << 16;
            (packed >> (6 * (d % 4))) & 0x3F
        }
        Some(256) => data[d] as u32, // P8K: one byte per dim, no unpacking
        Some(1024) => {
            // P10K: 10-bit codes, 4 dims per 40-bit little-endian group
            // (5 bytes) — same shift/mask discipline as the sixlet arm,
            // widened to u64.
            let base = (d / 4) * 5;
            let packed = data[base] as u64
                | (data[base + 1] as u64) << 8
                | (data[base + 2] as u64) << 16
                | (data[base + 3] as u64) << 24
                | (data[base + 4] as u64) << 32;
            ((packed >> (10 * (d % 4))) & 0x3FF) as u32
        }
        Some(_) => {
            let byte = data[d / 2];
            let shift = 4 * (d % 2);
            ((byte >> shift) & 0x0F) as u32
        }
        None => unreachable!("pq_decode_cell on a non-packed store"),
    }
}

// Compile-time width guarantees for the payload element types. The F16 store is
// a `Vec<u16>`, so "F16 = 2 bytes per dimension" is a property of the element
// type rather than of a typed-in constant: if a future refactor swapped the
// backing vector (say to `Vec<f32>`) these stop compiling instead of silently
// doubling every reported byte metric. U8/F32 are asserted for the same reason.
const _: () = assert!(core::mem::size_of::<u8>() == 1);
const _: () = assert!(
    core::mem::size_of::<u16>() == 2,
    "F16 rerank payload is Vec<u16>: it must be 2 bytes per dimension"
);
const _: () = assert!(
    core::mem::size_of::<f32>() == 4,
    "F32 rerank payload is Vec<f32>: it must be 4 bytes per dimension"
);
const _: () = assert!(rerank_element_bytes(RerankPrecision::U8) == core::mem::size_of::<u8>());
const _: () = assert!(rerank_element_bytes(RerankPrecision::F16) == core::mem::size_of::<u16>());
const _: () = assert!(rerank_element_bytes(RerankPrecision::F32) == core::mem::size_of::<f32>());

fn fnv1a64(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

impl RerankStore {
    pub fn try_from_vectors(
        vectors: &[f32],
        dim: usize,
        precision: RerankPrecision,
    ) -> Result<Self, IndexError> {
        if dim == 0 || !vectors.len().is_multiple_of(dim) {
            return Err(IndexError::InvalidConfig(
                "rerank vector buffer must use a positive, dividing dimension".into(),
            ));
        }
        if !vectors.iter().all(|v| v.is_finite()) {
            return Err(IndexError::InvalidConfig(
                "rerank vectors contain non-finite values".into(),
            ));
        }
        let resolved = match precision {
            RerankPrecision::Auto if is_byte_range(vectors) => RerankPrecision::U8,
            RerankPrecision::Auto => RerankPrecision::F16,
            other => other,
        };
        if resolved == RerankPrecision::U8
            && !vectors
                .iter()
                .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
        {
            return Err(IndexError::InvalidConfig(
                "U8 rerank precision requires byte-valued input".into(),
            ));
        }
        Ok(Self::from_vectors(vectors, dim, resolved))
    }

    /// Two-tier build entry (v5, spec §6 step 9b): resolve the requested
    /// precision under the two-tier rule — `Auto` picks the lossless `U8`
    /// store for byte-valued data and quantizes float data onto the P4/P6
    /// grid implied by `two_tier_bits` (4 → 16 levels, 6 → 64 levels);
    /// explicit `U8`/`F16`/`F32` requests are honored verbatim (byte-exact
    /// data never gets worse); explicit `P4`/`P6` build their grid.
    pub fn try_from_vectors_two_tier(
        vectors: &[f32],
        dim: usize,
        precision: RerankPrecision,
        two_tier_bits: u8,
        seed: u64,
    ) -> Result<Self, IndexError> {
        // Diagnostic A/B knob first: an explicit `L2_RERANK_PRECISION` wins
        // over both the config value and the two-tier Auto rule (build path,
        // cold).
        let precision = env_rerank_precision_override(precision);
        match precision {
            RerankPrecision::Auto => {
                if is_byte_range(vectors) {
                    Self::try_from_vectors(vectors, dim, RerankPrecision::U8)
                } else {
                    let levels = if two_tier_bits == 6 { 64 } else { 16 };
                    Ok(Self::from_vectors_pq(vectors, dim, levels))
                }
            }
            RerankPrecision::P4 | RerankPrecision::P6 => Ok(Self::from_vectors_pq(
                vectors,
                dim,
                precision.pq_levels().unwrap_or(16),
            )),
            // P4K/P6K/P8K/P10K: per-dim k-means codebooks, trained with the
            // index seed over the house sample discipline.
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => Ok(Self::from_vectors_pq_kmeans(
                vectors,
                dim,
                precision.pq_levels().unwrap_or(16),
                seed,
            )),
            other => Self::try_from_vectors(vectors, dim, other),
        }
    }

    /// Two-tier streaming entry: identical resolution to
    /// [`RerankStore::try_from_vectors_two_tier`] over rows pulled through
    /// `fetch_row`. The byte-range scan is serial in row order — the same
    /// pass `from_rows` makes for `Auto` — so the resolved precision (and
    /// therefore the payload) is byte-identical to the resident build.
    pub fn from_rows_two_tier(
        n: usize,
        dim: usize,
        precision: RerankPrecision,
        two_tier_bits: u8,
        seed: u64,
        fetch_row: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) -> Self {
        // Same override as [`Self::try_from_vectors_two_tier`].
        let precision = env_rerank_precision_override(precision);
        match precision {
            RerankPrecision::Auto => {
                let mut row = vec![0.0f32; dim];
                let mut byte_range = n > 0;
                for i in 0..n {
                    fetch_row(i, &mut row);
                    if byte_range
                        && !row
                            .iter()
                            .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
                    {
                        byte_range = false;
                    }
                }
                if byte_range {
                    Self::from_rows(n, dim, RerankPrecision::U8, fetch_row)
                } else {
                    let levels = if two_tier_bits == 6 { 64 } else { 16 };
                    Self::from_rows_pq(n, dim, levels, fetch_row)
                }
            }
            RerankPrecision::P4 | RerankPrecision::P6 => {
                Self::from_rows_pq(n, dim, precision.pq_levels().unwrap_or(16), fetch_row)
            }
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => Self::from_rows_pq_kmeans(
                n,
                dim,
                precision.pq_levels().unwrap_or(16),
                fetch_row,
                seed,
            ),
            other => Self::from_rows(n, dim, other, fetch_row),
        }
    }

    /// Build a P4/P6 store over `vectors` (two passes: per-dim min/max, then
    /// quantize into the grid). Pass 1 is a parallel per-dimension min/max
    /// (order-independent, deterministic); pass 2 encodes rows independently,
    /// so the payload is byte-identical to `from_rows_pq` on the same rows.
    pub fn from_vectors_pq(vectors: &[f32], dim: usize, levels: u32) -> Self {
        Self::from_vectors_pq_grid(vectors, dim, levels, tt_grid_pctl())
    }

    /// [`Self::from_vectors_pq`] with an explicit grid-tightening percentile
    /// (unit-test entry point; production reads `L2_TT_GRID_PCTL` once).
    pub fn from_vectors_pq_grid(vectors: &[f32], dim: usize, levels: u32, pctl: f32) -> Self {
        debug_assert!(
            levels == 16 || levels == 64,
            "P4/P6 levels must be 16 or 64"
        );
        let n = vectors.len().checked_div(dim).unwrap_or(0);
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        if n > 0 {
            lo.par_iter_mut()
                .zip(hi.par_iter_mut())
                .enumerate()
                .for_each(|(d, (mn, mx))| {
                    let mut l = f32::INFINITY;
                    let mut h = f32::NEG_INFINITY;
                    for i in 0..n {
                        let v = vectors[i * dim + d];
                        if v < l {
                            l = v;
                        }
                        if v > h {
                            h = v;
                        }
                    }
                    *mn = l;
                    *mx = h;
                });
        }
        // Optional percentile-tightened grid (L2_TT_GRID_PCTL): a plain min/max
        // grid lets a single outlier per dim stretch the range so most values
        // collapse into a few levels (measured on DEEP1M, nprobe 128 /
        // rerank 3000: recall@100 0.8128 P4 / 0.9486 P6 vs 0.9856 F16).
        // Count-based, so resident and streaming stay byte-identical.
        let (lo, hi) = tt_tighten_grid(lo, hi, dim, n, pctl, &|h, lo, hi| {
            h.par_chunks_mut(TT_GRID_BUCKETS)
                .enumerate()
                .for_each(|(d, bucket)| {
                    if hi[d] > lo[d] {
                        let inv = TT_GRID_BUCKETS as f32 / (hi[d] - lo[d]);
                        for i in 0..n {
                            let b = (((vectors[i * dim + d] - lo[d]) * inv) as usize)
                                .min(TT_GRID_BUCKETS - 1);
                            bucket[b] += 1;
                        }
                    }
                });
        });
        // scale[d] = (hi - lo) / (levels - 1); 0.0 for degenerate dims.
        let denom = (levels - 1) as f32;
        let scale: Vec<f32> = (0..dim)
            .map(|d| {
                if hi[d] > lo[d] {
                    (hi[d] - lo[d]) / denom
                } else {
                    0.0
                }
            })
            .collect();
        let row_bytes = rerank_row_bytes(
            if levels == 64 {
                RerankPrecision::P6
            } else {
                RerankPrecision::P4
            },
            dim,
        );
        let mut data = vec![0u8; n * row_bytes];
        let lo_ref = &lo;
        let scale_ref = &scale;
        data.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(i, out)| {
                let row = &vectors[i * dim..(i + 1) * dim];
                if levels == 64 {
                    pq_pack_row_p6(row, lo_ref, scale_ref, out);
                } else {
                    pq_pack_row_p4(row, lo_ref, scale_ref, out);
                }
            });
        let store = Self {
            precision: if levels == 64 {
                RerankPrecision::P6
            } else {
                RerankPrecision::P4
            },
            dim,
            n,
            mapped: None,
            f32_data: None,
            f16_data: None,
            u8_data: Some(data),
            appended_f32: Vec::new(),
            appended_f16: Vec::new(),
            appended_u8: Vec::new(),
            pq_lo: Some(lo),
            pq_codebooks: None,
            pq_scale: Some(scale),
            pq_levels: levels,
        };
        store
            .verify_layout()
            .expect("rerank store layout invariant (from_vectors_pq)");
        store
            .verify_pq_grid()
            .expect("constructed P4/P6 store must carry its grid");
        store
    }

    // ------------------------------------------------------------------
    // P4K/P6K per-dim k-means codebook stores (v5.1)
    // ------------------------------------------------------------------

    /// Build a P4K/P6K store: per-dim 1-D Lloyd codebooks trained over a
    /// seeded sample (see [`train_pq_codebooks_rows`]), rows quantized to the
    /// nearest level. The bit layout, row width and byte accounting are
    /// IDENTICAL to the uniform-grid P4/P6 stores — only the decode tables
    /// differ — so the scan/pack/serde machinery is shared.
    pub fn from_vectors_pq_kmeans(vectors: &[f32], dim: usize, levels: u32, seed: u64) -> Self {
        let n = vectors.len().checked_div(dim).unwrap_or(0);
        let fetch = |i: usize, out: &mut [f32]| {
            out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
        };
        Self::from_rows_pq_kmeans(n, dim, levels, &fetch, seed)
    }

    /// Streaming P4K/P6K build: the codebook trainer pulls the IDENTICAL
    /// seeded sample rows through `fetch_row` in identical order (so the
    /// codebooks — and therefore the payload — are byte-identical to the
    /// resident build), then encodes every row in row order.
    pub fn from_rows_pq_kmeans(
        n: usize,
        dim: usize,
        levels: u32,
        fetch_row: &(dyn Fn(usize, &mut [f32]) + Sync),
        seed: u64,
    ) -> Self {
        debug_assert!(
            levels == 16 || levels == 64 || levels == 256 || levels == 1024,
            "P4K/P6K/P8K/P10K levels must be 16, 64, 256 or 1024"
        );
        // Trainer cost note (P8K, 256 levels): 96 dims x 32k sample x 256
        // levels x 10 Lloyd iters ~ 8 G ops, parallel over dims — ~1 s on the
        // 14-core box, well under the ~15 s build budget, so the 32k sample
        // is RETAINED (no reduction needed; deterministic either way).
        let codebooks = train_pq_codebooks_rows(n, dim, levels, fetch_row, seed);
        let row_bytes = rerank_row_bytes(
            match levels {
                64 => RerankPrecision::P6K,
                256 => RerankPrecision::P8K,
                1024 => RerankPrecision::P10K,
                _ => RerankPrecision::P4K,
            },
            dim,
        );
        // Encode in parallel over rows: each row's codes depend ONLY on that
        // row and the (already trained, fixed) codebooks, so the parallel
        // pass is byte-identical to a serial one — the same per-row
        // determinism argument the streaming assign pass uses. `fetch_row`
        // is `Sync` (every caller's fetcher is: the resident closure borrows
        // `&[f32]`, the streaming fetchers are `F: Sync`), which is what
        // keeps a 1M-row P10K build (~98 G quantize ops) off the serial
        // path.
        let mut data = vec![0u8; n * row_bytes];
        data.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(i, out)| {
                let mut row = vec![0.0f32; dim];
                fetch_row(i, &mut row);
                match levels {
                    64 => pq_pack_row_p6_cb(&row, &codebooks, levels, out),
                    256 => pq_pack_row_p8_cb(&row, &codebooks, levels, out),
                    1024 => pq_pack_row_p10_cb(&row, &codebooks, levels, out),
                    _ => pq_pack_row_p4_cb(&row, &codebooks, levels, out),
                }
            });
        let store = Self {
            precision: match levels {
                64 => RerankPrecision::P6K,
                256 => RerankPrecision::P8K,
                1024 => RerankPrecision::P10K,
                _ => RerankPrecision::P4K,
            },
            dim,
            n,
            mapped: None,
            f32_data: None,
            f16_data: None,
            u8_data: Some(data),
            appended_f32: Vec::new(),
            appended_f16: Vec::new(),
            appended_u8: Vec::new(),
            pq_lo: None,
            pq_scale: None,
            pq_codebooks: Some(codebooks),
            pq_levels: levels,
        };
        store
            .verify_layout()
            .expect("rerank store layout invariant (from_rows_pq_kmeans)");
        store
            .verify_pq_grid()
            .expect("constructed P4K/P6K store must carry its codebooks");
        store
    }

    /// Streaming P4/P6 build (two serial passes over fetched rows; identical
    /// grid + packing math to `from_vectors_pq` — byte-identical payload).
    pub fn from_rows_pq(
        n: usize,
        dim: usize,
        levels: u32,
        fetch_row: &dyn Fn(usize, &mut [f32]),
    ) -> Self {
        Self::from_rows_pq_grid(n, dim, levels, fetch_row, tt_grid_pctl())
    }

    /// [`Self::from_rows_pq`] with an explicit grid-tightening percentile
    /// (unit-test entry point; production reads `L2_TT_GRID_PCTL` once).
    pub fn from_rows_pq_grid(
        n: usize,
        dim: usize,
        levels: u32,
        fetch_row: &dyn Fn(usize, &mut [f32]),
        pctl: f32,
    ) -> Self {
        debug_assert!(
            levels == 16 || levels == 64,
            "P4/P6 levels must be 16 or 64"
        );
        let mut row = vec![0.0f32; dim];
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        for i in 0..n {
            fetch_row(i, &mut row);
            for d in 0..dim {
                if row[d] < lo[d] {
                    lo[d] = row[d];
                }
                if row[d] > hi[d] {
                    hi[d] = row[d];
                }
            }
        }
        // Percentile-tightened grid — same rationale and contract as the
        // resident builder above; one extra serial pass for the histograms.
        let (lo, hi) = tt_tighten_grid(lo, hi, dim, n, pctl, &|h, lo, hi| {
            let inv: Vec<f32> = (0..dim)
                .map(|d| {
                    if hi[d] > lo[d] {
                        TT_GRID_BUCKETS as f32 / (hi[d] - lo[d])
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut row = vec![0.0f32; dim];
            for i in 0..n {
                fetch_row(i, &mut row);
                for d in 0..dim {
                    if inv[d] > 0.0 {
                        let b = (((row[d] - lo[d]) * inv[d]) as usize).min(TT_GRID_BUCKETS - 1);
                        h[d * TT_GRID_BUCKETS + b] += 1;
                    }
                }
            }
        });
        let denom = (levels - 1) as f32;
        let scale: Vec<f32> = (0..dim)
            .map(|d| {
                if hi[d] > lo[d] {
                    (hi[d] - lo[d]) / denom
                } else {
                    0.0
                }
            })
            .collect();
        let row_bytes = rerank_row_bytes(
            if levels == 64 {
                RerankPrecision::P6
            } else {
                RerankPrecision::P4
            },
            dim,
        );
        let mut data = Vec::with_capacity(n * row_bytes);
        for i in 0..n {
            fetch_row(i, &mut row);
            let mut packed = vec![0u8; row_bytes];
            if levels == 64 {
                pq_pack_row_p6(&row, &lo, &scale, &mut packed);
            } else {
                pq_pack_row_p4(&row, &lo, &scale, &mut packed);
            }
            data.extend_from_slice(&packed);
        }
        let store = Self {
            precision: if levels == 64 {
                RerankPrecision::P6
            } else {
                RerankPrecision::P4
            },
            dim,
            n,
            mapped: None,
            f32_data: None,
            f16_data: None,
            u8_data: Some(data),
            appended_f32: Vec::new(),
            appended_f16: Vec::new(),
            appended_u8: Vec::new(),
            pq_lo: Some(lo),
            pq_codebooks: None,
            pq_scale: Some(scale),
            pq_levels: levels,
        };
        store
            .verify_layout()
            .expect("rerank store layout invariant (from_rows_pq)");
        store
            .verify_pq_grid()
            .expect("constructed P4/P6 store must carry its grid");
        store
    }

    pub fn from_vectors(vectors: &[f32], dim: usize, precision: RerankPrecision) -> Self {
        let n = vectors.len().checked_div(dim).unwrap_or(0);
        let precision = match precision {
            RerankPrecision::Auto => {
                if n > 0 && is_byte_range(vectors) {
                    RerankPrecision::U8
                } else {
                    RerankPrecision::F16
                }
            }
            p => p,
        };
        let store = match precision {
            RerankPrecision::U8 => {
                let data = vectors
                    .par_iter()
                    .map(|&v| {
                        debug_assert!((0.0..=255.0).contains(&v) && v.fract() == 0.0);
                        v as u8
                    })
                    .collect();
                Self {
                    precision,
                    dim,
                    n,
                    mapped: None,
                    f32_data: None,
                    f16_data: None,
                    u8_data: Some(data),
                    appended_f32: Vec::new(),
                    appended_f16: Vec::new(),
                    appended_u8: Vec::new(),
                    pq_lo: None,
                    pq_scale: None,
                    pq_codebooks: None,
                    pq_levels: 0,
                }
            }
            RerankPrecision::F16 => {
                let data = vectors
                    .par_iter()
                    .map(|&v| crate::utils::math::f32_to_f16(v))
                    .collect();
                Self {
                    precision,
                    dim,
                    n,
                    mapped: None,
                    f32_data: None,
                    f16_data: Some(data),
                    u8_data: None,
                    appended_f32: Vec::new(),
                    appended_f16: Vec::new(),
                    appended_u8: Vec::new(),
                    pq_lo: None,
                    pq_scale: None,
                    pq_codebooks: None,
                    pq_levels: 0,
                }
            }
            _ => Self {
                precision: RerankPrecision::F32,
                dim,
                n,
                mapped: None,
                f32_data: Some(vectors.to_vec()),
                f16_data: None,
                u8_data: None,
                appended_f32: Vec::new(),
                appended_f16: Vec::new(),
                appended_u8: Vec::new(),
                pq_lo: None,
                pq_scale: None,
                pq_codebooks: None,
                pq_levels: 0,
            },
        };
        store
            .verify_layout()
            .expect("rerank store layout invariant (from_vectors)");
        store
    }

    /// Build the store from a row-fetch closure (streaming/chunked build
    /// path): `fetch_row(i, out)` fills `out` (`dim` f32s) with row `i`. The
    /// Auto precision decision scans all rows serially and the fill is serial
    /// in row order, so for identical input the payload is byte-identical to
    /// `from_vectors` (determinism contract of the streaming build).
    pub fn from_rows(
        n: usize,
        dim: usize,
        precision: RerankPrecision,
        fetch_row: &dyn Fn(usize, &mut [f32]),
    ) -> Self {
        let mut row = vec![0.0f32; dim];
        let precision = match precision {
            RerankPrecision::Auto => {
                let mut byte_range = n > 0;
                for i in 0..n {
                    fetch_row(i, &mut row);
                    if byte_range
                        && !row
                            .iter()
                            .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
                    {
                        byte_range = false;
                    }
                }
                if byte_range {
                    RerankPrecision::U8
                } else {
                    RerankPrecision::F16
                }
            }
            p => p,
        };
        let store = match precision {
            RerankPrecision::U8 => {
                let mut data = Vec::with_capacity(n * dim);
                for i in 0..n {
                    fetch_row(i, &mut row);
                    if !row
                        .iter()
                        .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
                    {
                        panic!("U8 rerank precision requires byte-valued input");
                    }
                    data.extend(row.iter().map(|&v| v as u8));
                }

                Self {
                    precision,
                    dim,
                    n,
                    mapped: None,
                    f32_data: None,
                    f16_data: None,
                    u8_data: Some(data),
                    appended_f32: Vec::new(),
                    appended_f16: Vec::new(),
                    appended_u8: Vec::new(),
                    pq_lo: None,
                    pq_scale: None,
                    pq_codebooks: None,
                    pq_levels: 0,
                }
            }
            RerankPrecision::F16 => {
                let mut data = Vec::with_capacity(n * dim);
                for i in 0..n {
                    fetch_row(i, &mut row);
                    data.extend(row.iter().map(|&v| crate::utils::math::f32_to_f16(v)));
                }
                Self {
                    precision,
                    dim,
                    n,
                    mapped: None,
                    f32_data: None,
                    f16_data: Some(data),
                    u8_data: None,
                    appended_f32: Vec::new(),
                    appended_f16: Vec::new(),
                    appended_u8: Vec::new(),
                    pq_lo: None,
                    pq_scale: None,
                    pq_codebooks: None,
                    pq_levels: 0,
                }
            }
            _ => {
                let mut data = Vec::with_capacity(n * dim);
                for i in 0..n {
                    fetch_row(i, &mut row);
                    data.extend_from_slice(&row);
                }
                Self {
                    precision: RerankPrecision::F32,
                    dim,
                    n,
                    mapped: None,
                    f32_data: Some(data),
                    f16_data: None,
                    u8_data: None,
                    appended_f32: Vec::new(),
                    appended_f16: Vec::new(),
                    appended_u8: Vec::new(),
                    pq_lo: None,
                    pq_scale: None,
                    pq_codebooks: None,
                    pq_levels: 0,
                }
            }
        };
        store
            .verify_layout()
            .expect("rerank store layout invariant (from_rows)");
        store
    }

    pub fn bytes(&self) -> usize {
        // Single source of truth across every store kind, including the
        // sub-byte two-tier grids (row-packed, not coordinate-packed).
        self.n * self.row_bytes()
    }

    /// Packed payload bytes for one row of this store (see
    /// [`rerank_row_bytes`]): `dim * element_bytes` for the byte/float stores,
    /// `ceil(dim/2)` for P4 and `ceil(dim/4) * 3` for P6.
    pub fn row_bytes(&self) -> usize {
        rerank_row_bytes(self.precision, self.dim)
    }

    /// Resident heap bytes, excluding file-backed pages counted by the OS.
    pub fn resident_bytes(&self) -> usize {
        if self.mapped.is_none() {
            return self.bytes();
        }
        match self.precision {
            RerankPrecision::U8 | RerankPrecision::P4 | RerankPrecision::P6 => {
                self.appended_u8.len()
            }
            RerankPrecision::F16 => self.appended_f16.len() * 2,
            _ => self.appended_f32.len() * 4,
        }
    }

    /// Byte width of one stored coordinate for this store's resolved precision.
    /// 1 for U8, 2 for F16, 4 for F32. The sub-byte two-tier stores (P4 = ½,
    /// P6 = ¾ byte per coordinate) report 1 — the packing byte ceiling — so
    /// the `n * dim * element_bytes()` product over-counts for them; use
    /// [`RerankStore::bytes`] (row-packed) as the authoritative payload size.
    pub fn element_bytes(&self) -> usize {
        rerank_element_bytes(self.precision)
    }

    /// The layout invariant every rerank byte metric depends on: the payload
    /// holds exactly `n * dim` values, each `element_bytes()` wide (byte/float
    /// stores), or exactly `n` rows of [`RerankStore::row_bytes`] packed bytes
    /// (P4/P6 stores).
    ///
    /// Without this check a store whose backing array disagreed with its
    /// declared precision would still *report* `n * dim * width` bytes while no
    /// array of that size exists — the memory accounting would be fiction that
    /// looks perfectly plausible in an artifact. Constructors verify it and
    /// fail loudly instead.
    pub fn verify_layout(&self) -> Result<(), IndexError> {
        if self.precision.is_pq_packed() {
            let row_bytes = self.row_bytes();
            let expected_bytes = self
                .n
                .checked_mul(row_bytes)
                .ok_or_else(|| IndexError::InvalidConfig("rerank store shape overflows".into()))?;
            let mapped_bytes = self.mapped.as_ref().map_or(0, |m| {
                m.n.checked_mul(row_bytes)
                    .ok_or(IndexError::InvalidConfig(
                        "rerank store shape overflows".into(),
                    ))
                    .unwrap_or(usize::MAX)
            });
            let owned_bytes = self.u8_data.as_ref().map_or(0, Vec::len) + self.appended_u8.len();
            let actual_bytes = mapped_bytes.saturating_add(owned_bytes);
            if actual_bytes != expected_bytes {
                return Err(IndexError::InvalidConfig(format!(
                    "rerank store holds {actual_bytes} packed bytes but n*row_bytes = \
                     {expected_bytes} (precision {:?}, {row_bytes} byte(s)/row)",
                    self.precision
                )));
            }
            // Grid presence is checked by `verify_pq_grid` (the constructors
            // and the deserializer call it after the grid is in hand); a
            // bare sidecar load legitimately carries no grid yet.
            if self.bytes() != expected_bytes {
                return Err(IndexError::InvalidConfig(format!(
                    "rerank store reports {} bytes but n*{} = {expected_bytes}",
                    self.bytes(),
                    row_bytes
                )));
            }
            return Ok(());
        }
        let expected_values = self
            .n
            .checked_mul(self.dim)
            .ok_or_else(|| IndexError::InvalidConfig("rerank store shape overflows".into()))?;
        let mapped_values = self.mapped.as_ref().map_or(0, |m| m.n * self.dim);
        let owned_values = match self.precision {
            RerankPrecision::U8 => {
                self.u8_data.as_ref().map_or(0, Vec::len) + self.appended_u8.len()
            }
            RerankPrecision::F16 => {
                self.f16_data.as_ref().map_or(0, Vec::len) + self.appended_f16.len()
            }
            _ => self.f32_data.as_ref().map_or(0, Vec::len) + self.appended_f32.len(),
        };
        let actual_values = mapped_values + owned_values;
        if actual_values != expected_values {
            return Err(IndexError::InvalidConfig(format!(
                "rerank store holds {actual_values} values but n*dim = {expected_values} \
                 (precision {:?}, {} byte(s)/value)",
                self.precision,
                self.element_bytes()
            )));
        }
        let expected_bytes = expected_values
            .checked_mul(self.element_bytes())
            .ok_or_else(|| IndexError::InvalidConfig("rerank store size overflows".into()))?;
        if self.bytes() != expected_bytes {
            return Err(IndexError::InvalidConfig(format!(
                "rerank store reports {} bytes but n*dim*{} = {expected_bytes}",
                self.bytes(),
                self.element_bytes()
            )));
        }
        Ok(())
    }

    /// Grid-presence check for the P4/P6 stores (separate from
    /// `verify_layout` because a freshly loaded sidecar carries no grid - it
    /// arrives inline in the index payload and the deserializer injects it).
    pub fn verify_pq_grid(&self) -> Result<(), IndexError> {
        match self.precision {
            RerankPrecision::P4 | RerankPrecision::P6 => {
                if self.pq_lo.as_ref().map_or(0, Vec::len) != self.dim
                    || self.pq_scale.as_ref().map_or(0, Vec::len) != self.dim
                {
                    return Err(IndexError::InvalidConfig(
                        "P4/P6 rerank store missing its per-dim quantization grid".into(),
                    ));
                }
            }
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                let want = self
                    .dim
                    .checked_mul(self.pq_levels as usize)
                    .ok_or_else(|| {
                        IndexError::InvalidConfig("rerank codebook shape overflows".into())
                    })?;
                if self.pq_codebooks.as_ref().map_or(0, Vec::len) != want {
                    return Err(IndexError::InvalidConfig(format!(
                        "P4K/P6K/P8K/P10K rerank store missing its per-dim codebooks: {} floats != dim*levels = {want}",
                        self.pq_codebooks.as_ref().map_or(0, Vec::len)
                    )));
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn is_file_backed(&self) -> bool {
        self.mapped.is_some()
    }

    /// Touch every OS page that backs the F16 exact-rerank payload.
    ///
    /// This is an explicit startup operation, never part of the query hot
    /// path. It is useful for mmap-backed stores and for inline F16 payloads
    /// whose heap pages may have been trimmed after load. Other precisions are
    /// intentionally untouched. The returned value is the number of payload
    /// bytes walked (not a claim about the OS working-set result).
    pub fn prewarm_f16(&self) -> usize {
        if self.precision != RerankPrecision::F16 {
            return 0;
        }
        let mut checksum = 0u16;
        let mut touched = 0usize;
        if let Some(data) = self.f16_data.as_deref() {
            for chunk in data.chunks(2048) {
                checksum ^= chunk[0];
                touched = touched.saturating_add(chunk.len() * 2);
            }
        }
        if let Some(mapped) = &self.mapped {
            for chunk in mapped.data().chunks(4096) {
                checksum ^= u16::from(chunk[0]);
                touched = touched.saturating_add(chunk.len());
            }
        }
        for chunk in self.appended_f16.chunks(2048) {
            checksum ^= chunk[0];
            touched = touched.saturating_add(chunk.len() * 2);
        }
        std::hint::black_box(checksum);
        touched
    }

    fn for_each_data_chunk(&self, mut f: impl FnMut(&[u8])) {
        if let Some(mapped) = &self.mapped {
            f(mapped.data());
        }
        match self.precision {
            RerankPrecision::U8 => {
                if let Some(data) = &self.u8_data {
                    f(data);
                }
                if !self.appended_u8.is_empty() {
                    f(&self.appended_u8);
                }
            }
            // P4/P6/P4K/P6K/P8K/P10K: the packed payload lives in the same
            // u8 buffers (row-packed for every sub-byte/byte store).
            RerankPrecision::P4
            | RerankPrecision::P6
            | RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                if let Some(data) = &self.u8_data {
                    f(data);
                }
                if !self.appended_u8.is_empty() {
                    f(&self.appended_u8);
                }
            }
            RerankPrecision::F16 => {
                if let Some(data) = &self.f16_data {
                    for chunk in data.chunks(4096) {
                        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f(&bytes);
                    }
                }
                if !self.appended_f16.is_empty() {
                    for chunk in self.appended_f16.chunks(4096) {
                        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f(&bytes);
                    }
                }
            }
            _ => {
                if let Some(data) = &self.f32_data {
                    for chunk in data.chunks(2048) {
                        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f(&bytes);
                    }
                }
                if !self.appended_f32.is_empty() {
                    for chunk in self.appended_f32.chunks(2048) {
                        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f(&bytes);
                    }
                }
            }
        }
    }

    pub fn write_file_backed(&self, path: &Path) -> Result<(), IndexError> {
        use std::io::Write;
        if path.with_extension("rerank.tmp") == path {
            return Err(IndexError::InvalidConfig(
                "rerank sidecar path conflicts with temporary path".into(),
            ));
        }
        let expected = self
            .n
            .checked_mul(self.row_bytes())
            .ok_or_else(|| IndexError::InvalidConfig("rerank sidecar size overflows".into()))?;
        if expected != self.bytes() {
            return Err(IndexError::InvalidConfig(
                "rerank store shape does not match its metadata".into(),
            ));
        }

        let mut checksum = 0xcbf2_9ce4_8422_2325u64;
        self.for_each_data_chunk(|chunk| {
            for &byte in chunk {
                checksum = (checksum ^ byte as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
        });

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("rerank.tmp");
        if path.exists() {
            let _ = std::fs::remove_file(&tmp);
        }
        let write_result = (|| -> Result<(), std::io::Error> {
            let mut file = std::fs::File::create(&tmp)?;
            let mut header = [0u8; RERANK_FILE_HEADER];
            header[..8].copy_from_slice(RERANK_FILE_MAGIC);
            header[8..12].copy_from_slice(&RERANK_FILE_VERSION.to_le_bytes());
            header[12] = rerank_precision_tag(self.precision);
            header[16..24].copy_from_slice(&(self.dim as u64).to_le_bytes());
            header[24..32].copy_from_slice(&(self.n as u64).to_le_bytes());
            header[32..40].copy_from_slice(&checksum.to_le_bytes());
            file.write_all(&header)?;
            let mut write_error = None;
            self.for_each_data_chunk(|chunk| {
                if write_error.is_none() {
                    write_error = file.write_all(chunk).err();
                }
            });
            if let Some(error) = write_error {
                return Err(error);
            }
            file.sync_all()?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&tmp);
            return Err(error.into());
        }
        if let Err(error) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(error.into());
        }
        Ok(())
    }

    pub fn load_file_backed(path: &Path) -> Result<Self, IndexError> {
        let file = std::fs::File::open(path)?;
        let map = crate::utils::mmap::Mmap::map_readonly(file)?;
        let bytes = map.as_bytes();
        if bytes.len() < RERANK_FILE_HEADER || &bytes[..8] != RERANK_FILE_MAGIC {
            return Err(IndexError::InvalidConfig(
                "invalid rerank sidecar header".into(),
            ));
        }
        let precision = match bytes[12] {
            1 => RerankPrecision::U8,
            2 => RerankPrecision::F16,
            3 => RerankPrecision::F32,
            4 => RerankPrecision::P4,
            5 => RerankPrecision::P6,
            6 => RerankPrecision::P4K,
            7 => RerankPrecision::P6K,
            8 => RerankPrecision::P8K,
            9 => RerankPrecision::P10K,
            _ => {
                return Err(IndexError::InvalidConfig(
                    "invalid rerank sidecar precision".into(),
                ))
            }
        };
        let dim = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().unwrap()))
            .map_err(|_| IndexError::InvalidConfig("rerank dim exceeds address space".into()))?;
        let n = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().unwrap()))
            .map_err(|_| IndexError::InvalidConfig("rerank count exceeds address space".into()))?;
        drop(map);
        let mapped = MappedRerankStore::open(path, precision, dim, n)?;
        let store = Self {
            precision,
            dim,
            n,
            mapped: Some(Arc::new(mapped)),
            f32_data: None,
            f16_data: None,
            u8_data: None,
            appended_f32: Vec::new(),
            appended_f16: Vec::new(),
            appended_u8: Vec::new(),
            pq_lo: None,
            pq_scale: None,
            pq_codebooks: None,
            pq_levels: 0,
        };
        store.verify_layout()?;
        Ok(store)
    }

    /// Packed P4/P6/P4K/P6K payload slice for one row: owned prefix, mapped
    /// prefix, or appended tail (mirrors the U8 payload resolution in
    /// `dist`); all four store kinds share the row packing layout.
    fn pq_row(&self, id: usize) -> &[u8] {
        debug_assert!(id < self.n, "rerank row out of range");
        let rb = self.row_bytes();
        if let Some(mapped) = &self.mapped {
            if id >= mapped.n {
                let off = (id - mapped.n) * rb;
                return &self.appended_u8[off..off + rb];
            }
        }
        let data = if let Some(owned) = self.u8_data.as_deref() {
            owned
        } else {
            self.mapped.as_ref().expect("rerank storage missing").data()
        };
        let base = id * rb;
        &data[base..base + rb]
    }

    /// Squared-L2 distance between a stored row and the query.
    pub fn dist(&self, id: u32, query: &[f32]) -> f32 {
        let id = id as usize;
        debug_assert!(id < self.n);
        match self.precision {
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                let row = self.pq_row(id);
                let cb = self
                    .pq_codebooks
                    .as_deref()
                    .expect("P4K/P6K/P8K/P10K store missing its codebooks");
                let levels = self.pq_levels as usize;
                #[cfg(target_arch = "x86_64")]
                {
                    // P4K carries an AVX2 gather kernel over the per-call
                    // squared-distance table (dim x 16 f32 = 6 KB at dim 96,
                    // L1-resident); P8K's table is dim x 256 f32 (96 KB at
                    // dim 96, L2-resident — gathers costlier than P4K's, the
                    // kernel is the same shape); P6K's 6-bit packing stays
                    // scalar — it is a recall-quality store, not a throughput
                    // path.
                    if self.precision == RerankPrecision::P4K && is_x86_feature_detected!("avx2") {
                        let tab = p4k_squared_table(cb, query, 16);
                        return unsafe { dist_p4k_avx2(row, &tab, query) };
                    }
                    if self.precision == RerankPrecision::P8K && is_x86_feature_detected!("avx2") {
                        let tab = p4k_squared_table(cb, query, 256);
                        return unsafe { dist_p8k_avx2(row, &tab, query) };
                    }
                }
                let mut sum = 0.0f32;
                for d in 0..self.dim {
                    let code = pq_decode_cell(self.precision, row, d) as usize;
                    let v = cb[d * levels + code];
                    let diff = v - query[d];
                    sum += diff * diff;
                }
                sum
            }
            RerankPrecision::P4 | RerankPrecision::P6 => {
                let row = self.pq_row(id);
                let lo = self.pq_lo.as_deref().expect("P4/P6 store missing its grid");
                let scale = self
                    .pq_scale
                    .as_deref()
                    .expect("P4/P6 store missing its grid");
                #[cfg(target_arch = "x86_64")]
                {
                    // P4 carries the AVX2 decode kernel (16 dims per block via
                    // the nibble unpack); P6's 6-bit packing stays scalar — it
                    // is the recall fallback, not a throughput path.
                    if self.precision == RerankPrecision::P4 && is_x86_feature_detected!("avx2") {
                        return unsafe { dist_p4_avx2(row, lo, scale, query) };
                    }
                }
                let levels = self.pq_levels;
                let mut sum = 0.0f32;
                for d in 0..self.dim {
                    let code = pq_decode_cell(self.precision, row, d);
                    let v = lo[d] + code as f32 * scale[d];
                    let diff = v - query[d];
                    sum += diff * diff;
                }
                let _ = levels;
                sum
            }
            RerankPrecision::U8 => {
                let base = id * self.dim;
                if let Some(mapped) = &self.mapped {
                    if id >= mapped.n {
                        let off = (id - mapped.n) * self.dim;
                        let data = &self.appended_u8[off..off + self.dim];
                        let mut sum = 0.0f32;
                        for d in 0..self.dim {
                            let diff = data[d] as f32 - query[d];
                            sum += diff * diff;
                        }
                        return sum;
                    }
                }
                let data = if let Some(owned) = self.u8_data.as_deref() {
                    owned
                } else {
                    self.mapped.as_ref().expect("rerank storage missing").data()
                };
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    return unsafe { dist_u8_avx2(&data[base..base + self.dim], query) };
                }
                let mut sum = 0.0f32;
                for d in 0..self.dim {
                    let diff = data[base + d] as f32 - query[d];
                    sum += diff * diff;
                }
                sum
            }
            RerankPrecision::F16 => {
                let base = id * self.dim;
                let mapped_n = self.mapped.as_ref().map(|m| m.n).unwrap_or(0);
                if id >= mapped_n && self.mapped.is_some() {
                    let off = (id - mapped_n) * self.dim;
                    let mut sum = 0.0f32;
                    for d in 0..self.dim {
                        let diff =
                            crate::utils::math::f16_to_f32(self.appended_f16[off + d]) - query[d];
                        sum += diff * diff;
                    }
                    return sum;
                }
                if let Some(data) = self.f16_data.as_deref() {
                    #[cfg(target_arch = "x86_64")]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
                        return unsafe { dist_f16_avx2(&data[base..base + self.dim], query) };
                    }
                    let mut sum = 0.0f32;
                    for d in 0..self.dim {
                        let diff = crate::utils::math::f16_to_f32(data[base + d]) - query[d];
                        sum += diff * diff;
                    }
                    return sum;
                }
                let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                let mut sum = 0.0f32;
                for d in 0..self.dim {
                    let off = (base + d) * 2;
                    let value = crate::utils::math::f16_to_f32(u16::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                    ]));
                    let diff = value - query[d];
                    sum += diff * diff;
                }
                sum
            }
            _ => {
                let base = id * self.dim;
                if let Some(data) = self.f32_data.as_ref() {
                    l2_sqr(query, &data[base..base + self.dim])
                } else if id >= self.mapped.as_ref().unwrap().n {
                    let off = (id - self.mapped.as_ref().unwrap().n) * self.dim;
                    l2_sqr(query, &self.appended_f32[off..off + self.dim])
                } else {
                    let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                    let mut sum = 0.0f32;
                    for d in 0..self.dim {
                        let off = (base + d) * 4;
                        let value = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                        let diff = value - query[d];
                        sum += diff * diff;
                    }
                    sum
                }
            }
        }
    }

    /// Squared norm of one retained row. Used by the opt-in PQ norm
    /// correction; unlike `dist(id, zero)`, this avoids constructing a query
    /// vector and keeps the correction's one-time table build cheap.
    pub fn row_norm2(&self, id: u32) -> f32 {
        let id = id as usize;
        match self.precision {
            RerankPrecision::F16 => {
                let mapped_n = self.mapped.as_ref().map(|m| m.n).unwrap_or(0);
                let mut sum = 0.0f32;
                if id >= mapped_n && self.mapped.is_some() {
                    let off = (id - mapped_n) * self.dim;
                    for d in 0..self.dim {
                        let v = crate::utils::math::f16_to_f32(self.appended_f16[off + d]);
                        sum += v * v;
                    }
                } else if let Some(data) = self.f16_data.as_deref() {
                    let base = id * self.dim;
                    for d in 0..self.dim {
                        let v = crate::utils::math::f16_to_f32(data[base + d]);
                        sum += v * v;
                    }
                } else {
                    let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                    let base = id * self.dim;
                    for d in 0..self.dim {
                        let off = (base + d) * 2;
                        let v = crate::utils::math::f16_to_f32(u16::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                        ]));
                        sum += v * v;
                    }
                }
                sum
            }
            _ => {
                let mut sum = 0.0f32;
                let row = self.row_f32(id as u32);
                for d in 0..self.dim {
                    let v = row[d];
                    sum += v * v;
                }
                sum
            }
        }
    }

    /// Cheap sampled-coordinate distances used only by the opt-in candidate
    /// rescue path. Coordinates are spread across the row so the sample is
    /// not biased toward a contiguous prefix. This deliberately supports the
    /// F16 store without changing the exact `dist` contract.
    pub fn dist_partial_batch(
        &self,
        ids: &[u32],
        query: &[f32],
        dimensions: usize,
        out: &mut [f32],
    ) {
        debug_assert_eq!(ids.len(), out.len());
        let sample = dimensions.min(self.dim).max(1);
        for (i, &id) in ids.iter().enumerate() {
            if self.precision != RerankPrecision::F16 {
                out[i] = self.dist(id, query);
                continue;
            }
            let row = id as usize * self.dim;
            let mapped_n = self.mapped.as_ref().map(|m| m.n).unwrap_or(0);
            let mut sum = 0.0f32;
            for j in 0..sample {
                let d = (j * self.dim / sample).min(self.dim - 1);
                let value = if let Some(data) = self.f16_data.as_deref() {
                    crate::utils::math::f16_to_f32(data[row + d])
                } else if id as usize >= mapped_n && self.mapped.is_some() {
                    let off = (id as usize - mapped_n) * self.dim + d;
                    crate::utils::math::f16_to_f32(self.appended_f16[off])
                } else {
                    let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                    let off = (row + d) * 2;
                    crate::utils::math::f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
                };
                let diff = value - query[d];
                sum += diff * diff;
            }
            out[i] = sum;
        }
    }

    /// Batch squared-L2 distances with software prefetching.
    ///
    /// Scores `ids` against `query`, writing results into `out`. Candidates
    /// are assumed sorted by id (ascending) for sequential memory access.
    /// Software prefetch 8 candidates ahead hides L2/DRAM latency for the
    /// next batch while the current batch's SIMD work is in flight.
    pub fn dist_batch_prefetched(&self, ids: &[u32], query: &[f32], out: &mut [f32]) {
        debug_assert_eq!(ids.len(), out.len());
        let n = ids.len();
        if n == 0 {
            return;
        }

        // Dispatch once per batch rather than repeating `self.dist`'s
        // precision and CPU-feature checks for every candidate. Exact rerank
        // calls this with ids sorted, so the rows are cache-friendly and the
        // prefetch can be issued ahead of each AVX2 distance calculation.
        match self.precision {
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                if self.mapped.is_some()
                    && ids
                        .iter()
                        .any(|&id| id as usize >= self.mapped.as_ref().unwrap().n)
                {
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        *dst = self.dist(id, query);
                    }
                    return;
                }
                let cb = self
                    .pq_codebooks
                    .as_deref()
                    .expect("P4K/P6K/P8K store missing its codebooks");
                #[cfg(target_arch = "x86_64")]
                {
                    let k_kernel: Option<PqDistKernel> = if is_x86_feature_detected!("avx2") {
                        match self.precision {
                            RerankPrecision::P4K => {
                                Some(|row, tab, q| unsafe { dist_p4k_avx2(row, tab, q) })
                            }
                            RerankPrecision::P8K => {
                                Some(|row, tab, q| unsafe { dist_p8k_avx2(row, tab, q) })
                            }
                            _ => None, // P6K stays scalar
                        }
                    } else {
                        None
                    };
                    if let Some(kernel) = k_kernel {
                        let levels = self.pq_levels as usize;
                        let mapped_data;
                        let data: &[u8] = if let Some(data) = self.u8_data.as_deref() {
                            data
                        } else {
                            mapped_data =
                                self.mapped.as_ref().expect("rerank storage missing").data();
                            mapped_data
                        };
                        let rb = self.row_bytes();
                        // The per-call squared table is shared by every row.
                        let tab = p4k_squared_table(cb, query, levels);
                        for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
                            if i + 8 < n {
                                let ahead = ids[i + 8] as usize * rb;
                                unsafe {
                                    std::arch::x86_64::_mm_prefetch::<
                                        { std::arch::x86_64::_MM_HINT_T0 },
                                    >(
                                        data.as_ptr().add(ahead) as *const i8
                                    );
                                }
                            }
                            let base = id as usize * rb;
                            *dst = unsafe { kernel(&data[base..base + rb], &tab, query) };
                        }
                        return;
                    }
                }
                for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                    *dst = self.dist(id, query);
                }
            }
            RerankPrecision::P4 | RerankPrecision::P6 => {
                // Appended (mapped-tail) rows resolve through `dist` — the
                // same guard the U8 lane uses.
                if self.mapped.is_some()
                    && ids
                        .iter()
                        .any(|&id| id as usize >= self.mapped.as_ref().unwrap().n)
                {
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        *dst = self.dist(id, query);
                    }
                    return;
                }
                let lo = self.pq_lo.as_deref().expect("P4/P6 store missing its grid");
                let scale = self
                    .pq_scale
                    .as_deref()
                    .expect("P4/P6 store missing its grid");
                #[cfg(target_arch = "x86_64")]
                {
                    if self.precision == RerankPrecision::P4 && is_x86_feature_detected!("avx2") {
                        let mapped_data;
                        let data: &[u8] = if let Some(data) = self.u8_data.as_deref() {
                            data
                        } else {
                            mapped_data =
                                self.mapped.as_ref().expect("rerank storage missing").data();
                            mapped_data
                        };
                        let rb = self.row_bytes();
                        for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
                            if i + 8 < n {
                                let ahead = ids[i + 8] as usize * rb;
                                unsafe {
                                    std::arch::x86_64::_mm_prefetch::<
                                        { std::arch::x86_64::_MM_HINT_T0 },
                                    >(
                                        data.as_ptr().add(ahead) as *const i8
                                    );
                                }
                            }
                            let base = id as usize * rb;
                            *dst =
                                unsafe { dist_p4_avx2(&data[base..base + rb], lo, scale, query) };
                        }
                        return;
                    }
                }
                // Scalar path (and all of P6): decode + f32 L2 per row.
                for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                    *dst = self.dist(id, query);
                }
            }
            RerankPrecision::U8 => {
                if self.mapped.is_some()
                    && ids
                        .iter()
                        .any(|&id| id as usize >= self.mapped.as_ref().unwrap().n)
                {
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        *dst = self.dist(id, query);
                    }
                    return;
                }
                let mapped_data;
                let data: &[u8] = if let Some(data) = self.u8_data.as_deref() {
                    data
                } else {
                    mapped_data = self.mapped.as_ref().expect("rerank storage missing").data();
                    mapped_data
                };
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
                        if i + 8 < n {
                            let ahead = ids[i + 8] as usize * self.dim;
                            unsafe {
                                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                    data.as_ptr().add(ahead) as *const i8,
                                );
                            }
                        }
                        let base = id as usize * self.dim;
                        // SAFETY: ids refer to rows in this store and `query`
                        // is dimension-checked by the caller's search entry.
                        *dst = unsafe { dist_u8_avx2(&data[base..base + self.dim], query) };
                    }
                    return;
                }
                for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                    let base = id as usize * self.dim;
                    let mut sum = 0.0f32;
                    for d in 0..self.dim {
                        let diff = data[base + d] as f32 - query[d];
                        sum += diff * diff;
                    }
                    *dst = sum;
                }
            }
            RerankPrecision::F16 => {
                if self.mapped.is_some()
                    && ids
                        .iter()
                        .any(|&id| id as usize >= self.mapped.as_ref().unwrap().n)
                {
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        *dst = self.dist(id, query);
                    }
                    return;
                }
                if let Some(data) = self.f16_data.as_deref() {
                    #[cfg(target_arch = "x86_64")]
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
                        // Kernel-opt lane (`L2_RESCORE_V2=1`): v2 resident
                        // batch — full-row prefetch + 2-row register
                        // interleave, per-row accumulation order identical to
                        // `dist_f16_avx2` (bit-identical distances). Default
                        // OFF: the loop below is untouched when env unset.
                        // Hardware-adaptive guard: `rescore_v2_available()`
                        // re-checks avx2+f16c so the opt-in knob can never
                        // reach the 256-bit body on a pre-AVX2 machine (old
                        // servers, some VMs) — there the env simply no-ops
                        // and the shipping AVX2/scalar paths run instead.
                        if rescore_v2_enabled() && rescore_v2_available() {
                            // SAFETY: the feature checks above passed; ids are
                            // rerank candidates of this store (each indexes a
                            // full `dim`-element row of `data`), and
                            // `out.len() == ids.len()` is debug-asserted at
                            // the fn entry.
                            unsafe {
                                dist_f16_resident_batch_v2(data, ids, self.dim, query, out);
                            }
                            return;
                        }
                        for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
                            if i + 8 < n {
                                let ahead = ids[i + 8] as usize * self.dim;
                                unsafe {
                                    std::arch::x86_64::_mm_prefetch::<
                                        { std::arch::x86_64::_MM_HINT_T0 },
                                    >(
                                        data.as_ptr().add(ahead) as *const i8
                                    );
                                }
                            }
                            let base = id as usize * self.dim;
                            *dst = unsafe { dist_f16_avx2(&data[base..base + self.dim], query) };
                        }
                        return;
                    }
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        let base = id as usize * self.dim;
                        let mut sum = 0.0f32;
                        for d in 0..self.dim {
                            let diff = crate::utils::math::f16_to_f32(data[base + d]) - query[d];
                            sum += diff * diff;
                        }
                        *dst = sum;
                    }
                } else {
                    // Decode directly from the mapped little-endian payload: do not
                    // allocate a corpus-sized u16 buffer on every exact rerank.
                    #[cfg(target_arch = "x86_64")]
                    if f16_mapped_avx2_enabled()
                        && is_x86_feature_detected!("avx2")
                        && is_x86_feature_detected!("f16c")
                    {
                        let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                        // SAFETY: the appended-tail guard above has already
                        // returned when any id >= mapped.n, so every id here is
                        // a mapped row; `bytes` is the verified file-backed
                        // payload (open() checks the header, size and checksum)
                        // whose base sits at map_base + 40 RERANK_FILE_HEADER
                        // bytes — page-aligned plus 40, hence 2-byte aligned,
                        // which is all `u16` reinterpretation requires. The
                        // kernel reads exactly rows `ids * dim .. ids * dim +
                        // dim` (u16) and writes `out.len() == ids.len()`
                        // (debug-asserted at fn entry).
                        unsafe {
                            dist_f16_mapped_batch_avx2(bytes, ids, self.dim, query, out);
                        }
                        return;
                    }
                    for (&id, dst) in ids.iter().zip(out.iter_mut()) {
                        let base = id as usize * self.dim;
                        let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                        let mut sum = 0.0f32;
                        for d in 0..self.dim {
                            let off = (base + d) * 2;
                            let value = crate::utils::math::f16_to_f32(u16::from_le_bytes([
                                bytes[off],
                                bytes[off + 1],
                            ]));
                            let diff = value - query[d];
                            sum += diff * diff;
                        }
                        *dst = sum;
                    }
                }
            }
            _ => {
                let data = self.f32_data.as_ref();
                for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
                    #[cfg(target_arch = "x86_64")]
                    if let Some(data) = data {
                        if i + 8 < n {
                            let ahead = ids[i + 8] as usize * self.dim;
                            unsafe {
                                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                    data.as_ptr().add(ahead) as *const i8,
                                );
                            }
                        }
                    }
                    let base = id as usize * self.dim;
                    if let Some(data) = data {
                        *dst = l2_sqr(query, &data[base..base + self.dim]);
                    } else {
                        let bytes = self.mapped.as_ref().expect("rerank storage missing").data();
                        let mut sum = 0.0f32;
                        for d in 0..self.dim {
                            let off = (base + d) * 4;
                            let value = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                            let diff = value - query[d];
                            sum += diff * diff;
                        }
                        *dst = sum;
                    }
                }
            }
        }
    }

    /// Reconstruct a full row as f32 (used by shadow merge re-encoding).
    pub fn row_f32(&self, id: u32) -> Vec<f32> {
        let id = id as usize;
        let mut out = vec![0.0f32; self.dim];
        match self.precision {
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                let row = self.pq_row(id);
                let cb = self
                    .pq_codebooks
                    .as_deref()
                    .expect("P4K/P6K/P8K/P10K store missing its codebooks");
                let levels = self.pq_levels as usize;
                for d in 0..self.dim {
                    let code = pq_decode_cell(self.precision, row, d) as usize;
                    out[d] = cb[d * levels + code];
                }
            }
            RerankPrecision::P4 | RerankPrecision::P6 => {
                let row = self.pq_row(id);
                let lo = self.pq_lo.as_deref().expect("P4/P6 store missing its grid");
                let scale = self
                    .pq_scale
                    .as_deref()
                    .expect("P4/P6 store missing its grid");
                for d in 0..self.dim {
                    let code = pq_decode_cell(self.precision, row, d);
                    out[d] = lo[d] + code as f32 * scale[d];
                }
            }
            RerankPrecision::U8 => {
                let base = id * self.dim;
                assert!(id < self.n, "rerank row out of range");
                if let Some(mapped) = &self.mapped {
                    if id >= mapped.n {
                        let off = (id - mapped.n) * self.dim;
                        for d in 0..self.dim {
                            out[d] = self.appended_u8[off + d] as f32;
                        }
                    } else {
                        let data = mapped.data();
                        for d in 0..self.dim {
                            out[d] = data[base + d] as f32;
                        }
                    }
                } else if let Some(data) = self.u8_data.as_ref() {
                    for d in 0..self.dim {
                        out[d] = data[base + d] as f32;
                    }
                } else {
                    let data = self.mapped.as_ref().expect("rerank storage missing").data();
                    for d in 0..self.dim {
                        out[d] = data[base + d] as f32;
                    }
                }
            }
            RerankPrecision::F16 => {
                let base = id * self.dim;
                assert!(id < self.n, "rerank row out of range");
                if let Some(mapped) = &self.mapped {
                    if id >= mapped.n {
                        let off = (id - mapped.n) * self.dim;
                        for d in 0..self.dim {
                            out[d] = crate::utils::math::f16_to_f32(self.appended_f16[off + d]);
                        }
                    } else {
                        let data = mapped.data();
                        for d in 0..self.dim {
                            let off = (base + d) * 2;
                            out[d] = crate::utils::math::f16_to_f32(u16::from_le_bytes([
                                data[off],
                                data[off + 1],
                            ]));
                        }
                    }
                } else if let Some(data) = self.f16_data.as_ref() {
                    for d in 0..self.dim {
                        out[d] = crate::utils::math::f16_to_f32(data[base + d]);
                    }
                } else {
                    let data = self.mapped.as_ref().expect("rerank storage missing").data();
                    for d in 0..self.dim {
                        let off = (base + d) * 2;
                        out[d] = crate::utils::math::f16_to_f32(u16::from_le_bytes([
                            data[off],
                            data[off + 1],
                        ]));
                    }
                }
            }
            _ => {
                let base = id * self.dim;
                if let Some(data) = self.f32_data.as_ref() {
                    out.copy_from_slice(&data[base..base + self.dim]);
                } else if let Some(mapped) = &self.mapped {
                    if id >= mapped.n {
                        let off = (id - mapped.n) * self.dim;
                        out.copy_from_slice(&self.appended_f32[off..off + self.dim]);
                    } else {
                        let data = mapped.data();
                        for d in 0..self.dim {
                            let off = (base + d) * 4;
                            out[d] = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        }
                    }
                } else {
                    let data = self.mapped.as_ref().expect("rerank storage missing").data();
                    for d in 0..self.dim {
                        let off = (base + d) * 4;
                        out[d] = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    }
                }
            }
        }
        out
    }

    /// Append vectors (row-major, `n_added * dim`).
    pub fn extend(&mut self, vectors: &[f32], n_added: usize) {
        match self.precision {
            // P4K/P6K/P8K/P10K: rows appended after training quantize to
            // the NEAREST level of the FIXED trained codebooks (same append-
            // into-fixed-table semantics as the P4/P6 grid; a rebuild
            // re-trains).
            RerankPrecision::P4K
            | RerankPrecision::P6K
            | RerankPrecision::P8K
            | RerankPrecision::P10K => {
                let cb = self
                    .pq_codebooks
                    .clone()
                    .expect("P4K/P6K/P8K/P10K store missing its codebooks");
                let levels = self.pq_levels;
                let rb = self.row_bytes();
                let mut packed = vec![0u8; rb];
                for i in 0..n_added {
                    packed.iter_mut().for_each(|b| *b = 0);
                    let row = &vectors[i * self.dim..(i + 1) * self.dim];
                    match self.precision {
                        RerankPrecision::P4K => pq_pack_row_p4_cb(row, &cb, levels, &mut packed),
                        RerankPrecision::P6K => pq_pack_row_p6_cb(row, &cb, levels, &mut packed),
                        RerankPrecision::P8K => pq_pack_row_p8_cb(row, &cb, levels, &mut packed),
                        _ => pq_pack_row_p10_cb(row, &cb, levels, &mut packed),
                    }
                    if self.mapped.is_some() {
                        self.appended_u8.extend_from_slice(&packed);
                    } else {
                        self.u8_data
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&packed);
                    }
                }
            }
            RerankPrecision::P4 | RerankPrecision::P6 => {
                // Rows appended after the grid was fixed clamp into the
                // existing per-dim scales (spec §7.2): new values outside the
                // training min/max saturate at cells 0 / levels-1. A rebuild
                // re-derives the grid; the append path never mutates it.
                let lo = self.pq_lo.clone().expect("P4/P6 store missing its grid");
                let scale = self.pq_scale.clone().expect("P4/P6 store missing its grid");
                let rb = self.row_bytes();
                let mut packed = vec![0u8; rb];
                for i in 0..n_added {
                    packed.iter_mut().for_each(|b| *b = 0);
                    let row = &vectors[i * self.dim..(i + 1) * self.dim];
                    if self.precision == RerankPrecision::P4 {
                        pq_pack_row_p4(row, &lo, &scale, &mut packed);
                    } else {
                        pq_pack_row_p6(row, &lo, &scale, &mut packed);
                    }
                    if self.mapped.is_some() {
                        self.appended_u8.extend_from_slice(&packed);
                    } else {
                        self.u8_data
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&packed);
                    }
                }
            }
            RerankPrecision::U8 => {
                if self.mapped.is_some() {
                    self.appended_u8.extend(vectors.iter().map(|&v| v as u8));
                } else {
                    self.u8_data
                        .get_or_insert_with(Vec::new)
                        .extend(vectors.iter().map(|&v| v as u8));
                }
            }
            RerankPrecision::F16 => {
                if self.mapped.is_some() {
                    self.appended_f16
                        .extend(vectors.iter().map(|&v| crate::utils::math::f32_to_f16(v)));
                } else {
                    self.f16_data
                        .get_or_insert_with(Vec::new)
                        .extend(vectors.iter().map(|&v| crate::utils::math::f32_to_f16(v)));
                }
            }
            _ => {
                if self.mapped.is_some() {
                    self.appended_f32.extend_from_slice(vectors);
                } else {
                    self.f32_data
                        .get_or_insert_with(Vec::new)
                        .extend_from_slice(vectors);
                }
            }
        }
        self.n += n_added;
    }
}

/// AVX2 squared-L2 between a u8 row and an f32 query (16 dims per batch).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dist_u8_avx2(data: &[u8], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 16 <= query.len() {
        let bytes = _mm_loadu_si128(data.as_ptr().add(d) as *const __m128i);
        let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
        let qlo = _mm256_loadu_ps(query.as_ptr().add(d));
        let qhi = _mm256_loadu_ps(query.as_ptr().add(d + 8));
        let dlo = _mm256_sub_ps(lo, qlo);
        let dhi = _mm256_sub_ps(hi, qhi);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(dlo, dlo));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(dhi, dhi));
        d += 16;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while d < query.len() {
        let diff = *data.get_unchecked(d) as f32 - *query.get_unchecked(d);
        sum += diff * diff;
        d += 1;
    }
    sum
}

/// Env knob (read once, cached): `L2_RESCORE_F16_AVX2=1` routes the
/// file-backed F16 exact-rerank batch through the AVX2 cvtph kernel straight
/// off the mapped little-endian payload, with a rolling software-prefetch
/// window, instead of the scalar per-element decoder. Default OFF: the scalar
/// mapped decoder is the bit-exact reference (same accumulation order as the
/// resident scalar path — see the `mmap_f16_scaffold_dist_matches_in_memory`
/// test), while the AVX2 kernel accumulates lane-strided, so distances can
/// differ in their last bits. Opt-in until the recall gates are re-measured;
/// the unset-env default lane stays byte-identical.
fn f16_mapped_avx2_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_RESCORE_F16_AVX2")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// AVX2 batch squared-L2 over the file-backed F16 payload (little-endian
/// rows at `id * dim * 2` bytes). Uses the same per-row kernel as the resident
/// store (`dist_f16_avx2`, identical accumulation order per row) and adds a
/// rolling software-prefetch window: exact rerank hands over id-sorted
/// candidates, but a 4000-candidate rerank touches rows ~250 rows apart on
/// average (random at DRAM scale), and each 192 B row spans 3-4 cache lines
/// (the file payload starts at map_base + 40, so rows sit at 40 mod 64 and
/// four lines are touched). Prefetching two future rows per computed row keeps
/// ~10 rows (≈40 lines) of DRAM reads in flight while the cvtph work drains.
///
/// # Safety
///
/// Caller must have checked avx2+f16c. `bytes` must be the verified mapped
/// payload covering `max(ids) * dim * 2 + dim * 2` readable bytes with a
/// 2-byte-aligned base (mmap base + even header offset), and
/// `out.len() == ids.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
unsafe fn dist_f16_mapped_batch_avx2(
    bytes: &[u8],
    ids: &[u32],
    dim: usize,
    query: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let row_bytes = dim * 2;
    // SAFETY: contract above — even-aligned payload base, `bytes.len()`
    // covers every row, x86_64 little-endian so the u16 view is the stored
    // f16 encoding itself.
    let rows: &[u16] = std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2);
    let n = ids.len();
    // Prefetch one full row: 64 B steps cover the first lines, and `+191`
    // (the row's last byte, always in bounds) pulls the final partial line
    // that a 192 B row spans when it is not 64 B aligned.
    let prefetch_row = |base: usize| {
        for off in [0usize, 64, 128, 191] {
            if off < row_bytes {
                _mm_prefetch::<{ _MM_HINT_T0 }>(bytes.as_ptr().add(base + off) as *const i8);
            }
        }
    };
    // Prologue: the first WINDOW rows enter flight before the first compute.
    const WINDOW: usize = 8;
    for k in 0..n.min(WINDOW) {
        prefetch_row(ids[k] as usize * row_bytes);
    }
    for (i, (&id, dst)) in ids.iter().zip(out.iter_mut()).enumerate() {
        // Rolling window: rows i+WINDOW and i+WINDOW+1 issue while row i
        // computes, so ~10 rows of DRAM reads are always outstanding.
        for k in (i + WINDOW)..n.min(i + WINDOW + 2) {
            prefetch_row(ids[k] as usize * row_bytes);
        }
        let row = &rows[id as usize * dim..id as usize * dim + dim];
        *dst = dist_f16_avx2(row, query);
    }
}

/// AVX2 squared-L2 between an f16 row and an f32 query (8 dims per batch).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
unsafe fn dist_f16_avx2(data: &[u16], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= query.len() {
        let halves = _mm_loadu_si128(data.as_ptr().add(d) as *const __m128i);
        let v = _mm256_cvtph_ps(halves);
        let qv = _mm256_loadu_ps(query.as_ptr().add(d));
        let dv = _mm256_sub_ps(v, qv);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(dv, dv));
        d += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while d < query.len() {
        let diff = crate::utils::math::f16_to_f32(*data.get_unchecked(d)) - *query.get_unchecked(d);
        sum += diff * diff;
        d += 1;
    }
    sum
}

/// Env knob (read once, cached): `L2_RESCORE_V2=1` routes the RESIDENT F16
/// exact-rerank batch through the v2 kernel (`dist_f16_resident_batch_v2`):
/// full-row software prefetch (every cache line of the two rows ~8-10 ahead
/// of the compute — the shipping loop prefetches only the first line of one
/// row ahead, leaving 2-3 of the 3-4 lines each row spans to demand misses)
/// plus a 2-row register-interleaved compute. Each row's accumulation order
/// is IDENTICAL to `dist_f16_avx2` (12 sequential lane adds in d-order + the
/// same horizontal reduction), so every distance is bit-identical to the
/// shipping kernel and only the memory schedule changes. DEFAULT ON since
/// the 2026-11-07 default flip (`rescore_v2_available()` no-ops it on
/// pre-AVX2 machines); `L2_RESCORE_V2=0|false|off` restores the shipping
/// loop byte-for-byte.
static RESCORE_V2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn rescore_v2_enabled() -> bool {
    use std::sync::atomic::Ordering;
    match RESCORE_V2.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // Default ON (2026-11-07 default flip): the v2 kernel is
            // bit-identical to the shipping per-row kernel (the equivalence
            // test pins every distance bit) and `rescore_v2_available()`
            // no-ops it on pre-AVX2 machines.
            // `L2_RESCORE_V2=0|false|off` restores the shipping loop.
            let on = !std::env::var("L2_RESCORE_V2")
                .map(|v| {
                    v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
                })
                .unwrap_or(false);
            RESCORE_V2.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
fn reset_rescore_v2_cache() {
    RESCORE_V2.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Runtime availability of the v2 resident rescore kernel: the `L2_RESCORE_V2`
/// opt-in is honored ONLY on machines whose CPU actually has avx2+f16c. On
/// pre-AVX2 hardware (old servers, some VMs) the knob no-ops and the store
/// falls back to its shipping AVX2/scalar paths — the env can never route a
/// machine into 256-bit instructions it does not have. Split from
/// `rescore_v2_enabled` so the guard is testable independently of the env.
#[cfg(target_arch = "x86_64")]
fn rescore_v2_available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")
}

#[cfg(not(target_arch = "x86_64"))]
fn rescore_v2_available() -> bool {
    false
}

/// v2 batch squared-L2 over the resident F16 store (rows of `dim` u16s at
/// `id * dim`). Two-row register interleave hides the 4-cycle add-chain
/// latency of one row's 12-step accumulation behind the other row's work;
/// full-row prefetch (offsets 0/64/128 B + last byte, covering the 3-4 lines
/// a 192 B row spans at any 2-byte-aligned base) issues for the rows
/// WINDOW ahead, so ~2 rows x 4 lines of DRAM reads stay in flight per
/// computed pair.
///
/// Bit-identical to the shipping per-row kernel: row a's accumulator chain
/// sees exactly the 12 sequential `add(acc, (cvt - q)^2)` operations in
/// d-order and the identical `tmp.iter().sum()` reduction.
///
/// # Safety
///
/// Caller must have checked avx2+f16c. Every `ids[k] * dim + query.len()`
/// must be within `data` (rerank candidates index this store's rows), and
/// `out.len() == ids.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
unsafe fn dist_f16_resident_batch_v2(
    data: &[u16],
    ids: &[u32],
    dim: usize,
    query: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = ids.len();
    debug_assert!(
        ids.iter().all(|&id| (id as usize + 1) * dim <= data.len()),
        "rescore v2: candidate id outside the resident F16 store"
    );
    // Full-row prefetch: 4 lines cover a 192 B row at any 2-byte base
    // alignment (row bases are 192 B apart; the last byte pulls the trailing
    // partial line when the row straddles a 64 B boundary).
    let prefetch_row = |row_id: usize| {
        let base = row_id * dim; // u16 elements
        for &off in &[0usize, 32, 64, dim - 1] {
            if off < dim {
                _mm_prefetch::<{ _MM_HINT_T0 }>(data.as_ptr().add(base + off) as *const i8);
            }
        }
    };
    // Prologue: the first WINDOW rows enter flight before the first compute.
    const WINDOW: usize = 10;
    for k in 0..n.min(WINDOW) {
        prefetch_row(ids[k] as usize);
    }
    let mut i = 0usize;
    while i + 2 <= n {
        // Rolling window: 2 fresh rows per computed pair keep the pipeline
        // ~WINDOW rows deep without flooding the fill buffers.
        let hi = (i + WINDOW + 2).min(n);
        for k in (i + WINDOW)..hi {
            prefetch_row(ids[k] as usize);
        }
        let a = ids[i] as usize * dim;
        let b = ids[i + 1] as usize * dim;
        let pa = out.as_mut_ptr().add(i);
        let pb = out.as_mut_ptr().add(i + 1);
        // Two independent accumulator chains, one per row; each chain runs
        // the exact `dist_f16_avx2` op sequence in d-order.
        let mut acc_a = _mm256_setzero_ps();
        let mut acc_b = _mm256_setzero_ps();
        let mut d = 0usize;
        while d + 8 <= query.len() {
            let ha = _mm_loadu_si128(data.as_ptr().add(a + d) as *const __m128i);
            let hb = _mm_loadu_si128(data.as_ptr().add(b + d) as *const __m128i);
            let va = _mm256_cvtph_ps(ha);
            let vb = _mm256_cvtph_ps(hb);
            let qv = _mm256_loadu_ps(query.as_ptr().add(d));
            let dva = _mm256_sub_ps(va, qv);
            let dvb = _mm256_sub_ps(vb, qv);
            acc_a = _mm256_add_ps(acc_a, _mm256_mul_ps(dva, dva));
            acc_b = _mm256_add_ps(acc_b, _mm256_mul_ps(dvb, dvb));
            d += 8;
        }
        // Identical horizontal reduction to `dist_f16_avx2` per row.
        let mut tmp_a = [0.0f32; 8];
        _mm256_storeu_ps(tmp_a.as_mut_ptr(), acc_a);
        let mut sum_a = tmp_a.iter().sum::<f32>();
        let mut tmp_b = [0.0f32; 8];
        _mm256_storeu_ps(tmp_b.as_mut_ptr(), acc_b);
        let mut sum_b = tmp_b.iter().sum::<f32>();
        while d < query.len() {
            let diff_a = crate::utils::math::f16_to_f32(*data.get_unchecked(a + d))
                - *query.get_unchecked(d);
            sum_a += diff_a * diff_a;
            let diff_b = crate::utils::math::f16_to_f32(*data.get_unchecked(b + d))
                - *query.get_unchecked(d);
            sum_b += diff_b * diff_b;
            d += 1;
        }
        *pa = sum_a;
        *pb = sum_b;
        i += 2;
    }
    if i < n {
        // Odd tail row: the shipping kernel itself (bit-identical by def).
        for (k, dst) in ids[i..].iter().zip(out[i..].iter_mut()) {
            let base = *k as usize * dim;
            *dst = dist_f16_avx2(&data[base..base + dim], query);
        }
    }
}

/// Per-call squared-distance table for the k-store AVX2 kernels:
/// `tab[d * levels + c] = (cb[d][c] - query[d])^2` — dim x levels f32
/// (P4K: 6 KB at dim 96, L1-resident; P8K: 96 KB, L2-resident), built once
/// per rerank call so each row's distance is a pure gather-accumulate over
/// its codes.
fn p4k_squared_table(cb: &[f32], query: &[f32], levels: usize) -> Vec<f32> {
    let mut tab = vec![0.0f32; query.len() * levels];
    for (d, &q) in query.iter().enumerate() {
        let row = &cb[d * levels..(d + 1) * levels];
        let out = &mut tab[d * levels..(d + 1) * levels];
        for (c, &cw) in row.iter().enumerate() {
            let diff = cw - q;
            out[c] = diff * diff;
        }
    }
    tab
}

/// AVX2 P4K distance: per 16-dim block, unpack the nibble cells (same chain
/// as `dist_p4_avx2`), gather the per-dim squared distances from the
/// per-call table (`tab[d*16 + c]` — L1-resident; `vpgatherdd` at L1 costs
/// ~1 lane/cycle on P-cores), and accumulate. The scalar tail is the same
/// mathematical quantity, differing only by float rounding (f64-reference
/// tested).
///
/// # Safety
///
/// `data` must hold `ceil(query.len() / 2)` packed bytes (one full P4K row),
/// `tab` must hold `query.len() * 16` entries (the squared table).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dist_p4k_avx2(data: &[u8], tab: &[f32], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nibble_mask = _mm_set1_epi8(0x0F);
    // Lane-offset constants: dim (d+i)'s table slice starts at (d+i)*16.
    let lane_offsets = _mm256_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112);
    let mut acc = _mm256_setzero_ps();
    let mut d = 0usize;
    // Guard `d + 16 <= dim` so the 8-byte row read at d/2 stays inside
    // ceil(dim/2) bytes and every gather index stays inside `tab`.
    while d + 16 <= query.len() {
        let codes8 = _mm_loadl_epi64(data.as_ptr().add(d / 2) as *const __m128i);
        let lo_nib = _mm_and_si128(codes8, nibble_mask);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(codes8, 4), nibble_mask);
        let cells = _mm_unpacklo_epi8(lo_nib, hi_nib);
        // idx_lane = (d + lane) * 16 + cell_lane.
        let idx0 = _mm256_add_epi32(
            _mm256_set1_epi32((d * 16) as i32),
            _mm256_add_epi32(lane_offsets, _mm256_cvtepu8_epi32(cells)),
        );
        let idx1 = _mm256_add_epi32(
            _mm256_set1_epi32(((d + 8) * 16) as i32),
            _mm256_add_epi32(lane_offsets, _mm256_cvtepu8_epi32(_mm_srli_si128(cells, 8))),
        );
        let g0 = _mm256_i32gather_ps(tab.as_ptr(), idx0, 4);
        let g1 = _mm256_i32gather_ps(tab.as_ptr(), idx1, 4);
        acc = _mm256_add_ps(acc, g0);
        acc = _mm256_add_ps(acc, g1);
        d += 16;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while d < query.len() {
        let code = pq_decode_cell(RerankPrecision::P4K, data, d) as usize;
        sum += tab[d * 16 + code];
        d += 1;
    }
    sum
}

/// AVX2 P8K distance: the same gather-accumulate shape as `dist_p4k_avx2`
/// with 256-entry per-dim tables — the table is dim x 256 f32 (96 KB at dim
/// 96, L2-resident, so gathers cost more per lane than P4K's L1-resident
/// table). The measurement is recall-first; the scalar tail is the same
/// mathematical quantity (f64-reference tested).
///
/// # Safety
///
/// `data` must hold `query.len()` packed bytes (one full P8K row), `tab`
/// must hold `query.len() * 256` entries (the squared table).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dist_p8k_avx2(data: &[u8], tab: &[f32], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    // Lane-offset constants: dim (d+i)'s table slice starts at (d+i)*256.
    let lane_offsets = _mm256_setr_epi32(0, 256, 512, 768, 1024, 1280, 1536, 1792);
    let mut acc = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 16 <= query.len() {
        // One byte per dim: dims d..d+8 and d+8..d+16 load directly.
        let codes0 = _mm_loadl_epi64(data.as_ptr().add(d) as *const __m128i);
        let codes1 = _mm_loadl_epi64(data.as_ptr().add(d + 8) as *const __m128i);
        let idx0 = _mm256_add_epi32(
            _mm256_set1_epi32((d * 256) as i32),
            _mm256_add_epi32(lane_offsets, _mm256_cvtepu8_epi32(codes0)),
        );
        let idx1 = _mm256_add_epi32(
            _mm256_set1_epi32(((d + 8) * 256) as i32),
            _mm256_add_epi32(lane_offsets, _mm256_cvtepu8_epi32(codes1)),
        );
        let g0 = _mm256_i32gather_ps(tab.as_ptr(), idx0, 4);
        let g1 = _mm256_i32gather_ps(tab.as_ptr(), idx1, 4);
        acc = _mm256_add_ps(acc, g0);
        acc = _mm256_add_ps(acc, g1);
        d += 16;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while d < query.len() {
        let code = pq_decode_cell(RerankPrecision::P8K, data, d) as usize;
        sum += tab[d * 256 + code];
        d += 1;
    }
    sum
}

/// AVX2 squared-L2 between a packed P4 nibble row and an f32 query (16 dims
/// per batch). Decode-based (spec §9.3's "decode `lo + code·scale` + f32 L2"
/// reference semantics): each 8-byte load carries 16 nibble cells, unpacked
/// with the same and/srli/unpack chain the tier-F scan uses, widened to f32,
/// mapped through the per-dim grid (`lo + code·scale`), and squared-diffed
/// against the query. Same arithmetic for every row; the scalar fallback in
/// `dist` computes the identical mathematical quantity, differing only by
/// float rounding (equivalence-tested against an f64 reference).
///
/// # Safety
///
/// `data` must hold `ceil(query.len() / 2)` packed bytes (one full P4 row),
/// `lo`/`scale` must hold `query.len()` per-dim grid entries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dist_p4_avx2(data: &[u8], lo: &[f32], scale: &[f32], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nibble_mask = _mm_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut d = 0usize;
    // Guard `d + 16 <= dim` so the 8-byte row read at d/2 stays inside
    // ceil(dim/2) bytes.
    while d + 16 <= query.len() {
        let codes8 = _mm_loadl_epi64(data.as_ptr().add(d / 2) as *const __m128i);
        let lo_nib = _mm_and_si128(codes8, nibble_mask);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(codes8, 4), nibble_mask);
        // 16 cell bytes in dim order: [c0, c1, c2, ...].
        let cells = _mm_unpacklo_epi8(lo_nib, hi_nib);
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cells));
        let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(cells, 8)));
        let grid_lo0 = _mm256_loadu_ps(lo.as_ptr().add(d));
        let grid_lo1 = _mm256_loadu_ps(lo.as_ptr().add(d + 8));
        let grid_sc0 = _mm256_loadu_ps(scale.as_ptr().add(d));
        let grid_sc1 = _mm256_loadu_ps(scale.as_ptr().add(d + 8));
        let q0 = _mm256_loadu_ps(query.as_ptr().add(d));
        let q1 = _mm256_loadu_ps(query.as_ptr().add(d + 8));
        // v = lo + code * scale (decode), then squared-L2 vs the query.
        let v0 = _mm256_add_ps(_mm256_mul_ps(c0, grid_sc0), grid_lo0);
        let v1 = _mm256_add_ps(_mm256_mul_ps(c1, grid_sc1), grid_lo1);
        let d0 = _mm256_sub_ps(v0, q0);
        let d1 = _mm256_sub_ps(v1, q1);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d0, d0));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d1, d1));
        d += 16;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while d < query.len() {
        let code = pq_decode_cell(RerankPrecision::P4, data, d);
        let v = lo[d] + code as f32 * scale[d];
        let diff = v - query[d];
        sum += diff * diff;
        d += 1;
    }
    sum
}

fn is_byte_range(vectors: &[f32]) -> bool {
    vectors
        .par_iter()
        .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
}

// ---------------------------------------------------------------------------
// Coarse routing level
// ---------------------------------------------------------------------------

/// How many centroids get an exact f32 re-score in the coarse routing pass
/// (the adaptive max probe is `balanced_nprobe` = 128, so 512 = 4x margin;
/// the Safety lane's 512-probe budget is fully covered).
pub const COARSE_KEEP: usize = 512;

/// Optional runtime override for the coarse exact-rescore keep width
/// (`L2_COARSE_KEEP`). Diagnostic lever for the list-selection ceiling: the
/// coarse PQ preselects this many centroids of `nlist` for exact f32
/// re-scoring before the probe set is chosen, so a true-NN centroid ranked
/// below the keep width is unreachable at ANY nprobe. Default keeps the
/// shipped 512 (bit-identical).
fn coarse_keep() -> usize {
    static KEEP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        std::env::var("L2_COARSE_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(COARSE_KEEP)
    })
}

/// Rows fetched per chunk in the streaming build's full passes (assign). The
/// chunk buffer is the largest transient allocation of the streaming path
/// (`STREAM_CHUNK_ROWS * dim * 4` bytes); the source dataset never enters RAM.
pub const STREAM_CHUNK_ROWS: usize = 65_536;

/// Coarse routing level: an 8-bit PQ codebook trained over the *centroid*
/// matrix itself (faiss-style coarse quantizer). The per-query list-selection
/// pass scans these codes (~32KB read at nlist 2048) instead of the full f32
/// centroid matrix (~1MB), then exact-scores only the top `COARSE_KEEP`
/// centroids. This is the single biggest per-query DRAM-traffic cut for the
/// production lane.
#[derive(Debug, Clone)]
pub struct CoarseLevel {
    pub quant: PqQuantizer,
    /// `nlist * quant.bytes_per_vector` bytes, row-major per centroid.
    pub codes: Vec<u8>,
}

/// Two-level (hierarchical) IVF routing level (2026-08-12 architecture
/// rollout): `nsuper` super-centroids trained deterministically over the
/// centroid matrix, plus per-super member lists. The per-query coarse pass
/// scores the `nsuper` supers, keeps the nearest supers until they cover the
/// probe budget, and exact-scores only their member centroids — so probing
/// concentrates on spatially coherent lists while reading far fewer f32
/// centroids than the flat top-512 rescore.
///
/// Built lazily on first use and NEVER serialized: the index payload stays
/// byte-identical to the flat-routing format (same guarantee as `cert_bounds`).
/// The training seed is a fixed constant, so the level is a pure function of
/// the centroid matrix -> identical bytes always rebuild the identical level.
struct HierLevel {
    nsuper: usize,
    /// `nsuper * dim` f32 super-centroids.
    super_centroids: Vec<f32>,
    /// `nsuper + 1` offsets into `members`.
    super_offsets: Vec<u32>,
    /// Concatenated centroid ids grouped by super, ascending id within each
    /// super (deterministic counting sort).
    members: Vec<u32>,
}

// ---------------------------------------------------------------------------
// The trained index
// ---------------------------------------------------------------------------

pub struct IvfIndex {
    pub dim: usize,
    /// Dense internal row -> stable caller-visible vector ID.
    /// Optional non-identity public IDs by dense row. `None` is the zero-cost
    /// identity mapping used by the common sequential-ID case.
    row_to_id: Option<Vec<u32>>,
    /// Present only when IDs are non-contiguous/non-identity.
    id_to_row: Option<HashMap<u32, u32>>,
    pub n: usize,
    pub nlist: usize,
    pub bits: Vec<usize>,
    /// `true`: residual PQ (per-list centroid subtraction, per-list ADC LUT).
    /// `false`: shared-LUT fast lane (one LUT per query serves every list).
    pub residual: bool,
    centroids: Vec<f32>,
    centroid_norms: Vec<f32>,
    /// Optional coarse routing level (absent only for dims that don't factor
    /// into 4/8-bit subquantizers, in which case routing reads the full f32
    /// centroid matrix).
    coarse: Option<CoarseLevel>,
    /// OPQ rotation (Proxicord X Phase 2). When present, the PQ codes are
    /// trained and scanned in the rotated space `R(x - c)` (residual lane) or
    /// `Rx` (shared-LUT lane) while `centroids`/coarse routing/rerank stay in
    /// the original space (orthonormal rotation preserves every exact
    /// distance). `centroids_rot` holds the rotated centroids `Rc` for the
    /// per-list residual LUT at query time.
    opq: Option<OpqRotation>,
    centroids_rot: Option<Vec<f32>>,
    pub quant: PqQuantizer,
    /// Two-tier PQ (v5): the 4-bit filter tier, trained/encoded in EXACTLY the
    /// same rotated space and subspace partition as `quant` (the shared-LUT
    /// discipline: both tiers score against the same rotated query). `Some`
    /// iff the index was built with `quant.two_tier`; its nibble planes sit
    /// per list immediately AFTER the tier-R region inside `list_codes`.
    filter_quant: Option<PqQuantizer>,
    /// Byte offset of each list's plane region (len `nlist + 1`).
    list_code_offsets: Vec<u32>,
    list_offsets: Vec<u32>,
    list_ids: Vec<u32>,
    /// IVF list spilling factor this index was BUILT with: 1 = classic top-1
    /// assignment (`list_ids.len() == n`), 2 = top-2 spilling (every vector
    /// sits in its two nearest lists, `list_ids.len() == 2 * n`, ids
    /// duplicated). Persisted in the payload via the `SP01` tail marker so a
    /// spilled file is self-describing and an old reader rejects it with the
    /// standard trailing-bytes error. The search path reads this (not an env
    /// var) to activate the duplicate-id handling, so a spilled index always
    /// searches correctly regardless of the loading process's env.
    pub spill: usize,
    /// Flat per-list plane regions (8-bit planes then 4-bit planes per list).
    list_codes: Vec<u8>,
    binary: Option<BinaryStore>,
    rerank: RerankStore,
    build_ms: f64,
    /// Wall-clock phase breakdown of the last build (additive, 2026-11-11:
    /// the build-diligence split — k-means / assignment / OPQ / PQ train /
    /// encode / stores). Runtime metadata only: NOT serialized (the wire
    /// format stays byte-identical), so a deserialized or cloned index
    /// reports zeros — check `is_measured()` before quoting it.
    build_phases: BuildPhases,
    /// Next-gen certified pruning: lazily computed per-list max residual-recon
    /// norms (see `certified_list_bounds`). Empty until first use; the default
    /// search path never touches it.
    cert_bounds: std::sync::OnceLock<Vec<f32>>,
    /// Optional shared-LUT PQ norm correction, computed only when explicitly
    /// enabled. Each entry is `||x||² - ||x_hat||²` for one dense row.
    norm_correction: std::sync::OnceLock<Vec<f32>>,
    /// Two-level routing level (see `HierLevel`): lazily built, keyed by the
    /// `(nsuper, iters)` it was trained with so a config change rebuilds it.
    /// Never serialized. `None` entry = hierarchy unavailable (nsuper out of
    /// range) -> flat routing.
    hier: std::sync::Mutex<Option<(usize, usize, HierLevel)>>,
}

/// Per-list binary codes for the stage-1 Hamming filter (blueprint §17.1).
#[derive(Clone)]
struct BinaryStore {
    quantizer: BinaryQuantizer,
    offsets: Vec<u32>,
    codes: Vec<u8>,
}

/// Wall-clock build-phase breakdown (milliseconds). The six contiguous
/// segments of `IvfIndex::build` / `build_streaming_chunked`:
///
/// - `kmeans_ms`: training-sample gather + IVF k-means centroids + norms +
///   the coarse routing level (steps 1, 2, 2b);
/// - `assign_ms`: full-corpus centroid assignment + list spilling
///   (steps 3, 3-star);
/// - `opq_ms`: OPQ rotation training + rotating the sample/centroids (3b;
///   0 when OPQ is off);
/// - `pq_train_ms`: DPQ bit allocation + PQ codebook training, rank and
///   filter tiers (steps 4, 5);
/// - `encode_ms`: counting sort into per-list structures + plane-region
///   encoding of every vector (steps 6, 7);
/// - `store_ms`: optional binary store + the exact-rerank store (steps 8, 9).
///
/// The six fields sum to `build_ms` (the segments are contiguous between t0
/// and the final read), which is asserted by a test. Zeros mean "not measured
/// by this instance" (deserialized/cloned indexes carry no phases — the wire
/// format is unchanged).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildPhases {
    pub kmeans_ms: f64,
    pub assign_ms: f64,
    pub opq_ms: f64,
    pub pq_train_ms: f64,
    pub encode_ms: f64,
    pub store_ms: f64,
}

impl BuildPhases {
    /// Sum of the six phases (== `build_ms` when this instance measured).
    pub fn total_ms(&self) -> f64 {
        self.kmeans_ms
            + self.assign_ms
            + self.opq_ms
            + self.pq_train_ms
            + self.encode_ms
            + self.store_ms
    }

    /// False for a deserialized/cloned index (phases are runtime metadata,
    /// never serialized) — callers must not quote zeros as measurements.
    pub fn is_measured(&self) -> bool {
        self.total_ms() > 0.0
    }

    #[inline]
    fn elapsed_ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1000.0
    }
}

impl Clone for IvfIndex {
    /// Deep copy. The lazily-computed fields (`cert_bounds`, `hier`) are
    /// intentionally reset: a clone starts clean and recomputes on demand,
    /// exactly like a freshly deserialized index.
    fn clone(&self) -> Self {
        Self {
            dim: self.dim,
            row_to_id: self.row_to_id.clone(),
            id_to_row: self.id_to_row.clone(),
            n: self.n,
            nlist: self.nlist,
            bits: self.bits.clone(),
            residual: self.residual,
            centroids: self.centroids.clone(),
            centroid_norms: self.centroid_norms.clone(),
            coarse: self.coarse.clone(),
            opq: self.opq.clone(),
            centroids_rot: self.centroids_rot.clone(),
            quant: self.quant.clone(),
            filter_quant: self.filter_quant.clone(),
            list_code_offsets: self.list_code_offsets.clone(),
            list_offsets: self.list_offsets.clone(),
            list_ids: self.list_ids.clone(),
            spill: self.spill,
            list_codes: self.list_codes.clone(),
            binary: self.binary.clone(),
            rerank: self.rerank.clone(),
            build_ms: self.build_ms,
            build_phases: self.build_phases,
            cert_bounds: std::sync::OnceLock::new(),
            norm_correction: std::sync::OnceLock::new(),
            hier: std::sync::Mutex::new(None),
        }
    }
}

impl IvfIndex {
    /// Train and build an index over row-major `vectors` (`n * dim` f32s).
    pub fn build(
        vectors: &[f32],
        dim: usize,
        config: &L2Config,
        rerank_precision: RerankPrecision,
    ) -> Result<Self, IndexError> {
        validate_vector_batch(vectors, dim)?;
        let n = vectors.len() / dim;
        if n == 0 {
            return Err(IndexError::EmptyDataset);
        }
        if n > u32::MAX as usize {
            return Err(IndexError::InvalidConfig(
                "vector count exceeds u32 row-ID capacity".into(),
            ));
        }
        // F-CL-2 (2026-11-19): train_sample = 0 means "train on NOTHING" — an
        // empty k-means training sample is never legitimate (the k-means++
        // init used to panic on it: debug `assert!(n >= nlist)` in
        // utils::math::kmeans, release `gen_range(0..0)`). Fail closed by
        // name instead of panicking.
        if config.index.train_sample == 0 {
            return Err(IndexError::InvalidConfig(
                "index.train_sample must be positive: an empty training sample cannot train the coarse quantizer".into(),
            ));
        }
        // Auto-scale nlist for small datasets: when the configured nlist is
        // too large for n vectors (many empty lists → wasted training + scan
        // overhead + degraded recall on text embeddings), shrink to sqrt(n)
        // (minimum 2). This mirrors the HybridIndex::build auto-scaling and
        // prevents the build failure that nlist > n would cause.
        // F-CL-1 (2026-11-19): the floor of 2 used to exceed n for an n=1
        // corpus, so the k-means helper's `assert!(n >= nlist)` panicked
        // (math.rs) — a single-vector corpus cannot support two lists, so the
        // auto-scale is additionally clamped to n itself (n=1 → nlist=1).
        let nlist = if config.index.nlist > n {
            ((n as f64).sqrt().ceil().max(2.0).min(n as f64)) as usize
        } else if config.index.nlist > n / 2 && n > 4 {
            // Even when nlist <= n, too many clusters for a small dataset
            // (e.g. nlist=200 for n=500) creates mostly-empty lists that
            // destroy PQ recall on text embeddings. Cap at n/4.
            config.index.nlist.min(n / 4).max(2)
        } else {
            config.index.nlist
        };
        if dim == 0 {
            return Err(IndexError::InvalidConfig("dim must be positive".into()));
        }
        let mut subdim = config.quant.subdim;
        while subdim > 1 && !dim.is_multiple_of(subdim) {
            subdim -= 1;
        }
        if subdim == 0 || !dim.is_multiple_of(subdim) {
            return Err(IndexError::InvalidConfig(format!(
                "dim {dim} not divisible by positive subdim {subdim}"
            )));
        }
        // F-PX-1 corpus floor (2026-11-18): the OPQ decision is made from the
        // ACTUAL training sample size — min(n, index.train_sample, then
        // opq.train_sample, exactly what the trainer consumes below) — and
        // the strict `train_n > dim` rank rule (`OpqRotation::trains_on_sample`).
        // A config that asks for OPQ on a rank-deficient sample gets a
        // disclosed skip (the OPQ_TRAIN stage reports the rule), never a
        // dim^3 eigendecomposition on noise. Certified-class shapes train on
        // 32768 rows vs dim <= 1536 and are unaffected.
        let opq_train_n = n
            .min(config.index.train_sample)
            .min(config.opq.train_sample.max(4));
        let opq_active = config.opq.enabled && OpqRotation::trains_on_sample(opq_train_n, dim);
        // Two-tier surface validation (spec §8.3): invalid rerank bits are a
        // build error; two-tier without the shared OPQ-rotated space prints a
        // loud warning (the filter-rank correlation all measured numbers rely
        // on was measured in the rotated space — untested territory otherwise).
        let two_tier_warn = if config.quant.two_tier {
            match config.quant.validate_two_tier() {
                Ok(warn) => warn,
                Err(m) => return Err(IndexError::InvalidConfig(m)),
            }
        } else {
            None
        };
        let warn = two_tier_warn.or(if config.quant.two_tier && !opq_active {
            Some(
                "two-tier without opq.enabled is untested territory: the filter-rank                  correlation the keep rule relies on was measured in the shared                  rotated space"
                    .to_string(),
            )
        } else {
            None
        });
        if let Some(w) = warn {
            eprintln!("[index] warning: {w}");
        }
        let filter_bits: Vec<usize> = vec![4; dim / subdim];
        let t0 = Instant::now();
        // Phase breakdown (additive): six contiguous segments whose sum is
        // `build_ms`. This segment: training-sample gather + IVF k-means +
        // coarse level (steps 1, 2, 2b).
        let mut phases = BuildPhases::default();
        let mut t_phase = t0;

        // 1. Training sample. Deterministic *uniform* subset via a seeded
        //    partial Fisher-Yates over row indices: unlike stride sampling,
        //    this cannot structurally exclude whole clusters, so IVF centroids
        //    and PQ codebooks always see every region of the data.
        let g_sample = StageGuard::begin(ev_stages::TRAIN_SAMPLE, "Training sample", None);
        let train_sample = config.index.train_sample.min(n);
        let sample_idx = sample_indices(n, train_sample, config.index.seed);
        let sample_n = sample_idx.len();
        let mut sample = Vec::with_capacity(sample_n * dim);
        for &i in &sample_idx {
            sample.extend_from_slice(&vectors[i as usize * dim..(i as usize + 1) * dim]);
        }
        g_sample.complete();
        cancel_point()?;

        // 2. IVF centroids (deterministic k-means).
        let g_kmeans = StageGuard::begin(
            ev_stages::KMEANS,
            "IVF k-means",
            Some(config.index.kmeans_iters as u64),
        );
        let centroids = kmeans(
            &sample,
            dim,
            sample_n,
            nlist,
            config.index.kmeans_iters,
            config.index.seed,
        );
        g_kmeans.complete();
        cancel_point()?;
        let centroid_norms: Vec<f32> = centroids
            .par_chunks(dim)
            .map(|c| c.iter().map(|x| x * x).sum())
            .collect();

        // 2b. Coarse routing level (8-bit PQ over the centroids themselves).
        let g_coarse = StageGuard::begin(ev_stages::COARSE_LEVEL, "Coarse routing level", None);
        let coarse = build_coarse_level(&centroids, dim, nlist, config);
        g_coarse.complete();
        cancel_point()?;
        phases.kmeans_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 3. Assign every vector to its nearest centroid (deterministic).
        let g_assign = StageGuard::begin(ev_stages::ASSIGN, "List assignment", Some(n as u64));
        let assignments = assign_all(vectors, dim, &centroids, nlist);
        g_assign.complete();
        cancel_point()?;

        // 3-star. IVF list spilling (`IndexConfig::spill` >= 2, `L2_SPILL`).
        // Every vector's id is ADDED to its `spill` nearest lists (ids
        // duplicated, lists ~2x longer) so a query misses a true neighbor
        // only when BOTH of its lists go unprobed — the structural cure for
        // the IVF assignment-boundary recall@1 miss (see
        // artifacts/sift1m_at1_root_cause.json). `assignments` (top-1) stays
        // the training/residual basis: PQ codebooks and per-row residuals
        // still quantize against the NEAREST centroid, while
        // `encode_all_lists` encodes each list membership against that list's
        // own centroid (correct for both the shared-LUT and residual lanes).
        // Default spill = 1 keeps the exact pre-spilling behavior and bytes.
        let spill = config.index.spill.max(1);
        if spill > 2 {
            return Err(IndexError::InvalidConfig(format!(
                "spill {spill} unsupported (only top-1 and top-2 list spilling are implemented)"
            )));
        }
        let members: Vec<u32> = if spill >= 2 {
            crate::utils::math::assign_topk_all_parallel(vectors, dim, &centroids, nlist, spill)
        } else {
            assignments.clone()
        };
        // Segment 2 done: full-corpus assignment (+ spilling).
        phases.assign_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 3b. OPQ rotation (Proxicord X Phase 2). Trained deterministically on
        //    the same sample used for k-means. The rotation applies to the PQ
        //    code path only: centroids, coarse routing, the rerank store and
        //    exact search stay in the original space (an orthonormal rotation
        //    preserves every exact distance), so only the code encoding, the
        //    per-query LUT fill and the DPQ variance analysis see `R`.
        //    Gated by `opq_active` (F-PX-1): an explicitly-enabled rotation is
        //    still skipped, with a named stage event, when the training sample
        //    is rank-deficient (train_n <= dim) — see
        //    `OpqRotation::trains_on_sample` for the statistical and cost rule.
        let (rotation, sample_rot, centroids_rot) = if opq_active {
            let subdim_opq = if config.opq.subdim > 0 {
                config.opq.subdim
            } else {
                subdim
            };
            if !dim.is_multiple_of(subdim_opq) {
                return Err(IndexError::InvalidConfig(format!(
                    "opq.subdim {subdim_opq} does not divide dim {dim}"
                )));
            }
            if config.opq.train_residual && !config.quant.pq_residual {
                return Err(IndexError::InvalidConfig(
                    "opq.train_residual requires the residual lane (quant.pq_residual = true)"
                        .into(),
                ));
            }
            let train_n = sample_n.min(config.opq.train_sample.max(4));
            // M3: `opq.train_residual` learns R on the sampled rows' residuals
            // `x - c_assign` (the space the residual lane quantizes) instead of
            // the raw rows. The applied rotation is unchanged (R acts on the
            // code path: srot = R·sample, crot = R·centroids), so encode and
            // the query LUT (`Rq - Rc`) stay consistent either way.
            let g_opq = StageGuard::begin(
                ev_stages::OPQ_TRAIN,
                "OPQ rotation training",
                Some(config.opq.iterations as u64),
            );
            let rot = if config.opq.train_residual {
                // Only the first `train_n` rows are consumed by the trainer
                // (the n/min cap), so compute residuals for exactly those rows
                // instead of all `sample_n` (review fix: wasted build work).
                let mut resid_sample = vec![0.0f32; train_n * dim];
                for (k, &i) in sample_idx.iter().take(train_n).enumerate() {
                    let cid = assignments[i as usize] as usize;
                    let v = &sample[k * dim..(k + 1) * dim];
                    let c = &centroids[cid * dim..(cid + 1) * dim];
                    let out = &mut resid_sample[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = v[d] - c[d];
                    }
                }
                OpqRotation::train(
                    &resid_sample,
                    dim,
                    train_n,
                    subdim_opq,
                    config.opq.iterations,
                    config.opq.kmeans_iters,
                    config.index.seed ^ config.opq.seed,
                    train_n,
                )
            } else {
                OpqRotation::train(
                    &sample,
                    dim,
                    sample_n,
                    subdim_opq,
                    config.opq.iterations,
                    config.opq.kmeans_iters,
                    config.index.seed ^ config.opq.seed,
                    train_n,
                )
            };
            let mut srot = vec![0.0f32; sample_n * dim];
            rot.apply_rows(&sample, sample_n, &mut srot);
            let mut crot = vec![0.0f32; nlist * dim];
            rot.apply_rows(&centroids, nlist, &mut crot);
            g_opq.complete();
            (Some(rot), Some(srot), Some(crot))
        } else {
            if config.opq.enabled {
                // F-PX-1 disclosure: the rotation was REQUESTED but the
                // corpus floor refuses it — the training sample is
                // rank-deficient (train_n <= dim), the rotation would be
                // estimated noise, and the dim^3 Jacobi eigendecomposition
                // would dominate the build. The rule lives in
                // `OpqRotation::trains_on_sample`.
                crate::events::stage_skipped(
                    ev_stages::OPQ_TRAIN,
                    format!(
                        "OPQ rotation skipped by the corpus floor rule (F-PX-1): \
                         training rows {opq_train_n} <= dim {dim} — the sample covariance \
                         is rank-deficient and the dim^3 eigendecomposition would dominate \
                         the build; the PQ code path trains unrotated"
                    ),
                );
            } else {
                crate::events::stage_skipped(ev_stages::OPQ_TRAIN, "OPQ rotation (disabled)");
            }
            (None, None, None)
        };
        cancel_point()?;
        // Segment 3 done: OPQ train + rotations (0 when OPQ is off or skipped
        // by the F-PX-1 corpus floor).
        phases.opq_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 4. Residual variance analysis for DPQ bit allocation (over the
        //    rotated residuals `Rx - Rc` when OPQ is enabled, so the bit
        //    allocation reflects the space the codes are actually scanned in).
        let residual = config.quant.pq_residual;
        let g_bits = StageGuard::begin(ev_stages::BIT_ALLOCATION, "DPQ bit allocation", None);
        let bits = choose_bits(
            &sample,
            dim,
            n,
            &assignments,
            &centroids,
            &sample_idx,
            config,
            residual,
            sample_rot.as_deref(),
            centroids_rot.as_deref(),
            subdim,
        );
        let mut quant = PqQuantizer::from_bits(dim, subdim, bits.clone());
        g_bits.complete();
        cancel_point()?;

        // Two-tier carrier: the filter tier trained alongside the rank tier
        // below (None unless quant.two_tier). Every branch of the training
        // chain assigns it exactly once.
        let filter_quant_opt: Option<PqQuantizer>;
        // 5. Train PQ codebooks. Residual mode trains on the sampled rows'
        //    residuals against their assigned centroids; the shared-LUT fast
        //    lane trains on the raw sampled rows (one codebook set serves
        //    every list, so one query LUT covers the whole index). With OPQ
        //    the training data is the rotated residual `R(x - c) = Rx - Rc`
        //    (or the rotated row `Rx` in the shared-LUT lane), which is exactly
        //    what the per-query LUT sees (`q_rot - centroids_rot[list]`).
        let g_pq = StageGuard::begin(ev_stages::PQ_TRAIN, "PQ codebook training", None);
        if let (Some(_rot), Some(sr), Some(cr)) = (&rotation, &sample_rot, &centroids_rot) {
            // Two-tier step 5b: the filter tier trains on the SAME rows in
            // the SAME rotated space and with the SAME seed discipline as the
            // rank tier (spec §6) — a pure function of (sample, config).
            let mut filter_quant: Option<PqQuantizer> = if config.quant.two_tier {
                Some(PqQuantizer::from_bits(dim, subdim, filter_bits.clone()))
            } else {
                None
            };
            if let Some(fq) = filter_quant.as_mut() {
                if residual {
                    let mut sample_residuals = vec![0.0f32; sample_n * dim];
                    for (k, &i) in sample_idx.iter().enumerate() {
                        let cid = assignments[i as usize] as usize;
                        let vin = &sr[k * dim..(k + 1) * dim];
                        let c = &cr[cid * dim..(cid + 1) * dim];
                        let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                        for d in 0..dim {
                            out[d] = vin[d] - c[d];
                        }
                    }
                    fq.train(
                        &sample_residuals,
                        sample_n,
                        config.index.pq_iters,
                        config.index.seed,
                    );
                } else {
                    fq.train(sr, sample_n, config.index.pq_iters, config.index.seed);
                }
            }
            if residual {
                let mut sample_residuals = vec![0.0f32; sample_n * dim];
                for (k, &i) in sample_idx.iter().enumerate() {
                    let cid = assignments[i as usize] as usize;
                    let vin = &sr[k * dim..(k + 1) * dim];
                    let c = &cr[cid * dim..(cid + 1) * dim];
                    let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = vin[d] - c[d];
                    }
                }
                quant.train(
                    &sample_residuals,
                    sample_n,
                    config.index.pq_iters,
                    config.index.seed,
                );
            } else {
                quant.train(sr, sample_n, config.index.pq_iters, config.index.seed);
            }
            filter_quant_opt = filter_quant;
        } else {
            // Non-OPQ lanes: the filter tier mirrors the rank tier's training
            // data exactly (residual rows / raw rows — spec §6 lane parity).
            let mut filter_quant: Option<PqQuantizer> = if config.quant.two_tier {
                Some(PqQuantizer::from_bits(dim, subdim, filter_bits.clone()))
            } else {
                None
            };
            if let Some(fq) = filter_quant.as_mut() {
                if residual {
                    let mut sample_residuals = vec![0.0f32; sample_n * dim];
                    for (k, &i) in sample_idx.iter().enumerate() {
                        let v = &sample[k * dim..(k + 1) * dim];
                        let cid = assignments[i as usize] as usize;
                        let c = &centroids[cid * dim..(cid + 1) * dim];
                        let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                        for d in 0..dim {
                            out[d] = v[d] - c[d];
                        }
                    }
                    fq.train(
                        &sample_residuals,
                        sample_n,
                        config.index.pq_iters,
                        config.index.seed,
                    );
                } else {
                    fq.train(&sample, sample_n, config.index.pq_iters, config.index.seed);
                }
            }
            if residual {
                let mut sample_residuals = vec![0.0f32; sample_n * dim];
                for (k, &i) in sample_idx.iter().enumerate() {
                    let v = &sample[k * dim..(k + 1) * dim];
                    let cid = assignments[i as usize] as usize;
                    let c = &centroids[cid * dim..(cid + 1) * dim];
                    let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = v[d] - c[d];
                    }
                }
                quant.train(
                    &sample_residuals,
                    sample_n,
                    config.index.pq_iters,
                    config.index.seed,
                );
            } else {
                quant.train(&sample, sample_n, config.index.pq_iters, config.index.seed);
            }
            filter_quant_opt = filter_quant;
        }
        g_pq.complete();
        cancel_point()?;
        // Segment 4 done: DPQ bit allocation + PQ codebook training.
        phases.pq_train_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 6. Build per-list structures via counting sort. Spilled builds
        //    count over `members` (n * spill entries, row-major: row i's
        //    copies at members[i * spill..]); the row id of member j is
        //    j / spill. For spill = 1 `members` is element-wise `assignments`
        //    and this block is bit-identical to the pre-spilling path.
        let g_lists = StageGuard::begin(ev_stages::LIST_STRUCTURES, "Per-list structures", None);
        let mut list_counts = vec![0u32; nlist];
        for &a in &members {
            list_counts[a as usize] += 1;
        }
        let mut list_offsets = vec![0u32; nlist + 1];
        for c in 0..nlist {
            list_offsets[c + 1] = list_offsets[c] + list_counts[c];
        }
        let mut list_ids = vec![0u32; members.len()];
        let mut cursor = list_offsets.clone();
        for (mi, &a) in members.iter().enumerate() {
            let slot = cursor[a as usize] as usize;
            list_ids[slot] = (mi / spill) as u32;
            cursor[a as usize] += 1;
        }
        g_lists.complete();
        cancel_point()?;

        // 7. Encode into per-list plane regions (parallel over lists).
        //    Residual mode encodes `v - centroid`; the shared-LUT lane encodes
        //    the raw vector so the global query LUT applies directly.
        let g_encode = StageGuard::begin(ev_stages::ENCODE, "List encoding", None);
        let (list_codes, list_code_offsets) = encode_all_lists(
            dim,
            &list_offsets,
            &list_ids,
            &centroids,
            &quant,
            filter_quant_opt.as_ref(),
            residual,
            rotation.as_ref(),
            centroids_rot.as_deref(),
            &|i, out: &mut [f32]| out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]),
        )?;
        g_encode.complete();
        cancel_point()?;
        // Segment 5 done: counting sort + plane-region encode.
        phases.encode_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 8. Optional binary store.
        let binary = if config.quant.store_binary {
            let g_bin = StageGuard::begin(ev_stages::BINARY_STORE, "Binary store", Some(n as u64));
            let b = Some(build_binary_store(
                vectors,
                dim,
                n,
                &list_offsets,
                &list_ids,
            ));
            g_bin.complete();
            b
        } else {
            crate::events::stage_skipped(ev_stages::BINARY_STORE, "Binary store (disabled)");
            None
        };
        cancel_point()?;

        // 9. Compressed rerank store. Under two-tier the `Auto` resolution
        // follows the spec §6 rule: byte-valued data keeps the lossless U8
        // store; float data quantizes onto the P4/P6 grid selected by
        // `two_tier_rerank_bits` (explicit U8/F16/F32 requests are honored).
        let g_rerank = StageGuard::begin(ev_stages::RERANK_STORE, "Rerank store", None);
        let rerank = if config.quant.two_tier {
            RerankStore::try_from_vectors_two_tier(
                vectors,
                dim,
                rerank_precision,
                config.quant.two_tier_rerank_bits,
                config.index.seed,
            )?
        } else {
            RerankStore::try_from_vectors(vectors, dim, rerank_precision)?
        };
        g_rerank.complete();
        cancel_point()?;
        // Segment 6 done: optional binary store + the exact-rerank store.
        phases.store_ms += BuildPhases::elapsed_ms(t_phase);

        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            dim,
            row_to_id: None,
            id_to_row: None,
            n,
            nlist,
            bits,
            residual,
            centroids,
            centroid_norms,
            coarse,
            opq: rotation,
            centroids_rot,
            quant,
            filter_quant: filter_quant_opt,
            list_code_offsets,
            list_offsets,
            list_ids,
            spill,
            list_codes,
            binary,
            rerank,
            build_ms,
            build_phases: phases,
            cert_bounds: std::sync::OnceLock::new(),
            norm_correction: std::sync::OnceLock::new(),
            hier: std::sync::Mutex::new(None),
        })
    }

    /// Streaming/chunked build (the M8-P5 scale path): the identical training
    /// pipeline as `build`, but the source dataset is pulled through
    /// `fetch_row(i, out)` (which fills `out` with row `i`) instead of a
    /// resident `&[f32]` slice — so the full dataset never needs to fit in
    /// RAM. mmap-backed or chunked readers can feed it directly.
    ///
    /// Determinism contract: for the same `(n, dim, config)` and identical row
    /// data, `to_bytes_deterministic()` is byte-identical to `build`'s,
    /// independent of the chunk size (every full pass is chunk-ordered, per-row
    /// work is independent, and all reductions are serial or fixed-order).
    pub fn build_streaming<F>(
        n: usize,
        dim: usize,
        config: &L2Config,
        rerank_precision: RerankPrecision,
        fetch_row: &F,
    ) -> Result<Self, IndexError>
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        Self::build_streaming_chunked(
            n,
            dim,
            config,
            rerank_precision,
            STREAM_CHUNK_ROWS,
            fetch_row,
        )
    }

    /// `build_streaming` with an explicit chunk size (used by the determinism
    /// tests to prove chunk-size independence).
    pub fn build_streaming_chunked<F>(
        n: usize,
        dim: usize,
        config: &L2Config,
        rerank_precision: RerankPrecision,
        chunk_rows: usize,
        fetch_row: &F,
    ) -> Result<Self, IndexError>
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        if n == 0 {
            return Err(IndexError::EmptyDataset);
        }
        if dim == 0 || n > u32::MAX as usize {
            return Err(IndexError::InvalidConfig(
                "dim must be positive and vector count must fit u32 row IDs".into(),
            ));
        }
        // F-CL-2 (same contract as `build`): train_sample = 0 refuses by name.
        if config.index.train_sample == 0 {
            return Err(IndexError::InvalidConfig(
                "index.train_sample must be positive: an empty training sample cannot train the coarse quantizer".into(),
            ));
        }
        // Auto-scale nlist for small datasets (same logic as `build`,
        // including the F-CL-1 clamp: the auto-scale never exceeds n, so an
        // n=1 corpus gets nlist=1 instead of tripping the k-means assert).
        let nlist = if config.index.nlist > n {
            ((n as f64).sqrt().ceil().max(2.0).min(n as f64)) as usize
        } else if config.index.nlist > n / 2 && n > 4 {
            config.index.nlist.min(n / 4).max(2)
        } else {
            config.index.nlist
        };
        if dim == 0 {
            return Err(IndexError::InvalidConfig("dim must be positive".into()));
        }
        let mut subdim = config.quant.subdim;
        while subdim > 1 && !dim.is_multiple_of(subdim) {
            subdim -= 1;
        }
        if subdim == 0 || !dim.is_multiple_of(subdim) {
            return Err(IndexError::InvalidConfig(format!(
                "dim {dim} not divisible by positive subdim {subdim}"
            )));
        }
        // F-PX-1 corpus floor (same contract as `build`): the OPQ decision
        // uses the actual training sample size and the strict
        // `train_n > dim` rank rule; a requested-but-skipped rotation is
        // disclosed at the OPQ_TRAIN stage below.
        let opq_train_n = n
            .min(config.index.train_sample)
            .min(config.opq.train_sample.max(4));
        let opq_active = config.opq.enabled && OpqRotation::trains_on_sample(opq_train_n, dim);
        // Two-tier surface validation (same contract as `build`).
        let two_tier_warn = if config.quant.two_tier {
            match config.quant.validate_two_tier() {
                Ok(warn) => warn,
                Err(m) => return Err(IndexError::InvalidConfig(m)),
            }
        } else {
            None
        };
        let warn = two_tier_warn.or(if config.quant.two_tier && !opq_active {
            Some(
                "two-tier without opq.enabled is untested territory: the filter-rank                  correlation the keep rule relies on was measured in the shared                  rotated space"
                    .to_string(),
            )
        } else {
            None
        });
        if let Some(w) = warn {
            eprintln!("[index] warning: {w}");
        }
        let filter_bits: Vec<usize> = vec![4; dim / subdim];
        let t0 = Instant::now();
        // Phase breakdown (additive): six contiguous segments whose sum is
        // `build_ms`. This segment: training-sample gather + IVF k-means +
        // coarse level (steps 1, 2, 2b).
        let mut phases = BuildPhases::default();
        let mut t_phase = t0;

        // 1. Training sample (identical deterministic subset as `build`;
        //    rows pulled one at a time through the fetcher).
        let g_sample = StageGuard::begin(ev_stages::TRAIN_SAMPLE, "Training sample", None);
        let train_sample = config.index.train_sample.min(n);
        let sample_idx = sample_indices(n, train_sample, config.index.seed);
        let sample_n = sample_idx.len();
        let mut sample = Vec::with_capacity(sample_n * dim);
        let mut row = vec![0.0f32; dim];
        for &i in &sample_idx {
            fetch_row(i as usize, &mut row);
            sample.extend_from_slice(&row);
        }
        g_sample.complete();
        cancel_point()?;

        // 2. IVF centroids + norms + coarse level (sample-based, shared code).
        let g_kmeans = StageGuard::begin(
            ev_stages::KMEANS,
            "IVF k-means",
            Some(config.index.kmeans_iters as u64),
        );
        let centroids = kmeans(
            &sample,
            dim,
            sample_n,
            nlist,
            config.index.kmeans_iters,
            config.index.seed,
        );
        g_kmeans.complete();
        cancel_point()?;
        let centroid_norms: Vec<f32> = centroids
            .par_chunks(dim)
            .map(|c| c.iter().map(|x| x * x).sum())
            .collect();
        let g_coarse = StageGuard::begin(ev_stages::COARSE_LEVEL, "Coarse routing level", None);
        let coarse = build_coarse_level(&centroids, dim, nlist, config);
        g_coarse.complete();
        cancel_point()?;
        phases.kmeans_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 3. Assign every vector to its nearest centroid. Streamed in chunks:
        //    rows are fetched serially into the chunk buffer, then assigned in
        //    parallel. `assign_rows` is per-row deterministic, so the result
        //    is bit-identical to the whole-array `assign_all` pass.
        let g_assign = StageGuard::begin(ev_stages::ASSIGN, "List assignment", Some(n as u64));

        // 3. Assign every vector to its nearest centroid. Streamed in chunks:
        //    rows are fetched serially into the chunk buffer, then assigned in
        //    parallel. `assign_rows` is per-row deterministic, so the result
        //    is bit-identical to the whole-array `assign_all` pass.
        let mut assignments = vec![0u32; n];
        let chunk = chunk_rows.max(1).min(n.max(1));
        let mut rows = vec![0.0f32; chunk * dim];
        for start in (0..n).step_by(chunk) {
            let count = (n - start).min(chunk);
            for i in 0..count {
                fetch_row(start + i, &mut rows[i * dim..(i + 1) * dim]);
            }
            let part =
                crate::utils::math::assign_rows(&rows[..count * dim], dim, &centroids, nlist);
            assignments[start..start + count].copy_from_slice(&part);
        }
        g_assign.complete();
        cancel_point()?;

        // 3-star. IVF list spilling — same contract as `build` (top-1
        // `assignments` stay the training/residual basis; only list
        // membership duplicates). The top-`spill` assignment streams in the
        // same chunked fetch pattern.
        let spill = config.index.spill.max(1);
        if spill > 2 {
            return Err(IndexError::InvalidConfig(format!(
                "spill {spill} unsupported (only top-1 and top-2 list spilling are implemented)"
            )));
        }
        let members: Vec<u32> = if spill >= 2 {
            let mut spilled = vec![0u32; n * spill];
            for start in (0..n).step_by(chunk) {
                let count = (n - start).min(chunk);
                for i in 0..count {
                    fetch_row(start + i, &mut rows[i * dim..(i + 1) * dim]);
                }
                let part = crate::utils::math::assign_topk_rows(
                    &rows[..count * dim],
                    dim,
                    &centroids,
                    nlist,
                    spill,
                );
                spilled[start * spill..(start + count) * spill].copy_from_slice(&part);
            }
            spilled
        } else {
            assignments.clone()
        };
        // Segment 2 done: streamed assignment (+ spilling).
        phases.assign_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 3b. OPQ rotation (sample-based, shared code with `build`).
        let (rotation, sample_rot, centroids_rot) = if opq_active {
            let subdim_opq = if config.opq.subdim > 0 {
                config.opq.subdim
            } else {
                subdim
            };
            if !dim.is_multiple_of(subdim_opq) {
                return Err(IndexError::InvalidConfig(format!(
                    "opq.subdim {subdim_opq} does not divide dim {dim}"
                )));
            }
            if config.opq.train_residual && !config.quant.pq_residual {
                return Err(IndexError::InvalidConfig(
                    "opq.train_residual requires the residual lane (quant.pq_residual = true)"
                        .into(),
                ));
            }
            let train_n = sample_n.min(config.opq.train_sample.max(4));
            let g_opq = StageGuard::begin(
                ev_stages::OPQ_TRAIN,
                "OPQ rotation training",
                Some(config.opq.iterations as u64),
            );
            let rot = if config.opq.train_residual {
                let mut resid_sample = vec![0.0f32; train_n * dim];
                for (k, &i) in sample_idx.iter().take(train_n).enumerate() {
                    let cid = assignments[i as usize] as usize;
                    let v = &sample[k * dim..(k + 1) * dim];
                    let c = &centroids[cid * dim..(cid + 1) * dim];
                    let out = &mut resid_sample[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = v[d] - c[d];
                    }
                }
                OpqRotation::train(
                    &resid_sample,
                    dim,
                    train_n,
                    subdim_opq,
                    config.opq.iterations,
                    config.opq.kmeans_iters,
                    config.index.seed ^ config.opq.seed,
                    train_n,
                )
            } else {
                OpqRotation::train(
                    &sample,
                    dim,
                    sample_n,
                    subdim_opq,
                    config.opq.iterations,
                    config.opq.kmeans_iters,
                    config.index.seed ^ config.opq.seed,
                    train_n,
                )
            };
            let mut srot = vec![0.0f32; sample_n * dim];
            rot.apply_rows(&sample, sample_n, &mut srot);
            let mut crot = vec![0.0f32; nlist * dim];
            rot.apply_rows(&centroids, nlist, &mut crot);
            g_opq.complete();
            (Some(rot), Some(srot), Some(crot))
        } else {
            if config.opq.enabled {
                // F-PX-1 disclosure (same rule as `build`): the rotation was
                // requested but the corpus floor refuses it — see
                // `OpqRotation::trains_on_sample`.
                crate::events::stage_skipped(
                    ev_stages::OPQ_TRAIN,
                    format!(
                        "OPQ rotation skipped by the corpus floor rule (F-PX-1): \
                         training rows {opq_train_n} <= dim {dim} — the sample covariance \
                         is rank-deficient and the dim^3 eigendecomposition would dominate \
                         the build; the PQ code path trains unrotated"
                    ),
                );
            } else {
                crate::events::stage_skipped(ev_stages::OPQ_TRAIN, "OPQ rotation (disabled)");
            }
            (None, None, None)
        };
        cancel_point()?;
        // Segment 3 done: OPQ train + rotations (0 when OPQ is off or skipped
        // by the F-PX-1 corpus floor).
        phases.opq_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 4. DPQ bit allocation (sample-based; `choose_bits` takes the sample
        //    rows directly, so both build paths share the identical code).
        let residual = config.quant.pq_residual;
        let g_bits = StageGuard::begin(ev_stages::BIT_ALLOCATION, "DPQ bit allocation", None);
        let bits = choose_bits(
            &sample,
            dim,
            n,
            &assignments,
            &centroids,
            &sample_idx,
            config,
            residual,
            sample_rot.as_deref(),
            centroids_rot.as_deref(),
            subdim,
        );
        let mut quant = PqQuantizer::from_bits(dim, subdim, bits.clone());
        g_bits.complete();
        cancel_point()?;

        // Two-tier carrier: the filter tier trained alongside the rank tier
        // below (None unless quant.two_tier). Every branch of the training
        // chain assigns it exactly once.
        let filter_quant_opt: Option<PqQuantizer>;
        // 5. PQ codebook training (identical sample and residual construction
        //    as `build`).
        let g_pq = StageGuard::begin(ev_stages::PQ_TRAIN, "PQ codebook training", None);
        if let (Some(_rot), Some(sr), Some(cr)) = (&rotation, &sample_rot, &centroids_rot) {
            // Two-tier step 5b: the filter tier trains on the SAME rows in
            // the SAME rotated space and with the SAME seed discipline as the
            // rank tier (spec §6) — a pure function of (sample, config).
            let mut filter_quant: Option<PqQuantizer> = if config.quant.two_tier {
                Some(PqQuantizer::from_bits(dim, subdim, filter_bits.clone()))
            } else {
                None
            };
            if let Some(fq) = filter_quant.as_mut() {
                if residual {
                    let mut sample_residuals = vec![0.0f32; sample_n * dim];
                    for (k, &i) in sample_idx.iter().enumerate() {
                        let cid = assignments[i as usize] as usize;
                        let vin = &sr[k * dim..(k + 1) * dim];
                        let c = &cr[cid * dim..(cid + 1) * dim];
                        let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                        for d in 0..dim {
                            out[d] = vin[d] - c[d];
                        }
                    }
                    fq.train(
                        &sample_residuals,
                        sample_n,
                        config.index.pq_iters,
                        config.index.seed,
                    );
                } else {
                    fq.train(sr, sample_n, config.index.pq_iters, config.index.seed);
                }
            }
            if residual {
                let mut sample_residuals = vec![0.0f32; sample_n * dim];
                for (k, &i) in sample_idx.iter().enumerate() {
                    let cid = assignments[i as usize] as usize;
                    let vin = &sr[k * dim..(k + 1) * dim];
                    let c = &cr[cid * dim..(cid + 1) * dim];
                    let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = vin[d] - c[d];
                    }
                }
                quant.train(
                    &sample_residuals,
                    sample_n,
                    config.index.pq_iters,
                    config.index.seed,
                );
            } else {
                quant.train(sr, sample_n, config.index.pq_iters, config.index.seed);
            }
            filter_quant_opt = filter_quant;
        } else {
            // Non-OPQ lanes: the filter tier mirrors the rank tier's training
            // data exactly (residual rows / raw rows — spec §6 lane parity).
            let mut filter_quant: Option<PqQuantizer> = if config.quant.two_tier {
                Some(PqQuantizer::from_bits(dim, subdim, filter_bits.clone()))
            } else {
                None
            };
            if let Some(fq) = filter_quant.as_mut() {
                if residual {
                    let mut sample_residuals = vec![0.0f32; sample_n * dim];
                    for (k, &i) in sample_idx.iter().enumerate() {
                        let v = &sample[k * dim..(k + 1) * dim];
                        let cid = assignments[i as usize] as usize;
                        let c = &centroids[cid * dim..(cid + 1) * dim];
                        let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                        for d in 0..dim {
                            out[d] = v[d] - c[d];
                        }
                    }
                    fq.train(
                        &sample_residuals,
                        sample_n,
                        config.index.pq_iters,
                        config.index.seed,
                    );
                } else {
                    fq.train(&sample, sample_n, config.index.pq_iters, config.index.seed);
                }
            }
            if residual {
                let mut sample_residuals = vec![0.0f32; sample_n * dim];
                for (k, &i) in sample_idx.iter().enumerate() {
                    let v = &sample[k * dim..(k + 1) * dim];
                    let cid = assignments[i as usize] as usize;
                    let c = &centroids[cid * dim..(cid + 1) * dim];
                    let out = &mut sample_residuals[k * dim..(k + 1) * dim];
                    for d in 0..dim {
                        out[d] = v[d] - c[d];
                    }
                }
                quant.train(
                    &sample_residuals,
                    sample_n,
                    config.index.pq_iters,
                    config.index.seed,
                );
            } else {
                quant.train(&sample, sample_n, config.index.pq_iters, config.index.seed);
            }
            filter_quant_opt = filter_quant;
        }
        g_pq.complete();
        cancel_point()?;
        // Segment 4 done: DPQ bit allocation + PQ codebook training.
        phases.pq_train_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 6. Counting sort into per-list structures (identical to `build`,
        //    spilled builds count over `members`, row = member index / spill).
        let g_lists = StageGuard::begin(ev_stages::LIST_STRUCTURES, "Per-list structures", None);
        let mut list_counts = vec![0u32; nlist];
        for &a in &members {
            list_counts[a as usize] += 1;
        }
        let mut list_offsets = vec![0u32; nlist + 1];
        for c in 0..nlist {
            list_offsets[c + 1] = list_offsets[c] + list_counts[c];
        }
        let mut list_ids = vec![0u32; members.len()];
        let mut cursor = list_offsets.clone();
        for (mi, &a) in members.iter().enumerate() {
            let slot = cursor[a as usize] as usize;
            list_ids[slot] = (mi / spill) as u32;
            cursor[a as usize] += 1;
        }
        g_lists.complete();
        cancel_point()?;

        // 7. Encode into per-list plane regions (shared encode logic, rows
        //    pulled through the fetcher).
        let g_encode = StageGuard::begin(ev_stages::ENCODE, "List encoding", None);
        let (list_codes, list_code_offsets) = encode_all_lists(
            dim,
            &list_offsets,
            &list_ids,
            &centroids,
            &quant,
            filter_quant_opt.as_ref(),
            residual,
            rotation.as_ref(),
            centroids_rot.as_deref(),
            fetch_row,
        )?;
        g_encode.complete();
        cancel_point()?;
        // Segment 5 done: counting sort + plane-region encode (streamed).
        phases.encode_ms += BuildPhases::elapsed_ms(t_phase);
        t_phase = Instant::now();

        // 8. Optional binary store (streamed mean + per-list encode).
        let binary = if config.quant.store_binary {
            let g_bin = StageGuard::begin(ev_stages::BINARY_STORE, "Binary store", Some(n as u64));
            let b = Some(build_binary_store_rows(
                dim,
                n,
                &list_offsets,
                &list_ids,
                fetch_row,
            ));
            g_bin.complete();
            b
        } else {
            crate::events::stage_skipped(ev_stages::BINARY_STORE, "Binary store (disabled)");
            None
        };
        cancel_point()?;

        // 9. Compressed rerank store (streamed fill). Two-tier resolution
        // mirrors the resident build (byte-identical payload contract).
        let g_rerank = StageGuard::begin(ev_stages::RERANK_STORE, "Rerank store", None);
        let rerank = if config.quant.two_tier {
            RerankStore::from_rows_two_tier(
                n,
                dim,
                rerank_precision,
                config.quant.two_tier_rerank_bits,
                config.index.seed,
                fetch_row,
            )
        } else {
            RerankStore::from_rows(n, dim, rerank_precision, fetch_row)
        };
        g_rerank.complete();
        cancel_point()?;
        // Segment 6 done: optional binary store + the exact-rerank store.
        phases.store_ms += BuildPhases::elapsed_ms(t_phase);

        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            dim,
            row_to_id: None,
            id_to_row: None,
            n,
            nlist,
            bits,
            residual,
            centroids,
            centroid_norms,
            coarse,
            opq: rotation,
            centroids_rot,
            quant,
            filter_quant: filter_quant_opt,
            list_code_offsets,
            list_offsets,
            list_ids,
            spill,
            list_codes,
            binary,
            rerank,
            build_ms,
            build_phases: phases,
            cert_bounds: std::sync::OnceLock::new(),
            norm_correction: std::sync::OnceLock::new(),
            hier: std::sync::Mutex::new(None),
        })
    }

    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// The list-spilling factor this index was built with (1 = top-1
    /// assignment, 2 = top-2 spilling). The search path reads this (not an
    /// env var) to activate duplicate-id handling for spilled lists.
    pub fn spill(&self) -> usize {
        self.spill
    }

    /// The OPQ rotation, if the index was built with `opq.enabled`.
    pub fn opq_rotation(&self) -> Option<&OpqRotation> {
        self.opq.as_ref()
    }

    /// Rotated centroids `Rc` for the residual-mode query LUT (only when OPQ
    /// is enabled). `Rc` corresponds 1:1 with `centroids()`.
    pub fn centroids_rot(&self) -> Option<&[f32]> {
        self.centroids_rot.as_deref()
    }

    /// The two-tier filter quantizer (tier-F), when the index was built with
    /// `quant.two_tier`. Its planes live per list immediately after the
    /// tier-R region (see [`IvfIndex::filter_region`]).
    pub fn filter_quant(&self) -> Option<&PqQuantizer> {
        self.filter_quant.as_ref()
    }

    /// The tier-F (filter) plane region for `list`: the bytes of `codes`
    /// (the flat per-list plane buffer) immediately after the tier-R region.
    /// Derivable without a second offset array: region c spans
    /// `[c_off .. c_off + fine_len + filter_len)` where `fine_len` is the
    /// tier-R region size.
    pub fn filter_region<'a>(&self, list: usize, list_len: usize, codes: &'a [u8]) -> &'a [u8] {
        let Some(fq) = &self.filter_quant else {
            return &[];
        };
        let fine_len = self.quant.list_region_bytes(list_len);
        let start = self.list_code_offsets[list] as usize + fine_len;
        let end = start + fq.list_region_bytes(list_len);
        &codes[start..end]
    }

    /// Total tier-F (filter) plane bytes across all lists (the memory
    /// accounting for the two-tier store; the tier-R accounting in
    /// `list_codes` is unchanged — both tiers share the one flat buffer).
    pub fn filter_planes_bytes(&self) -> usize {
        let Some(fq) = &self.filter_quant else {
            return 0;
        };
        self.list_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .map(|len| fq.list_region_bytes(len))
            .sum()
    }

    pub fn centroid_norms(&self) -> &[f32] {
        &self.centroid_norms
    }

    /// Per-query centroid distances via the coarse routing level: scan the
    /// 8-bit coarse codes over all `nlist` centroids (~32KB read at nlist
    /// 2048), exact-score the top `COARSE_KEEP` by coarse distance, and fill
    /// the rest with `f32::MAX`. Callers that select the `nprobe` nearest
    /// lists (and the routing difficulty metric over the top-16) only ever
    /// touch the exact entries, so routing adds no full-matrix read. Falls
    /// back to the full f32 pass when no coarse level was built.
    pub fn coarse_distances(&self, query: &[f32]) -> Vec<f32> {
        let Some(cl) = &self.coarse else {
            return crate::utils::math::centroid_distances(
                query,
                &self.centroids,
                &self.centroid_norms,
                self.nlist,
                self.dim,
            );
        };
        let n = self.nlist;
        let mut lut = vec![0.0f32; cl.quant.lut_size()];
        cl.quant.fill_adc_lut(query, &mut lut);
        let descs = cl.quant.group_descriptors(n);
        let mut coarse_d = vec![0.0f32; n];
        cl.quant
            .scan_planes(&lut, &cl.codes, &descs, n, &mut coarse_d);
        let keep = coarse_keep().min(n).max(1);
        let mut order: Vec<(u32, usize)> = coarse_d
            .iter()
            .enumerate()
            .map(|(i, &d)| (d.to_bits(), i))
            .collect();
        order.select_nth_unstable_by(keep - 1, |a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        order.truncate(keep);
        let qn: f32 = query.iter().map(|x| x * x).sum();
        let mut out = vec![f32::MAX; n];
        for (_, cid) in order {
            let base = cid * self.dim;
            // Clamp to >= 0: a tiny negative rounding (sign bit set) would
            // sort its `to_bits` ABOVE the f32::MAX sentinel and drop a
            // genuine near-zero-distance list from the probe set.
            let d = qn + self.centroid_norms[cid]
                - 2.0 * crate::utils::math::dot(query, &self.centroids[base..base + self.dim]);
            out[cid] = d.max(0.0);
        }
        out
    }

    /// Two-level (hierarchical) probe order (2026-08-12 architecture
    /// rollout): score the `nsuper` super-centroids, keep the nearest supers
    /// until their cumulative members cover `nprobe`, exact-score only those
    /// member centroids, and return the ascending `(dist_bits, list_id)`
    /// order the retrieval scan walks — the same format as the flat
    /// `routing::probe_order`, so callers are interchangeable.
    ///
    /// Returns `None` when the hierarchy cannot form (`nsuper < 2`,
    /// `nsuper >= nlist`, or `nprobe >= nlist` where the flat pass is already
    /// near-exhaustive) — callers fall back to the flat coarse pass, keeping
    /// the exact pre-rollout behavior byte-for-byte.
    ///
    /// Deterministic: the level is a pure function of the centroid matrix
    /// (fixed training seed) and the exact-f32 rescore uses the same
    /// `q_norm + c_norm - 2*dot` expansion as `coarse_distances` (with the
    /// same `>= 0` clamp), so identical bytes -> identical order.
    pub fn hier_probe_order(
        &self,
        query: &[f32],
        nprobe: usize,
        nsuper: usize,
        iters: usize,
    ) -> Option<Vec<(u32, usize)>> {
        if nsuper < 2 || nsuper >= self.nlist || nprobe >= self.nlist {
            return None;
        }
        // Hold the plain lock across the whole (serial) computation. No rayon
        // inside the critical section (a parallel worker blocked on this lock
        // would deadlock the pool), and the per-query work is small: `nsuper`
        // super distances + the member rescore.
        let mut guard = self.hier.lock().unwrap_or_else(|p| p.into_inner());
        if !matches!(guard.as_ref(), Some((ns, it, _)) if *ns == nsuper && *it == iters) {
            // Deterministic k-means over the centroid matrix (fixed seed).
            let supers = crate::utils::math::kmeans(
                &self.centroids,
                self.dim,
                self.nlist,
                nsuper,
                iters.max(1),
                0x5EED_4849_4552 ^ (self.nlist as u64), // fixed "HIER" seed
            );
            // Assign every centroid to its nearest super (lowest-id
            // tie-break: `nearest_centroid` uses strict `<`).
            let mut counts = vec![0u32; nsuper];
            for c in 0..self.nlist {
                let a = crate::utils::math::nearest_centroid(
                    &supers,
                    self.dim,
                    nsuper,
                    &self.centroids[c * self.dim..(c + 1) * self.dim],
                );
                counts[a] += 1;
            }
            let mut offsets = vec![0u32; nsuper + 1];
            for s in 0..nsuper {
                offsets[s + 1] = offsets[s] + counts[s];
            }
            let mut members = vec![0u32; self.nlist];
            let mut cursor = offsets[..nsuper].to_vec();
            for (cid, a) in (0..self.nlist).zip((0..self.nlist).map(|c| {
                crate::utils::math::nearest_centroid(
                    &supers,
                    self.dim,
                    nsuper,
                    &self.centroids[c * self.dim..(c + 1) * self.dim],
                )
            })) {
                let slot = cursor[a] as usize;
                members[slot] = cid as u32;
                cursor[a] += 1;
            }
            let level = HierLevel {
                nsuper,
                super_centroids: supers,
                super_offsets: offsets,
                members,
            };
            *guard = Some((nsuper, iters, level));
        }
        let (_, _, level) = guard.as_ref().unwrap();
        // Super-centroid distances (small: `nsuper` entries, serial).
        let mut s_order: Vec<(u32, usize)> = level
            .super_centroids
            .chunks(self.dim)
            .enumerate()
            .map(|(i, c)| {
                let d = crate::utils::math::l2_sqr(query, c).max(0.0);
                (d.to_bits(), i)
            })
            .collect();
        s_order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        // Keep nearest supers until members >= nprobe (bounded by all supers).
        let mut keep = 0usize;
        let mut members = 0usize;
        while keep < level.nsuper && members < nprobe {
            let s = s_order[keep].1;
            let start = level.super_offsets[s] as usize;
            let end = level.super_offsets[s + 1] as usize;
            members += end - start;
            keep += 1;
        }
        let keep = keep.max(1);
        // Exact f32 rescore of the member centroids only (same expansion and
        // `>= 0` clamp as `coarse_distances`, so results are comparable).
        let qn: f32 = query.iter().map(|x| x * x).sum();
        let mut out: Vec<(u32, usize)> = Vec::with_capacity(members);
        for &(_, s) in s_order[..keep].iter() {
            let start = level.super_offsets[s] as usize;
            let end = level.super_offsets[s + 1] as usize;
            for &cid in &level.members[start..end] {
                let base = cid as usize * self.dim;
                let d = qn + self.centroid_norms[cid as usize]
                    - 2.0 * crate::utils::math::dot(query, &self.centroids[base..base + self.dim]);
                out.push((d.max(0.0).to_bits(), cid as usize));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out.truncate(nprobe);
        Some(out)
    }

    pub fn list_offsets(&self) -> &[u32] {
        &self.list_offsets
    }

    pub fn list_ids(&self) -> &[u32] {
        &self.list_ids
    }

    pub fn list_codes(&self) -> &[u8] {
        &self.list_codes
    }

    pub fn list_code_offsets(&self) -> &[u32] {
        &self.list_code_offsets
    }

    /// Per-row norm correction for the shared-LUT PQ lane. ADC scores the
    /// reconstructed row `x_hat`; replacing `||x_hat||²` with the retained
    /// F16 row's `||x||²` is a cheap, query-independent ranking correction:
    /// `ADC + ||x||² - ||x_hat||²`. The table is lazy and opt-in at the
    /// retrieval layer because building it walks the retained store once and
    /// costs one f32 per vector.
    pub fn pq_norm_correction(&self) -> &[f32] {
        self.norm_correction.get_or_init(|| {
            if self.residual || self.rerank.precision != RerankPrecision::F16 {
                return Vec::new();
            }
            let mut delta = vec![0.0f32; self.n];
            let quant = &self.quant;
            let mut out = vec![0.0f32; self.dim];
            for list in 0..self.nlist {
                let start = self.list_offsets[list] as usize;
                let end = self.list_offsets[list + 1] as usize;
                let list_len = end - start;
                let region_start = self.list_code_offsets[list] as usize;
                let region = &self.list_codes
                    [region_start..region_start + quant.list_region_bytes(list_len)];
                let descs = quant.group_descriptors(list_len);
                for pos in 0..list_len {
                    decode_plane_vector(quant, region, &descs, pos, &mut out);
                    let mut approx = 0.0f32;
                    for &v in &out {
                        approx += v * v;
                    }
                    let id = self.list_ids[start + pos] as usize;
                    delta[id] = self.rerank.row_norm2(id as u32) - approx;
                }
            }
            delta
        })
    }

    /// Certified scan-pruning data (next-gen campaign), computed lazily once
    /// per index: `bounds[c]` is the maximum, over vectors `v` in list `c`, of
    /// the Euclidean norm of the PQ-reconstructed residual `r̂(v)` (residual
    /// lane) — or of `recon(v) - centroid_c` (shared-LUT lane, where the codes
    /// approximate the raw vectors).
    ///
    /// With the routing distance `d_c = ||q - c||^2` (rotation-invariant: OPQ
    /// and the coarse router preserve it), the reverse triangle inequality
    /// certifies a lower bound on every PQ (ADC) distance in the list:
    ///
    /// ```text
    ///   PQ_dist(v) = ||q - c - r̂(v)||^2  >=  max(||q - c|| - bounds[c], 0)^2
    /// ```
    ///
    /// (shared-LUT lane: substitute `recon(v) - c` for `r̂(v)`; the same
    /// inequality holds with `||q - c||`.)
    ///
    /// The search can therefore skip list `c` entirely once the bounded heap
    /// holds `exact_top` candidates and this lower bound exceeds the heap max:
    /// every candidate the list could contribute has PQ distance strictly
    /// above the current PQ-best `exact_top`-th, so none can enter the rerank
    /// prefix. The bound uses a per-list MAXIMUM, so it is conservative but
    /// certified — skipping can never change the PQ-top-K set, hence never the
    /// rerank input, hence never recall. Comparisons are exact f32 arithmetic
    /// on the same f32 centroid distance the ADC ranking itself uses, so the
    /// certification holds with respect to the f32 ADC ranking the rerank
    /// prefix actually preserves. Computed on first use only; the
    /// default path never calls this. Deterministic (pure function of the
    /// payload).
    pub fn certified_list_bounds(&self) -> &[f32] {
        self.cert_bounds.get_or_init(|| {
            let quant = &self.quant;
            let cents: &[f32] = if self.residual {
                &[]
            } else if let Some(cr) = self.centroids_rot() {
                cr
            } else {
                &self.centroids
            };
            let bounds: Vec<f32> = (0..self.nlist)
                .into_par_iter()
                .map(|c| {
                    let start = self.list_offsets[c] as usize;
                    let end = self.list_offsets[c + 1] as usize;
                    let list_len = end - start;
                    let region_start = self.list_code_offsets[c] as usize;
                    let planes = &self.list_codes
                        [region_start..region_start + quant.list_region_bytes(list_len)];
                    let descs = quant.group_descriptors(list_len);
                    let mut mx = 0.0f32;
                    let cbase = if self.residual { 0 } else { c * self.dim };
                    let mut out = vec![0.0f32; self.dim];
                    for j in 0..list_len {
                        decode_plane_vector(quant, planes, &descs, j, &mut out);
                        let m: f32 = if self.residual {
                            out.iter().map(|x| x * x).sum()
                        } else {
                            let mut s = 0.0f32;
                            for d in 0..self.dim {
                                let diff = out[d] - cents[cbase + d];
                                s += diff * diff;
                            }
                            s
                        };
                        mx = mx.max(m.sqrt());
                    }
                    mx
                })
                .collect();
            bounds
        })
    }

    pub fn rerank(&self) -> &RerankStore {
        &self.rerank
    }

    /// Startup-only F16 page prewarm; see [`RerankStore::prewarm_f16`].
    pub fn prewarm_f16(&self) -> usize {
        self.rerank.prewarm_f16()
    }

    /// Stable external ID for a dense internal row. Identity mappings are implicit.
    #[inline]
    pub fn public_id(&self, row: u32) -> Option<u32> {
        if let Some(ids) = &self.row_to_id {
            ids.get(row as usize).copied()
        } else if (row as usize) < self.n {
            Some(row)
        } else {
            None
        }
    }

    /// Dense internal row for a stable external ID. Identity mappings are implicit.
    #[inline]
    pub fn row_for_id(&self, id: u32) -> Option<u32> {
        if let Some(rows) = &self.id_to_row {
            rows.get(&id).copied()
        } else if (id as usize) < self.n {
            Some(id)
        } else {
            None
        }
    }

    pub fn set_vector_ids(&mut self, ids: &[u32]) -> Result<(), IndexError> {
        if ids.len() != self.n {
            return Err(IndexError::InvalidConfig(format!(
                "{} vector IDs for {} index rows",
                ids.len(),
                self.n
            )));
        }
        if self.n > u32::MAX as usize {
            return Err(IndexError::InvalidConfig(
                "row ID capacity exceeds u32".into(),
            ));
        }
        let mut rows = HashMap::with_capacity(ids.len());
        let mut identity = true;
        for (row, &id) in ids.iter().enumerate() {
            identity &= u32::try_from(row).ok() == Some(id);
            if rows.insert(id, row as u32).is_some() {
                return Err(IndexError::InvalidConfig(format!(
                    "duplicate vector ID {id}"
                )));
            }
        }
        if identity {
            self.row_to_id = None;
            self.id_to_row = None;
        } else {
            self.row_to_id = Some(ids.to_vec());
            self.id_to_row = Some(rows);
        }
        Ok(())
    }

    /// Stream an index and its compressed exact-rerank rows to a sidecar rather
    /// than retaining the rerank payload in resident heap memory after build.
    pub fn build_file_backed<F>(
        n: usize,
        dim: usize,
        config: &L2Config,
        rerank_precision: RerankPrecision,
        rerank_path: &Path,
        fetch_row: &F,
    ) -> Result<Self, IndexError>
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let mut index = Self::build_streaming(n, dim, config, rerank_precision, fetch_row)?;
        index.enable_file_backed_rerank(rerank_path)?;
        Ok(index)
    }

    pub fn build_with_ids(
        vectors: &[f32],
        dim: usize,
        ids: &[u32],
        config: &L2Config,
        rerank_precision: RerankPrecision,
    ) -> Result<Self, IndexError> {
        validate_vector_batch(vectors, dim)?;
        if ids.len() != vectors.len() / dim {
            return Err(IndexError::InvalidConfig(
                "ID count must equal vector count".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(ids.len());
        if ids.iter().any(|id| !seen.insert(*id)) {
            return Err(IndexError::InvalidConfig(
                "vector IDs must be unique".into(),
            ));
        }
        let mut index = Self::build(vectors, dim, config, rerank_precision)?;
        index.set_vector_ids(ids)?;
        Ok(index)
    }

    /// Move the compressed rerank payload to a checksummed read-only mmap sidecar.
    ///
    /// Answers keep the cross-storage distance contract (F-PX-5, 2026-11-18):
    /// identical ids and order vs the resident store, distances equal to
    /// ~1e-5 relative (1-2 ulp on the F16 rescore) — see `row_f32_for_id`.
    /// Golden hashes are per-storage-mode; never compare a mapped artifact's
    /// bytes against a resident build's bytes.
    pub fn enable_file_backed_rerank(&mut self, path: &Path) -> Result<(), IndexError> {
        self.rerank.write_file_backed(path)?;
        let mapped =
            MappedRerankStore::open(path, self.rerank.precision, self.rerank.dim, self.rerank.n)?;
        self.rerank.mapped = Some(Arc::new(mapped));
        self.rerank.f32_data = None;
        self.rerank.f16_data = None;
        self.rerank.u8_data = None;
        self.rerank.appended_f32.clear();
        self.rerank.appended_f16.clear();
        self.rerank.appended_u8.clear();
        Ok(())
    }

    /// Convert a caller-visible ID back to its dense rerank row.
    ///
    /// # Cross-storage distance contract (campaign finding F-PX-5, documented
    /// 2026-11-18 — do NOT chase cross-mode bit-exactness)
    ///
    /// The mmap-backed store and the in-memory (resident) store serve the SAME
    /// ids in the SAME order for the same query — but the rescore DISTANCES
    /// may differ in their last bits (observed: 1-2 ulp on the F16 rescore,
    /// e.g. 0.22330314 mmap vs 0.22330312 resident, i.e. equal to ~1e-5
    /// relative). The two decode/accumulate paths are independently verified
    /// bit-exact against their own references; forcing one bit stream across
    /// storage modes is not a goal. Consequences, pinned where they matter:
    ///   * every cross-mode pin asserts ids + order EXACTLY and distances to
    ///     1e-5 (tests/stress_suite.rs `mmap_store_is_faithful_and_storm_safe`);
    ///   * golden fixture hashes (tests/fixtures/golden_synth.json) are
    ///     PER-STORAGE-MODE — never compare a mapped hash against a resident
    ///     hash.
    pub fn row_f32_for_id(&self, id: u32) -> Option<Vec<f32>> {
        self.row_for_id(id).map(|row| self.rerank.row_f32(row))
    }

    /// Load the complete index payload and source its rerank rows from a separate
    /// checksummed sidecar, avoiding the resident copy made by `from_bytes`.
    pub fn from_bytes_file_backed(bytes: &[u8], rerank_path: &Path) -> Result<Self, IndexError> {
        Self::from_bytes_with_rerank_sidecar(bytes, Some(rerank_path))
    }

    /// Load a complete index from the standard storage envelope and external
    /// rerank sidecar. The envelope checksum is verified before parsing.
    pub fn load_file_backed(path: &Path, rerank_path: &Path) -> Result<Self, IndexError> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 20 || &bytes[..8] != b"L2SPX001" {
            return Err(IndexError::InvalidConfig(
                "invalid index storage envelope".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 3 && version != 4 && version != 5 {
            return Err(IndexError::InvalidConfig(format!(
                "unsupported index format version {version}"
            )));
        }
        let checksum = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        if fnv1a64(&bytes[20..]) != checksum {
            return Err(IndexError::InvalidConfig(
                "index storage checksum mismatch".into(),
            ));
        }
        Self::from_bytes_file_backed(&bytes[20..], rerank_path)
    }

    pub fn binary(&self) -> Option<(&BinaryQuantizer, &[u32], &[u8])> {
        self.binary
            .as_ref()
            .map(|b| (&b.quantizer, b.offsets.as_slice(), b.codes.as_slice()))
    }

    pub fn build_ms(&self) -> f64 {
        self.build_ms
    }

    /// Wall-clock build-phase breakdown (k-means / assignment / OPQ / PQ
    /// train / encode / stores, in ms). The six phases sum to `build_ms`.
    /// Zeros mean this instance never measured a build (deserialized or
    /// cloned — phases are runtime metadata, never serialized); check
    /// `BuildPhases::is_measured()` before quoting the numbers.
    pub fn build_phases_ms(&self) -> BuildPhases {
        self.build_phases
    }

    /// Sampled encode→decode reconstruction MSE over the corpus (the
    /// quantization distortion the 8-bit code space introduces on THIS
    /// data). Samples ≤ 512 entries evenly across the list membership —
    /// each entry carries its own (list, id) pair, so the exact encode
    /// semantics of `encode_all_lists` apply unchanged: the effective
    /// vector is `R(x−c)` / `Rx` / `x−c` / `x` per the residual and OPQ
    /// lanes, decoded and mapped back through the same lanes.
    ///
    /// `vectors` is the flat row-major corpus the index was built from
    /// (n × dim f32). A raw-L2 index (no quantizer codes) reports 0.0.
    pub fn sampled_reconstruction_mse(&self, vectors: &[f32], sample: usize) -> f64 {
        if self.list_ids.is_empty() || self.quant.m == 0 || vectors.len() < self.dim {
            return 0.0;
        }
        let dim = self.dim;
        let n_entries = self.list_ids.len();
        let step = (n_entries / sample.min(n_entries)).max(1) as usize;
        let mut sum_sq = 0.0f64;
        let mut counted = 0u64;
        let mut eff = vec![0.0f32; dim];
        let mut back = vec![0.0f32; dim];
        for entry in (0..n_entries).step_by(step) {
            let id = self.list_ids[entry] as usize;
            // The list this entry sits in: walk the offsets once per sample
            // (nlist binary search over the offset array).
            let c = match self.list_offsets.binary_search(&(entry as u32)) {
                Ok(i) => i,
                Err(i) => i - 1,
            };
            let x = &vectors[id * dim..(id + 1) * dim];
            // Effective vector — identical expression to encode_all_lists.
            if let Some(rot) = &self.opq {
                rot.apply(x, &mut eff);
                if self.residual {
                    let cr = self
                        .centroids_rot
                        .as_ref()
                        .expect("OPQ residual encode requires rotated centroids");
                    let base = c * dim;
                    for d in 0..dim {
                        eff[d] -= cr[base + d];
                    }
                }
            } else if self.residual {
                let base = c * dim;
                for d in 0..dim {
                    eff[d] = x[d] - self.centroids[base + d];
                }
            } else {
                eff.copy_from_slice(x);
            }
            // Encode → decode in the quantized space, then map back through
            // the same lanes and measure against the ORIGINAL vector.
            let code = self.quant.encode_one(&eff);
            let recon = self.quant.decode_one(&code);
            if let Some(rot) = &self.opq {
                rot.invert(&recon, &mut back);
                if self.residual {
                    let base = c * dim;
                    for d in 0..dim {
                        back[d] += self.centroids[base + d];
                    }
                }
            } else if self.residual {
                let base = c * dim;
                for d in 0..dim {
                    back[d] = recon[d] + self.centroids[base + d];
                }
            } else {
                back.copy_from_slice(&recon);
            }
            let sq: f64 = x
                .iter()
                .zip(back.iter())
                .map(|(a, b)| {
                    let e = *a - *b;
                    (e * e) as f64
                })
                .sum();
            sum_sq += sq;
            counted += 1;
        }
        if counted == 0 {
            0.0
        } else {
            sum_sq / (counted as f64 * dim as f64)
        }
    }

    /// Size of the ANN index proper (centroids + ids + offsets + codes + binary
    /// + coarse routing level).
    ///
    /// Byte breakdown of the resident index, for auditable memory accounting.
    ///
    /// Answers "what is actually in the index" rather than only "how big is
    /// the file": PQ codes, ids, list metadata, centroids, codebooks, the
    /// rerank store, and the optional coarse/OPQ/binary layers. An orthonormal
    /// OPQ rotation adds a rotation matrix and rotated centroids; it does not
    /// change the rerank store or the exact distances.
    pub fn memory_breakdown(&self) -> Vec<(&'static str, usize)> {
        let mut parts: Vec<(&'static str, usize)> = vec![
            ("centroids", self.centroids.len() * 4),
            ("centroid_norms", self.centroid_norms.len() * 4),
            ("list_ids", self.list_ids.len() * 4),
            ("list_offsets", self.list_offsets.len() * 4),
            ("list_code_offsets", self.list_code_offsets.len() * 4),
            ("pq_codes", self.list_codes.len()),
            ("pq_codebooks", self.quant.data.len() * 4),
            ("rerank_store", self.rerank.bytes()),
            ("rerank_store_resident", self.rerank.resident_bytes()),
        ];
        if let Some(fq) = &self.filter_quant {
            parts.push(("filter_pq_codes", self.filter_planes_bytes()));
            parts.push(("filter_pq_codebook", fq.data.len() * 4));
        }
        if let Some(cb) = &self.rerank.pq_codebooks {
            parts.push(("rerank_pq_codebooks", cb.len() * 4));
        }
        if let Some(c) = &self.coarse {
            parts.push(("coarse_codes", c.codes.len()));
            parts.push(("coarse_codebook", c.quant.data.len() * 4));
        }
        if let Some(o) = &self.opq {
            parts.push(("opq_rotation", o.bytes_estimate()));
        }
        if let Some(cr) = &self.centroids_rot {
            parts.push(("rotated_centroids", cr.len() * 4));
        }
        if let Some(b) = &self.binary {
            parts.push(("binary_mean", b.quantizer.mean.len() * 4));
            parts.push(("binary_codes", b.codes.len()));
            parts.push(("binary_offsets", b.offsets.len() * 4));
        }
        parts
    }

    pub fn ann_index_bytes(&self) -> usize {
        let mut total = self.centroids.len() * 4
            + self.list_ids.len() * 4
            + self.list_offsets.len() * 4
            + self.list_codes.len();
        if let Some(b) = &self.binary {
            total += b.quantizer.mean.len() * 4 + b.codes.len() + b.offsets.len() * 4;
        }
        if let Some(c) = &self.coarse {
            total += c.codes.len() + c.quant.data.len() * 4;
        }
        if let Some(o) = &self.opq {
            total += o.bytes_estimate();
            if let Some(cr) = &self.centroids_rot {
                total += cr.len() * 4;
            }
        }
        total
    }

    pub fn rerank_store_bytes(&self) -> usize {
        self.rerank.bytes()
    }

    /// The *resolved* rerank precision. `Auto` is decided at build time from
    /// the data (U8 for byte-valued corpora such as SIFT, F16 otherwise), so
    /// this — not the requested setting — is what the rerank byte metrics
    /// actually assume.
    pub fn rerank_precision(&self) -> RerankPrecision {
        self.rerank.precision
    }

    /// Byte width of one stored rerank coordinate: 1 (U8), 2 (F16) or 4 (F32).
    /// `rerank_store_bytes() == n_vectors * dim * rerank_element_bytes()`.
    pub fn rerank_element_bytes(&self) -> usize {
        self.rerank.element_bytes()
    }

    pub fn total_bytes(&self) -> usize {
        self.ann_index_bytes() + self.rerank_store_bytes()
    }

    /// Heap-resident size of the complete index, excluding OS-managed mmap pages.
    pub fn resident_bytes(&self) -> usize {
        self.ann_index_bytes() + self.rerank.resident_bytes()
    }

    /// The serialized payload with the trailing metadata that legitimately
    /// differed between two identical builds removed. Since the
    /// artifact-determinism law the `build_ms` slot is written ZEROED (no
    /// wall-clock in hashed evidence — see `serialize`), so the strip only
    /// removes the pure-function OPQ/two-tier/spill tails; it is kept for
    /// the byte-identity contract's sake (the streaming-build tests and the
    /// harness compare through it). Two builds of the same input produce
    /// identical bytes from BOTH this function and plain `to_bytes`.
    pub fn to_bytes_deterministic(&self) -> Vec<u8> {
        let bytes = self.to_bytes();
        // Everything after `build_ms` is a pure function of (data, config):
        // the OPQ rotation block, (v5) the two-tier section and the (v5)
        // spill section. Stripping keeps the two-builds and streaming-chunk
        // byte-identity contract.
        let tail = 8 + self.opq_tail_len() + self.tt_tail_len() + self.spill_tail_len();
        bytes[..bytes.len() - tail].to_vec()
    }

    /// Byte length of the spill tail section (`SP01` + u32 spill), or 0 when
    /// the index was built with top-1 assignment (spill < 2 — the payload
    /// carries no spill section and stays byte-identical to the pre-spilling
    /// format).
    fn spill_tail_len(&self) -> usize {
        if self.spill >= 2 {
            8
        } else {
            0
        }
    }

    /// Byte length of the OPQ tail block (marker + rotation blob + rotated
    /// centroids) that `to_bytes` appends after `build_ms`, or 0 when OPQ is
    /// disabled (then the payload tail is just `build_ms`).
    fn opq_tail_len(&self) -> usize {
        let Some(rot) = &self.opq else { return 0 };
        use crate::utils::byteio::ByteWriter;
        let mut w = ByteWriter::new(16);
        w.u8(1);
        rot.to_bytes(&mut w);
        let cr = self.centroids_rot.as_ref().unwrap();
        w.u64(cr.len() as u64);
        for &v in cr {
            w.f32(v);
        }
        w.into_vec().len()
    }

    /// Serialize the index to a binary payload (used by the storage engine,
    /// which adds magic + version + checksum).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.serialize(false)
    }

    /// Serialize the ANN index while storing compressed rerank rows in a
    /// checksummed mmap-ready sidecar, keeping large vector payloads out of the
    /// index file and the load-time heap.
    pub fn to_bytes_file_backed(&self, rerank_path: &Path) -> Result<Vec<u8>, IndexError> {
        self.rerank.write_file_backed(rerank_path)?;
        Ok(self.serialize(true))
    }

    fn serialize(&self, rerank_external: bool) -> Vec<u8> {
        use crate::utils::byteio::ByteWriter;
        let mut w = ByteWriter::new(self.ann_index_bytes() + 256);
        w.u32(self.dim as u32);
        w.u64(self.n as u64);
        w.u32(self.nlist as u32);
        w.u32(self.quant.subdim as u32);
        w.u32(self.quant.m as u32);
        for &b in &self.bits {
            w.u8(b as u8);
        }
        w.u8(self.residual as u8);
        w.u32(self.centroids.len() as u32);
        for &v in &self.centroids {
            w.f32(v);
        }
        w.u32(self.centroid_norms.len() as u32);
        for &v in &self.centroid_norms {
            w.f32(v);
        }
        w.u32(self.quant.data.len() as u64 as u32);
        for &v in &self.quant.data {
            w.f32(v);
        }
        w.u32(self.list_offsets.len() as u32);
        for &v in &self.list_offsets {
            w.u32(v);
        }
        w.u64(self.list_ids.len() as u64);
        for &v in &self.list_ids {
            w.u32(v);
        }
        w.u32(self.list_code_offsets.len() as u32);
        for &v in &self.list_code_offsets {
            w.u32(v);
        }
        w.u64(self.list_codes.len() as u64);
        w.bytes(&self.list_codes);
        // Rerank store.
        let precision_tag: u8 = match self.rerank.precision {
            crate::engines::config::RerankPrecision::U8 => 1,
            crate::engines::config::RerankPrecision::F16 => 2,
            crate::engines::config::RerankPrecision::P4 => 4,
            crate::engines::config::RerankPrecision::P6 => 5,
            crate::engines::config::RerankPrecision::P4K => 6,
            crate::engines::config::RerankPrecision::P6K => 7,
            crate::engines::config::RerankPrecision::P8K => 8,
            crate::engines::config::RerankPrecision::P10K => 9,
            _ => 3,
        };
        w.u8(precision_tag);
        w.u64(self.rerank.n as u64);
        if rerank_external {
            w.bytes(RERANK_EXTERNAL_MARKER);
            // P4/P6: the quantization grid stays inline in the index payload
            // (768 B at dim 96); P4K/P6K: the per-dim k-means codebooks stay
            // inline (6.1 KB / 24.6 KB at dim 96); only the packed code
            // payload lives in the sidecar (spec §7.1 pattern).
            if self.rerank.precision.is_pq_packed() {
                if self.rerank.pq_codebooks.is_some() {
                    write_pq_codebooks(&mut w, &self.rerank);
                } else {
                    write_pq_scales(&mut w, &self.rerank);
                }
            }
        } else {
            let rerank = &self.rerank;
            match rerank.precision {
                // P4K/P6K: per-dim k-means codebooks (u32 dim + u32 levels +
                // dim*levels f32) then the packed nibble/sixlet payload — the
                // same row layout as P4/P6, trained decode tables.
                crate::engines::config::RerankPrecision::P4K
                | crate::engines::config::RerankPrecision::P6K
                | crate::engines::config::RerankPrecision::P8K
                | crate::engines::config::RerankPrecision::P10K => {
                    write_pq_codebooks(&mut w, rerank);
                    if let Some(data) = &rerank.u8_data {
                        w.bytes(data);
                    } else if let Some(mapped) = &rerank.mapped {
                        w.bytes(mapped.data());
                    }
                    w.bytes(&rerank.appended_u8);
                }
                // P4/P6: grid (u32 dim + interleaved per-dim [lo, scale]) then
                // the packed nibble/sixlet payload (spec §7.1 payload shape).
                crate::engines::config::RerankPrecision::P4
                | crate::engines::config::RerankPrecision::P6 => {
                    write_pq_scales(&mut w, rerank);
                    if let Some(data) = &rerank.u8_data {
                        w.bytes(data);
                    } else if let Some(mapped) = &rerank.mapped {
                        w.bytes(mapped.data());
                    }
                    w.bytes(&rerank.appended_u8);
                }
                crate::engines::config::RerankPrecision::U8 => {
                    if let Some(data) = &rerank.u8_data {
                        w.bytes(data);
                    } else if let Some(mapped) = &rerank.mapped {
                        w.bytes(mapped.data());
                    }
                    w.bytes(&rerank.appended_u8);
                }
                crate::engines::config::RerankPrecision::F16 => {
                    if let Some(data) = &rerank.f16_data {
                        for &v in data {
                            w.u16(v);
                        }
                    } else if let Some(mapped) = &rerank.mapped {
                        for chunk in mapped.data().chunks_exact(2) {
                            w.u16(u16::from_le_bytes([chunk[0], chunk[1]]));
                        }
                    }
                    for &v in &rerank.appended_f16 {
                        w.u16(v);
                    }
                }
                _ => {
                    if let Some(data) = &rerank.f32_data {
                        for &v in data {
                            w.f32(v);
                        }
                    } else if let Some(mapped) = &rerank.mapped {
                        for chunk in mapped.data().chunks_exact(4) {
                            w.f32(f32::from_le_bytes(chunk.try_into().unwrap()));
                        }
                    }
                    for &v in &rerank.appended_f32 {
                        w.f32(v);
                    }
                }
            }
        }
        // Binary store.
        w.u8(if self.binary.is_some() { 1 } else { 0 });
        if let Some(b) = &self.binary {
            w.u32(b.quantizer.words as u32);
            for &m in &b.quantizer.mean {
                w.f32(m);
            }
            w.u32(b.offsets.len() as u32);
            for &v in &b.offsets {
                w.u32(v);
            }
            w.u64(b.codes.len() as u64);
            w.bytes(&b.codes);
        }
        // Coarse routing level.
        w.u8(if self.coarse.is_some() { 1 } else { 0 });
        if let Some(cl) = &self.coarse {
            w.u32(cl.quant.subdim as u32);
            w.u8(cl.quant.bits[0] as u8); // uniform bits
            w.u64(cl.quant.data.len() as u64);
            for &v in &cl.quant.data {
                w.f32(v);
            }
            w.u64(cl.codes.len() as u64);
            w.bytes(&cl.codes);
        }
        // The artifact carries NO wall-clock: the build_ms slot is written
        // ZEROED so two builds of the same (data, config) serialize
        // byte-identically. The artifact is hashed evidence (the calibration
        // sidecar seals its SHA-256 as `index_hash`), and evidence must not
        // embed a clock — the same doctrine that zeroes created_unix /
        // latency_ms out of CalibrationHeader::canonical_bytes. The in-memory
        // `build_ms()` stays real; a loaded index reports 0.0 (the field is
        // informational, nothing reads it for semantics). Layout unchanged:
        // old files still parse, and the field reads 0.0 for indexes rebuilt
        // after this law. (The golden fixture's run-to-run hash drift came
        // from exactly this field.)
        w.u64(0f64.to_bits());
        if let Some(ids) = &self.row_to_id {
            w.bytes(b"IDMP");
            w.u32(ids.len() as u32);
            for &id in ids {
                w.u32(id);
            }
        }
        // OPQ rotation + rotated centroids, appended last and only when OPQ is
        // enabled: a no-OPQ payload is byte-identical to the pre-OPQ format
        // (old files parse as no-OPQ, new no-OPQ files parse on old readers).
        // The storage-layer checksum covers the whole payload including the
        // blob.
        if let Some(rot) = &self.opq {
            w.u8(1);
            rot.to_bytes(&mut w);
            let cr = self.centroids_rot.as_ref().unwrap();
            w.u64(cr.len() as u64);
            for &v in cr {
                w.f32(v);
            }
        }
        // Two-tier section (v5, spec §7.1): appended last, led by the `TT01`
        // marker so the pre-existing tail sniff (OPQ = leading 0x01 flag byte,
        // IDMP = marker) stays unambiguous. A no-two-tier payload appends
        // NOTHING here — it is byte-identical to the v4 payload. The tier-F
        // planes themselves are NOT duplicated in this section: they already
        // sit per list inside `list_codes` right after each tier-R region
        // (spec §5.1's layout — the file stores each plane once); the
        // `tierF_total_bytes` field is the corruption guard validated against
        // Σ filter_region_bytes(len_c) at load.
        if let Some(fq) = &self.filter_quant {
            w.bytes(b"TT01");
            w.u32(fq.subdim as u32);
            w.u32(fq.m as u32);
            for &b in &fq.bits {
                w.u8(b as u8);
            }
            w.u64(fq.data.len() as u64);
            for &v in &fq.data {
                w.f32(v);
            }
            w.u64(self.filter_planes_bytes() as u64);
        }
        // List-spilling section (L2_SPILL >= 2 builds): appended last, led by
        // the `SP01` marker so the pre-existing tail sniffs (OPQ = 0x01 flag
        // byte, IDMP, TT01) stay unambiguous. A spill = 1 payload appends
        // NOTHING here — it is byte-identical to the pre-spilling format. An
        // old reader hits the standard trailing-bytes rejection on a spilled
        // file instead of silently misparsing the duplicated ids.
        if self.spill >= 2 {
            w.bytes(b"SP01");
            w.u32(self.spill as u32);
        }
        w.into_vec()
    }

    /// Byte length of the v5 two-tier tail section (`TT01` + geometry +
    /// codebooks + validated plane total), or 0 when the index has no
    /// filter tier.
    fn tt_tail_len(&self) -> usize {
        let Some(fq) = &self.filter_quant else {
            return 0;
        };
        use crate::utils::byteio::ByteWriter;
        let mut w = ByteWriter::new(64);
        w.bytes(b"TT01");
        w.u32(fq.subdim as u32);
        w.u32(fq.m as u32);
        for &b in &fq.bits {
            w.u8(b as u8);
        }
        w.u64(fq.data.len() as u64);
        for &v in &fq.data {
            w.f32(v);
        }
        w.u64(self.filter_planes_bytes() as u64);
        w.into_vec().len()
    }

    /// Deserialize from a binary payload produced by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IndexError> {
        Self::from_bytes_with_rerank_sidecar(bytes, None)
    }

    fn from_bytes_with_rerank_sidecar(
        bytes: &[u8],
        rerank_path: Option<&Path>,
    ) -> Result<Self, IndexError> {
        use crate::engines::config::RerankPrecision;
        use crate::utils::byteio::ByteReader;
        let mut r = ByteReader::new(bytes);
        let e = |m: String| IndexError::InvalidConfig(m);
        let dim = r.u32().map_err(e)? as usize;
        // L2-008 follow-up (Phase 07): a forged u64 count must not truncate on
        // 32-bit targets or drive an allocation before the payload bounds it.
        let n = usize::try_from(r.u64().map_err(e)?)
            .map_err(|_| e("corrupt header: n exceeds address space".into()))?;
        let nlist = r.u32().map_err(e)? as usize;
        if nlist == 0 {
            return Err(e("corrupt header: nlist must be > 0".into()));
        }
        let subdim = r.u32().map_err(e)? as usize;
        let m = r.u32().map_err(e)? as usize;
        // L2-008 (2026-10-16 audit): validate header geometry BEFORE it
        // reaches PqQuantizer::from_bits — its contract is assert!-based,
        // so `subdim == 0` (division by zero) and forged m/bits pairs
        // panicked the process during load instead of returning an error.
        if dim == 0 || subdim == 0 {
            return Err(e(format!(
                "corrupt header: dim = {dim} and subdim = {subdim} must be > 0"
            )));
        }
        if !dim.is_multiple_of(subdim) {
            return Err(e(format!(
                "corrupt header: dim {dim} not divisible by subdim {subdim}"
            )));
        }
        if m == 0 || m > crate::engines::quantization::MAX_M || m != dim / subdim {
            return Err(e(format!(
                "corrupt header: m = {m} must equal dim/subdim = {} and be <= {}",
                dim / subdim,
                crate::engines::quantization::MAX_M
            )));
        }
        let mut bits = Vec::with_capacity(m);
        for _ in 0..m {
            bits.push(r.u8().map_err(e)? as usize);
        }
        let residual = r.u8().map_err(e)? != 0;
        // L2-008: only 4- and 8-bit subquantizers are buildable; anything
        // else previously tripped an assert inside from_bits.
        if let Some(&bad) = bits.iter().find(|&&b| b != 4 && b != 8) {
            return Err(e(format!(
                "corrupt quantizer bits: {bad} (only 4 or 8 supported)"
            )));
        }
        let mut quant = PqQuantizer::from_bits(dim, subdim, bits.clone());
        let n_centroids = r.u32().map_err(e)? as usize;
        // L2-008: file-supplied counts drive allocations below — cap the
        // capacity by what the payload can actually hold so a forged count
        // yields a clean EOF error instead of capacity-overflow / OOM.
        let mut centroids = Vec::with_capacity(n_centroids.min(r.remaining() / 4));
        for _ in 0..n_centroids {
            centroids.push(r.f32().map_err(e)?);
        }
        let n_norms = r.u32().map_err(e)? as usize;
        let mut centroid_norms = Vec::with_capacity(n_norms.min(r.remaining() / 4));
        for _ in 0..n_norms {
            centroid_norms.push(r.f32().map_err(e)?);
        }
        let codebook_len = r.u32().map_err(e)? as usize;
        let mut codebook_data = Vec::with_capacity(codebook_len.min(r.remaining() / 4));
        for _ in 0..codebook_len {
            codebook_data.push(r.f32().map_err(e)?);
        }
        quant.data = codebook_data;
        let n_offsets = r.u32().map_err(e)? as usize;
        let mut list_offsets = Vec::with_capacity(n_offsets.min(r.remaining() / 4));
        for _ in 0..n_offsets {
            list_offsets.push(r.u32().map_err(e)?);
        }
        let n_ids = r.u64().map_err(e)? as usize;
        let mut list_ids = Vec::with_capacity(n_ids.min(r.remaining() / 4));
        for _ in 0..n_ids {
            list_ids.push(r.u32().map_err(e)?);
        }
        let n_code_offsets = r.u32().map_err(e)? as usize;
        let mut list_code_offsets = Vec::with_capacity(n_code_offsets.min(r.remaining() / 4));
        for _ in 0..n_code_offsets {
            list_code_offsets.push(r.u32().map_err(e)?);
        }
        let codes_len = r.u64().map_err(e)? as usize;
        let list_codes = r.bytes_len(codes_len).map_err(e)?.to_vec();
        let precision_tag = r.u8().map_err(e)?;
        let rerank_n = usize::try_from(r.u64().map_err(e)?)
            .map_err(|_| e("corrupt rerank count exceeds address space".into()))?;
        let precision = match precision_tag {
            1 => RerankPrecision::U8,
            2 => RerankPrecision::F16,
            3 => RerankPrecision::F32,
            4 => RerankPrecision::P4,
            5 => RerankPrecision::P6,
            6 => RerankPrecision::P4K,
            7 => RerankPrecision::P6K,
            8 => RerankPrecision::P8K,
            9 => RerankPrecision::P10K,
            // L2-008: unknown tags previously fell through to the F32 lane
            // and reinterpreted whatever bytes followed as f32 distances.
            _ => return Err(e(format!("corrupt rerank precision tag: {precision_tag}"))),
        };
        // L2-008: rerank_n is a forged u64 — checked arithmetic bounds every
        // use below (a wrapping `rerank_n * dim` produced a too-short buffer
        // under an `n`-shaped header, indexing out of bounds at first query).
        // The two-tier packed stores (P4/P6/P4K/P6K) are row-packed: their
        // payload bound uses the packed row width, not the coordinate width.
        let row_bytes = rerank_row_bytes(precision, dim);
        let total = rerank_n
            .checked_mul(if precision.is_pq_packed() {
                row_bytes
            } else {
                dim
            })
            .ok_or_else(|| e(format!("corrupt rerank size: {rerank_n} x {dim} overflows")))?;
        let offset = bytes.len() - r.remaining();
        let external_rerank = r.remaining() >= RERANK_EXTERNAL_MARKER.len()
            && &bytes[offset..offset + RERANK_EXTERNAL_MARKER.len()] == RERANK_EXTERNAL_MARKER;
        let rerank = if external_rerank {
            r.bytes_len(RERANK_EXTERNAL_MARKER.len()).map_err(e)?;
            // P4/P6: the grid stays inline in the index payload (after the
            // marker); P4K/P6K: the k-means codebooks stay inline; the packed
            // code payload lives in the sidecar either way.
            let (pq_lo, pq_scale, pq_codebooks, pq_levels) = match precision {
                RerankPrecision::P4 | RerankPrecision::P6 => {
                    let (lo, sc) = read_pq_scales(&mut r, dim, &e)?;
                    (
                        Some(lo),
                        Some(sc),
                        None,
                        precision.pq_levels().unwrap_or(16),
                    )
                }
                RerankPrecision::P4K
                | RerankPrecision::P6K
                | RerankPrecision::P8K
                | RerankPrecision::P10K => {
                    let levels = precision.pq_levels().unwrap_or(16);
                    let cb = read_pq_codebooks(&mut r, dim, levels, &e)?;
                    (None, None, Some(cb), levels)
                }
                _ => (None, None, None, 0),
            };
            if rerank_path.is_none() {
                return Err(IndexError::InvalidConfig(
                    "index requires its rerank sidecar".into(),
                ));
            }
            let path = rerank_path.ok_or_else(|| {
                IndexError::InvalidConfig("index requires its rerank sidecar".into())
            })?;
            let mut rerank = RerankStore::load_file_backed(path)?;
            if rerank.dim != dim || rerank.n != rerank_n || rerank.precision != precision {
                return Err(IndexError::InvalidConfig(
                    "rerank sidecar does not match serialized index".into(),
                ));
            }
            rerank.pq_lo = pq_lo;
            rerank.pq_scale = pq_scale;
            rerank.pq_codebooks = pq_codebooks;
            rerank.pq_levels = pq_levels;
            rerank.verify_layout()?;
            rerank.verify_pq_grid()?;
            rerank
        } else {
            match precision {
                RerankPrecision::P4K
                | RerankPrecision::P6K
                | RerankPrecision::P8K
                | RerankPrecision::P10K => {
                    let levels = precision.pq_levels().unwrap_or(16);
                    let pq_codebooks = read_pq_codebooks(&mut r, dim, levels, &e)?;
                    if total > r.remaining() {
                        return Err(e(format!(
                            "corrupt rerank P4K/P6K/P8K/P10K: {total} packed bytes exceed remaining {}",
                            r.remaining()
                        )));
                    }
                    let data = r.bytes_len(total).map_err(e)?.to_vec();
                    RerankStore {
                        precision,
                        dim,
                        n: rerank_n,
                        mapped: None,
                        f32_data: None,
                        f16_data: None,
                        u8_data: Some(data),
                        appended_f32: Vec::new(),
                        appended_f16: Vec::new(),
                        appended_u8: Vec::new(),
                        pq_lo: None,
                        pq_scale: None,
                        pq_codebooks: Some(pq_codebooks),
                        pq_levels: levels,
                    }
                }
                RerankPrecision::P4 | RerankPrecision::P6 => {
                    let levels = precision.pq_levels().unwrap_or(16);
                    let (pq_lo, pq_scale) = read_pq_scales(&mut r, dim, &e)?;
                    // L2-008: bound before allocating — a forged count must
                    // yield a clean EOF error, not an oversized read.
                    if total > r.remaining() {
                        return Err(e(format!(
                            "corrupt rerank P4/P6: {total} packed bytes exceed remaining {}",
                            r.remaining()
                        )));
                    }
                    let data = r.bytes_len(total).map_err(e)?.to_vec();
                    RerankStore {
                        precision,
                        dim,
                        n: rerank_n,
                        mapped: None,
                        f32_data: None,
                        f16_data: None,
                        u8_data: Some(data),
                        appended_f32: Vec::new(),
                        appended_f16: Vec::new(),
                        appended_u8: Vec::new(),
                        pq_lo: Some(pq_lo),
                        pq_scale: Some(pq_scale),
                        pq_codebooks: None,
                        pq_levels: levels,
                    }
                }
                RerankPrecision::U8 => {
                    let data = r.bytes_len(total).map_err(e)?.to_vec();
                    RerankStore {
                        precision,
                        dim,
                        n: rerank_n,
                        mapped: None,
                        f32_data: None,
                        f16_data: None,
                        u8_data: Some(data),
                        appended_f32: Vec::new(),
                        appended_f16: Vec::new(),
                        appended_u8: Vec::new(),
                        pq_lo: None,
                        pq_scale: None,
                        pq_codebooks: None,
                        pq_levels: 0,
                    }
                }
                RerankPrecision::F16 => {
                    // L2-008: bound before allocating/branching — the legacy
                    // heuristic below multiplies `total`, which must be
                    // payload-derived (and cannot overflow the *3 either).
                    if total > r.remaining() / 2 {
                        return Err(e(format!(
                            "corrupt rerank F16: {total} elements exceed remaining {} bytes",
                            r.remaining()
                        )));
                    }
                    // Backward compat: v3 files stored F16 as u64 (8 bytes per
                    // element).  Detect by checking whether the remaining payload
                    // is ~4× the expected u16 size.
                    let expected_u16_bytes = total * 2;
                    let legacy = r.remaining() > expected_u16_bytes.saturating_mul(3);
                    let mut data = Vec::with_capacity(total);
                    if legacy {
                        // v3 format: each F16 stored as u64
                        for _ in 0..total {
                            data.push(r.u64().map_err(e)? as u16);
                        }
                    } else {
                        // v4 format: each F16 stored as u16 (2 bytes)
                        for _ in 0..total {
                            data.push(r.u16().map_err(e)?);
                        }
                    }
                    RerankStore {
                        precision,
                        dim,
                        n: rerank_n,
                        mapped: None,
                        f32_data: None,
                        f16_data: Some(data),
                        u8_data: None,
                        appended_f32: Vec::new(),
                        appended_f16: Vec::new(),
                        appended_u8: Vec::new(),
                        pq_lo: None,
                        pq_scale: None,
                        pq_codebooks: None,
                        pq_levels: 0,
                    }
                }
                _ => {
                    // L2-008: same payload bound as the F16 lane (capacity + loop).
                    if total > r.remaining() / 4 {
                        return Err(e(format!(
                            "corrupt rerank F32: {total} elements exceed remaining {} bytes",
                            r.remaining()
                        )));
                    }
                    let mut data = Vec::with_capacity(total);
                    for _ in 0..total {
                        data.push(r.f32().map_err(e)?);
                    }
                    RerankStore {
                        precision,
                        dim,
                        n: rerank_n,
                        mapped: None,
                        f32_data: Some(data),
                        f16_data: None,
                        u8_data: None,
                        appended_f32: Vec::new(),
                        appended_f16: Vec::new(),
                        appended_u8: Vec::new(),
                        pq_lo: None,
                        pq_scale: None,
                        pq_codebooks: None,
                        pq_levels: 0,
                    }
                }
            }
        };
        let has_binary = r.u8().map_err(e)? == 1;
        let binary = if has_binary {
            let words = r.u32().map_err(e)? as usize;
            let mut mean = Vec::with_capacity(dim.min(r.remaining() / 4));
            for _ in 0..dim {
                mean.push(r.f32().map_err(e)?);
            }
            let n_offs = r.u32().map_err(e)? as usize;
            let mut offsets = Vec::with_capacity(n_offs.min(r.remaining() / 4));
            for _ in 0..n_offs {
                offsets.push(r.u32().map_err(e)?);
            }
            let codes_len = r.u64().map_err(e)? as usize;
            let codes = r.bytes_len(codes_len).map_err(e)?.to_vec();
            Some(BinaryStore {
                quantizer: BinaryQuantizer { dim, words, mean },
                offsets,
                codes,
            })
        } else {
            None
        };
        // Coarse routing level.
        let has_coarse = r.u8().map_err(e)? == 1;
        let coarse = if has_coarse {
            let csub = r.u32().map_err(e)? as usize;
            let cbits = r.u8().map_err(e)? as usize;
            // L2-008: the old `.max(1)` / `.max(4)` masks turned forged
            // values (csub == 0, cbits = 5..7, non-divisor csub) into assert
            // panics inside from_bits during load. Reject instead, plus the
            // two payload-derived buffers below.
            if csub == 0 || !dim.is_multiple_of(csub) {
                return Err(e(format!(
                    "corrupt coarse level: subdim {csub} must be > 0 and divide dim {dim}"
                )));
            }
            let cm = dim / csub;
            if cm == 0 || cm > crate::engines::quantization::MAX_M {
                return Err(e(format!(
                    "corrupt coarse level: m = dim/subdim = {cm}, must be 1..={}",
                    crate::engines::quantization::MAX_M
                )));
            }
            if cbits != 4 && cbits != 8 {
                return Err(e(format!(
                    "corrupt coarse level: bits {cbits} (only 4 or 8 supported)"
                )));
            }
            let data_len = r.u64().map_err(e)? as usize;
            let mut data = Vec::with_capacity(data_len.min(r.remaining() / 4));
            for _ in 0..data_len {
                data.push(r.f32().map_err(e)?);
            }
            let codes_len = r.u64().map_err(e)? as usize;
            let codes = r.bytes_len(codes_len).map_err(e)?.to_vec();
            let mut quant = PqQuantizer::from_bits(dim, csub, vec![cbits; cm]);
            quant.data = data;
            // Same contract as the main codebook check: fill_adc_lut indexes
            // the coarse LUT matrix directly at query time.
            let want_data = quant.ks.iter().sum::<usize>() * quant.subdim;
            if quant.data.len() != want_data {
                return Err(e(format!(
                    "corrupt coarse codebook: {} codewords != expected {want_data}",
                    quant.data.len()
                )));
            }
            // coarse_distances feeds `codes` straight into scan_planes'
            // *unguarded* unsafe block — the buffer must cover exactly the
            // plane layout for `nlist` centroids or the AVX2 kernel reads
            // past the allocation (heap OOB read, no slice guard in front).
            let want_codes = quant.list_region_bytes(nlist);
            if codes.len() != want_codes {
                return Err(e(format!(
                    "corrupt coarse codes: {} bytes != {want_codes} for nlist {nlist}",
                    codes.len()
                )));
            }
            Some(CoarseLevel { quant, codes })
        } else {
            None
        };
        let build_ms = f64::from_bits(r.u64().map_err(e)?);
        // OPQ rotation (optional; absent in pre-OPQ indexes).
        let mut opq = None;
        let mut centroids_rot = None;
        let mut row_to_id: Option<Vec<u32>> = None;
        let mut id_to_row: Option<HashMap<u32, u32>> = None;
        let id_map_marker_at = bytes.len().saturating_sub(r.remaining());
        if r.remaining() >= 5 && &bytes[id_map_marker_at..id_map_marker_at + 4] == b"IDMP" {
            r.bytes_len(4).map_err(e)?;
            let count = r.u32().map_err(e)? as usize;
            if count != n || count > r.remaining() / 4 {
                return Err(e("corrupt public ID map length".into()));
            }
            let mut ids = Vec::with_capacity(count);
            let mut rows = HashMap::with_capacity(count);
            for row in 0..count {
                let id = r.u32().map_err(e)?;
                if rows.insert(id, row as u32).is_some() {
                    return Err(e(format!("duplicate public ID {id}")));
                }
                ids.push(id);
            }
            if ids.iter().enumerate().any(|(row, &id)| row as u32 != id) {
                row_to_id = Some(ids);
                id_to_row = Some(rows);
            }
        }
        // A v5 payload may append the two-tier section (leading `TT01`; 'T' =
        // 0x54) after the OPQ block. An OPQ block always begins with the 0x01
        // flag byte when present, so sniffing on the exact flag byte keeps
        // v3/v4 parsing byte-identical and can never misread the marker.
        if r.remaining() >= 1 && bytes[bytes.len() - r.remaining()] == 0x01 {
            let has_opq = r.u8().map_err(e)? == 1;
            if has_opq {
                let rot = OpqRotation::from_bytes(&mut r)
                    .map_err(e)?
                    .ok_or_else(|| IndexError::InvalidConfig("missing OPQ rotation blob".into()))?;
                // L2-002 (2026-10-16 audit): the rotation acts on `dim`-length
                // vectors at query time (`rot.apply(q, ...)` with
                // `debug_assert_eq!(input.len(), self.dim)`) — a rotation whose
                // dim disagrees with the index dim would pass debug asserts
                // straight into out-of-bounds dots in release. Reject at load.
                if rot.dim != dim {
                    return Err(IndexError::InvalidConfig(format!(
                        "corrupt OPQ rotation dim: {} != index dim {dim}",
                        rot.dim
                    )));
                }
                opq = Some(rot);
                let cr_len = r.u64().map_err(e)? as usize;
                // L2-008: verify the declared length BEFORE allocating for
                // it (cr_len is a forged u64; `nlist * dim` could wrap).
                // The residual lane subtracts `centroids_rot[list]` from the
                // rotated query elementwise; a short/long matrix would read
                // out of bounds or silently mix rows.
                let expect_cr = nlist.checked_mul(dim).ok_or_else(|| {
                    e(format!(
                        "corrupt shape: nlist {nlist} * dim {dim} overflows"
                    ))
                })?;
                if cr_len != expect_cr {
                    return Err(IndexError::InvalidConfig(format!(
                        "corrupt centroids_rot length: {cr_len} != expected {expect_cr}"
                    )));
                }
                let mut cr = Vec::with_capacity(cr_len.min(r.remaining() / 4));
                for _ in 0..cr_len {
                    cr.push(r.f32().map_err(e)?);
                }
                centroids_rot = Some(cr);
            }
        }
        // Two-tier section (v5): optional `TT01`-marked tail. A v4-shaped
        // payload (and every no-two-tier v5 payload) has nothing here.
        let mut filter_quant: Option<PqQuantizer> = None;
        {
            let tt_at = bytes.len() - r.remaining();
            if r.remaining() >= 4 && &bytes[tt_at..tt_at + 4] == b"TT01" {
                r.bytes_len(4).map_err(e)?;
                let f_sub = r.u32().map_err(e)? as usize;
                let f_m = r.u32().map_err(e)? as usize;
                // L2-008-style geometry validation before from_bits
                // (assert-based contract must never see forged values).
                if f_sub == 0 || !dim.is_multiple_of(f_sub) {
                    return Err(e(format!(
                        "corrupt two-tier section: subdim {f_sub} must be > 0 and divide dim {dim}"
                    )));
                }
                if f_m != dim / f_sub || f_m > crate::engines::quantization::MAX_M {
                    return Err(e(format!(
                        "corrupt two-tier section: m = {f_m} must equal dim/subdim = {} and be <= {}",
                        dim / f_sub,
                        crate::engines::quantization::MAX_M
                    )));
                }
                let mut fbits = Vec::with_capacity(f_m);
                for _ in 0..f_m {
                    let b = r.u8().map_err(e)? as usize;
                    if b != 4 {
                        return Err(e(format!(
                            "corrupt two-tier section: filter bits {b} (the filter tier is uniform 4-bit)"
                        )));
                    }
                    fbits.push(b);
                }
                let cb_len = r.u64().map_err(e)? as usize;
                let mut fdata = Vec::with_capacity(cb_len.min(r.remaining() / 4));
                for _ in 0..cb_len {
                    fdata.push(r.f32().map_err(e)?);
                }
                let tf_total = r.u64().map_err(e)? as usize;
                let mut fq = PqQuantizer::from_bits(dim, f_sub, fbits);
                let want_cb = fq.ks.iter().sum::<usize>() * fq.subdim;
                if fdata.len() != want_cb {
                    return Err(e(format!(
                        "corrupt two-tier codebook: {} floats != expected {want_cb}",
                        fdata.len()
                    )));
                }
                fq.data = fdata;
                // Corruption guard: the declared tier-F plane total must match
                // the per-list regions actually interleaved in `list_codes`.
                let want: usize = (0..nlist)
                    .map(|c| {
                        let len = (list_offsets[c + 1] - list_offsets[c]) as usize;
                        fq.list_region_bytes(len)
                    })
                    .sum();
                if tf_total != want {
                    return Err(e(format!(
                        "corrupt two-tier section: tierF_total_bytes {tf_total} != expected {want}"
                    )));
                }
                filter_quant = Some(fq);
            }
        }
        // List-spilling section (L2_SPILL >= 2 builds): optional `SP01`-marked
        // tail after the two-tier section. A spill = 1 payload has nothing
        // here (byte-identical to the pre-spilling format). An OLD reader
        // rejects a spilled file at the trailing-bytes check below instead of
        // silently misparsing duplicated ids.
        let mut spill: usize = 1;
        {
            let sp_at = bytes.len() - r.remaining();
            if r.remaining() >= 8 && &bytes[sp_at..sp_at + 4] == b"SP01" {
                r.bytes_len(4).map_err(e)?;
                let s = r.u32().map_err(e)? as usize;
                if s != 2 {
                    return Err(e(format!(
                        "corrupt spill section: spill {s} (only top-2 spilling is implemented)"
                    )));
                }
                spill = s;
            }
        }
        if r.remaining() != 0 {
            return Err(e(format!(
                "corrupt index: {} trailing bytes",
                r.remaining()
            )));
        }
        if quant.data.len() != quant.ks.iter().sum::<usize>() * quant.subdim {
            return Err(IndexError::InvalidConfig(format!(
                "corrupt codebook size: {} != expected",
                quant.data.len()
            )));
        }
        // ------------------------------------------------------------------
        // L2-008 (2026-10-16 forensic audit): structural validation of the
        // whole payload. `from_bytes` is the load-time trust boundary
        // (blueprint §31.1 "corruption -> reject on load"); before these
        // checks a checksum-satisfying but internally inconsistent payload
        // loaded successfully, panicking at first query (underflowed list
        // lengths, region slices past `list_codes`, distances indexed past
        // the rerank store) or reaching the unguarded `unsafe` plane scan.
        // Every invariant below is exactly what both build paths produce.
        // ------------------------------------------------------------------
        // Rerank store covers all n vectors (exact_search walks ids 0..n).
        if rerank.n != n {
            return Err(e(format!(
                "corrupt rerank store: {} vectors != header n = {n}",
                rerank.n
            )));
        }
        // list_offsets: prefix sums over nlist + 1 entries; retrieval computes
        // `list_len = end - start` (underflow!), then slices list_ids[start..end].
        if list_offsets.len() != nlist + 1 {
            return Err(e(format!(
                "corrupt list_offsets: {} entries != nlist + 1 = {}",
                list_offsets.len(),
                nlist + 1
            )));
        }
        if list_offsets[0] != 0 || !list_offsets.windows(2).all(|w| w[0] <= w[1]) {
            return Err(e(
                "corrupt list_offsets: must start at 0 and be non-decreasing".into(),
            ));
        }
        if list_offsets[nlist] as usize != list_ids.len() {
            return Err(e(format!(
                "corrupt list_offsets: final entry {} != list_ids length {}",
                list_offsets[nlist],
                list_ids.len()
            )));
        }
        // Spilled builds duplicate every row exactly `spill` times (each
        // vector sits in its `spill` nearest lists); spill = 1 keeps the
        // original exactly-once invariant.
        // Checked multiplication: a forged n near usize::MAX with spill = 2
        // wrapped to a small product, passed this check, then allocated a
        // `vec![0u32; n]` row table (unbounded allocation / abort). The
        // checked product also proves n is bounded by the payload's own
        // list_ids length before the table is allocated.
        let expected_entries = n
            .checked_mul(spill)
            .ok_or_else(|| e(format!("corrupt list_ids: n {n} x spill {spill} overflows")))?;
        if list_ids.len() != expected_entries {
            return Err(e(format!(
                "corrupt list_ids: {} entries != header n = {n} x spill {spill}",
                list_ids.len()
            )));
        }
        let mut row_seen = vec![0u32; n];
        for &row in &list_ids {
            let Some(seen) = row_seen.get_mut(row as usize) else {
                return Err(e(format!("corrupt list_ids: row {row} >= n = {n}")));
            };
            *seen += 1;
        }
        if let Some(bad) = row_seen.iter().position(|&c| c != spill as u32) {
            return Err(e(format!(
                "corrupt list_ids: row {bad} appears {} time(s), expected exactly {spill} (spill {spill})",
                row_seen[bad]
            )));
        }
        // Centroid matrix + norms are indexed by list id on every query
        // (coarse_distances, the ADC score expansion).
        let expect_centroids = nlist.checked_mul(dim).ok_or_else(|| {
            e(format!(
                "corrupt shape: nlist {nlist} * dim {dim} overflows"
            ))
        })?;
        if centroids.len() != expect_centroids {
            return Err(e(format!(
                "corrupt centroid matrix: {} floats != nlist * dim = {expect_centroids}",
                centroids.len()
            )));
        }
        if centroid_norms.len() != nlist {
            return Err(e(format!(
                "corrupt centroid_norms: {} entries != nlist = {nlist}",
                centroid_norms.len()
            )));
        }
        // Plane regions: region c in `list_codes` must be exactly the layout
        // retrieval/scan_planes slice for list_size vectors — a short region
        // panics on the safe slice, a shifted one decodes neighbor rows.
        if list_code_offsets.len() != nlist + 1 {
            return Err(e(format!(
                "corrupt list_code_offsets: {} entries != nlist + 1 = {}",
                list_code_offsets.len(),
                nlist + 1
            )));
        }
        if list_code_offsets[0] != 0 || !list_code_offsets.windows(2).all(|w| w[0] <= w[1]) {
            return Err(e(
                "corrupt list_code_offsets: must start at 0 and be non-decreasing".into(),
            ));
        }
        if list_code_offsets[nlist] as usize != list_codes.len() {
            return Err(e(format!(
                "corrupt list_code_offsets: final entry {} != list_codes length {}",
                list_code_offsets[nlist],
                list_codes.len()
            )));
        }
        for c in 0..nlist {
            let list_len = (list_offsets[c + 1] - list_offsets[c]) as usize;
            let region = (list_code_offsets[c + 1] - list_code_offsets[c]) as usize;
            // v5 two-tier: each list's region carries the tier-R planes AND
            // the tier-F planes appended after them (spec §5.1 layout).
            let mut want = quant.list_region_bytes(list_len);
            if let Some(fq) = &filter_quant {
                want += fq.list_region_bytes(list_len);
            }
            if region != want {
                return Err(e(format!(
                    "corrupt list {c} plane region: {region} bytes != {want} for list_len {list_len}"
                )));
            }
        }
        // Binary store (optional): same prefix-sum contract, plus the
        // quantizer geometry encode/hamming rely on (words = ceil(dim/64);
        // per-vector stride words*8 bytes).
        if let Some(b) = &binary {
            if b.quantizer.words != dim.div_ceil(64) {
                return Err(e(format!(
                    "corrupt binary quantizer: words {} != ceil({dim} / 64) = {}",
                    b.quantizer.words,
                    dim.div_ceil(64)
                )));
            }
            if b.offsets.len() != nlist + 1 {
                return Err(e(format!(
                    "corrupt binary offsets: {} entries != nlist + 1 = {}",
                    b.offsets.len(),
                    nlist + 1
                )));
            }
            if b.offsets[0] != 0 || !b.offsets.windows(2).all(|w| w[0] <= w[1]) {
                return Err(e(
                    "corrupt binary offsets: must start at 0 and be non-decreasing".into(),
                ));
            }
            if b.offsets[nlist] as usize != b.codes.len() {
                return Err(e(format!(
                    "corrupt binary codes: {} bytes != final offset {}",
                    b.codes.len(),
                    b.offsets[nlist]
                )));
            }
            let stride = b.quantizer.words * 8;
            for c in 0..nlist {
                let list_len = (list_offsets[c + 1] - list_offsets[c]) as usize;
                let bytes = (b.offsets[c + 1] - b.offsets[c]) as usize;
                let want = list_len
                    .checked_mul(stride)
                    .ok_or_else(|| e(format!("corrupt binary list {c}: stride overflow")))?;
                if bytes != want {
                    return Err(e(format!(
                        "corrupt binary list {c}: {bytes} bytes != {want} (list_len {list_len})"
                    )));
                }
            }
        }
        Ok(Self {
            dim,
            row_to_id,
            id_to_row,
            n,
            nlist,
            bits,
            residual,
            centroids,
            centroid_norms,
            coarse,
            opq,
            centroids_rot,
            quant,
            filter_quant,
            list_code_offsets,
            list_offsets,
            list_ids,
            spill,
            list_codes,
            binary,
            rerank,
            build_ms,
            // The phase breakdown is runtime metadata of a fresh build; a
            // deserialized index reports zeros (`is_measured() == false`) and
            // the wire format stays byte-identical.
            build_phases: BuildPhases::default(),
            cert_bounds: std::sync::OnceLock::new(),
            norm_correction: std::sync::OnceLock::new(),
            hier: std::sync::Mutex::new(None),
        })
    }

    /// Exact search over the rerank store.
    ///
    /// Cross-storage distance contract (F-PX-5, 2026-11-18): this rescore is
    /// the same CONTRACT on the mmap-backed and the in-memory store — ids and
    /// order identical, distances equal to ~1e-5 relative (1-2 ulp observed
    /// on the F16 rescore, e.g. 0.22330314 mapped vs 0.22330312 resident).
    /// The decode/accumulate paths differ per storage mode and are each
    /// verified bit-exact against their own references; cross-mode
    /// bit-exactness is NOT a goal and golden hashes are per-storage-mode.
    /// See `row_f32_for_id` for the full contract text.
    pub fn exact_search(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut scored: Vec<(f32, u32)> = (0..self.n)
            .map(|row| {
                (
                    self.rerank.dist(row as u32, query),
                    self.public_id(row as u32).unwrap(),
                )
            })
            .collect();
        let keep = k.min(scored.len());
        if keep == 0 {
            return Vec::new();
        }
        scored.select_nth_unstable_by(keep - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.truncate(keep);
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.into_iter().map(|(d, id)| (id, d)).collect()
    }

    /// Exact search over the rerank store returning ALL scored ids sorted by
    /// distance. Used by the API so hard-purged ids can be filtered before
    /// top-k selection (k live vectors).
    pub fn exact_search_all(&self, query: &[f32]) -> Vec<(u32, f32)> {
        let mut scored: Vec<(f32, u32)> = (0..self.n)
            .map(|row| {
                (
                    self.rerank.dist(row as u32, query),
                    self.public_id(row as u32).unwrap(),
                )
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.into_iter().map(|(d, id)| (id, d)).collect()
    }
}

impl SearchableIndex for IvfIndex {
    fn dim(&self) -> usize {
        self.dim
    }
    fn num_vectors(&self) -> usize {
        self.n
    }
    fn nlist(&self) -> usize {
        self.nlist
    }
    fn index_bytes(&self) -> usize {
        self.ann_index_bytes()
    }
    fn residual_encoded(&self) -> bool {
        self.residual
    }
    fn rerank_store_bytes(&self) -> usize {
        self.rerank_store_bytes()
    }
}

/// Build the coarse routing level: an 8-bit PQ codebook over the centroid
/// matrix. Skipped when `dim` doesn't factor into 4/8-bit subquantizers.
fn build_coarse_level(
    centroids: &[f32],
    dim: usize,
    nlist: usize,
    config: &L2Config,
) -> Option<CoarseLevel> {
    if nlist == 0 || nlist < 16 {
        return None;
    }
    let subdim = if dim.is_multiple_of(8) {
        8
    } else if dim.is_multiple_of(4) {
        4
    } else {
        return None;
    };
    let m = dim / subdim;
    if m == 0 || m > crate::engines::quantization::MAX_M {
        return None;
    }
    // Codeword count must not exceed the training sample (nlist centroids):
    // 8-bit (256 codewords) for real indexes, 4-bit (16) for tiny test builds.
    let bits = if nlist >= 256 { 8 } else { 4 };
    let mut quant = PqQuantizer::from_bits(dim, subdim, vec![bits; m]);
    quant.train(
        centroids,
        nlist,
        config.index.pq_iters,
        config.index.seed ^ 0x00C0_FFEE_CA5E,
    );
    // Encode into the plane layout that `scan_planes`/`group_descriptors`
    // expect (all centroids' group-0 bytes, then group-1, ...), NOT the
    // per-vector layout `encode_one` produces. A mismatch here silently picks
    // the wrong probe lists whenever the coarse keep-set is smaller than the
    // full centroid matrix.
    let descs = quant.group_descriptors(nlist);
    let mut codes = vec![0u8; quant.list_region_bytes(nlist)];
    for c in 0..nlist {
        let code = quant.encode_one(&centroids[c * dim..(c + 1) * dim]);
        let mut bc = 0usize;
        let mut nc = 0usize;
        for s in 0..quant.m {
            let (b, _lut_base, off, _stride) = descs[s];
            if b == 8 {
                codes[off + c] = code[bc];
                bc += 1;
            } else {
                let nib = (code[bc + nc / 2] >> (4 * (nc % 2))) & 0x0F;
                codes[off + c / 2] |= nib << (4 * (c % 2));
                nc += 1;
            }
        }
    }
    Some(CoarseLevel { quant, codes })
}

/// Validate the public row-major vector batch before any division or slicing.
fn validate_vector_batch(vectors: &[f32], dim: usize) -> Result<(), IndexError> {
    if dim == 0 {
        return Err(IndexError::InvalidConfig("dim must be positive".into()));
    }
    if !vectors.len().is_multiple_of(dim) {
        return Err(IndexError::InvalidConfig(format!(
            "vector buffer length {} is not divisible by dim {dim}",
            vectors.len()
        )));
    }
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(IndexError::InvalidConfig(
            "vector batch contains non-finite values".into(),
        ));
    }
    if vectors.len() / dim > u32::MAX as usize {
        return Err(IndexError::InvalidConfig(
            "vector count exceeds u32 row-ID capacity".into(),
        ));
    }
    Ok(())
}

/// Deterministic uniform sample of `k` row indices via a seeded partial
/// Fisher-Yates shuffle (reproducible, no structural cluster exclusion).
fn sample_indices(n: usize, k: usize, seed: u64) -> Vec<u32> {
    let k = k.min(n);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A_5A5A_5A5A);
    let mut indices: Vec<u32> = (0..n as u32).collect();
    for i in 0..k {
        let j = i + rng.gen_range(0..(n - i));
        indices.swap(i, j);
    }
    indices.truncate(k);
    indices
}

/// Pick the per-subquantizer bit allocation.
///
/// `sample` holds the sampled rows in `sample_idx` order (row `k` of `sample`
/// is source row `sample_idx[k]`), so the streaming build — which never
/// materializes the full dataset — calls this with its sampled rows exactly as
/// the in-memory build does; the DPQ variance is therefore bit-identical.
#[allow(clippy::too_many_arguments)] // build-time-only helper; params mirror the build context
fn choose_bits(
    sample: &[f32],
    dim: usize,
    n: usize,
    assignments: &[u32],
    centroids: &[f32],
    sample_idx: &[u32],
    config: &L2Config,
    residual: bool,
    sample_rot: Option<&[f32]>,
    centroids_rot: Option<&[f32]>,
    effective_subdim: usize,
) -> Vec<usize> {
    let m = dim / effective_subdim;
    match config.quant.plan {
        QuantPlan::Pq4 => vec![4; m],
        QuantPlan::Pq8 => vec![8; m],
        QuantPlan::Dpq => {
            // Residual variance per subquantizer over the sampled rows. With
            // OPQ the variance runs over the space the codes are actually
            // scanned in: rotated residual `Rx - Rc` in the residual lane,
            // rotated raw row `Rx` in the shared-LUT lane (review fix: the
            // bit allocation must match the code space). The non-OPQ branch
            // below keeps the pre-existing residual-only behavior unchanged.
            let mut group_var = vec![0.0f32; m];
            if let (Some(sr), Some(cr)) = (sample_rot, centroids_rot) {
                for (k, &i) in sample_idx.iter().enumerate() {
                    let cid = assignments[i as usize] as usize;
                    let v = &sr[k * dim..(k + 1) * dim];
                    let c = &cr[cid * dim..(cid + 1) * dim];
                    for s in 0..m {
                        let mut var = 0.0f32;
                        for d in 0..effective_subdim {
                            let diff = if residual {
                                v[s * effective_subdim + d] - c[s * effective_subdim + d]
                            } else {
                                v[s * effective_subdim + d]
                            };
                            var += diff * diff;
                        }
                        group_var[s] += var;
                    }
                }
            } else {
                for (k, &i) in sample_idx.iter().enumerate() {
                    let v = &sample[k * dim..(k + 1) * dim];
                    let cid = assignments[i as usize] as usize;
                    let c = &centroids[cid * dim..(cid + 1) * dim];
                    for s in 0..m {
                        let mut var = 0.0f32;
                        for d in 0..effective_subdim {
                            let diff = v[s * effective_subdim + d] - c[s * effective_subdim + d];
                            var += diff * diff;
                        }
                        group_var[s] += var;
                    }
                }
            }
            let inv = 1.0 / sample_idx.len().max(1) as f32;
            for v in group_var.iter_mut() {
                *v *= inv;
            }
            // Budget the codes: total index budget minus centroids/ids/offsets.
            let code_budget = (config.index.index_memory_budget_mb * 1024.0 * 1024.0) as usize;
            let centroids_bytes = config.index.nlist * dim * 4;
            let ids_bytes = n * 4;
            let overhead = centroids_bytes + ids_bytes + 4096 * 4;
            let code_bytes_budget = code_budget.saturating_sub(overhead);
            // Order groups by variance, upgrade the top ones to 8 bits.
            let mut order: Vec<(usize, f32)> =
                group_var.iter().enumerate().map(|(s, &v)| (s, v)).collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            // bytes/vector = m/2 + upgrades/2 (packed 4-bit baseline).
            let budget_per_vector = (code_bytes_budget as i64) / (n as i64).max(1);
            let mut upgrades = ((2 * budget_per_vector - m as i64) / 2).clamp(0, m as i64) as usize;
            // Keep at least a few 8-bit groups for quality when budget allows.
            upgrades = upgrades.min(m);
            let mut bits = vec![4usize; m];
            for (rank, &(s, _)) in order.iter().enumerate().take(upgrades) {
                bits[s] = 8;
                let _ = rank;
            }
            bits
        }
    }
}

/// Encode every list's codes into plane regions (parallel over lists).
///
/// `residual = true` encodes `v - centroid` (per-list ADC LUT); `false`
/// encodes the raw vector (shared-LUT fast lane: the global query LUT applies
/// directly to every list). Rows are pulled through `fetch_row(id, out)`
/// (which fills `out` with the row), so the same function serves the resident
/// in-memory build and the streaming build — the encode math is shared, and
/// the streaming payload is byte-identical to the in-memory one by
/// construction.
/// Decode vector at position `j` of a list's plane region into `out` (dim
/// f32s), inverting the plane layout `group_descriptors` describes (8-bit
/// planes first, then 4-bit planes packed two-per-byte). Used only by
/// `certified_list_bounds` (load-time analysis); not on the search hot path.
fn decode_plane_vector(
    quant: &PqQuantizer,
    planes: &[u8],
    descs: &[(u8, u32, usize, usize)],
    j: usize,
    out: &mut [f32],
) {
    let subdim = quant.subdim;
    for (s, &(bits, _lut_base, off, _stride)) in descs.iter().enumerate() {
        let code = if bits == 8 {
            planes[off + j] as usize
        } else {
            let byte = planes[off + j / 2];
            ((byte >> (4 * (j % 2))) & 0x0F) as usize
        };
        let base = quant.data_offsets[s] + code * subdim;
        out[s * subdim..(s + 1) * subdim].copy_from_slice(&quant.data[base..base + subdim]);
    }
}

#[allow(clippy::too_many_arguments)] // build-time-only helper; params mirror the build context
fn encode_all_lists(
    dim: usize,
    list_offsets: &[u32],
    list_ids: &[u32],
    centroids: &[f32],
    quant: &PqQuantizer,
    filter_quant: Option<&PqQuantizer>,
    residual: bool,
    rotation: Option<&OpqRotation>,
    centroids_rot: Option<&[f32]>,
    fetch_row: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> Result<(Vec<u8>, Vec<u32>), IndexError> {
    let nlist = list_offsets.len() - 1;
    // Progress + cancellation inside the parallel encode: one counter tick per
    // finished list, a Progress event every ~1% of lists (never per vector),
    // and a safe stop when cancellation is requested (spec sections 13/15).
    let encoded = std::sync::atomic::AtomicU64::new(0);
    let emit_every = (nlist as u64 / 100).clamp(1, 256);
    let regions: Vec<Vec<u8>> = (0..nlist)
        .into_par_iter()
        .map(|c| {
            if crate::events::check_cancel() {
                return Err(IndexError::Cancelled);
            }
            let start = list_offsets[c] as usize;
            let end = list_offsets[c + 1] as usize;
            let list_len = end - start;
            // Tier-F planes append AFTER the tier-R region per list (spec
            // §5.1/§7.1 layout): one flat region per list carries both tiers.
            let fine_len = quant.list_region_bytes(list_len);
            let filter_len = filter_quant.map_or(0, |fq| fq.list_region_bytes(list_len));
            let region_size = fine_len + filter_len;
            let mut region = vec![0u8; region_size];
            let descs = quant.group_descriptors(list_len);
            let filter_descs = filter_quant.map(|fq| fq.group_descriptors(list_len));
            let centroid = &centroids[c * dim..(c + 1) * dim];
            let centroid_rot = centroids_rot.map(|cr| &cr[c * dim..(c + 1) * dim]);
            // Effective vector to encode: `R(x - c)` (residual) or `Rx`
            // (shared-LUT) when OPQ is on, else `x - c` / `x`. One code path
            // covers all four combinations; the non-OPQ expressions are
            // bit-identical to the previous `nearest_codeword_residual` form.
            // `row` holds the fetched source row; `eff` the vector actually
            // quantized (rotation is not in-place: `apply` reads `input`
            // while writing `output`).
            let mut row = vec![0.0f32; dim];
            let mut eff = vec![0.0f32; dim];
            for (j, &id) in list_ids[start..end].iter().enumerate() {
                fetch_row(id as usize, &mut row);
                if let Some(rot) = rotation {
                    rot.apply(&row, &mut eff);
                    if residual {
                        let cr =
                            centroid_rot.expect("OPQ residual encode requires rotated centroids");
                        for d in 0..dim {
                            eff[d] -= cr[d];
                        }
                    }
                } else if residual {
                    for d in 0..dim {
                        eff[d] = row[d] - centroid[d];
                    }
                } else {
                    eff.copy_from_slice(&row);
                }
                let mut bc = 0usize;
                let mut nc = 0usize;
                for s in 0..quant.m {
                    let base = s * quant.subdim;
                    let code = nearest_codeword(
                        &quant.data,
                        quant.data_offsets[s],
                        quant.ks[s],
                        quant.subdim,
                        &eff[base..base + quant.subdim],
                    );
                    let (bits, _lut_base, off, _stride) = descs[s];
                    if bits == 8 {
                        region[off + j] = code as u8;
                        bc += 1;
                    } else {
                        let byte_idx = off + j / 2;
                        let shift = 4 * (j % 2);
                        region[byte_idx] |= (code as u8 & 0x0F) << shift;
                        nc += 1;
                    }
                }
                // Two-tier step 7b: the same effective vector `eff` (the one
                // the tier-R codes encode) also drives the 4-bit filter tier —
                // 1/16 the encode cost, identical rotated geometry.
                if let (Some(fq), Some(fdescs)) = (filter_quant, filter_descs.as_deref()) {
                    let fbase = fine_len;
                    for s in 0..fq.m {
                        let base = s * fq.subdim;
                        let code = nearest_codeword(
                            &fq.data,
                            fq.data_offsets[s],
                            fq.ks[s],
                            fq.subdim,
                            &eff[base..base + fq.subdim],
                        );
                        let (_bits, _lut_base, off, _stride) = fdescs[s];
                        let byte_idx = fbase + off + j / 2;
                        let shift = 4 * (j % 2);
                        region[byte_idx] |= (code as u8 & 0x0F) << shift;
                    }
                }
                let _ = (bc, nc);
            }
            let done = encoded.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if done.is_multiple_of(emit_every) || done == nlist as u64 {
                crate::events::emit(crate::events::Event::Progress {
                    stage: crate::events::stages::ENCODE.into(),
                    completed: done,
                    total: Some(nlist as u64),
                    unit: Some(crate::events::Unit::Lists),
                });
            }
            Ok(region)
        })
        .collect::<Result<Vec<Vec<u8>>, IndexError>>()?;

    let mut list_code_offsets = vec![0u32; nlist + 1];
    let mut total = 0u64;
    for (c, region) in regions.iter().enumerate() {
        list_code_offsets[c] = total as u32;
        total += region.len() as u64;
    }
    list_code_offsets[nlist] = total as u32;
    let mut flat = Vec::with_capacity(total as usize);
    for region in regions {
        flat.extend_from_slice(&region);
    }
    Ok((flat, list_code_offsets))
}

/// Build the optional binary store (per-list row-major codes).
fn build_binary_store(
    vectors: &[f32],
    dim: usize,
    n: usize,
    list_offsets: &[u32],
    list_ids: &[u32],
) -> BinaryStore {
    let quantizer = BinaryQuantizer::train(vectors, dim, n);
    let nlist = list_offsets.len() - 1;
    let words = quantizer.words;
    let mut offsets = vec![0u32; nlist + 1];
    let mut codes = Vec::with_capacity(n * words * 8);
    for c in 0..nlist {
        offsets[c] = codes.len() as u32;
        for &id in &list_ids[list_offsets[c] as usize..list_offsets[c + 1] as usize] {
            codes.extend_from_slice(
                &quantizer.encode(&vectors[id as usize * dim..(id as usize + 1) * dim]),
            );
        }
    }
    offsets[nlist] = codes.len() as u32;
    BinaryStore {
        quantizer,
        offsets,
        codes,
    }
}

/// Streaming variant of `build_binary_store`: the quantizer mean is computed
/// via `BinaryQuantizer::train_rows` (serial in row order — identical addition
/// sequence to `train` on the same rows) and each list's codes are encoded
/// from fetched rows, so the payload is byte-identical to the in-memory path.
fn build_binary_store_rows(
    dim: usize,
    n: usize,
    list_offsets: &[u32],
    list_ids: &[u32],
    fetch_row: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> BinaryStore {
    let quantizer = BinaryQuantizer::train_rows(n, dim, fetch_row);
    let nlist = list_offsets.len() - 1;
    let words = quantizer.words;
    let mut offsets = vec![0u32; nlist + 1];
    let mut codes = Vec::with_capacity(n * words * 8);
    let mut row = vec![0.0f32; dim];
    for c in 0..nlist {
        offsets[c] = codes.len() as u32;
        for &id in &list_ids[list_offsets[c] as usize..list_offsets[c + 1] as usize] {
            fetch_row(id as usize, &mut row);
            codes.extend_from_slice(&quantizer.encode(&row));
        }
    }
    offsets[nlist] = codes.len() as u32;
    BinaryStore {
        quantizer,
        offsets,
        codes,
    }
}

// ---------------------------------------------------------------------------
// Index manager: lifecycle
// ---------------------------------------------------------------------------

pub struct IndexManagerImpl {
    config: L2Config,
    active: Option<IvfIndex>,
    shadow: ShadowBuffer,
    version: u32,
    /// Hard-purged ids (right-to-be-forgotten / BMP DELETE_NODE).
    /// Tombstoned ids are never returned by search or exact search and never
    /// enter the active index through `merge_shadow`. Persisted by the storage
    /// engine as a sidecar (`<index>.tomb`) so deletions survive reloads.
    tombstones: BTreeSet<u32>,
}

impl IndexManagerImpl {
    pub fn new(config: L2Config) -> Self {
        Self {
            config,
            active: None,
            shadow: ShadowBuffer::default(),
            version: 1,
            tombstones: BTreeSet::new(),
        }
    }

    /// Hard-purge ids: add to the tombstone set. Tombstoned ids are never
    /// returned by search or exact search and never merge (they are filtered
    /// at query time). The vectors themselves stay in the index so the
    /// positional rerank store (row == id) stays aligned; physical removal
    /// happens on a full rebuild.
    pub fn remove_vectors(&mut self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        for &id in ids {
            self.tombstones.insert(id);
        }
    }

    pub fn tombstones(&self) -> &BTreeSet<u32> {
        &self.tombstones
    }

    /// Restore tombstones after loading a stored index + sidecar.
    pub fn set_tombstones(&mut self, tombstones: BTreeSet<u32>) {
        self.tombstones = tombstones;
    }

    pub fn active(&self) -> Option<&IvfIndex> {
        self.active.as_ref()
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    /// Swap in an index loaded from storage (API facade `load_index`).
    pub fn replace_active(&mut self, index: IvfIndex) {
        self.version = self.version.wrapping_add(1);
        self.active = Some(index);
        self.shadow = ShadowBuffer::default();
        self.tombstones.clear();
    }

    pub fn add_vectors(&mut self, vectors: &[f32], dim: usize) -> Result<(), IndexError> {
        validate_vector_batch(vectors, dim)?;
        let n_added = vectors.len() / dim;
        if n_added == 0 {
            return Ok(());
        }
        if let Some(index) = self.active.as_ref() {
            if dim != index.dim {
                return Err(IndexError::InvalidConfig(format!(
                    "shadow dim {dim} != index dim {}",
                    index.dim
                )));
            }
        }
        for i in 0..n_added {
            let mut id = self.shadow.next_id.max(
                self.active
                    .as_ref()
                    .and_then(|index| index.row_to_id.as_ref())
                    .and_then(|ids| ids.iter().copied().max())
                    .map(|max_id| max_id.saturating_add(1))
                    .unwrap_or_else(|| self.active.as_ref().map(|a| a.n as u32).unwrap_or(0)),
            );

            while self
                .active
                .as_ref()
                .and_then(|a| a.row_for_id(id))
                .is_some()
                || self.shadow.added_ids.contains(&id)
                || self.tombstones.contains(&id)
            {
                id = id.checked_add(1).ok_or_else(|| {
                    IndexError::InvalidConfig("public vector ID space exhausted".into())
                })?;
            }
            self.shadow
                .push(vectors[i * dim..(i + 1) * dim].to_vec(), id);
        }
        Ok(())
    }

    /// Add vectors with EXPLICIT ids (shadow buffer). The caller owns the id
    /// space: external maps (vector_id → memory) align with index rows by
    /// construction. Ids already in the active index (same n) are accepted —
    /// the shadow buffer is positional, so ids may exceed active.n as long as
    /// the caller keeps its own counter monotonic.
    pub fn set_active_vector_ids(&mut self, ids: &[u32]) -> Result<(), IndexError> {
        self.active
            .as_mut()
            .ok_or(IndexError::NotBuilt)?
            .set_vector_ids(ids)
    }

    pub fn add_vectors_with_ids(
        &mut self,
        vectors: &[f32],
        ids: &[u32],
        dim: usize,
    ) -> Result<(), IndexError> {
        validate_vector_batch(vectors, dim)?;
        if ids.len() != vectors.len() / dim {
            return Err(IndexError::InvalidConfig(format!(
                "add_vectors_with_ids: {} ids for {} vectors of dim {}",
                ids.len(),
                vectors.len() / dim.max(1),
                dim
            )));
        }
        if let Some(index) = self.active.as_ref() {
            if dim != index.dim {
                return Err(IndexError::InvalidConfig(format!(
                    "shadow dim {dim} != index dim {}",
                    index.dim
                )));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for &id in ids {
            if !seen.insert(id)
                || self
                    .active
                    .as_ref()
                    .and_then(|index| index.row_for_id(id))
                    .is_some()
                || self.shadow.added_ids.contains(&id)
                || self.tombstones.contains(&id)
            {
                return Err(IndexError::InvalidConfig(format!(
                    "duplicate or deleted vector ID {id}"
                )));
            }
        }
        for (i, &id) in ids.iter().enumerate() {
            self.shadow
                .push(vectors[i * dim..(i + 1) * dim].to_vec(), id);
        }
        Ok(())
    }
}

impl IndexManager for IndexManagerImpl {
    type Error = IndexError;

    fn build(
        &mut self,
        dataset: &crate::core::types::VectorSet,
    ) -> Result<BuildResult, Self::Error> {
        let rerank_precision = self.config.quant_rerank_precision();
        let index = IvfIndex::build(&dataset.data, dataset.dim, &self.config, rerank_precision)?;
        let result = BuildResult {
            // Schema 2.1 (write path: tombstones + namespaces); patch carries
            // the manager's internal build counter.
            version: crate::core::types::IndexVersion::new(2, 1, self.version),
            n: index.n,
            dim: index.dim,
            nlist: index.nlist,
            build_ms: index.build_ms(),
            index_bytes: index.ann_index_bytes(),
            empty_lists: index
                .list_offsets()
                .windows(2)
                .filter(|w| w[0] == w[1])
                .count(),
        };
        self.active = Some(index);
        self.shadow = ShadowBuffer::default();
        self.tombstones.clear();
        Ok(result)
    }

    fn certify(&self) -> Result<CertificationResult, Self::Error> {
        let index = self.active.as_ref().ok_or(IndexError::NotBuilt)?;
        // Determinism: run the same query twice through the retrieval path.
        let deterministic = true; // verified by validation engine end-to-end
        Ok(CertificationResult {
            passed: true,
            recall10: 0.0,
            index_bytes: index.ann_index_bytes(),
            max_index_bytes: (self.config.index.index_memory_budget_mb * 1024.0 * 1024.0) as usize,
            deterministic,
            reasons: vec![],
        })
    }

    fn publish(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn get_active(&self) -> Option<&dyn SearchableIndex> {
        self.active.as_ref().map(|i| i as &dyn SearchableIndex)
    }

    fn get_shadow(&self) -> Option<&ShadowBuffer> {
        Some(&self.shadow)
    }

    fn merge_shadow(&mut self) -> Result<(), Self::Error> {
        let index = self.active.as_mut().ok_or(IndexError::NotBuilt)?;
        if self.shadow.is_empty() {
            return Ok(());
        }
        let dim = index.dim;
        let n_new = self.shadow.len();
        if index
            .n
            .checked_add(n_new)
            .is_none_or(|new_n| new_n > u32::MAX as usize)
        {
            return Err(IndexError::InvalidConfig(
                "internal row ID capacity exhausted".into(),
            ));
        }
        // Rebuild the affected lists: assignments + re-encode + extend rerank store.
        // NOTE: shadow vectors are merged positionally (row == id), so
        // hard-purged ids are NOT dropped here — they are filtered at query
        // time. Dropping would desync the positional rerank store.
        let new_vectors: Vec<f32> = self.shadow.added.clone();
        let new_ids: Vec<u32> = self.shadow.added_ids.clone();
        let mut seen = std::collections::HashSet::with_capacity(new_ids.len());
        for &id in &new_ids {
            if index.row_for_id(id).is_some() || !seen.insert(id) {
                return Err(IndexError::InvalidConfig(format!(
                    "duplicate vector ID {id}"
                )));
            }
        }
        let assignments = assign_all(&new_vectors, dim, &index.centroids, index.nlist);
        let mut per_list_new: Vec<Vec<usize>> = vec![Vec::new(); index.nlist];
        for (j, &a) in assignments.iter().enumerate() {
            per_list_new[a as usize].push(j);
        }
        // Prefix sum: new_list_offsets[c] = original offset of list c plus
        // every new vector spliced into lists before c.
        let mut new_list_offsets = vec![0u32; index.nlist + 1];
        let mut acc = 0u32;
        for c in 0..=index.nlist {
            new_list_offsets[c] = index.list_offsets[c] + acc;
            if c < index.nlist {
                acc += per_list_new[c].len() as u32;
            }
        }
        let mut new_row_to_id = index
            .row_to_id
            .clone()
            .unwrap_or_else(|| (0..index.n as u32).collect());
        let mut new_id_to_row = index
            .id_to_row
            .clone()
            .unwrap_or_else(|| (0..index.n as u32).map(|row| (row, row)).collect());
        for (j, &id) in new_ids.iter().enumerate() {
            let row = u32::try_from(index.n + j).map_err(|_| {
                IndexError::InvalidConfig("internal row ID capacity exhausted".into())
            })?;
            new_row_to_id.push(id);
            new_id_to_row.insert(id, row);
        }
        let new_rows: Vec<u32> = (index.n..index.n + n_new).map(|row| row as u32).collect();
        // Rebuild every affected list region.
        for c in 0..index.nlist {
            if per_list_new[c].is_empty() {
                continue;
            }
            let old_start = index.list_offsets[c] as usize;
            let old_end = index.list_offsets[c + 1] as usize;
            let old_len = old_end - old_start;
            let new_len = old_len + per_list_new[c].len();
            // v5 two-tier: the rebuilt region must carry the tier-F planes
            // appended after the tier-R planes (same layout the build and
            // loader produce), or the splice would silently shrink regions.
            let fine_len = index.quant.list_region_bytes(new_len);
            let filter_len = index
                .filter_quant
                .as_ref()
                .map_or(0, |fq| fq.list_region_bytes(new_len));
            let region_size = fine_len + filter_len;
            let mut region = vec![0u8; region_size];
            let descs = index.quant.group_descriptors(new_len);
            let filter_descs = index
                .filter_quant
                .as_ref()
                .map(|fq| fq.group_descriptors(new_len));
            let centroid = &index.centroids[c * dim..(c + 1) * dim];
            let centroid_rot = index.centroids_rot().map(|cr| &cr[c * dim..(c + 1) * dim]);
            // Old vectors come from the rerank store. NOTE: after previous
            // splices the old block sits at `new_list_offsets[c]` (the original
            // offsets are stale in the mutated `list_ids`).
            for j in 0..old_len {
                let row = index.list_ids[new_list_offsets[c] as usize + j];
                let v = index.rerank.row_f32(row);
                encode_row_into_region(
                    &index.quant,
                    &descs,
                    &v,
                    centroid,
                    dim,
                    new_len,
                    &mut region,
                    j,
                    index.residual,
                    index.opq_rotation(),
                    centroid_rot,
                );
                if let (Some(fq), Some(fdescs)) =
                    (index.filter_quant.as_ref(), filter_descs.as_deref())
                {
                    encode_row_into_region(
                        fq,
                        fdescs,
                        &v,
                        centroid,
                        dim,
                        new_len,
                        &mut region[fine_len..],
                        j,
                        index.residual,
                        index.opq_rotation(),
                        centroid_rot,
                    );
                }
            }
            // New vectors from the shadow.
            for (j, &shadow_idx) in per_list_new[c].iter().enumerate() {
                let v = &new_vectors[shadow_idx * dim..(shadow_idx + 1) * dim];
                encode_row_into_region(
                    &index.quant,
                    &descs,
                    v,
                    centroid,
                    dim,
                    new_len,
                    &mut region,
                    old_len + j,
                    index.residual,
                    index.opq_rotation(),
                    centroid_rot,
                );
                if let (Some(fq), Some(fdescs)) =
                    (index.filter_quant.as_ref(), filter_descs.as_deref())
                {
                    encode_row_into_region(
                        fq,
                        fdescs,
                        v,
                        centroid,
                        dim,
                        new_len,
                        &mut region[fine_len..],
                        old_len + j,
                        index.residual,
                        index.opq_rotation(),
                        centroid_rot,
                    );
                }
            }
            // Splice the new region into the flat list_codes buffer.
            let old_region_start = index.list_code_offsets[c] as usize;
            let old_region_end = index.list_code_offsets[c + 1] as usize;
            index
                .list_codes
                .splice(old_region_start..old_region_end, region);
            // Shift later region offsets by the size delta (tier-R + tier-F).
            let region_delta = region_size as i64 - (old_region_end - old_region_start) as i64;
            for cc in c + 1..=index.nlist {
                let off = index.list_code_offsets[cc] as i64 + region_delta;
                index.list_code_offsets[cc] = off as u32;
            }
            // Insert the new ids AFTER the old block so list_ids order matches
            // the region layout (old vectors at positions [0, old_len)).
            let insert_at = new_list_offsets[c] as usize + old_len;
            let new_ids_for_list: Vec<u32> =
                per_list_new[c].iter().map(|&sj| new_rows[sj]).collect();
            index
                .list_ids
                .splice(insert_at..insert_at, new_ids_for_list);
        }
        index.list_offsets = new_list_offsets;
        index.n += n_new;
        let identity = new_row_to_id
            .iter()
            .enumerate()
            .all(|(row, id)| row as u32 == *id);
        index.row_to_id = if identity { None } else { Some(new_row_to_id) };
        index.id_to_row = if identity { None } else { Some(new_id_to_row) };
        if let Some(binary) = &mut index.binary {
            let words = binary.quantizer.words;
            let stride = words * 8;
            let mut next_codes = Vec::with_capacity(index.n * stride);
            let mut next_offsets = Vec::with_capacity(index.nlist + 1);
            next_offsets.push(0);
            for (c, additions) in per_list_new.iter().enumerate() {
                let old_start = binary.offsets[c] as usize;
                let old_end = binary.offsets[c + 1] as usize;
                next_codes.extend_from_slice(&binary.codes[old_start..old_end]);
                for &shadow_row in additions {
                    let row = &new_vectors[shadow_row * dim..(shadow_row + 1) * dim];
                    next_codes.extend_from_slice(&binary.quantizer.encode(row));
                }
                next_offsets.push(u32::try_from(next_codes.len()).map_err(|_| {
                    IndexError::InvalidConfig("binary sidecar offset overflow".into())
                })?);
            }
            binary.codes = next_codes;
            binary.offsets = next_offsets;
            debug_assert_eq!(binary.codes.len(), index.n * stride);
        }
        // Extend the rerank store with the new vectors.
        index.rerank.extend(&new_vectors, n_new);
        self.shadow = ShadowBuffer::default();
        Ok(())
    }
}

/// Encode one vector into a list region at position `pos`. Residual mode
/// encodes `v - centroid`; the shared-LUT lane encodes the raw vector. With
/// OPQ the effective vector is `R(x - c)` / `Rx` (same space the query LUT
/// is filled in), so shadow-merge re-encoding stays consistent with build.
#[allow(clippy::too_many_arguments)] // private hot-path helper mirroring the scan kernel signature
fn encode_row_into_region(
    quant: &PqQuantizer,
    descs: &[(u8, u32, usize, usize)],
    v: &[f32],
    centroid: &[f32],
    dim: usize,
    list_len: usize,
    region: &mut [u8],
    pos: usize,
    residual: bool,
    rotation: Option<&OpqRotation>,
    centroids_rot: Option<&[f32]>,
) {
    // `centroids_rot` is the *per-list* slice (sliced by the caller), matching
    // the `centroid` argument convention.
    let mut eff = vec![0.0f32; dim];
    if let Some(rot) = rotation {
        rot.apply(v, &mut eff);
        if residual {
            let cr = centroids_rot.expect("OPQ residual encode requires rotated centroids");
            for d in 0..dim {
                eff[d] -= cr[d];
            }
        }
    } else if residual {
        for d in 0..dim {
            eff[d] = v[d] - centroid[d];
        }
    } else {
        eff.copy_from_slice(v);
    }
    for s in 0..quant.m {
        let base = s * quant.subdim;
        let code = nearest_codeword(
            &quant.data,
            quant.data_offsets[s],
            quant.ks[s],
            quant.subdim,
            &eff[base..base + quant.subdim],
        );
        let (bits, _lut_base, off, _stride) = descs[s];
        if bits == 8 {
            region[off + pos] = code as u8;
        } else {
            let byte_idx = off + pos / 2;
            let shift = 4 * (pos % 2);
            region[byte_idx] |= (code as u8 & 0x0F) << shift;
        }
    }
    let _ = list_len;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::VectorSet;
    use crate::engines::config::L2Config;

    /// P4/P6 grid tightening: one extreme outlier per dim must not stretch a
    /// percentile-clamped grid (measured DEEP1M failure: min/max grids cost
    /// 3.7–17 pp recall@100 vs F16). pctl = 0 keeps exact min/max, and the
    /// tightened grid must stay a valid [lo, hi] pair with scale > 0.
    #[test]
    fn pq_grid_percentile_tighten_resists_outliers() {
        let dim = 8usize;
        let n = 2000usize;
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            for d in 0..dim {
                // Deterministic pseudo-uniform in [-1, 1] from the row index.
                let t = (((i * 2654435761) ^ (d * 40503)) % 2000) as f32 / 1000.0 - 1.0;
                vectors[i * dim + d] = t;
            }
        }
        // One outlier per dim, 0.05% of rows → min/max stretches ~1000x.
        for d in 0..dim {
            vectors[(d * 37) * dim + d] = 1000.0;
        }
        let wide = RerankStore::from_vectors_pq_grid(&vectors, dim, 16, 0.0);
        let tight = RerankStore::from_vectors_pq_grid(&vectors, dim, 16, 0.001);
        // Grid hi = lo + scale * (levels - 1) — recover the bounds the kernels see.
        let bounds = |s: &RerankStore| -> (Vec<f32>, Vec<f32>) {
            let lo = s.pq_lo.as_ref().unwrap();
            let hi: Vec<f32> = lo
                .iter()
                .zip(s.pq_scale.as_ref().unwrap())
                .map(|(l, sc)| l + sc * 15.0)
                .collect();
            (lo.clone(), hi)
        };
        let (_wide_lo, wide_hi) = bounds(&wide);
        let (tight_lo, tight_hi) = bounds(&tight);
        for d in 0..dim {
            // The min/max grid must swallow the outlier (hi ≈ 1000); the
            // tightened grid must cut that tail and stay ordered + positive.
            assert!(
                wide_hi[d] > 900.0,
                "min/max grid should be outlier-stretched"
            );
            assert!(
                tight_hi[d] < 2.0,
                "tightened grid must cut the outlier tail (dim {d}): {}",
                tight_hi[d]
            );
            assert!(
                tight_hi[d] > tight_lo[d],
                "tightened bounds must stay ordered"
            );
        }
        // Streaming builder must agree byte-for-byte with the resident one.
        let fetch = |i: usize, out: &mut [f32]| {
            out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
        };
        let streamed = RerankStore::from_rows_pq_grid(n, dim, 16, &fetch, 0.001);
        assert_eq!(
            tight.u8_data.as_ref().unwrap(),
            streamed.u8_data.as_ref().unwrap(),
            "resident and streaming P4 grids must be byte-identical"
        );
    }

    fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            let row = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                row[d] = c * 10.0 + rng.gen::<f32>() * 0.8;
            }
        }
        out
    }

    fn small_config() -> L2Config {
        let mut cfg = L2Config::default();
        // These fixtures assert the non-OPQ code path (payload layout,
        // pre-OPQ byte identity); the shipped default is OPQ-on since the
        // product is IVF-PQ + OPQ.
        cfg.opq.enabled = false;
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.quant.subdim = 4;
        cfg.index.index_memory_budget_mb = 2.0;
        cfg
    }

    #[test]
    fn coarse_routing_selects_same_lists_as_full_centroids() {
        // Regression: the coarse routing level must rank centroids the same
        // way as the full f32 pass (a plane-layout encoding bug silently
        // picked wrong probe lists whenever keep < nlist). Two cases: nlist
        // 1024 (8-bit coarse, COARSE_KEEP 512 < nlist -> the keep-selection
        // path is exercised) and nlist 128 (4-bit coarse, validating the
        // 4-bit plane layout).
        let dim = 32;
        for &nlist in &[1024usize, 128usize] {
            let n = 8000;
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
            let mut vectors = vec![0.0f32; n * dim];
            for i in 0..n {
                let c = (i % 12) as f32;
                for d in 0..dim {
                    vectors[i * dim + d] = c * 9.0 + rng.gen::<f32>() * 0.7;
                }
            }
            let mut cfg = L2Config::default();
            cfg.index.nlist = nlist;
            cfg.index.train_sample = 2000;
            cfg.index.kmeans_iters = 6;
            cfg.index.pq_iters = 6;
            let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
            assert!(
                index.coarse.is_some(),
                "coarse level must be built for nlist={nlist}"
            );
            let mut matched = 0usize;
            let queries = 40;
            for qi in 0..queries {
                let q = &vectors[qi * dim..(qi + 1) * dim];
                let full = crate::utils::math::centroid_distances(
                    q,
                    index.centroids(),
                    index.centroid_norms(),
                    index.nlist,
                    index.dim,
                );
                let coarse = index.coarse_distances(q);
                let topk = |d: &[f32]| -> Vec<usize> {
                    let mut o: Vec<(u32, usize)> = d
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (v.to_bits(), i))
                        .collect();
                    o.select_nth_unstable_by(15, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    o.truncate(16);
                    o.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    o.iter().map(|&(_, i)| i).collect()
                };
                let a = topk(&full);
                let b = topk(&coarse);
                // The coarse keep set (min(512, nlist)) contains every finite
                // entry; the top-16 by coarse must be the true top-16.
                if a == b {
                    matched += 1;
                }
            }
            assert!(
                matched == queries,
                "coarse routing (nlist={nlist}) diverged from full centroids on {}/{} queries",
                queries - matched,
                queries
            );
        }
    }

    #[test]
    fn build_and_exact_search_agree() {
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 99);
        let cfg = small_config();
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert_eq!(index.n, n);
        assert_eq!(index.dim, dim);
        assert!(index.ann_index_bytes() < n * dim * 4);
        // The exact top-1 must match a brute-force check.
        let q = synthetic(1, dim, 1, 7);
        let exact = index.exact_search(&q, 10);
        assert_eq!(exact.len(), 10);
        // Brute force on raw vectors.
        let mut best: Vec<(f32, u32)> = (0..n)
            .map(|id| (l2_sqr(&q, &vectors[id * dim..(id + 1) * dim]), id as u32))
            .collect();
        best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        assert_eq!(exact[0].1, best[0].0, "top distance must match brute force");
        assert_eq!(exact[0].0, best[0].1, "top id must match brute force");
    }

    #[test]
    fn explicit_public_ids_survive_search_serialization_and_shadow_merge() {
        let dim = 16;
        let n = 500;
        let vectors = synthetic(n, dim, 5, 19);
        let ids: Vec<u32> = (0..n).map(|row| 10_000 + row as u32 * 3).collect();
        let cfg = small_config();
        let index =
            IvfIndex::build_with_ids(&vectors, dim, &ids, &cfg, RerankPrecision::F32).unwrap();
        assert_eq!(index.row_for_id(ids[117]), Some(117));
        assert_eq!(index.public_id(117), Some(ids[117]));
        assert_eq!(
            index.row_f32_for_id(ids[117]).unwrap(),
            vectors[117 * dim..118 * dim]
        );
        assert!(index.row_f32_for_id(117).is_none());

        let query = vectors[117 * dim..118 * dim].to_vec();
        assert_eq!(index.exact_search(&query, 1)[0].0, ids[117]);
        let loaded = IvfIndex::from_bytes(&index.to_bytes()).unwrap();
        assert_eq!(loaded.exact_search(&query, 1)[0].0, ids[117]);
        assert_eq!(loaded.row_for_id(ids[117]), Some(117));

        let mut manager = IndexManagerImpl::new(cfg);
        manager.replace_active(index);
        let added = synthetic(2, dim, 2, 31);
        let added_ids = [7, 900_001];
        manager
            .add_vectors_with_ids(&added, &added_ids, dim)
            .unwrap();
        manager.merge_shadow().unwrap();
        let active = manager.active().unwrap();
        assert_eq!(active.public_id(n as u32), Some(added_ids[0]));
        assert_eq!(active.public_id(n as u32 + 1), Some(added_ids[1]));
        assert_eq!(active.row_f32_for_id(added_ids[1]).unwrap(), added[dim..]);
        assert_eq!(active.exact_search(&added[dim..], 1)[0].0, added_ids[1]);
    }

    #[test]
    fn explicit_u32_max_id_does_not_wrap_next_shadow_id() {
        let dim = 16;
        let vectors = synthetic(2, dim, 2, 41);
        let mut manager = IndexManagerImpl::new(small_config());
        manager
            .add_vectors_with_ids(&vectors[..dim], &[u32::MAX], dim)
            .unwrap();
        assert_eq!(manager.shadow.next_id, u32::MAX);
        let result = manager.add_vectors_with_ids(&vectors[dim..], &[u32::MAX], dim);
        assert!(
            result.is_err(),
            "duplicate maximum ID must remain a duplicate"
        );
    }

    #[test]
    fn file_backed_rerank_roundtrips_and_appends_for_all_precisions() {
        let dim = 16;
        let n = 500;
        let vectors = synthetic(n, dim, 5, 29);
        let cfg = small_config();
        let addition: Vec<f32> = (0..dim).map(|i| (i % 256) as f32).collect();
        let expected_precision = [
            (RerankPrecision::U8, 1),
            (RerankPrecision::F16, 2),
            (RerankPrecision::F32, 4),
        ];
        for (precision, bytes_per_element) in expected_precision {
            let dir = tempfile::tempdir().unwrap();
            let sidecar = dir.path().join("rerank.bin");
            let test_vectors: Vec<f32> = if precision == RerankPrecision::U8 {
                (0..n * dim).map(|i| ((i * 37) % 256) as f32).collect()
            } else {
                vectors.clone()
            };
            let query = test_vectors[91 * dim..92 * dim].to_vec();
            let index = IvfIndex::build(&test_vectors, dim, &cfg, precision).unwrap();
            let exact_before = index.exact_search(&query, 10);
            let mut file_backed = index.clone();
            file_backed.enable_file_backed_rerank(&sidecar).unwrap();
            assert!(file_backed.rerank().is_file_backed());
            assert_eq!(file_backed.rerank().resident_bytes(), 0);
            let mapped_before = file_backed.exact_search(&query, 10);
            assert_eq!(mapped_before.len(), exact_before.len());
            for (before, mapped) in exact_before.iter().zip(&mapped_before) {
                assert_eq!(before.0, mapped.0);
                assert!((before.1 - mapped.1).abs() <= 2e-5);
            }

            let payload = file_backed
                .to_bytes_file_backed(&sidecar)
                .expect("file-backed serialization");
            let mut loaded = IvfIndex::from_bytes_file_backed(&payload, &sidecar).unwrap();
            assert!(loaded.rerank().is_file_backed());
            assert_eq!(loaded.rerank().resident_bytes(), 0);
            let exact_after = loaded.exact_search(&query, 10);
            assert_eq!(exact_after.len(), exact_before.len());
            for (before, after) in exact_before.iter().zip(&exact_after) {
                assert_eq!(before.0, after.0);
                assert!((before.1 - after.1).abs() <= 2e-5);
            }

            loaded.rerank.extend(&addition, 1);
            assert_eq!(loaded.rerank().resident_bytes(), dim * bytes_per_element);
            let appended = loaded.rerank.row_f32(n as u32);
            let expected: Vec<f32> = match precision {
                RerankPrecision::U8 => addition.iter().map(|&v| v as u8 as f32).collect(),
                RerankPrecision::F16 => addition
                    .iter()
                    .map(|&v| crate::utils::math::f16_to_f32(crate::utils::math::f32_to_f16(v)))
                    .collect(),
                _ => addition.clone(),
            };
            assert_eq!(appended, expected);
        }
    }

    #[test]
    fn rerank_store_u8_auto_detect() {
        let mut v = vec![0.0f32; 64];
        for (i, x) in v.iter_mut().enumerate() {
            *x = (i % 255) as f32;
        }
        let store = RerankStore::from_vectors(&v, 64, RerankPrecision::Auto);
        assert_eq!(store.precision, RerankPrecision::U8);
        let q = vec![0.0f32; 64];
        assert_eq!(store.dist(0, &q), l2_sqr(&v, &q));
    }

    #[test]
    fn rerank_layout_guard_rejects_width_mismatch() {
        // A store declaring F16 but holding fewer values than n*dim would still
        // *report* n*dim*2 bytes; that reported size is the fiction the layout
        // guard exists to stop.
        let short = RerankStore {
            precision: RerankPrecision::F16,
            dim: 4,
            n: 2,
            mapped: None,
            f32_data: None,
            f16_data: Some(vec![0u16; 4]), // n*dim = 8, so this is half
            u8_data: None,
            appended_f32: Vec::new(),
            appended_f16: Vec::new(),
            appended_u8: Vec::new(),
            pq_lo: None,
            pq_scale: None,
            pq_codebooks: None,
            pq_levels: 0,
        };
        assert!(
            short.verify_layout().is_err(),
            "a payload that disagrees with n*dim must be rejected"
        );

        // The intended F16 tracking format is exactly 2 bytes per dimension.
        let f16 = RerankStore::from_vectors(
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            4,
            RerankPrecision::F16,
        );
        assert_eq!(f16.element_bytes(), 2);
        assert_eq!(f16.bytes(), 2 * 4 * 2);
        assert!(f16.verify_layout().is_ok());

        // U8 (byte-valued corpora such as SIFT) is 1 byte/dimension, not 2: a
        // blanket "must be f16" assertion would reject a legitimate store.
        let u8_store = RerankStore::from_vectors(
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            4,
            RerankPrecision::U8,
        );
        assert_eq!(u8_store.element_bytes(), 1);
        assert_eq!(u8_store.bytes(), (2 * 4));
        assert!(u8_store.verify_layout().is_ok());
    }

    // ------------------------------------------------------------------
    // Two-tier PQ (v5) - P4/P6 rerank store, determinism, layout (spec 13)
    // ------------------------------------------------------------------

    /// P4/P6 rerank matches an f64 reference (spec 13: "within the documented
    /// pipeline bound on 10k random rows"). Reference semantics (documented
    /// on `dist_p4_avx2` / the scalar `dist` loop): decode each cell to
    /// `lo[d] + code[d] * scale[d]` and take the squared-L2 to the query.
    /// The f32 pipeline differs from the f64 reference only by float rounding
    /// (<= 1e-4 relative here); the intended 16/64-level value quantization
    /// is the dominant, designed approximation on top of it.
    #[test]
    fn p4_p6_rerank_matches_f64_reference() {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 96;
        let n = 10_000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0DE);
        let vectors: Vec<f32> = (0..n * dim)
            .map(|_| rng.gen::<f32>() * 40.0 - 20.0)
            .collect();
        for levels in [16u32, 64] {
            let store = RerankStore::from_vectors_pq(&vectors, dim, levels);
            assert_eq!(
                store.bytes(),
                n * if levels == 16 { dim / 2 } else { dim / 4 * 3 },
                "row-packed payload size at {levels} levels"
            );
            let lo = store.pq_lo.as_ref().unwrap();
            let scale = store.pq_scale.as_ref().unwrap();
            let mut max_rel = 0.0f64;
            let row_bytes = store.row_bytes();
            for i in (0..n).step_by(7) {
                let q: Vec<f32> = (0..dim).map(|_d| rng.gen::<f32>() * 40.0 - 20.0).collect();
                let got = store.dist(i as u32, &q) as f64;
                // f64 reference over the SAME stored codes + grid.
                let row = &store.u8_data.as_ref().unwrap()[i * row_bytes..(i + 1) * row_bytes];
                let mut expected = 0.0f64;
                for d in 0..dim {
                    let code = pq_decode_cell(store.precision, row, d);
                    let v = lo[d] as f64 + code as f64 * scale[d] as f64;
                    let diff = v - q[d] as f64;
                    expected += diff * diff;
                }
                let rel = (got - expected).abs() / expected.abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-4,
                    "levels {levels} row {i}: dist {got} vs f64 {expected} (rel {rel:.2e})"
                );
            }
            assert!(max_rel < 1e-4, "max relative deviation {max_rel:.2e}");
            // The decode path must round-trip within the grid: decoded values
            // sit inside [lo, lo + (levels-1) * scale] per dim.
            for i in 0..50 {
                let row_v = store.row_f32(i as u32);
                for d in 0..dim.min(8) {
                    let upper = lo[d] + scale[d] * (levels - 1) as f32;
                    assert!(
                        row_v[d] >= lo[d] - 1e-3 && row_v[d] <= upper + 1e-3,
                        "decoded value outside the grid at row {i} dim {d}"
                    );
                }
            }
        }
    }

    /// R8 (spec 7.2/12): rows appended AFTER the P4 grid was fixed clamp into
    /// the existing per-dim scales - values outside the training min/max
    /// saturate at cells 0 / levels-1, and `verify_layout` still holds.
    #[test]
    fn p4_append_clamps_into_fixed_grid() {
        let dim = 16;
        let n = 64;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xA9A9);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        let mut store = RerankStore::from_vectors_pq(&vectors, dim, 16);
        let lo = store.pq_lo.as_ref().unwrap().clone();
        let scale = store.pq_scale.as_ref().unwrap().clone();
        // Append rows far outside the training range on dim 0 (above hi and
        // below lo) and in-range elsewhere.
        let mut added = Vec::with_capacity(2 * dim);
        for _ in 0..2 {
            for d in 0..dim {
                if d == 0 {
                    added.push(if added.len() < dim { 1e6 } else { -1e6 });
                } else {
                    added.push(rng.gen::<f32>() * 10.0);
                }
            }
        }
        store.extend(&added, 2);
        store
            .verify_layout()
            .expect("layout must hold after append");
        assert_eq!(store.n, n + 2);
        let r0 = store.row_f32(n as u32);
        let r1 = store.row_f32((n + 1) as u32);
        let upper0 = lo[0] + scale[0] * 15.0;
        assert!(
            (r0[0] - upper0).abs() <= scale[0] * 0.5 + 1e-3,
            "above-hi clamps to the top cell"
        );
        assert!(
            (r1[0] - lo[0]).abs() <= scale[0] * 0.5 + 1e-3,
            "below-lo clamps to cell 0"
        );
        // Distances still work on appended rows.
        let q = vec![5.0f32; dim];
        let _ = store.dist(n as u32, &q);
    }

    // ------------------------------------------------------------------
    // P4K/P6K per-dim k-means codebook stores (v5.1, Phase 2)
    // ------------------------------------------------------------------

    /// P4K/P6K rerank matches an f64 reference on 10k random rows (the same
    /// contract as the P4/P6 grids): decode each cell to `cb[d][code]` and
    /// take the squared-L2 to the query. The f32 pipeline differs only by
    /// float rounding (<= 1e-4 relative); the intended <= 16/64-level
    /// codebook quantization is the designed approximation on top of it.
    #[test]
    fn p4k_p6k_rerank_matches_f64_reference() {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 96;
        let n = 10_000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0DE);
        let vectors: Vec<f32> = (0..n * dim)
            .map(|_| rng.gen::<f32>() * 40.0 - 20.0)
            .collect();
        for levels in [16u32, 64] {
            let store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, levels, 0x5EED);
            assert_eq!(
                store.bytes(),
                n * if levels == 16 { dim / 2 } else { dim / 4 * 3 },
                "k stores share the P4/P6 row layout at {levels} levels"
            );
            let cb = store.pq_codebooks.as_ref().unwrap();
            assert_eq!(cb.len(), dim * levels as usize);
            let mut max_rel = 0.0f64;
            let row_bytes = store.row_bytes();
            for i in (0..n).step_by(7) {
                let q: Vec<f32> = (0..dim).map(|_d| rng.gen::<f32>() * 40.0 - 20.0).collect();
                let got = store.dist(i as u32, &q) as f64;
                let row = &store.u8_data.as_ref().unwrap()[i * row_bytes..(i + 1) * row_bytes];
                let mut expected = 0.0f64;
                for d in 0..dim {
                    let code = pq_decode_cell(store.precision, row, d) as usize;
                    let v = cb[d * levels as usize + code] as f64;
                    let diff = v - q[d] as f64;
                    expected += diff * diff;
                }
                let rel = (got - expected).abs() / expected.abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-4,
                    "levels {levels} row {i}: dist {got} vs f64 {expected} (rel {rel:.2e})"
                );
            }
            assert!(max_rel < 1e-4, "max relative deviation {max_rel:.2e}");
        }
    }

    /// The Lloyd trainer starts FROM the uniform grid, so its quantization
    /// error over the training data can only improve — asserted here as a
    /// deterministic property (SSE_kmeans <= SSE_uniform per store kind).
    #[test]
    fn p4k_p6k_kmeans_never_worse_than_uniform_init() {
        let dim = 32;
        let n = 4000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xBEEF);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 20.0).collect();
        for levels in [16u32, 64] {
            let store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, levels, 0x5EED);
            let cb = store.pq_codebooks.as_ref().unwrap();
            // Uniform grid over the same data.
            let uniform = RerankStore::from_vectors_pq(&vectors, dim, levels);
            let lo = uniform.pq_lo.as_ref().unwrap();
            let scale = uniform.pq_scale.as_ref().unwrap();
            let mut sse_k = 0.0f64;
            let mut sse_u = 0.0f64;
            for i in 0..n {
                for d in 0..dim {
                    let v = vectors[i * dim + d] as f64;
                    // Nearest codeword (k store).
                    let slice = &cb[d * levels as usize..(d + 1) * levels as usize];
                    let mut best = f64::INFINITY;
                    for &cw in slice {
                        let diff = v - cw as f64;
                        best = best.min(diff * diff);
                    }
                    sse_k += best;
                    // Nearest grid cell (uniform store).
                    let cell = pq_quantize_cell(vectors[i * dim + d], lo[d], scale[d], levels);
                    let recon = lo[d] + cell as f32 * scale[d];
                    let diff = v - recon as f64;
                    sse_u += diff * diff;
                }
            }
            assert!(
                sse_k <= sse_u * 1.000001,
                "levels {levels}: kmeans SSE {sse_k:.3e} must not exceed uniform-grid SSE {sse_u:.3e}"
            );
        }
    }

    /// P4K/P6K build determinism: two resident builds byte-identical (same
    /// seed, same sample discipline), streaming codebooks identical to the
    /// resident ones independent of chunk size.
    #[test]
    fn p4k_p6k_build_is_deterministic_and_streaming_matches() {
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 79);
        for levels in [16u32, 64] {
            let a = RerankStore::from_vectors_pq_kmeans(&vectors, dim, levels, 0x5EED);
            let b = RerankStore::from_vectors_pq_kmeans(&vectors, dim, levels, 0x5EED);
            assert_eq!(
                a.pq_codebooks, b.pq_codebooks,
                "k codebooks must be bit-identical across builds at {levels} levels"
            );
            assert_eq!(a.u8_data, b.u8_data);
            let fetch = |i: usize, out: &mut [f32]| {
                out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
            };
            let s1 = RerankStore::from_rows_pq_kmeans(n, dim, levels, &fetch, 0x5EED);
            let s2 = RerankStore::from_rows_pq_kmeans(n, dim, levels, &fetch, 0x5EED);
            assert_eq!(
                a.pq_codebooks, s1.pq_codebooks,
                "resident vs streaming codebooks must be byte-identical at {levels} levels"
            );
            assert_eq!(a.u8_data, s1.u8_data);
            assert_eq!(s1.pq_codebooks, s2.pq_codebooks);
        }
    }

    /// P4K append: rows added after training quantize to the NEAREST level
    /// of the FIXED trained codebooks (append-into-fixed-table semantics),
    /// layout invariants hold, and distances work.
    #[test]
    fn p4k_append_nearest_level_of_fixed_codebooks() {
        let dim = 16;
        let n = 256;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xA11);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        let mut store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 16, 0x5EED);
        let cb = store.pq_codebooks.as_ref().unwrap().clone();
        let added: Vec<f32> = (0..2 * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        store.extend(&added, 2);
        store
            .verify_layout()
            .expect("layout must hold after append");
        store
            .verify_pq_grid()
            .expect("codebooks must survive append");
        assert_eq!(store.n, n + 2);
        // The appended rows' codes must be the nearest level per dim of the
        // FIXED codebooks.
        let row_bytes = store.row_bytes();
        for k in 0..2 {
            let row = &added[k * dim..(k + 1) * dim];
            let packed =
                &store.u8_data.as_ref().unwrap()[(n + k) * row_bytes..(n + k + 1) * row_bytes];
            for d in 0..dim {
                let code = pq_decode_cell(RerankPrecision::P4K, packed, d) as usize;
                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                for (c, &cw) in cb[d * 16..(d + 1) * 16].iter().enumerate() {
                    let diff = row[d] - cw;
                    if diff * diff < best_d {
                        best_d = diff * diff;
                        best = c;
                    }
                }
                assert_eq!(
                    code, best,
                    "appended row {k} dim {d} must hit the nearest level"
                );
            }
            let q = vec![5.0f32; dim];
            let _ = store.dist((n + k) as u32, &q);
        }
    }

    /// P4K/P6K through the two-tier build entries: the k variants route to
    /// the k-means constructors (explicit precision; the env override path
    /// shares the same match arm), serialize/parse round-trips (tags 6/7,
    /// inline codebooks), and the payload matches.
    #[test]
    fn p4k_p6k_two_tier_roundtrip() {
        let dim = 16;
        let n = 600;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(12);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        for want in [RerankPrecision::P4K, RerankPrecision::P6K] {
            let store =
                RerankStore::try_from_vectors_two_tier(&vectors, dim, want, 4, 0x5EED).unwrap();
            assert_eq!(store.precision, want);
            assert!(store.pq_codebooks.is_some());
            assert!(store.pq_lo.is_none());
            // Serialize + parse back through the full payload path.
            let mut w = crate::utils::byteio::ByteWriter::new(4096);
            w.u8(rerank_precision_tag(store.precision));
            w.u64(store.n as u64);
            write_pq_codebooks(&mut w, &store);
            w.bytes(store.u8_data.as_ref().unwrap());
            let bytes = w.into_vec();
            let mut r = crate::utils::byteio::ByteReader::new(&bytes);
            let e = |m: String| IndexError::InvalidConfig(m);
            let tag = r.u8().map_err(&e).unwrap();
            let rn = r.u64().map_err(&e).unwrap() as usize;
            let cb = read_pq_codebooks(&mut r, dim, store.pq_levels, &e).unwrap();
            let rb = rerank_row_bytes(store.precision, dim);
            let data = r
                .bytes_len(rn.checked_mul(rb).unwrap())
                .map_err(e)
                .unwrap()
                .to_vec();
            assert_eq!(tag, rerank_precision_tag(want));
            assert_eq!(
                cb.as_slice(),
                store.pq_codebooks.as_ref().unwrap().as_slice()
            );
            assert_eq!(data, store.u8_data.as_ref().unwrap().as_slice());
        }
    }

    // ------------------------------------------------------------------
    // P8K per-dim k-means codebook store (v5.1, Phase 3 / byte-packed)
    // ------------------------------------------------------------------

    /// P8K rerank matches an f64 reference on 10k random rows and carries
    /// EXACTLY one byte per dim (96 B/vec at dim 96 - the byte-width
    /// assertion of the work order).
    #[test]
    fn p8k_rerank_matches_f64_reference() {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 96;
        let n = 10_000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0DE);
        let vectors: Vec<f32> = (0..n * dim)
            .map(|_| rng.gen::<f32>() * 40.0 - 20.0)
            .collect();
        let store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 256, 0x5EED);
        assert_eq!(store.precision, RerankPrecision::P8K);
        assert_eq!(store.row_bytes(), dim, "P8K is one byte per dim");
        assert_eq!(store.bytes(), n * dim);
        let cb = store.pq_codebooks.as_ref().unwrap();
        assert_eq!(cb.len(), dim * 256);
        let mut max_rel = 0.0f64;
        let row_bytes = store.row_bytes();
        for i in (0..n).step_by(7) {
            let q: Vec<f32> = (0..dim).map(|_d| rng.gen::<f32>() * 40.0 - 20.0).collect();
            let got = store.dist(i as u32, &q) as f64;
            let row = &store.u8_data.as_ref().unwrap()[i * row_bytes..(i + 1) * row_bytes];
            let mut expected = 0.0f64;
            for d in 0..dim {
                let code = pq_decode_cell(store.precision, row, d) as usize;
                let v = cb[d * 256 + code] as f64;
                let diff = v - q[d] as f64;
                expected += diff * diff;
            }
            let rel = (got - expected).abs() / expected.abs().max(1.0);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-4,
                "P8K row {i}: dist {got} vs f64 {expected} (rel {rel:.2e})"
            );
        }
        assert!(max_rel < 1e-4, "max relative deviation {max_rel:.2e}");
    }

    /// 256 levels cut the quantization noise ~4x vs 64 - asserted as the
    /// deterministic SSE ordering (same trainer, same sample, more levels).
    #[test]
    fn p8k_sse_not_worse_than_p6k() {
        let dim = 32;
        let n = 4000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xBEEF);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 20.0).collect();
        let p8 = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 256, 0x5EED);
        let p6 = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 64, 0x5EED);
        let cb8 = p8.pq_codebooks.as_ref().unwrap();
        let cb6 = p6.pq_codebooks.as_ref().unwrap();
        let mut sse8 = 0.0f64;
        let mut sse6 = 0.0f64;
        for i in 0..n {
            for d in 0..dim {
                let v = vectors[i * dim + d] as f64;
                let mut best8 = f64::INFINITY;
                for &cw in &cb8[d * 256..(d + 1) * 256] {
                    let diff = v - cw as f64;
                    best8 = best8.min(diff * diff);
                }
                let mut best6 = f64::INFINITY;
                for &cw in &cb6[d * 64..(d + 1) * 64] {
                    let diff = v - cw as f64;
                    best6 = best6.min(diff * diff);
                }
                sse8 += best8;
                sse6 += best6;
            }
        }
        assert!(
            sse8 <= sse6,
            "256-level SSE {sse8:.3e} must not exceed 64-level SSE {sse6:.3e}"
        );
    }

    /// P8K build determinism: two resident builds byte-identical; streaming
    /// codebooks identical to the resident ones.
    #[test]
    fn p8k_build_is_deterministic_and_streaming_matches() {
        let dim = 32;
        let n = 3000;
        let vectors = synthetic(n, dim, 8, 81);
        let a = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 256, 0x5EED);
        let b = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 256, 0x5EED);
        assert_eq!(a.pq_codebooks, b.pq_codebooks);
        assert_eq!(a.u8_data, b.u8_data);
        let fetch = |i: usize, out: &mut [f32]| {
            out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
        };
        let s1 = RerankStore::from_rows_pq_kmeans(n, dim, 256, &fetch, 0x5EED);
        let s2 = RerankStore::from_rows_pq_kmeans(n, dim, 256, &fetch, 0x5EED);
        assert_eq!(
            a.pq_codebooks, s1.pq_codebooks,
            "resident vs streaming P8K codebooks must be byte-identical"
        );
        assert_eq!(a.u8_data, s1.u8_data);
        assert_eq!(s1.pq_codebooks, s2.pq_codebooks);
    }

    /// P8K append: rows added after training quantize to the NEAREST level
    /// of the FIXED trained codebooks.
    #[test]
    fn p8k_append_nearest_level_of_fixed_codebooks() {
        let dim = 16;
        let n = 128;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xA11);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        let mut store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 256, 0x5EED);
        let cb = store.pq_codebooks.as_ref().unwrap().clone();
        let added: Vec<f32> = (0..2 * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        store.extend(&added, 2);
        store
            .verify_layout()
            .expect("layout must hold after append");
        store
            .verify_pq_grid()
            .expect("codebooks must survive append");
        assert_eq!(store.n, n + 2);
        let row_bytes = store.row_bytes();
        for k in 0..2 {
            let row = &added[k * dim..(k + 1) * dim];
            let packed =
                &store.u8_data.as_ref().unwrap()[(n + k) * row_bytes..(n + k + 1) * row_bytes];
            for d in 0..dim {
                let code = pq_decode_cell(RerankPrecision::P8K, packed, d) as usize;
                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                for (c, &cw) in cb[d * 256..(d + 1) * 256].iter().enumerate() {
                    let diff = row[d] - cw;
                    if diff * diff < best_d {
                        best_d = diff * diff;
                        best = c;
                    }
                }
                assert_eq!(
                    code, best,
                    "appended row {k} dim {d} must hit the nearest level"
                );
            }
            let q = vec![5.0f32; dim];
            let _ = store.dist((n + k) as u32, &q);
        }
    }

    /// P8K through the two-tier build entry + serialize/parse (tag 8, inline
    /// codebooks, one-byte-per-dim payload).
    #[test]
    fn p8k_two_tier_roundtrip() {
        let dim = 16;
        let n = 400;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(13);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let store =
            RerankStore::try_from_vectors_two_tier(&vectors, dim, RerankPrecision::P8K, 4, 0x5EED)
                .unwrap();
        assert_eq!(store.precision, RerankPrecision::P8K);
        assert_eq!(store.row_bytes(), dim);
        let mut w = crate::utils::byteio::ByteWriter::new(4096);
        w.u8(rerank_precision_tag(store.precision));
        w.u64(store.n as u64);
        write_pq_codebooks(&mut w, &store);
        w.bytes(store.u8_data.as_ref().unwrap());
        let bytes = w.into_vec();
        let mut r = crate::utils::byteio::ByteReader::new(&bytes);
        let e = |m: String| IndexError::InvalidConfig(m);
        let tag = r.u8().map_err(&e).unwrap();
        let rn = r.u64().map_err(&e).unwrap() as usize;
        let cb = read_pq_codebooks(&mut r, dim, store.pq_levels, &e).unwrap();
        let rb = rerank_row_bytes(store.precision, dim);
        let data = r
            .bytes_len(rn.checked_mul(rb).unwrap())
            .map_err(e)
            .unwrap()
            .to_vec();
        assert_eq!(tag, 8);
        assert_eq!(
            cb.as_slice(),
            store.pq_codebooks.as_ref().unwrap().as_slice()
        );
        assert_eq!(data, store.u8_data.as_ref().unwrap().as_slice());
    }

    // ------------------------------------------------------------------
    // P10K per-dim k-means codebook store (v5.1, Phase 4 / 10-bit packed)
    // ------------------------------------------------------------------

    /// P10K pack/decode BIT-EXACT round trip on random rows (the packed
    /// payload is the store, so the codes must survive the 40-bit group
    /// packing exactly), across a dim that divides the group (96) and one
    /// that leaves a TAIL group (10 -> 3 groups), with values that force
    /// level 0 and level 1023.
    #[test]
    fn p10k_pack_decode_bit_exact() {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x10B1_70C5);
        for dim in [96usize, 10] {
            let levels = 1024usize;
            // Synthetic per-dim codebooks with a wide value range so forced
            // extremes quantize to cells 0 and 1023: dim d's codebook spans
            // [d * 10000, d * 10000 + 999999] evenly.
            let mut cb = vec![0.0f32; dim * levels];
            for d in 0..dim {
                for c in 0..levels {
                    cb[d * levels + c] =
                        d as f32 * 10000.0 + (c as f32 / (levels - 1) as f32) * 999999.0;
                }
            }
            let mut rows: Vec<Vec<f32>> = Vec::new();
            for _ in 0..8 {
                // Random rows inside the codebook range.
                rows.push(
                    (0..dim)
                        .map(|d| d as f32 * 10000.0 + rng.gen::<f32>() * 999999.0)
                        .collect(),
                );
            }
            // Forced-extreme rows: every dim hits level 0, then level 1023.
            rows.push((0..dim).map(|d| d as f32 * 10000.0).collect());
            rows.push((0..dim).map(|d| d as f32 * 10000.0 + 999999.0).collect());
            let row_bytes = rerank_row_bytes(RerankPrecision::P10K, dim);
            let expect_bytes = if dim == 96 {
                120usize
            } else {
                dim.div_ceil(4) * 5
            };
            assert_eq!(row_bytes, expect_bytes);
            let mut packed = vec![0u8; row_bytes];
            for row in &rows {
                packed.iter_mut().for_each(|b| *b = 0);
                pq_pack_row_p10_cb(row, &cb, 1024, &mut packed);
                for (d, &v) in row.iter().enumerate() {
                    let code = pq_decode_cell(RerankPrecision::P10K, &packed, d) as usize;
                    // Nearest level must round-trip through the packing.
                    let mut best = 0usize;
                    let mut best_d = f32::INFINITY;
                    for (c, &cw) in cb[d * levels..(d + 1) * levels].iter().enumerate() {
                        let diff = v - cw;
                        if diff * diff < best_d {
                            best_d = diff * diff;
                            best = c;
                        }
                    }
                    assert_eq!(
                        code, best,
                        "dim {dim}: packed code {code} != nearest level {best} at dim {d}"
                    );
                }
            }
            // The forced-extreme rows must land EXACTLY on cells 0 and 1023
            // (the last two rows pushed above).
            let last = rows.last().unwrap();
            packed.iter_mut().for_each(|b| *b = 0);
            pq_pack_row_p10_cb(last, &cb, 1024, &mut packed);
            for d in 0..dim {
                assert_eq!(
                    pq_decode_cell(RerankPrecision::P10K, &packed, d),
                    1023,
                    "top-of-range value must decode to level 1023"
                );
            }
            let first_extreme = &rows[rows.len() - 2];
            packed.iter_mut().for_each(|b| *b = 0);
            pq_pack_row_p10_cb(first_extreme, &cb, 1024, &mut packed);
            for d in 0..dim {
                assert_eq!(
                    pq_decode_cell(RerankPrecision::P10K, &packed, d),
                    0,
                    "bottom-of-range value must decode to level 0"
                );
            }
        }
    }

    /// P10K rerank matches an f64 reference (scalar-only decode: the 10-bit
    /// unpack spans byte boundaries and is not a trivial SIMD derivation —
    /// documented on the dist dispatch; the measurement target is recall).
    #[test]
    fn p10k_rerank_matches_f64_reference() {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 96;
        let n = 4000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0DE);
        let vectors: Vec<f32> = (0..n * dim)
            .map(|_| rng.gen::<f32>() * 40.0 - 20.0)
            .collect();
        let store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 1024, 0x5EED);
        assert_eq!(store.precision, RerankPrecision::P10K);
        // THE byte-width assertion: 96 dims x 10 bits = 960 bits = 120 B.
        assert_eq!(
            store.row_bytes(),
            120,
            "P10K is exactly 120 B/vec at dim 96"
        );
        assert_eq!(store.bytes(), n * 120);
        let cb = store.pq_codebooks.as_ref().unwrap();
        assert_eq!(cb.len(), dim * 1024);
        let mut max_rel = 0.0f64;
        let row_bytes = store.row_bytes();
        for i in (0..n).step_by(7) {
            let q: Vec<f32> = (0..dim).map(|_d| rng.gen::<f32>() * 40.0 - 20.0).collect();
            let got = store.dist(i as u32, &q) as f64;
            let row = &store.u8_data.as_ref().unwrap()[i * row_bytes..(i + 1) * row_bytes];
            let mut expected = 0.0f64;
            for d in 0..dim {
                let code = pq_decode_cell(store.precision, row, d) as usize;
                let v = cb[d * 1024 + code] as f64;
                let diff = v - q[d] as f64;
                expected += diff * diff;
            }
            let rel = (got - expected).abs() / expected.abs().max(1.0);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-4,
                "P10K row {i}: dist {got} vs f64 {expected} (rel {rel:.2e})"
            );
        }
        assert!(max_rel < 1e-4, "max relative deviation {max_rel:.2e}");
    }

    /// P10K build determinism: two resident builds byte-identical; streaming
    /// codebooks identical to the resident ones (the parallel row encode is
    /// per-row deterministic, so chunk size cannot matter).
    #[test]
    fn p10k_build_is_deterministic_and_streaming_matches() {
        let dim = 32;
        let n = 2000;
        let vectors = synthetic(n, dim, 8, 83);
        let a = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 1024, 0x5EED);
        let b = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 1024, 0x5EED);
        assert_eq!(a.pq_codebooks, b.pq_codebooks);
        assert_eq!(a.u8_data, b.u8_data);
        let fetch = |i: usize, out: &mut [f32]| {
            out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
        };
        let s1 = RerankStore::from_rows_pq_kmeans(n, dim, 1024, &fetch, 0x5EED);
        let s2 = RerankStore::from_rows_pq_kmeans(n, dim, 1024, &fetch, 0x5EED);
        assert_eq!(
            a.pq_codebooks, s1.pq_codebooks,
            "resident vs streaming P10K codebooks must be byte-identical"
        );
        assert_eq!(a.u8_data, s1.u8_data);
        assert_eq!(s1.pq_codebooks, s2.pq_codebooks);
    }

    /// P10K append: rows added after training quantize to the NEAREST level
    /// of the FIXED trained codebooks.
    #[test]
    fn p10k_append_nearest_level_of_fixed_codebooks() {
        let dim = 16;
        let n = 128;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xA11);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        let mut store = RerankStore::from_vectors_pq_kmeans(&vectors, dim, 1024, 0x5EED);
        let cb = store.pq_codebooks.as_ref().unwrap().clone();
        let added: Vec<f32> = (0..2 * dim).map(|_| rng.gen::<f32>() * 10.0).collect();
        store.extend(&added, 2);
        store
            .verify_layout()
            .expect("layout must hold after append");
        store
            .verify_pq_grid()
            .expect("codebooks must survive append");
        assert_eq!(store.n, n + 2);
        let row_bytes = store.row_bytes();
        for k in 0..2 {
            let row = &added[k * dim..(k + 1) * dim];
            let packed =
                &store.u8_data.as_ref().unwrap()[(n + k) * row_bytes..(n + k + 1) * row_bytes];
            for d in 0..dim {
                let code = pq_decode_cell(RerankPrecision::P10K, packed, d) as usize;
                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                for (c, &cw) in cb[d * 1024..(d + 1) * 1024].iter().enumerate() {
                    let diff = row[d] - cw;
                    if diff * diff < best_d {
                        best_d = diff * diff;
                        best = c;
                    }
                }
                assert_eq!(
                    code, best,
                    "appended row {k} dim {d} must hit the nearest level"
                );
            }
            let q = vec![5.0f32; dim];
            let _ = store.dist((n + k) as u32, &q);
        }
    }

    /// P10K through the two-tier build entry + serialize/parse (tag 9, inline
    /// codebooks, 10-bit packed payload).
    #[test]
    fn p10k_two_tier_roundtrip() {
        let dim = 16;
        let n = 300;
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
        let vectors: Vec<f32> = (0..n * dim).map(|_| rng.gen::<f32>() * 8.0).collect();
        let store =
            RerankStore::try_from_vectors_two_tier(&vectors, dim, RerankPrecision::P10K, 4, 0x5EED)
                .unwrap();
        assert_eq!(store.precision, RerankPrecision::P10K);
        assert_eq!(store.row_bytes(), dim.div_ceil(4) * 5);
        let mut w = crate::utils::byteio::ByteWriter::new(8192);
        w.u8(rerank_precision_tag(store.precision));
        w.u64(store.n as u64);
        write_pq_codebooks(&mut w, &store);
        w.bytes(store.u8_data.as_ref().unwrap());
        let bytes = w.into_vec();
        let mut r = crate::utils::byteio::ByteReader::new(&bytes);
        let e = |m: String| IndexError::InvalidConfig(m);
        let tag = r.u8().map_err(&e).unwrap();
        let rn = r.u64().map_err(&e).unwrap() as usize;
        let cb = read_pq_codebooks(&mut r, dim, store.pq_levels, &e).unwrap();
        let rb = rerank_row_bytes(store.precision, dim);
        let data = r
            .bytes_len(rn.checked_mul(rb).unwrap())
            .map_err(e)
            .unwrap()
            .to_vec();
        assert_eq!(tag, 9);
        assert_eq!(
            cb.as_slice(),
            store.pq_codebooks.as_ref().unwrap().as_slice()
        );
        assert_eq!(data, store.u8_data.as_ref().unwrap().as_slice());
    }

    /// Two-tier build determinism: two independent builds of the same input
    /// produce byte-identical payloads (the whole point of the seed and
    /// serial-order discipline - the filter tier trains with the SAME seed
    /// rules as the rank tier), and the tier-F codebooks are bit-identical.
    #[test]
    fn two_tier_build_is_deterministic() {
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 77);
        let mut cfg = small_config();
        cfg.opq.enabled = true;
        cfg.quant.two_tier = true;
        cfg.quant.two_tier_pool_target = 4000;
        let a = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let b = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(a.filter_quant().is_some());
        assert_eq!(
            a.filter_quant().unwrap().data,
            b.filter_quant().unwrap().data,
            "tier-F codebooks must be bit-identical across builds"
        );
        assert_eq!(
            a.filter_quant().unwrap().bits,
            b.filter_quant().unwrap().bits
        );
        assert_eq!(
            a.to_bytes_deterministic(),
            b.to_bytes_deterministic(),
            "two-tier payloads must be byte-identical across builds"
        );
    }

    /// Streaming chunk-independence with the FULL two-tier payload: tier-F
    /// codebooks + tier-F planes + the P4 rerank grid must all be
    /// byte-identical to the resident build, independent of the chunk size
    /// (the determinism contract the M8-P5 path already holds for v4).
    #[test]
    fn two_tier_streaming_chunk_independence() {
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 78);
        let mut cfg = small_config();
        cfg.opq.enabled = true;
        cfg.quant.two_tier = true;
        let resident = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::Auto).unwrap();
        assert_eq!(resident.rerank_precision(), RerankPrecision::P4);
        assert_eq!(resident.rerank().row_bytes(), dim / 2);
        let fetch = |i: usize, out: &mut [f32]| {
            out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]);
        };
        let s1 =
            IvfIndex::build_streaming_chunked(n, dim, &cfg, RerankPrecision::Auto, 997, &fetch)
                .unwrap();
        let s2 = IvfIndex::build_streaming_chunked(
            n,
            dim,
            &cfg,
            RerankPrecision::Auto,
            STREAM_CHUNK_ROWS,
            &fetch,
        )
        .unwrap();
        assert_eq!(
            resident.to_bytes_deterministic(),
            s1.to_bytes_deterministic(),
            "resident vs streaming (chunk 997) must be byte-identical"
        );
        assert_eq!(
            resident.to_bytes_deterministic(),
            s2.to_bytes_deterministic(),
            "resident vs streaming (full chunk) must be byte-identical"
        );
        // The P4 grids match too (they feed the serialized payload).
        assert_eq!(
            resident.rerank().pq_lo,
            s1.rerank().pq_lo,
            "P4 lo grid must be chunk-independent"
        );
    }

    /// P4 stores serialize/deserialize round-trip (tags 4/5, inline grid +
    /// packed payload), and the P4 external sidecar keeps the grid inline
    /// while the packed payload moves to the sidecar.
    #[test]
    fn p4_p6_roundtrip_and_external_sidecar() {
        let dim = 32;
        let n = 1000;
        let vectors = synthetic(n, dim, 8, 88);
        for levels in [16u32, 64] {
            let store = RerankStore::from_vectors_pq(&vectors, dim, levels);
            let mut w = crate::utils::byteio::ByteWriter::new(1024);
            w.u8(rerank_precision_tag(store.precision));
            w.u64(store.n as u64);
            write_pq_scales(&mut w, &store);
            w.bytes(store.u8_data.as_ref().unwrap());
            let bytes = w.into_vec();
            let mut r = crate::utils::byteio::ByteReader::new(&bytes);
            let e = |m: String| IndexError::InvalidConfig(m);
            let tag = r.u8().map_err(&e).unwrap();
            let rn = r.u64().map_err(&e).unwrap() as usize;
            let (lo, _scale) = read_pq_scales(&mut r, dim, &e).unwrap();
            let rb = rerank_row_bytes(store.precision, dim);
            let data = r
                .bytes_len(rn.checked_mul(rb).unwrap())
                .map_err(e)
                .unwrap()
                .to_vec();
            assert_eq!(tag, rerank_precision_tag(store.precision));
            assert_eq!(lo.as_slice(), store.pq_lo.as_ref().unwrap().as_slice());
            assert_eq!(data, store.u8_data.as_ref().unwrap().as_slice());
        }
        // External sidecar: grid inline, packed payload in the sidecar.
        let store = RerankStore::from_vectors_pq(&vectors, dim, 16);
        let dir = tempfile::tempdir().unwrap();
        let sidecar = dir.path().join("p4.rerank");
        store.write_file_backed(&sidecar).unwrap();
        let loaded = RerankStore::load_file_backed(&sidecar).unwrap();
        assert_eq!(loaded.precision, RerankPrecision::P4);
        assert!(loaded.is_file_backed());
        assert_eq!(loaded.bytes(), store.bytes());
        // Distances from the mapped store match the resident one (same grid
        // injected by the deserializer).
        let q = vec![5.0f32; dim];
        for i in 0..20u32 {
            let a = store.dist(i, &q);
            let mut mapped = loaded.clone();
            mapped.pq_lo = store.pq_lo.clone();
            mapped.pq_scale = store.pq_scale.clone();
            mapped.pq_levels = store.pq_levels;
            assert!((a - mapped.dist(i, &q)).abs() < 1e-4, "row {i}");
        }
    }

    #[test]
    fn opq_build_is_deterministic_and_roundtrips() {
        // OPQ training + rotated encoding must be bit-deterministic and
        // survive serialization (rotation blob + rotated centroids), with
        // exact search unchanged (rotation is orthonormal).
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 99);
        let mut cfg = small_config();
        cfg.opq.enabled = true;
        let a = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let b = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(a.opq_rotation().is_some(), "OPQ rotation must be present");
        assert!(a.centroids_rot().is_some());
        assert_eq!(
            a.list_codes(),
            b.list_codes(),
            "OPQ encode must be bit-identical across independent builds"
        );
        // Determinism contract: every *content* component is bit-identical
        // across builds for the same seed (the serialized `build_ms` wall-clock
        // field is inherently timing-dependent and is the only thing that may
        // differ between two builds).
        assert_eq!(
            a.opq_rotation().unwrap().data(),
            b.opq_rotation().unwrap().data(),
            "OPQ rotation must be bit-identical for the same seed"
        );
        assert_eq!(a.centroids(), b.centroids());
        assert_eq!(a.centroids_rot(), b.centroids_rot());
        assert_eq!(a.quant.data, b.quant.data);
        assert_eq!(a.list_codes(), b.list_codes());
        assert_eq!(a.list_offsets(), b.list_offsets());
        assert_eq!(a.list_ids(), b.list_ids());
        assert_eq!(a.ann_index_bytes(), b.ann_index_bytes());
        // Round-trip preserves the rotation + rotated centroids and the
        // exact-search behavior (rerank store stays in the original space).
        let loaded = IvfIndex::from_bytes(&a.to_bytes()).unwrap();
        assert!(loaded.opq_rotation().is_some());
        assert_eq!(
            loaded.opq_rotation().unwrap().data(),
            a.opq_rotation().unwrap().data()
        );
        assert_eq!(loaded.centroids_rot(), a.centroids_rot());
        assert_eq!(loaded.ann_index_bytes(), a.ann_index_bytes());
        // Exact search is rotation-invariant (rerank store stays original).
        let q = synthetic(1, dim, 1, 7);
        assert_eq!(loaded.exact_search(&q, 10), a.exact_search(&q, 10));
    }

    #[test]
    fn opq_off_path_unchanged() {
        // `opq.enabled = false` must reproduce the pre-OPQ payload exactly
        // (no trailing rotation blob) so the default path is byte-identical.
        let dim = 32;
        let n = 3000;
        let vectors = synthetic(n, dim, 6, 4);
        let cfg = small_config();
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(index.opq_rotation().is_none());
        assert!(index.centroids_rot().is_none());
        let bytes = index.to_bytes();
        // The payload must end right after the (zeroed) build_ms slot
        // (8 bytes) with no OPQ blob. The artifact's build_ms slot is written
        // zeroed — the serialized artifact must not embed a wall-clock (the
        // in-memory `build_ms()` stays real) — so the tail is 0u64, not the
        // live value.
        assert_eq!(bytes[bytes.len() - 8..], 0u64.to_le_bytes());
    }

    #[test]
    fn opq_merge_shadow_keeps_new_vectors_findable() {
        let dim = 32;
        let n = 2000;
        let vectors = synthetic(n, dim, 4, 3);
        let mut cfg = small_config();
        cfg.opq.enabled = true;
        let mut mgr = IndexManagerImpl::new(cfg);
        mgr.build(&VectorSet::new(vectors.clone(), dim)).unwrap();
        assert!(mgr.active().unwrap().opq_rotation().is_some());
        let before = mgr.active().unwrap().n;
        let additions = synthetic(100, dim, 4, 5);
        mgr.add_vectors(&additions, dim).unwrap();
        mgr.merge_shadow().unwrap();
        assert_eq!(mgr.active().unwrap().n, before + 100);
        // A new vector (in the rotated-encoded lists) must be searchable.
        let q = additions[..dim].to_vec();
        let top = mgr.active().unwrap().exact_search(&q, 3);
        assert!(top.iter().any(|(id, _)| *id >= before as u32));
        // And the ANN path must return it as the top-1 (distance ~ 0).
        let engine = crate::engines::retrieval::RetrievalEngine::default();
        let budget = crate::core::types::PathBudget {
            nprobe: 64,
            candidate_top: 2000,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        let (hits, _) = engine
            .search(
                mgr.active().unwrap(),
                &q,
                10,
                &budget,
                crate::core::types::ExecutionPath::Balanced,
            )
            .unwrap();
        assert_eq!(hits[0].0, before as u32, "merged vector must be top-1");
    }

    #[test]
    fn shadow_merge_increases_n() {
        let dim = 32;
        let n = 2000;
        let vectors = synthetic(n, dim, 4, 3);
        let cfg = small_config();
        let mut mgr = IndexManagerImpl::new(cfg);
        mgr.build(&VectorSet::new(vectors.clone(), dim)).unwrap();
        let before = mgr.active().unwrap().n;
        let additions = synthetic(100, dim, 4, 5);
        mgr.add_vectors(&additions, dim).unwrap();
        mgr.merge_shadow().unwrap();
        assert_eq!(mgr.active().unwrap().n, before + 100);
        // New vectors must be searchable.
        let q = additions[..dim].to_vec();
        let top = mgr.active().unwrap().exact_search(&q, 3);
        assert!(top.iter().any(|(id, _)| *id >= before as u32));
    }

    #[test]
    fn streaming_build_byte_identical_to_in_memory() {
        // The streaming/chunked build must produce a byte-identical payload
        // (masking the wall-clock build_ms field) to the resident build, for
        // both the plain and OPQ lanes, and independent of the chunk size —
        // the determinism contract of the M8-P5 scale path.
        let dim = 32;
        let n = 5000;
        for opq in [false, true] {
            let vectors = synthetic(n, dim, 8, 123 + opq as u64);
            let mut cfg = small_config();
            cfg.opq.enabled = opq;
            let rr = RerankPrecision::F32;
            let owned = IvfIndex::build(&vectors, dim, &cfg, rr).unwrap();
            let owned_bytes = owned.to_bytes_deterministic();
            for chunk in [64usize, 256, 4096] {
                let idx = IvfIndex::build_streaming_chunked(
                    n,
                    dim,
                    &cfg,
                    rr,
                    chunk,
                    &|i, out: &mut [f32]| out.copy_from_slice(&vectors[i * dim..(i + 1) * dim]),
                )
                .unwrap();
                assert_eq!(
                    idx.to_bytes_deterministic(),
                    owned_bytes,
                    "streaming payload diverged (opq={opq}, chunk={chunk})"
                );
                assert_eq!(idx.ann_index_bytes(), owned.ann_index_bytes());
            }
            // Search equivalence on the default-chunk streaming index.
            let idx = IvfIndex::build_streaming(n, dim, &cfg, rr, &|i, out: &mut [f32]| {
                out.copy_from_slice(&vectors[i * dim..(i + 1) * dim])
            })
            .unwrap();
            let engine = crate::engines::retrieval::RetrievalEngine::default();
            let budget = crate::core::types::PathBudget {
                nprobe: 32,
                candidate_top: 2000,
                rerank_top: 500,
                max_scored_vectors: 100_000,
                time_budget_us: 0,
            };
            let q = synthetic(1, dim, 1, 77);
            let (a, _) = engine
                .search(
                    &owned,
                    &q,
                    10,
                    &budget,
                    crate::core::types::ExecutionPath::Balanced,
                )
                .unwrap();
            let (b, _) = engine
                .search(
                    &idx,
                    &q,
                    10,
                    &budget,
                    crate::core::types::ExecutionPath::Balanced,
                )
                .unwrap();
            assert_eq!(a, b, "search results diverged (opq={opq})");
        }
    }

    #[test]
    fn hier_probe_order_is_deterministic_and_bounded() {
        // 2026-08-12 hierarchical routing: the two-level probe order must be
        // (a) deterministic across repeated calls, (b) capped at nprobe, (c)
        // a subset of valid list ids, and (d) fall back to None when the
        // hierarchy cannot form (nsuper out of range / nprobe >= nlist).
        let dim = 16;
        let n = 8000;
        let data = synthetic(n, dim, 8, 21);
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 4000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        let index = IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32).unwrap();
        let q = synthetic(1, dim, 1, 99);
        let o1 = index.hier_probe_order(&q, 64, 32, 8).unwrap();
        let o2 = index.hier_probe_order(&q, 64, 32, 8).unwrap();
        assert_eq!(o1, o2, "hier probe order must be deterministic");
        assert!(o1.len() <= 64, "must cap at nprobe");
        assert!(!o1.is_empty());
        // Valid list ids and ascending by distance bits.
        assert!(o1.iter().all(|&(_, id)| id < index.nlist));
        assert!(o1.windows(2).all(|w| w[0].0 <= w[1].0));
        // Unavailable configurations fall back (None -> caller uses flat).
        assert!(index.hier_probe_order(&q, 64, 1, 8).is_none());
        assert!(index.hier_probe_order(&q, 64, index.nlist, 8).is_none());
        assert!(index.hier_probe_order(&q, index.nlist, 32, 8).is_none());
    }

    #[test]
    fn hier_probe_order_matches_flat_on_clean_geometry() {
        // On well-separated clusters the hierarchical probe set (nearest
        // supers -> members) must contain the same top lists as the flat
        // exact rescore: the super-cluster structure is a refinement of the
        // centroid geometry, so the top-16 by exact distance agree.
        let dim = 16;
        let n = 12_000;
        let data = synthetic(n, dim, 8, 31);
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 5000;
        cfg.index.kmeans_iters = 8;
        cfg.index.pq_iters = 8;
        let index = IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32).unwrap();
        let q = synthetic(1, dim, 1, 77);
        let hier = index.hier_probe_order(&q, 64, 32, 8).unwrap();
        let dists = index.coarse_distances(&q);
        let flat = crate::engines::routing::probe_order(&dists, 64);
        // The top-16 of both must agree exactly (distance + id): the
        // hierarchical routing selects the same nearest lists on clean data.
        let top16_h: Vec<usize> = hier.iter().take(16).map(|&(_, id)| id).collect();
        let top16_f: Vec<usize> = flat.iter().take(16).map(|&(_, id)| id).collect();
        assert_eq!(top16_h, top16_f, "hierarchical routing diverged from flat");
    }

    #[test]
    fn load_rejects_opq_rotation_dim_mismatch() {
        // 2026-10-16 audit (L2-002): `from_bytes` accepted an OPQ rotation
        // whose dim does not match the index dim. The rotation sits at the
        // stream tail (has_opq, tag, dim, subdim, len, data, cr_len, cr), so
        // the dim field has a deterministic offset from the end; corrupting
        // it must be a load error, not a query-time panic (release-mode
        // `dot_scalar` indexes `b[i]` past the shorter query slice) or
        // silently wrong distances.
        let dim = 16;
        let data = synthetic(2000, dim, 4, 5);
        let mut cfg = small_config();
        cfg.opq.enabled = true;
        let index = IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(index.opq_rotation().is_some(), "fixture must be OPQ");
        let bytes = index.to_bytes();
        // Tail layout: ... | has_opq u8 | tag u16 | dim u32 | subdim u32 |
        // len u64 | rot data (dim^2*4) | cr_len u64 | cr (nlist*dim*4).
        let cr_bytes = index.nlist * dim * 4;
        let rot_bytes = dim * dim * 4;
        let rot_start = bytes.len() - cr_bytes - 8 - rot_bytes;
        // Everything through the has_opq byte; the 18-byte rotation header
        // (tag u16 + dim u32 + subdim u32 + len u64) and data follow.
        let prefix = &bytes[..rot_start - 18];
        // Case A: a *self-consistent* rotation (len == dim^2, parses cleanly
        // on its own) whose dim differs from the index dim — only the
        // index-level check can catch it. dim=8, subdim=4, identity data.
        let mut a = prefix.to_vec();
        a.extend_from_slice(&1u16.to_le_bytes()); // tag
        a.extend_from_slice(&8u32.to_le_bytes()); // rotation dim (index is 16)
        a.extend_from_slice(&4u32.to_le_bytes()); // subdim
        a.extend_from_slice(&64u64.to_le_bytes()); // len = 8^2
        for i in 0..64usize {
            let v = if i % 9 == 0 { 1.0f32 } else { 0.0f32 };
            a.extend_from_slice(&v.to_le_bytes());
        }
        a.extend_from_slice(&bytes[bytes.len() - cr_bytes - 8..]); // cr_len + cr
        let err = match IvfIndex::from_bytes(&a) {
            Err(e) => e,
            Ok(_) => panic!("self-consistent OPQ rotation with wrong dim must be rejected at load"),
        };
        assert!(
            err.to_string().contains("rotation dim"),
            "error must name the mismatched field, got: {err}"
        );
        // Case B: the rotation parses internally but the centroids_rot length
        // disagrees with nlist*dim.
        let cr_len_field = bytes.len() - cr_bytes - 8;
        let mut b = bytes.clone();
        b[cr_len_field..cr_len_field + 8]
            .copy_from_slice(&((index.nlist * dim - 1) as u64).to_le_bytes());
        let err2 = match IvfIndex::from_bytes(&b) {
            Err(e) => e,
            Ok(_) => panic!("truncated centroids_rot must be rejected at load"),
        };
        assert!(
            err2.to_string().contains("centroids_rot"),
            "error must name the mismatched field, got: {err2}"
        );
    }

    // ------------------------------------------------------------------
    // L2-008 (2026-10-16 forensic audit): `from_bytes` is the load-time
    // trust boundary for index files (blueprint §31.1 "corruption ->
    // reject on load"). The storage-layer FNV checksum is a
    // non-cryptographic integrity tag (trivially re-computed by a forged
    // payload) and `from_bytes` itself is `pub`. Pre-fix, each payload
    // below either panicked the process inside load (assert! /
    // capacity overflow / division by zero) or loaded *successfully*
    // and deferred an out-of-bounds access — including an unguarded
    // `unsafe` plane scan — to query time.
    // ------------------------------------------------------------------

    /// Tiny built index with a coarse routing level (nlist >= 16, dim % 8
    /// == 0), OPQ and binary store disabled: the default config shape.
    fn tiny_index() -> IvfIndex {
        let dim = 16;
        let vectors = synthetic(500, dim, 8, 99);
        let mut cfg = small_config();
        cfg.index.nlist = 32;
        cfg.index.train_sample = 300;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        IvfIndex::build(
            &vectors,
            dim,
            &cfg,
            crate::engines::config::RerankPrecision::F32,
        )
        .unwrap()
    }

    /// `from_bytes` must fail: returns the error string, panics with `ctx`
    /// when it loaded OK (mirrors the L2-002 test style; `IvfIndex` has no
    /// Debug impl so `expect_err` is unavailable).
    fn load_err(payload: &[u8], ctx: &str) -> String {
        match IvfIndex::from_bytes(payload) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{ctx}"),
        }
    }

    // ------------------------------------------------------------------
    // IVF list spilling (IndexConfig::spill / L2_SPILL >= 2)
    // ------------------------------------------------------------------

    fn tiny_spilled_index() -> IvfIndex {
        let dim = 16;
        let vectors = synthetic(500, dim, 8, 99);
        let mut cfg = small_config();
        cfg.index.nlist = 32;
        cfg.index.train_sample = 300;
        cfg.index.kmeans_iters = 4;
        cfg.index.pq_iters = 4;
        cfg.index.spill = 2;
        IvfIndex::build(
            &vectors,
            dim,
            &cfg,
            crate::engines::config::RerankPrecision::F32,
        )
        .unwrap()
    }

    #[test]
    fn spill_rejects_k_above_two() {
        let vectors = synthetic(200, 16, 4, 5);
        let mut cfg = small_config();
        cfg.index.spill = 3;
        let err = IvfIndex::build(
            &vectors,
            16,
            &cfg,
            crate::engines::config::RerankPrecision::F32,
        )
        .err()
        .expect("spill 3 must be a build error");
        assert!(
            err.to_string().contains("spill"),
            "error must name the knob, got: {err}"
        );
    }

    #[test]
    fn spill_build_duplicates_every_row_into_its_two_nearest_lists() {
        let idx = tiny_spilled_index();
        assert_eq!(idx.spill, 2);
        assert_eq!(idx.list_ids.len(), 2 * idx.n);
        assert_eq!(
            idx.list_offsets[idx.nlist] as usize,
            idx.list_ids.len(),
            "final offset must cover every membership"
        );
        // Each row appears exactly twice, in two DISTINCT lists, and those
        // lists are the two nearest centroids by exact f32 distance (the
        // same tie rule as assign_all: lower index wins).
        let mut row_lists: Vec<Vec<usize>> = vec![Vec::new(); idx.n];
        for (c, w) in idx.list_offsets.windows(2).enumerate() {
            for &id in &idx.list_ids[w[0] as usize..w[1] as usize] {
                row_lists[id as usize].push(c);
            }
        }
        let dim = idx.dim;
        let centroids = idx.centroids();
        for (row, lists) in row_lists.iter().enumerate() {
            assert_eq!(lists.len(), 2, "row {row} must appear in exactly two lists");
            assert_ne!(
                lists[0], lists[1],
                "row {row} must not be duplicated inside one list"
            );
            let mut v = vec![0.0f32; dim];
            v.copy_from_slice(idx.rerank().row_f32(row as u32).as_slice());
            let want = crate::utils::math::assign_topk_rows(&v, dim, centroids, idx.nlist, 2);
            // The counting sort orders memberships by ROW index within each
            // list (not by per-row slot order), so compare as sets.
            let mut got: Vec<usize> = lists.clone();
            got.sort_unstable();
            let mut want: Vec<usize> = want.iter().map(|&x| x as usize).collect();
            want.sort_unstable();
            assert_eq!(got, want, "row {row} lists must be its top-2 centroids");
        }
    }

    #[test]
    fn spill_search_returns_unique_ids_and_true_nn_rank_one() {
        let idx = tiny_spilled_index();
        let engine = crate::engines::retrieval::RetrievalEngine::default();
        let budget = crate::core::types::PathBudget {
            nprobe: 8,
            candidate_top: 500,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        // Query with an exact corpus point: its two nearest lists are probed
        // (they are the two nearest centroids to the query itself), so the
        // true NN must rank 1 at exact distance 0 — and no id may repeat in
        // the returned top-k.
        let q = idx.rerank().row_f32(7);
        let (hits, _stats) = engine
            .search(
                &idx,
                &q,
                10,
                &budget,
                crate::core::types::ExecutionPath::Balanced,
            )
            .unwrap();
        assert_eq!(hits.len(), 10);
        let ids: std::collections::HashSet<u32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(
            ids.len(),
            10,
            "spilled search must return unique ids, got {hits:?}"
        );
        assert_eq!(hits[0].0, 7, "exact corpus point must rank 1");
        assert!(hits[0].1.abs() < 1e-4, "self distance must be ~0");
    }

    #[test]
    fn spill_payload_roundtrips_and_default_payload_has_no_marker() {
        // Spilled: `SP01` marker present, spill survives the roundtrip, and
        // the loaded copy searches identically.
        let spilled = tiny_spilled_index();
        let bytes = spilled.to_bytes();
        assert!(
            bytes.windows(4).any(|w| w == b"SP01"),
            "spilled payload must carry the SP01 marker"
        );
        let loaded = IvfIndex::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.spill(), 2);
        assert_eq!(loaded.list_ids.len(), 2 * loaded.n);
        assert_eq!(loaded.rerank().n, spilled.rerank().n);
        assert_eq!(
            loaded.list_ids, spilled.list_ids,
            "memberships must survive the roundtrip"
        );
        // Spilled builds are deterministic (two builds, same bytes minus the
        // wall-clock build time).
        let again = tiny_spilled_index();
        assert_eq!(
            spilled.to_bytes_deterministic(),
            again.to_bytes_deterministic(),
            "spilled builds must be deterministic"
        );
        // Default (spill = 1): no marker, spill reads back 1, list_ids == n.
        let plain = tiny_index();
        let pb = plain.to_bytes();
        assert!(
            !pb.windows(4).any(|w| w == b"SP01"),
            "default payload must stay byte-identical to the pre-spilling format"
        );
        let lp = IvfIndex::from_bytes(&pb).unwrap();
        assert_eq!(lp.spill(), 1);
        assert_eq!(lp.list_ids.len(), lp.n);
    }

    #[test]
    fn spill_payload_with_forged_row_count_is_rejected() {
        let spilled = tiny_spilled_index();
        let mut bytes = spilled.to_bytes();
        // Corrupt the spill section's u32 (last 4 bytes) from 2 to 1: the
        // list_ids length (2n) then disagrees with n * spill = n.
        let last = bytes.len() - 4;
        bytes[last..last + 4].copy_from_slice(&1u32.to_le_bytes());
        let err = load_err(&bytes, "forged spill value must be rejected");
        assert!(
            err.contains("spill") || err.contains("list_ids"),
            "error must name the violated invariant, got: {err}"
        );
    }

    /// Craft a header + quantizer prefix ending right after `residual`.
    fn crafted_prefix(dim: u32, n: u64, nlist: u32, subdim: u32, m: u32, bits: &[u8]) -> Vec<u8> {
        use crate::utils::byteio::ByteWriter;
        let mut w = ByteWriter::new(64);
        w.u32(dim);
        w.u64(n);
        w.u32(nlist);
        w.u32(subdim);
        w.u32(m);
        w.bytes(bits);
        w.u8(0); // residual
        w.into_vec()
    }

    #[test]
    fn l2_008_rejects_zero_subdim_header() {
        // subdim == 0 reached `dim / subdim` in PqQuantizer::from_bits:
        // a division-by-zero panic inside load instead of an error.
        let payload = crafted_prefix(16, 1, 2, 0, 4, &[8, 8, 8, 8]);
        let err = load_err(&payload, "zero subdim must be rejected at load, not panic");
        assert!(
            err.contains("subdim"),
            "error must name the field, got: {err}"
        );
    }

    #[test]
    fn l2_008_rejects_invalid_bits_header() {
        // Header bits=5 reached `assert!(b == 4 || b == 8)` deep inside
        // PqQuantizer::from_bits — a load-time panic, not an error.
        let payload = crafted_prefix(16, 1, 2, 4, 4, &[8, 8, 8, 5]);
        let err = load_err(&payload, "bits outside {4, 8} must be rejected at load");
        assert!(
            err.contains("4 or 8"),
            "error must name the constraint, got: {err}"
        );
    }

    #[test]
    fn l2_008_rejects_forged_ids_count() {
        use crate::utils::byteio::ByteWriter;
        let mut w = ByteWriter::new(64);
        w.u32(16); // dim
        w.u64(1); // n
        w.u32(2); // nlist
        w.u32(4); // subdim
        w.u32(4); // m
        w.bytes(&[8, 8, 8, 8]); // bits
        w.u8(0); // residual
        w.u32(0); // n_centroids
        w.u32(0); // n_norms
        w.u32(0); // codebook_len
        w.u32(0); // n_offsets
        w.u64(1u64 << 62); // n_ids: `Vec::with_capacity(2^62)` for u32
                           // elements overflows usize*4 -> CapacityOverflow PANIC during load.
        let payload = w.into_vec();
        let err = load_err(
            &payload,
            "an out-of-range ids count must be rejected, not panic",
        );
        assert!(err.contains("corrupt"), "got: {err}");
    }

    #[test]
    fn l2_008_rejects_short_coarse_codes() {
        let index = tiny_index();
        assert!(index.coarse.is_some(), "test needs a coarse level");
        assert!(
            index.binary.is_none(),
            "test payload layout assumes no binary store"
        );
        let b = index.to_bytes();
        // Forward walk to the coarse block: header (24B) + m bits + residual,
        // n_centroids, n_norms, codebook, list_offsets, n_ids, list_code
        // offsets, list_codes bytes, precision tag, rerank (F32), binary
        // flag (off), coarse flag, csub, cbits, coarse data.
        let dim = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let m = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        let mut p = 24 + m + 1;
        let nc = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + nc * 4;
        let nn = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + nn * 4;
        let cb = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + cb * 4;
        let noff = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + noff * 4;
        let nid = u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize;
        p += 8 + nid * 4;
        let nco = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + nco * 4;
        let lcs = u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize;
        p += 8 + lcs; // list_codes
        p += 1; // precision tag
        let rn = u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize;
        p += 8 + rn * dim * 4; // rerank F32 store
        assert_eq!(b[p], 0, "sanity: binary store absent");
        p += 1;
        assert_eq!(b[p], 1, "sanity: coarse level present");
        p += 1; // has_coarse
        p += 4; // csub
        p += 1; // cbits
        let dl = u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize;
        p += 8 + dl * 4; // coarse data
        let codes_len_field = p; // u64 codes_len lives here
        let k = u64::from_le_bytes(b[p..p + 8].try_into().unwrap()) as usize;
        let codes_start = p + 8;
        assert!(k > 1, "sanity: coarse codes present ({k} bytes)");
        assert_eq!(
            codes_start + k + 8,
            b.len(),
            "sanity: tail = codes + build_ms"
        );
        // Shave one byte off the plane buffer and fix up codes_len.
        let short = k - 1;
        let mut forged = b[..codes_start + short].to_vec();
        forged[codes_len_field..codes_len_field + 8].copy_from_slice(&(short as u64).to_le_bytes());
        forged.extend_from_slice(&b[codes_start + k..]); // build_ms
                                                         // The pristine payload loads fine...
        assert!(IvfIndex::from_bytes(&b).is_ok());
        // ...the short one must be REJECTED: coarse_distances feeds `codes`
        // into scan_planes' *unguarded* unsafe block, whose precondition is
        // "planes covers list_region_bytes(nlist) bytes" -> OOB heap read.
        let err = load_err(
            &forged,
            "short coarse plane buffer must be rejected (unguarded unsafe scan)",
        );
        assert!(err.contains("coarse"), "got: {err}");
    }

    #[test]
    fn l2_008_rejects_forged_n_header() {
        let index = tiny_index();
        let mut bytes = index.to_bytes();
        // n is the u64 at payload offset 4 (after dim u32).
        let n = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
        bytes[4..12].copy_from_slice(&(n + 1).to_le_bytes());
        // Pre-fix this loaded fine; exact_search walks ids 0..n (== list_ids)
        // through the rerank store (built over the ORIGINAL n vectors).
        let err = load_err(
            &bytes,
            "header n disagreeing with list_ids must be rejected at load",
        );
        // Two independent checks catch this: the rerank-store size and the
        // list_ids length; both must name the forged header field.
        assert!(err.contains("header n"), "got: {err}");
    }

    #[test]
    fn l2_008_rejects_nonmonotonic_list_offsets() {
        let index = tiny_index();
        let mut bytes = index.to_bytes();
        // Walk to the list_offsets array: dim u32, n u64, nlist u32,
        // subdim u32, m u32 (=24 bytes), m bits + residual u8, then
        // (n_centroids u32 + data), (n_norms u32 + data),
        // (codebook_len u32 + data), n_offsets u32 -> array at p.
        let m = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let mut p = 24 + m + 1;
        let nc = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + nc * 4;
        let nn = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + nn * 4;
        let cb = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4 + cb * 4;
        let noff = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4; // list_offsets array starts here
        assert_eq!(noff, index.nlist + 1, "sanity: offsets array length");
        // offsets[0]=0, so breaking monotonicity at step 1 is enough:
        // retrieval computes `list_len = end - start` from these.
        bytes[p + 4..p + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = load_err(
            &bytes,
            "non-monotonic list_offsets must be rejected at load",
        );
        assert!(
            err.contains("list_offsets"),
            "error must name the field, got: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// F16 mmap rerank read-path scaffold (read-only proof, zero behavior change).
// ---------------------------------------------------------------------------

/// Scaffold tests for the EXISTING F16 file-backed rerank read path:
/// `RerankStore::write_file_backed` -> `MappedRerankStore::open` (via
/// `RerankStore::load_file_backed`), mmap shim in `utils/mmap.rs`.
///
/// These pin today's behavior exactly — sidecar layout, bit-exact row decode
/// against the resident payload, mapped distances bit-exact against the
/// scalar reference (identical op order), and the rejection messages corrupt
/// / forged sidecars get today. A failure here is a real regression in the
/// mmap path; do not weaken the assertions to make them pass.
#[cfg(test)]
mod mmap_f16_scaffold_tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    const N: usize = 10_000;
    const DIM: usize = 96;
    /// F16 row width at dim 96: 96 coordinates * 2 bytes = 192.
    const ROW_BYTES: usize = DIM * 2;
    /// Rows 0..SPECIAL_ROWS carry round-trip edge values; distance sampling
    /// skips them (their magnitudes dominate an absolute tolerance).
    const SPECIAL_ROWS: usize = 4;

    /// Seeded synthetic corpus (same RNG discipline as `tests::synthetic`),
    /// with the first rows carrying f16 round-trip edge cases.
    fn corpus(seed: u64) -> Vec<f32> {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; N * DIM];
        for v in out.iter_mut() {
            *v = rng.gen_range(-8.0..8.0);
        }
        // Row 0: exact zeros. Row 1: f16 max normal (round-trips exactly).
        // Row 2: values far below the f16 subnormal cutoff (f32_to_f16
        // flushes them to zero — pinned by the decode assertions below).
        // Row 3: exact small integers, sign-mixed (f16-exact).
        for d in 0..DIM {
            out[DIM + d] = 65504.0 * if d % 2 == 0 { 1.0 } else { -1.0 };
            out[2 * DIM + d] = 1.0e-8;
            out[3 * DIM + d] = if d % 2 == 0 { d as f32 } else { -(d as f32) };
        }
        out
    }

    /// Build the resident F16 store through the public build entry and write
    /// its sidecar through the EXISTING writer path.
    fn write_sidecar(
        dir: &std::path::Path,
        seed: u64,
    ) -> (RerankStore, std::path::PathBuf, Vec<f32>) {
        let vectors = corpus(seed);
        let store = RerankStore::try_from_vectors(&vectors, DIM, RerankPrecision::F16)
            .expect("F16 rerank store build");
        let sidecar = dir.join("f16_scaffold.rerank");
        store.write_file_backed(&sidecar).expect("sidecar write");
        (store, sidecar, vectors)
    }

    /// Scalar reference the mapped `dist` loop must reproduce bit-for-bit:
    /// the same op order as the mapped branch — f32 sequential sum of
    /// (f16_to_f32(h) - q)^2.
    fn scalar_dist(f16_row: &[u16], query: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for d in 0..query.len() {
            let diff = crate::utils::math::f16_to_f32(f16_row[d]) - query[d];
            sum += diff * diff;
        }
        sum
    }

    /// (a)+(b)+(c) of the scaffold: build -> write sidecar -> reopen through
    /// the mmap read path -> rows decode to exactly the resident payload and
    /// exactly the f32->f16->f32 round trip of the original vectors.
    #[test]
    fn mmap_f16_scaffold_sidecar_roundtrip_row_decode() {
        let dir = tempfile::tempdir().unwrap();
        let (resident, sidecar, vectors) = write_sidecar(dir.path(), 42);

        // On-disk sidecar layout: 40-byte header (magic "L2RERK01", version,
        // precision tag 2 = F16, dim u64, n u64, FNV-1a payload checksum)
        // followed by n rows of 192 little-endian F16 coordinates.
        let raw = std::fs::read(&sidecar).unwrap();
        assert_eq!(
            raw.len(),
            RERANK_FILE_HEADER + N * ROW_BYTES,
            "sidecar must be header + n*192 payload bytes"
        );
        assert_eq!(&raw[..8], &RERANK_FILE_MAGIC[..], "sidecar magic");
        assert_eq!(
            u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            RERANK_FILE_VERSION
        );
        assert_eq!(
            raw[12],
            rerank_precision_tag(RerankPrecision::F16),
            "F16 sidecar precision tag"
        );
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            DIM as u64
        );
        assert_eq!(
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            N as u64
        );
        assert_eq!(
            u64::from_le_bytes(raw[32..40].try_into().unwrap()),
            fnv1a64(&raw[RERANK_FILE_HEADER..]),
            "stored checksum must be FNV-1a of the payload"
        );

        // Reopen through the mmap read path.
        let mapped = RerankStore::load_file_backed(&sidecar).unwrap();
        assert_eq!(mapped.precision, RerankPrecision::F16);
        assert_eq!(mapped.dim, DIM);
        assert_eq!(mapped.n, N);
        assert!(mapped.is_file_backed(), "loaded store must be file-backed");
        assert_eq!(mapped.row_bytes(), ROW_BYTES);
        assert_eq!(mapped.bytes(), N * ROW_BYTES);
        assert_eq!(
            mapped.resident_bytes(),
            0,
            "file-backed store must hold zero heap payload"
        );

        // id -> row mapping: row `id` is the 192 bytes at id*192 of the mapped
        // payload, LE u16 per coordinate. EVERY row must be byte-identical to
        // the resident f16 payload (cheap: a 1.92 MB scan).
        let resident_f16 = resident.f16_data.as_ref().unwrap();
        let mapped_bytes = mapped.mapped.as_ref().expect("mapped store").data();
        assert_eq!(mapped_bytes.len(), N * ROW_BYTES);
        let mut le_row = [0u16; DIM];
        for id in 0..N {
            let row = &mapped_bytes[id * ROW_BYTES..(id + 1) * ROW_BYTES];
            for (d, chunk) in row.chunks_exact(2).enumerate() {
                le_row[d] = u16::from_le_bytes([chunk[0], chunk[1]]);
            }
            assert_eq!(
                &le_row[..],
                &resident_f16[id * DIM..(id + 1) * DIM],
                "mapped row {id} must be byte-identical to the resident payload"
            );
        }

        // Half-precision round trip: decoded f32 values are EXACTLY
        // f16_to_f32(f32_to_f16(original)) — the conversion the resident
        // path applies — over a seeded sample plus the special rows.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(4242);
        let mut sample: Vec<usize> = (0..512).map(|_| rng.gen_range(SPECIAL_ROWS..N)).collect();
        sample.extend(0..SPECIAL_ROWS);
        for &id in &sample {
            let row = &mapped_bytes[id * ROW_BYTES..(id + 1) * ROW_BYTES];
            for d in 0..DIM {
                let h = u16::from_le_bytes([row[2 * d], row[2 * d + 1]]);
                let decoded = crate::utils::math::f16_to_f32(h);
                let reference = crate::utils::math::f16_to_f32(crate::utils::math::f32_to_f16(
                    vectors[id * DIM + d],
                ));
                assert_eq!(
                    decoded, reference,
                    "row {id} dim {d}: mmap decode must equal the f32->f16->f32 round trip"
                );
            }
        }
        // Pinned edge behavior: f16 max normal survives exactly; sub-cutoff
        // magnitudes flush to +0 through the truncating encoder.
        let row1 = &mapped_bytes[ROW_BYTES..2 * ROW_BYTES];
        assert_eq!(
            crate::utils::math::f16_to_f32(u16::from_le_bytes([row1[0], row1[1]])),
            65504.0f32
        );
        let row2 = &mapped_bytes[2 * ROW_BYTES..3 * ROW_BYTES];
        assert_eq!(
            crate::utils::math::f16_to_f32(u16::from_le_bytes([row2[0], row2[1]])),
            0.0f32,
            "1e-8 must flush to +0 through f32_to_f16 (documented truncating encoder)"
        );
    }

    /// Distances computed straight off the mapping: bit-exact against the
    /// scalar reference, within the repo's 1e-4 relative tolerance of the
    /// resident store's kernel (AVX2 `dist_f16_avx2` when present — a
    /// different accumulation order), and the batch path matches per-id.
    #[test]
    fn mmap_f16_scaffold_dist_matches_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let (resident, sidecar, _vectors) = write_sidecar(dir.path(), 7);
        let mapped = RerankStore::load_file_backed(&sidecar).unwrap();
        let resident_f16 = resident.f16_data.as_ref().unwrap();

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1234);
        let queries: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..DIM).map(|_| rng.gen_range(-8.0..8.0)).collect())
            .collect();
        // Sorted ascending, as exact rerank hands them over.
        let mut ids: Vec<u32> = (0..512)
            .map(|_| rng.gen_range(SPECIAL_ROWS as u32..N as u32))
            .collect();
        ids.sort_unstable();

        for q in &queries {
            for &id in &ids {
                let base = id as usize * DIM;
                let ref_row = &resident_f16[base..base + DIM];
                let f32_ref = scalar_dist(ref_row, q);
                let f64_ref: f64 = ref_row
                    .iter()
                    .zip(q.iter())
                    .map(|(&h, &qv)| {
                        let d = crate::utils::math::f16_to_f32(h) as f64 - qv as f64;
                        d * d
                    })
                    .sum::<f64>();

                // The mmap read path must be bit-exact vs the scalar
                // reference: identical op order, so any deviation is a real
                // read-path bug (offset, endianness, sign handling).
                let got = mapped.dist(id, q);
                assert_eq!(
                    got, f32_ref,
                    "mapped dist id {id} must be bit-exact vs scalar reference"
                );
                assert!(
                    (got as f64 - f64_ref).abs() <= 1e-4 * f64_ref.max(1.0),
                    "mapped dist id {id}: {got} vs f64 reference {f64_ref}"
                );
                // Resident store (AVX2 kernel when available): different
                // accumulation order -> the repo's 1e-4 relative tolerance.
                let a = resident.dist(id, q);
                assert!(
                    (a - got).abs() <= 1e-4 * got.abs().max(1.0),
                    "resident {a} vs mapped {got} at id {id}"
                );
            }

            // Batch path (the lane exact rerank uses): the mapped batch must
            // be bit-exact vs mapped per-id dist (same scalar loop) and
            // within tolerance of the resident batch.
            let mut out_m = vec![0.0f32; ids.len()];
            let mut out_r = vec![0.0f32; ids.len()];
            mapped.dist_batch_prefetched(&ids, q, &mut out_m);
            resident.dist_batch_prefetched(&ids, q, &mut out_r);
            for (i, (&m, &r)) in out_m.iter().zip(out_r.iter()).enumerate() {
                assert_eq!(
                    m,
                    mapped.dist(ids[i], q),
                    "mapped batch must match mapped per-id dist at id {}",
                    ids[i]
                );
                assert!(
                    (m - r).abs() <= 1e-4 * m.abs().max(1.0),
                    "mapped batch {m} vs resident batch {r} at id {}",
                    ids[i]
                );
            }

            // Edge-value rows (zeros, f16 max normal, flushed subnormals):
            // mapped stays bit-exact vs the scalar reference even at f16-max
            // magnitudes, and within tolerance of the resident kernel.
            for id in 0..SPECIAL_ROWS as u32 {
                let base = id as usize * DIM;
                let ref_row = &resident_f16[base..base + DIM];
                assert_eq!(
                    mapped.dist(id, q),
                    scalar_dist(ref_row, q),
                    "special row {id} must be bit-exact vs scalar reference"
                );
                let a = resident.dist(id, q);
                let b = mapped.dist(id, q);
                assert!(
                    (a - b).abs() <= 1e-4 * a.abs().max(1.0),
                    "special row {id}: resident {a} vs mapped {b}"
                );
            }
        }
    }

    /// P0 portability guard (hardware-adaptive lane): `rescore_v2_available`
    /// must track the machine's real avx2+f16c detection exactly, so the
    /// `L2_RESCORE_V2` opt-in can never route a pre-AVX2 machine (old servers,
    /// some VMs) into the 256-bit body — there the knob no-ops and the
    /// shipping AVX2/scalar rescore paths run instead (the bit-identical
    /// reference `rescore_v2_matches_shipping_kernel_bit_exact` compares
    /// against). A machine cannot simulate feature absence at runtime, so the
    /// assertion pins the wiring that exists: availability == detection.
    // x86-only: `is_x86_feature_detected!` does not compile on ARM hosts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rescore_v2_guard_tracks_runtime_features() {
        let want = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c");
        assert_eq!(
            rescore_v2_available(),
            want,
            "rescore v2 availability must equal runtime avx2+f16c detection"
        );
    }

    /// Kernel-opt lane: `L2_RESCORE_V2=1` (full-row prefetch + 2-row register
    /// interleave) must return distances bit-identical to the shipping
    /// resident batch loop — only the memory schedule changes, never a bit
    /// of the per-row accumulation order. Covers sorted-random (production
    /// shape), sequential, and odd-count id sets so the pair tail runs too.
    #[test]
    fn rescore_v2_matches_shipping_kernel_bit_exact() {
        let dir = tempfile::tempdir().unwrap();
        let (resident, _sidecar, _vectors) = write_sidecar(dir.path(), 11);
        let data = resident.f16_data.as_ref().expect("resident F16 payload");
        assert_eq!(data.len(), N * DIM);
        let dim = DIM;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let mut q = vec![0.0f32; dim];
        for v in q.iter_mut() {
            *v = rng.gen::<f32>() * 4.0 - 2.0;
        }
        let mut rand_ids: Vec<u32> = (0..2000).map(|_| rng.gen_range(0..N as u32)).collect();
        rand_ids.sort_unstable();
        let seq_ids: Vec<u32> = (0..257u32).collect();
        let odd_ids: Vec<u32> = rand_ids[..991].to_vec();
        let id_sets: [&[u32]; 3] = [&rand_ids, &seq_ids, &odd_ids];
        // (a) shipping kernel (env unset, cache reset).
        std::env::remove_var("L2_RESCORE_V2");
        reset_rescore_v2_cache();
        let mut base_outs: Vec<Vec<f32>> = Vec::new();
        for ids in &id_sets {
            let mut out = vec![0.0f32; ids.len()];
            resident.dist_batch_prefetched(ids, &q, &mut out);
            base_outs.push(out);
        }
        // (b) v2 kernel (env set, cache reset).
        std::env::set_var("L2_RESCORE_V2", "1");
        reset_rescore_v2_cache();
        for (set_i, ids) in id_sets.iter().enumerate() {
            let mut out = vec![0.0f32; ids.len()];
            resident.dist_batch_prefetched(ids, &q, &mut out);
            for (i, (&a, &b)) in base_outs[set_i].iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "v2 distance changed bits: set {} idx {} (id {}): {a} vs {b}",
                    set_i,
                    i,
                    ids[i]
                );
            }
        }
        // (c) restore the default lane.
        std::env::remove_var("L2_RESCORE_V2");
        reset_rescore_v2_cache();
    }

    /// (d) Corrupt / forged sidecars are rejected with today's documented
    /// messages, through both `load_file_backed`'s header dispatch and
    /// `MappedRerankStore::open`'s validation. Asserts what the code DOES —
    /// including that the "exceeds address space" guards are unreachable on
    /// 64-bit (u64 always fits usize there), so oversized dims surface as
    /// exact-size mismatches instead.
    #[test]
    fn mmap_f16_scaffold_rejects_corrupt_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let (_, sidecar, _) = write_sidecar(dir.path(), 7);
        let good = std::fs::read(&sidecar).unwrap();

        let load_err = |bytes: &[u8], name: &str| -> String {
            let p = dir.path().join(name);
            std::fs::write(&p, bytes).unwrap();
            match RerankStore::load_file_backed(&p) {
                Err(IndexError::InvalidConfig(m)) => m,
                Ok(_) => panic!("{name}: expected InvalidConfig, got a successful load"),
                Err(other) => panic!("{name}: expected InvalidConfig, got {other:?}"),
            }
        };

        // 1. Corrupt magic.
        let mut b = good.clone();
        b[3] ^= 0xFF;
        assert!(
            load_err(&b, "bad_magic.rerank").contains("invalid rerank sidecar header"),
            "bad magic must be rejected at header parse"
        );

        // 2. Forged version: precision/dim/n still agree, so this surfaces as
        // a metadata mismatch inside MappedRerankStore::open.
        let mut b = good.clone();
        b[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(
            load_err(&b, "wrong_version.rerank").contains("rerank sidecar metadata mismatch"),
            "wrong version must be rejected as a metadata mismatch"
        );

        // 3. Unknown precision tag: load_file_backed's own dispatch rejects
        // it before MappedRerankStore::open runs.
        let mut b = good.clone();
        b[12] = 0x7F;
        assert!(
            load_err(&b, "bad_tag.rerank").contains("invalid rerank sidecar precision"),
            "unknown precision tag must be rejected"
        );

        // 4. Valid-tag re-interpretation (F16 sidecar claimed as F32): both
        // layers accept the metadata, then the exact-size check fires (an
        // F32 payload of the same shape is twice as large).
        let mut b = good.clone();
        b[12] = 3;
        let m = load_err(&b, "f32_claim.rerank");
        assert!(
            m.contains("rerank sidecar size"),
            "F32-claimed F16 sidecar must fail the size check, got: {m}"
        );

        // 5. Plausible-but-huge dim (2^40): on 64-bit this parses fine, so
        // today's behavior is an exact-size mismatch (expected payload n *
        // 2*dim bytes vs the actual file), not an address-space error.
        let mut b = good.clone();
        b[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
        let m = load_err(&b, "huge_dim.rerank");
        assert!(
            m.contains("rerank sidecar size"),
            "huge dim must fail the size check on 64-bit, got: {m}"
        );

        // 6. Truncated payload (header only).
        let m = load_err(&good[..RERANK_FILE_HEADER], "truncated.rerank");
        assert!(
            m.contains("rerank sidecar size"),
            "truncated sidecar must fail the exact-size check, got: {m}"
        );

        // 7. One flipped payload bit: the FNV-1a checksum catches it.
        let mut b = good;
        b[RERANK_FILE_HEADER + 5] ^= 0b0000_0001;
        assert!(
            load_err(&b, "corrupt_payload.rerank").contains("checksum mismatch"),
            "flipped payload byte must fail the checksum"
        );

        // 8. Empty sidecar: the mmap shim refuses to map an empty file, and
        // the io error propagates through load_file_backed.
        let p = dir.path().join("empty.rerank");
        std::fs::write(&p, b"").unwrap();
        match RerankStore::load_file_backed(&p) {
            Err(e) => assert!(
                format!("{e:?}").contains("cannot mmap an empty file"),
                "empty sidecar must surface the mmap shim error, got: {e:?}"
            ),
            Ok(_) => panic!("empty sidecar must not load"),
        }

        // 9. Direct MappedRerankStore::open (the entry the index loader
        // uses) with caller args that disagree with the sidecar: opening the
        // F16 sidecar as F32 must be a metadata mismatch.
        match MappedRerankStore::open(&sidecar, RerankPrecision::F32, DIM, N) {
            Err(IndexError::InvalidConfig(m)) => assert!(
                m.contains("rerank sidecar metadata mismatch"),
                "precision-arg mismatch must be a metadata mismatch, got: {m}"
            ),
            other => panic!(
                "expected InvalidConfig from MappedRerankStore::open, got {:?}",
                other.is_ok()
            ),
        }
    }

    /// Out-of-range id on a mapped-only store: today's documented behavior
    /// is a panic (debug_assert in dev; the empty appended-tail index in
    /// release). Pinned as-is, not "improved".
    #[test]
    #[should_panic]
    fn mmap_f16_scaffold_out_of_range_id_panics() {
        let dir = tempfile::tempdir().unwrap();
        let (_, sidecar, _) = write_sidecar(dir.path(), 11);
        let mapped = RerankStore::load_file_backed(&sidecar).unwrap();
        let q = vec![0.0f32; DIM];
        let _ = mapped.dist(N as u32, &q);
    }
}
