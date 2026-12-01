//! Configuration Engine (blueprint §24).
//!
//! Configuration hierarchy (blueprint §24.1): system defaults -> hardware
//! detection overrides -> user configuration -> runtime overrides. Defaults are
//! tuned toward the stretch-goal gates (blueprint §32).

use crate::core::interfaces::ConfigEngine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Precision of the compressed rerank store (blueprint §19.1 "Memory
/// Minimalism"). `Auto` picks `U8` when every value is an integer in
/// `[0, 255]` (e.g. SIFT descriptors, lossless), otherwise `F16`.
///
/// `P4`/`P6` (two-tier PQ, v5) are sub-byte quantized grids: per-dim
/// min/max scales with 16 (P4) or 64 (P6) levels per dimension, packed at
/// 0.5 (P4) / 0.75 (P6) bytes per dimension. They are selected only by the
/// explicit two-tier knob (`quant.two_tier` + `two_tier_rerank_bits`), and
/// `Auto` resolves to them only for non-byte data — byte-exact corpora keep
/// the lossless `U8` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankPrecision {
    Auto,
    U8,
    F16,
    F32,
    /// 16-level per-dim grid, 0.5 B/dim (48 B/vec at 96-d) — the two-tier
    /// default that brings the Deep1M index under the 100 MB gate.
    P4,
    /// 64-level per-dim grid, 0.75 B/dim (72 B/vec at 96-d) — the two-tier
    /// recall fallback when P4 quantization noise caps recall.
    P6,
    /// 16-level per-dim K-MEANS codebook (P4K): same nibble packing as P4
    /// (0.5 B/dim) but the decode table is a trained 1-D Lloyd codebook per
    /// dim instead of a uniform grid — a non-uniform codebook buys ~2
    /// effective bits over a uniform grid at the same bit width. Measured
    /// motivation (DEEP1M, nprobe 128 / rerank 3000): the uniform P4/P6
    /// grids cost 3.7–17 pp recall@100 vs F16, and the percentile clamp
    /// barely moved P6 — uniform per-dim resolution was the binding
    /// constraint, not grid placement.
    P4K,
    /// 64-level per-dim k-means codebook (P6K): same sixlet packing as P6
    /// (0.75 B/dim), trained decode table. The recall-quality target among
    /// the two-tier stores (approaches uniform-256 quality; needs recall@100
    /// >= 0.99 at nprobe 256 + pool 4000 where F16 measures 0.9953).
    P6K,
    /// 256-level per-dim k-means codebook (P8K): ONE BYTE per dim (96 B/vec
    /// at 96-d — the same width as the U8 store, but with a trained non-
    /// uniform decode table instead of the byte-exact identity map). 256
    /// levels cut the quantization noise ~4x vs 64; the measured ladder
    /// (F16 0.9953 / P6K 0.9561 at nprobe 256 + pool 4000) decides whether
    /// the 0.99 target is reachable at byte width.
    P8K,
    /// 1024-level per-dim k-means codebook (P10K): 10-bit codes packed 4
    /// dims per 40-bit little-endian group — exactly 120 B/vec at dim 96.
    /// The final rung of the measured frontier: interpolation puts recall@100
    /// at ~0.992-0.993 with a ~140 MB index — the cheapest candidate for the
    /// recall-triple gate (recall@1/@10/@100 >= 0.99).
    P10K,
}

impl RerankPrecision {
    /// Quantization levels of a P4/P6/P4K/P6K store (`None` for the
    /// byte/float stores).
    pub fn pq_levels(self) -> Option<u32> {
        match self {
            RerankPrecision::P4 | RerankPrecision::P4K => Some(16),
            RerankPrecision::P6 | RerankPrecision::P6K => Some(64),
            RerankPrecision::P8K => Some(256),
            RerankPrecision::P10K => Some(1024),
            _ => None,
        }
    }

    /// True for the sub-byte packed stores (grid and k-means codebook kinds
    /// alike — they share the row layout and byte accounting).
    pub fn is_pq_packed(self) -> bool {
        self.pq_levels().is_some()
    }
}

/// Quantization plan selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantPlan {
    /// Dynamic precision: bits allocated per subquantizer by residual variance
    /// under a memory budget (stretch feature, blueprint §16).
    Dpq,
    /// Uniform 4-bit PQ (smallest codes).
    Pq4,
    /// Uniform 8-bit PQ (highest per-candidate quality).
    Pq8,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct L2Config {
    // -- Index (blueprint §24.3) --
    pub index: IndexConfig,
    // -- Quantization --
    pub quant: QuantConfig,
    // -- OPQ rotation (Proxicord X Phase 2) --
    pub opq: OpqConfig,
    // -- Search paths (blueprint §18.2) --
    pub paths: PathsConfig,
    // -- Routing --
    pub routing: RoutingConfig,
    // -- Predictive control (Proxicord X M4) --
    pub predictive: PredictiveConfig,
    // -- Retrieval pipeline stages (blueprint §17.1) --
    pub pipeline: PipelineConfig,
    // -- Worker pool --
    pub runtime: RuntimeConfig,
    // -- Storage --
    pub storage: StorageConfig,
    // -- Benchmark --
    pub bench: BenchConfig,
}

impl L2Config {
    /// Effective rerank-store precision for index builds.
    pub fn quant_rerank_precision(&self) -> RerankPrecision {
        self.quant.rerank_precision
    }

    /// The shape-derived constructor: build a config calibrated for a corpus
    /// of `n` vectors of dimensionality `d`, with available RAM unknown (the
    /// warn-only RAM gate then never blocks — pass [`Self::from_shape_with_ram`]
    /// when the budget is known).
    ///
    /// This is the P0 constructor path: the PQ geometry comes from the
    /// auto-scaler (`auto_scale_params` → `Subdim::for_dim`, the total
    /// geometry primitive), so the config is buildable for EVERY
    /// dimensionality — no `subdim = 8` on a 1536-d corpus, no `nlist = 2048`
    /// on a 50k corpus. The legacy [`Default`] is the dimension-blind global
    /// baseline and stays only for serde deserialization + the
    /// shape-unknown callers (see `STATUS.md` — removed in v0.6.0).
    ///
    /// Applied (mirroring the auto-scaled branch of `resolve_operating_point`):
    /// `index.nlist = round(2·√N)` clamped, `quant.subdim` = the largest
    /// divisor of `d` ≤ min(64, max(1, d/8)), `paths.balanced_nprobe` =
    /// nlist/16, `paths.balanced_rerank` = clamp(N/250, 200, 8000),
    /// top-1 assignment (`index.spill = 1`), shared-LUT build
    /// (`quant.pq_residual = false`). Every other field keeps the global
    /// default; explicit overrides the caller applies afterwards win by
    /// construction.
    ///
    /// Note: the engine's hardware auto-tune (`ProxicordEngine::new`) keys on
    /// the sentinel defaults (nprobe 144 / rerank 1200); a shape-derived
    /// config carries its own values, so the tune correctly leaves it alone.
    pub fn from_shape(n: usize, d: usize) -> L2Config {
        Self::from_shape_with_ram(n, d, 0.0)
    }

    /// [`Self::from_shape`] with a known available-RAM budget (MB). The RAM
    /// figure feeds the dynamic resident budget arithmetic
    /// (`auto_scale_params.fits_ram` / `ram_warning`) — warn-only; precision
    /// is never silently switched.
    pub fn from_shape_with_ram(n: usize, d: usize, available_ram_mb: f64) -> L2Config {
        let auto = crate::engines::benchmark::auto_scale_params(n, d, available_ram_mb);
        let mut cfg = L2Config::default();
        cfg.index.nlist = auto.nlist;
        cfg.quant.subdim = auto.subdim;
        cfg.paths.balanced_nprobe = auto.nprobe;
        cfg.paths.balanced_rerank = auto.rerank;
        cfg.index.spill = 1;
        cfg.quant.pq_residual = false;
        cfg
    }

    /// Budget for a single execution path (blueprint §18.2).
    pub fn path_budget(
        &self,
        path: crate::core::types::ExecutionPath,
    ) -> crate::core::types::PathBudget {
        let p = &self.paths;
        let (nprobe, rerank, candidates) = match path {
            crate::core::types::ExecutionPath::Fast => {
                (p.fast_nprobe, p.fast_rerank, p.fast_candidates)
            }
            crate::core::types::ExecutionPath::Balanced => {
                (p.balanced_nprobe, p.balanced_rerank, p.balanced_candidates)
            }
            crate::core::types::ExecutionPath::Safety => {
                (p.safety_nprobe, p.safety_rerank, p.safety_candidates)
            }
        };
        crate::core::types::PathBudget {
            nprobe: nprobe.min(self.index.nlist),
            candidate_top: candidates,
            rerank_top: rerank,
            max_scored_vectors: p.max_scored_vectors,
            time_budget_us: 0,
        }
    }

    /// Resolve the effective `pipeline.exact_rerank_top` cap against the
    /// requested per-path rerank budgets (benchmark-harness integrity fix,
    /// 2026-10-16 forensic audit).
    ///
    /// The exact stage clamps every path's rerank budget at the global cap
    /// (`retrieval.rs`: `budget.rerank_top.min(exact_rerank_top)`), so a
    /// harness that requests `paths.balanced_rerank = 4000` with the default
    /// cap of 2000 silently measures a 2000-deep rerank under a
    /// "rerank=4000" label. Confirmed on
    /// `artifacts/new_scripts/run_sift_deep`: the 2000 and 4000 grid rows are
    /// identical to five decimals on both datasets while `avg_scored` is
    /// pinned at exactly 2000.0 — the rerank knob had no effect above the
    /// cap and half the OPQ grid was a duplicate measurement.
    ///
    /// Contract:
    /// - `explicit_cap = Some(c)` (the `L2_EXACT_RERANK_TOP` recall-ceiling
    ///   experiment knob) wins verbatim, even when it truncates a requested
    ///   budget (`clamped = true`, the caller must warn).
    /// - `explicit_cap = None`: the cap is raised to the widest requested
    ///   path budget so requested == effective (`raised = true` when that
    ///   changed anything).
    ///
    /// Defaults are unaffected: safety_rerank 2000 == cap 2000, so the
    /// measured production operating point is byte-identical.
    pub fn resolve_exact_rerank_cap(&mut self, explicit_cap: Option<usize>) -> ExactRerankCap {
        let widest_budget = self
            .paths
            .fast_rerank
            .max(self.paths.balanced_rerank)
            .max(self.paths.safety_rerank);
        let before = self.pipeline.exact_rerank_top;
        let effective = match explicit_cap {
            Some(c) => c,
            None => before.max(widest_budget),
        };
        self.pipeline.exact_rerank_top = effective;
        ExactRerankCap {
            effective,
            widest_budget,
            raised: effective > before,
            clamped: effective < widest_budget,
        }
    }
}

/// Outcome of [`L2Config::resolve_exact_rerank_cap`] (see its docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactRerankCap {
    /// The cap the search will actually apply.
    pub effective: usize,
    /// Widest per-path rerank budget the config requests.
    pub widest_budget: usize,
    /// The default cap was raised to cover the requested budget.
    pub raised: bool,
    /// An explicit cap truncates a requested budget (caller must warn).
    pub clamped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IndexConfig {
    pub nlist: usize,
    /// Training sample size for centroids + codebooks.
    pub train_sample: usize,
    pub kmeans_iters: usize,
    pub pq_iters: usize,
    pub seed: u64,
    /// Target total index size in MB (stretch gate: < 25 MB on SIFT1M).
    pub index_memory_budget_mb: f64,
    /// Shadow buffer merge threshold (vectors).
    pub shadow_merge_threshold: usize,
    /// IVF list spilling (build-time top-k centroid assignment). `1` (the
    /// default) is the classic top-1 assignment — behavior and serialized
    /// bytes are bit-identical to the pre-spilling format. `2` assigns every
    /// vector to its TWO nearest lists (ids duplicated, lists ~2x longer, the
    /// rerank store and PQ codebooks unchanged), which fixes the IVF
    /// assignment-boundary recall@1 miss: a vector is missed only when BOTH
    /// of its lists go unprobed. Search-side duplicate handling is automatic
    /// (`ExactRerankStage` dedups the adjacent id copies). Only 1 and 2 are
    /// implemented. Build via `L2_SPILL=2` (default OFF).
    pub spill: usize,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            // 2048 lists = the orbvec reference geometry (twice the candidates
            // per probe vs 4096, which is what makes recall@100 ~ 0.98 at
            // nprobe 48-96 with a shared-LUT 8-bit first stage).
            nlist: 2048,
            train_sample: 100_000,
            kmeans_iters: 12,
            pq_iters: 12,
            seed: 0x6c_32_73_70_61_63_65, // "proxicord"
            index_memory_budget_mb: 24.0,
            shadow_merge_threshold: 10_000,
            // Top-1 assignment (spilling OFF): the default lane's build,
            // bytes and search behavior are bit-identical to the certified
            // boards.
            spill: 1,
        }
    }
}

/// OPQ (Optimized Product Quantization) rotation configuration.
///
/// When `enabled`, the index build learns a deterministic orthonormal
/// rotation `R` and trains/scans the PQ codes in the rotated space, while
/// coarse routing and the exact rerank store stay in the original space
/// (rotation-invariant distances). Default OFF: the build path is byte-identical
/// to the pre-OPQ behavior until the M3 A/B proves a measured benefit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpqConfig {
    pub enabled: bool,
    pub seed: u64,
    /// Outer OPQ-iterative rounds (quantize -> align). Default 0: the
    /// parametric start alone is the trained rotation. Measured on hidden
    /// anisotropy, the alternate-optimization refinement converges to a
    /// strictly HIGHER PQ error than the one-shot covariance start (13.8-14.0
    /// vs 13.1) while adding real training cost, so it is kept only as an
    /// experimental knob.
    pub iterations: usize,
    /// Inner k-means iterations per block during rotation training.
    pub kmeans_iters: usize,
    /// Training rows used by the rotation trainer (capped by `index.train_sample`).
    pub train_sample: usize,
    /// PQ grid block width for the rotation (0 = inherit `quant.subdim`).
    pub subdim: usize,
    /// Train the rotation on the sampled rows' residuals `x - c_assign` (the
    /// space the residual lane actually quantizes) instead of the raw rows.
    /// Only meaningful in the residual lane (`quant.pq_residual = true`),
    /// which is validated at build time. Default false (raw-space training).
    /// M3 A/B knob: the raw-space parametric rotation measured +32.7% PQ
    /// error on SIFT1M, so this variant is the fair test of whether a
    /// residual-aligned rotation can reduce the scan work for recall@100.
    pub train_residual: bool,
}

impl Default for OpqConfig {
    fn default() -> Self {
        Self {
            // OPQ is the shipped default: the product is IVF-PQ + OPQ. The
            // rotation is orthonormal, so coarse routing, the exact rerank
            // store and ground truth are unaffected; only the PQ code path
            // (encoding, query LUT) is trained in the rotated space. Set this
            // to `false` explicitly to reproduce the pre-OPQ payload.
            enabled: true,
            seed: 0x0F0F_5EED_0F0F_5EED,
            iterations: 0,
            kmeans_iters: 8,
            train_sample: 32_768,
            subdim: 0,
            train_residual: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QuantConfig {
    pub plan: QuantPlan,
    /// Subquantizer width in dimensions (must divide the vector dim).
    pub subdim: usize,
    /// Enable the 1-bit binary Hamming filter stage (extra store).
    pub store_binary: bool,
    /// Precision of the compressed rerank store.
    pub rerank_precision: RerankPrecision,
    /// `true`: train PQ codebooks on residuals (per-list centroid subtraction)
    /// and rebuild the ADC LUT per list. `false` (default): the shared-LUT
    /// fast lane (orbvec reference `pq_residual = false`) — codebooks train on
    /// raw vectors, one LUT serves every list, so the scan is pure gathers and
    /// the query builds exactly one LUT.
    pub pq_residual: bool,
    /// Two-tier PQ (v5): a 4-bit filter tier (`filter_quant`, m × 4-bit, the
    /// same m/subdim as the rank tier) is scanned before the 8-bit rank tier
    /// and cuts the rank pass to the top fraction of each probed list.
    /// Default false; flipping it changes the build AND the query path
    /// together (the index must have been built with the same flag — a
    /// two-tier query request against a plain index logs and runs the v4
    /// path, it never errors).
    pub two_tier: bool,
    /// Global budget of tier-R (fine) candidates per query. The keep-fraction
    /// is derived: f = clamp(pool_target / scanned, keep_min, keep_max), so
    /// the rank-tier work is pinned at `pool_target` regardless of nprobe.
    pub two_tier_pool_target: usize,
    /// Lower clamp for the derived keep-fraction (never keep less than this
    /// fraction of a list).
    pub two_tier_keep_min: f32,
    /// Upper clamp for the derived keep-fraction (never keep more than this
    /// fraction of a list).
    pub two_tier_keep_max: f32,
    /// Per-list floor so short lists are never emptied by the fraction rule.
    pub two_tier_min_keep_per_list: usize,
    /// Rerank-store precision under two-tier: 4 (P4, 48 B/vec at 96-d,
    /// ~71 MB index) or 6 (P6, 72 B/vec, ~94 MB index). Byte-valued corpora
    /// keep the lossless U8 store regardless (byte data never gets worse).
    pub two_tier_rerank_bits: u8,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            plan: QuantPlan::Pq8,
            subdim: 8,
            store_binary: false,
            rerank_precision: RerankPrecision::Auto,
            // Shared-LUT fast lane by default (the production reference
            // operating point); residual PQ stays selectable for deep recall.
            pq_residual: false,
            // Two-tier OFF by default: the no-two-tier build/query behavior is
            // byte-identical to v4 (the payload carries no two-tier section).
            // Design operating point when enabled: nprobe 128 ⇒
            // f = 20k/62.5k = 0.32, fine pool ≈ 20k, P4 rerank.
            two_tier: false,
            two_tier_pool_target: 20_000,
            two_tier_keep_min: 0.05,
            two_tier_keep_max: 0.50,
            two_tier_min_keep_per_list: 64,
            two_tier_rerank_bits: 4,
        }
    }
}

impl QuantConfig {
    /// Build-time validation of the two-tier surface (spec §8.3). The
    /// `two_tier && !opq.enabled` case is deliberately NOT an error — it
    /// returns the warning text the build must print — because the filter–rank
    /// correlation all measured numbers rely on assumes the shared rotated
    /// space; non-OPQ two-tier is untested territory and must not silently
    /// become a default path, but it must also not be forbidden.
    pub fn validate_two_tier(&self) -> Result<Option<String>, String> {
        if !self.two_tier {
            // P4/P6/P4K/P6K are reachable only through the two-tier knob: an
            // explicit sub-byte `rerank_precision` without two-tier would
            // produce a store no pre-v5 reader understands for no measured
            // benefit.
            if self.rerank_precision.is_pq_packed() {
                return Err(format!(
                    "rerank_precision {:?} requires quant.two_tier = true",
                    self.rerank_precision
                ));
            }
            return Ok(None);
        }
        if self.two_tier_rerank_bits != 4 && self.two_tier_rerank_bits != 6 {
            return Err(format!(
                "two_tier_rerank_bits {} invalid (only 4 or 6)",
                self.two_tier_rerank_bits
            ));
        }
        // The OPQ warning is issued by the build (which knows the full config);
        // only the self-contained knob validity is checked here.
        Ok(None)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    pub fast_nprobe: usize,
    pub balanced_nprobe: usize,
    pub safety_nprobe: usize,
    pub fast_rerank: usize,
    pub balanced_rerank: usize,
    pub safety_rerank: usize,
    pub fast_candidates: usize,
    pub balanced_candidates: usize,
    pub safety_candidates: usize,
    pub max_scored_vectors: usize,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            // Predictive fast path (blueprint §18), calibrated by the
            // performance-engineering measurement on the SIFT1M frontier:
            // recall@100 >= 0.98 with the 16 B/vector shared-LUT 8-bit lane
            // needs ~96+ probed lists per query (nprobe 96 -> recall@100
            // 0.9844, 128 -> 0.9923), so the fast lane must probe at least 64
            // lists — a 24-list fast probe scores only ~0.85 recall@100 and
            // measurably drags the gate's average down. The adaptive range
            // [64, 120] with balanced rerank 1500 keeps recall@100 ~0.9877
            // (statistically identical to 128/2000 at ~18% lower latency, p50
            // ~0.57 ms warm). Degenerate ties escalate to the Safety lane
            // (nprobe 512). The exact stage is bounded per path: fast-lane
            // queries exact-score the PQ-top-512, balanced queries the
            // PQ-top-1500.
            fast_nprobe: 64,
            balanced_nprobe: 144,
            safety_nprobe: 512,
            fast_rerank: 512,
            // 2026-08-11 precision campaign (PROXICORD_X_PRECISION_REPORT):
            // the mission's quality contract is recall@100 >= 0.989, which the
            // previous 120/1000 default (0.9844) does not meet. Measured on the
            // full 10,000-query SIFT1M set (interleaved w16, multiple reps,
            // deterministic): 144/1200 reaches recall@100 0.9904 with the best
            // QPS16 of every passing candidate (128/1500 0.9897, 136/1500
            // 0.9905-0.9912, 120/2000 0.9885-0.9895 — the last also fails the
            // gate at the 2000-query scale). The scan grows ~19% (59.3k ->
            // ~70.4k vectors) but the rerank budget stays below the 2000 hard
            // cap and QPS remains the best of the quality-passing set. deep1m
            // OPQ keeps its explicit 128/2000 point.
            balanced_rerank: 1200,
            safety_rerank: 2000,
            fast_candidates: 2000,
            balanced_candidates: 5000,
            safety_candidates: 8000,
            max_scored_vectors: 400_000,
        }
    }
}

/// A versioned **search-time** operating point.
///
/// A profile bundles only parameters that are applied at query time (probe
/// depth and exact-rerank budget). It never touches the index build, so
/// switching profiles cannot invalidate a built/serialized index, and two
/// profiles measured against the same index are directly comparable.
///
/// The name describes the *trade-off*, not a dataset: the same table is valid
/// everywhere, and which row to use is decided by the caller's recall/latency
/// SLO. That is deliberate — a dataset-named table would be a hardcoded answer
/// that silently stops being right when the data changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchProfile {
    pub name: &'static str,
    pub fast_nprobe: usize,
    pub balanced_nprobe: usize,
    pub fast_rerank: usize,
    pub balanced_rerank: usize,
    /// One-line description of the measured trade-off this row buys.
    pub note: &'static str,
}

/// The shipped search profiles, ordered from cheapest to most accurate.
///
/// The measured evidence behind the table (1M x 96-d Deep1M, IVF-PQ + OPQ,
/// nlist=2048, m=12, 8-bit uniform, 300 queries, 4 workers, warm-up excluded)
/// is that recall@100 stops being limited by probing and starts being limited
/// by the size of the exact-rerank pool:
///
/// | profile     | nprobe | rerank | recall@100 | p99       |
/// |-------------|--------|--------|------------|-----------|
/// | `latency`   | 144    | 1200   | 0.9664     | 1032 us   |
/// | `balanced`  | 256    | 1200   | 0.9709     | 1032 us   |
/// | `recall`    | 256    | 4000   | 0.9953     | 1849 us   |
/// | `recall_max`| 512    | 4000   | 0.9966     | 2064 us   |
///
/// Two facts follow and are why the table looks like this. First, quadrupling
/// the rerank pool at a fixed probe depth buys +2.4 pp of recall, while raising
/// the probe depth 4x at a fixed rerank pool buys +0.03 pp. Second, past
/// `nprobe` 256 the scan is redundant: the pool already holds more candidates
/// than the rerank budget will score, so extra probing only changes *which*
/// candidates compete for the same slots.
///
/// `latency` is the historical default and is kept as a row (not deleted) so
/// the competition protocol can state exactly which point it measured.
pub const SEARCH_PROFILES: &[SearchProfile] = &[
    SearchProfile {
        name: "latency",
        fast_nprobe: 64,
        balanced_nprobe: 144,
        fast_rerank: 512,
        balanced_rerank: 1200,
        note: "historical default; tuned for SIFT1M where 144/1200 reaches 0.9904",
    },
    SearchProfile {
        name: "balanced",
        fast_nprobe: 64,
        balanced_nprobe: 256,
        fast_rerank: 768,
        balanced_rerank: 2000,
        note: "wider probe with a slightly larger exact pool; small recall gain for a small cost",
    },
    SearchProfile {
        name: "recall",
        fast_nprobe: 128,
        balanced_nprobe: 256,
        fast_rerank: 1024,
        balanced_rerank: 4000,
        note: "meets the 0.98 recall@100 contract on 96-d OPQ data at ~1.8x the p99 of latency",
    },
    SearchProfile {
        name: "recall_max",
        fast_nprobe: 128,
        balanced_nprobe: 512,
        fast_rerank: 1024,
        balanced_rerank: 4000,
        note: "deepest shipped search point; +0.13 pp over recall for ~12% more p99",
    },
];

/// Look a profile up by name. `None` for an unknown name — callers must report
/// the miss rather than fall through to a default and mislabel the run.
pub fn search_profile(name: &str) -> Option<&'static SearchProfile> {
    let name = name.trim();
    SEARCH_PROFILES.iter().find(|p| p.name == name)
}

/// Apply a named profile's search-time parameters to `cfg`.
///
/// Returns `Err` for an unknown name so a typo cannot silently measure the
/// default profile under the wrong label.
pub fn apply_search_profile(
    cfg: &mut L2Config,
    name: &str,
) -> Result<&'static SearchProfile, String> {
    let profile = search_profile(name).ok_or_else(|| {
        format!(
            "unknown search profile '{name}' (known: {})",
            SEARCH_PROFILES
                .iter()
                .map(|p| p.name)
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    cfg.paths.fast_nprobe = profile.fast_nprobe;
    cfg.paths.balanced_nprobe = profile.balanced_nprobe;
    cfg.paths.fast_rerank = profile.fast_rerank;
    cfg.paths.balanced_rerank = profile.balanced_rerank;
    Ok(profile)
}

/// Difficulty-band count for the calibrated predictive nprobe table.
pub const PREDICTIVE_BANDS: usize = 10;

/// Predictive control engine configuration (Proxicord X M4).
///
/// The controller replaces the linear `adaptive_cells` difficulty map with a
/// **measured** per-difficulty-band minimum-nprobe table (calibrated on the
/// target dataset against ground truth: the smallest nprobe per band that
/// holds recall@100 >= 0.98), then applies marginal-gain escalation: run the
/// calibrated scan first and extend to the full balanced probe only when the
/// cheap result looks risky (list-spread guardrail + heap-worst vs next
/// centroid-distance signal). The floor is never *reduced* below the
/// calibrated table, and escalation only adds work, so quality is enforced
/// by construction plus a post-hoc floor check.
///
/// Default ON since the 2026-08-12 production decision (interleaved A/B,
/// sift1m, w12+w16, 3 reps each, artifacts/visionx/performance/m4_ab.json + docs
/// mapping): predictive-on recall@100 0.9913 vs 0.9896 off (identical in
/// 6/6 interleaved pairs), recall@10 1.0000 both, QPS delta -6% (within
/// machine noise), p95 -20% / p99 -29% at w12. The controller is now the
/// production fast-path guard: the calibrated table routes easy queries
/// cheaply while the M4.5 incremental escalation guarantees balanced
/// coverage whenever the cheap result looks risky — quality by construction.
///
/// Earlier evidence (artifacts/visionx/performance/m4_ab_{tableonly,listspread3,
/// margin05}.json): a table-only controller cut scan work ~14% (59.6k ->
/// 51.3k vecs/query) but recall@100 dropped 0.9875 -> 0.9811; both raw
/// escalation signals were net-negative pre-M4.5 (list-spread at 3 fired
/// 99.8% because the top-100 naturally spans many lists; margin 0.5 fired
/// 53.2% and cost ~22% QPS). Predictor overhead measured 0.02us/query, far
/// inside the 10us budget. Re-measure per dataset with `perf_profiler
/// calibrate`.
///
/// M4.5 (incremental escalation, `search_with_order_adaptive`): the
/// escalation stage no longer re-runs the whole Balanced lane from scratch
/// when a signal fires (the pre-fix behavior: ~2x scan + 2x exact rerank on
/// ~100% of k=100 queries, measured -52.8% QPS vs predictive-off). It now
/// scans the calibrated probe set, evaluates the risk signals on the PQ
/// top-k (no exact work), extends to the balanced probe set in the SAME
/// bounded heap when a signal fires, and runs the exact rerank exactly once
/// — the merged candidate set is bit-identical to the old Balanced re-run,
/// so the recall@100 gain is preserved by construction. Re-measured w16
/// (artifacts/visionx/performance/m4_ab.json, 2000 queries, 3 interleaved reps,
/// LOAD 1-10): predictive-on QPS delta -6.4% (was -52.8%), recall@100
/// 0.9897 kept vs 0.9875 off, recall@10 1.0000 both. The residual delta is
/// the cost of the guaranteed balanced coverage (list-spread at 3 still
/// fires on ~all k=100 queries); a k-relative escalation threshold is the
/// tuning knob if that coverage can be relaxed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictiveConfig {
    /// Master switch for the calibrated table + escalation controller.
    pub enabled: bool,
    /// Per-difficulty-band minimum nprobe (band = floor(difficulty * BANDS),)
    /// measured on SIFT1M against ground truth (recall@100 >= 0.98). Band 0
    /// = easiest queries, band BANDS-1 = hardest. Values are clamped to
    /// [min_nprobe, max_nprobe] at runtime.
    pub calibration: [usize; PREDICTIVE_BANDS],
    /// Absolute floor: the controller never probes below this, regardless of
    /// the calibration entry (protects against calibration gaps/out-of-distribution
    /// queries scoring near 0 difficulty).
    pub min_nprobe: usize,
    /// Hard cap: never probe above this (normally `paths.balanced_nprobe`).
    pub max_nprobe: usize,
    /// Marginal-gain escalation: after the calibrated scan, extend to the
    /// balanced probe when the PQ-heap worst distance is within this ratio of
    /// the next unprobed centroid's distance (a plausible better candidate
    /// may exist in an unprobed list). 0 disables this signal (list-spread
    /// guardrail still applies).
    pub escalation_margin_ratio: f32,
    /// Marginal-gain escalation: extend when the returned top-k spans at
    /// least this many distinct lists (boundary/ambiguous query signal).
    /// NOTE (M4 measured): at k=100 this signal is non-discriminative on
    /// SIFT1M — a top-100 naturally spans 3+ lists, so threshold 3 fires on
    /// 99.8% of queries and doubles the most expensive stage (-56% QPS). Use
    /// with a k-relative threshold or the margin signal instead.
    pub escalation_lists: usize,
    /// Scan-layer safe early termination: when > 0, the scan stops once the
    /// bounded heap is full and its worst PQ distance is below
    /// `(1 + ratio) * next_centroid_distance` (the next unprobed list's
    /// centroid). NOTE: centroid distance is a *heuristic* lower bound for
    /// the shared-LUT lane (no per-list radius is stored), so this is NOT
    /// provably lossless — it must be validated by the quality-floor gate and
    /// the M4 A/B recall measurement. 0 disables it (default; the calibrated
    /// table + escalation alone are the safe production path).
    pub early_stop_ratio: f32,
    /// Overhead budget (us) for the whole controller per query; measured in
    /// the cost model (`predictor_overhead_us`).
    pub max_overhead_us: u64,
}

impl Default for PredictiveConfig {
    fn default() -> Self {
        Self {
            // 2026-08-12 production decision: the predictive fast-path guard
            // is the production default (recall@100 +0.17pp vs off, identical
            // across 6/6 interleaved reps; QPS within noise; see the struct
            // docs). `L2_PREDICTIVE=0` still disables it for A/B.
            enabled: true,
            // Measured on SIFT1M (perf_profiler calibrate, 3000 queries,
            // deep-rerank 2000, gate recall@100 >= 0.98 AND recall@10 >= 0.999):
            // the margin/spread difficulty metric concentrates SIFT1M queries
            // in bands 5-9 (difficulty >= 0.5; bands 0-4 hold only 122/3000
            // queries, below the evidence threshold), and EVERY measured band
            // needs nprobe 96 — i.e. the linear map's 120-probe ceiling for
            // hard queries is 25% more work than the measured minimum. Bands
            // 0-4 get the min_nprobe floor (32) with escalation protecting the
            // quality floor if such queries ever appear. Re-measure per
            // dataset with `perf_profiler calibrate`.
            calibration: [32, 32, 32, 32, 32, 96, 96, 96, 96, 96],
            min_nprobe: 32,
            // Tracks the balanced probe (paths.balanced_nprobe = 144 since the
            // 2026-08-11 precision campaign); the controller never probes above
            // the balanced budget.
            max_nprobe: 144,
            escalation_margin_ratio: 0.0,
            escalation_lists: 3,
            early_stop_ratio: 0.0,
            max_overhead_us: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RoutingConfig {
    /// Difficulty thresholds for path selection (blueprint §9.2.1).
    pub fast_threshold: f32,
    pub balanced_threshold: f32,
    /// Risk thresholds (low/medium/high).
    pub risk_low: f32,
    pub risk_medium: f32,
    /// Routing analysis timeout in microseconds.
    pub timeout_us: u64,
    /// Circuit breaker: consecutive failures before tripping.
    pub breaker_trip_threshold: u32,
    /// Circuit breaker cooldown in microseconds.
    pub breaker_cooldown_us: u64,
    /// Fall back to the exhaustive path above this difficulty.
    pub fallback_difficulty: f32,
    /// Fast-path guardrail: if a Fast-lane result's top-k spans more than this
    /// many distinct source lists, the query sits at a cell boundary and the
    /// execution engine re-runs the Balanced lane (blueprint §18.5).
    pub fast_escalation_lists: usize,
    /// Two-level (hierarchical) IVF routing: cluster the `nlist` centroids
    /// into `hier_nsuper` super-centroids (deterministic k-means over the
    /// centroid matrix, derived seed) and select the probe set from the
    /// nearest super-clusters only. Reduces the per-query coarse pass to a
    /// few hundred KB and concentrates probing on spatially coherent lists.
    /// Built lazily (never serialized) so the index payload is byte-identical
    /// to the flat-routing format.
    ///
    /// Default OFF (2026-08-12 A/B): on sift1m it is recall-neutral
    /// (predictive-on 0.9913 vs hier+pred 0.9904, both above the 0.989 gate)
    /// but on deep1m OPQ it regresses recall@100 0.9806 -> 0.9775 (below the
    /// 0.98 contract) and halves QPS — the super-centroid structure is
    /// trained in the original space while OPQ scans in the rotated space, so
    /// it cannot adapt to deep1m's flatter centroid geometry. Kept as a
    /// measured opt-in (`L2_ROUTING_HIER=1`) until an OPQ-aware variant is
    /// proven. The production default stays flat routing.
    pub hierarchical: bool,
    /// Super-centroid count for the hierarchical level (0 = auto:
    /// `min(256, nlist/2)`). Must be `>= 2` and `< nlist` to activate.
    pub hier_nsuper: usize,
    /// Deterministic k-means iterations for the super-centroid training.
    pub hier_iters: usize,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            // Calibrated on the reference margin/spread difficulty score
            // (0 = clear in-cell query, 1 = ambiguous): SIFT1M in-distribution
            // queries score below ~0.5, so the fast threshold sits at 0.5 and
            // only genuinely ambiguous queries escalate to Balanced/Safety.
            fast_threshold: 0.5,
            balanced_threshold: 0.8,
            risk_low: 0.3,
            risk_medium: 0.6,
            timeout_us: 50,
            breaker_trip_threshold: 5,
            breaker_cooldown_us: 1_000_000,
            fallback_difficulty: 1.0,
            // A concentrated top-10 (1-2 lists) is a clean in-cell query; 3+
            // distinct lists means boundary ambiguity -> escalate. Tune per
            // dataset: SIFT1M fast-path top-10s use 1-2 lists.
            fast_escalation_lists: 3,
            // Two-level routing OFF by default (2026-08-12 A/B: sift1m
            // neutral, deep1m OPQ regresses recall below contract — see the
            // field docs). Enable with `L2_ROUTING_HIER=1`.
            hierarchical: false,
            hier_nsuper: 256,
            hier_iters: 12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    /// Stage capacities (blueprint §17.1: 10M->5K->2K->500->200->10).
    pub binary_top: usize,
    pub coarse_top: usize,
    pub refined_top: usize,
    pub residual_top: usize,
    /// Max candidates the exact rerank scores. The scan already orders by the
    /// full mixed-bit PQ distance, so only the PQ-best `exact_rerank_top`
    /// candidates need exact scoring for a given k (k <= exact_rerank_top).
    /// Bounding this is what makes the fast path cheap: at nprobe=8 the scan
    /// yields ~2k candidates, but scoring the PQ-top-256 (not all 2k) against
    /// the 128 B/vec rerank store is ~10x less memory traffic.
    pub exact_rerank_top: usize,
    /// Enable the f64 codebook re-score stage. Off by default: the scan's
    /// f32 LUT distance already ranks candidates, and the exact rerank does
    /// the definitive ordering, so this stage is a quality-of-ties nicety.
    pub residual_refine: bool,
    pub early_exit_ratio: f32,
    /// Time budget (us) for the whole candidate-generation chain.
    pub stage_time_budget_us: u64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            binary_top: 5000,
            coarse_top: 2000,
            refined_top: 5000,
            residual_top: 4000,
            exact_rerank_top: 2000,
            residual_refine: false,
            early_exit_ratio: 0.9,
            stage_time_budget_us: 400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub workers: usize,
    pub queue_capacity: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            workers: 16,
            queue_capacity: 4096,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub index_path: String,
    pub shadow_path: String,
    pub checksum: bool,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            index_path: "artifacts/proxicord.index".to_string(),
            shadow_path: "artifacts/proxicord.shadow".to_string(),
            checksum: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchConfig {
    pub dataset_dir: String,
    pub workers: usize,
    pub queries: usize,
    pub k: usize,
    pub out_path: String,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            dataset_dir: "datasets".to_string(),
            workers: 16,
            queries: 10_000,
            k: 10,
            out_path: "artifacts/proxicord_bench.json".to_string(),
        }
    }
}

/// The configuration engine implementation.
#[derive(Debug, Default)]
pub struct ConfigEngineImpl {
    config: L2Config,
    overrides: BTreeMap<String, String>,
}

impl ConfigEngineImpl {
    pub fn new(config: L2Config) -> Self {
        Self {
            config,
            overrides: BTreeMap::new(),
        }
    }

    pub fn config(&self) -> &L2Config {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut L2Config {
        &mut self.config
    }
}

impl ConfigEngine for ConfigEngineImpl {
    type Config = L2Config;
    type Error = String;

    fn load(&mut self, path: Option<&str>) -> Result<Self::Config, Self::Error> {
        if let Some(path) = path {
            let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
            let parsed: L2Config =
                serde_json::from_str(&text).map_err(|e| format!("invalid config {path}: {e}"))?;
            self.config = parsed;
        }
        self.apply_overrides();
        Ok(self.config.clone())
    }

    fn get(&self, key: &str) -> Option<String> {
        self.overrides.get(key).cloned()
    }

    fn set(&mut self, key: &str, value: String) -> Result<(), Self::Error> {
        self.overrides.insert(key.to_string(), value);
        Ok(())
    }

    fn reload(&mut self) -> Result<(), Self::Error> {
        self.apply_overrides();
        Ok(())
    }
}

impl ConfigEngineImpl {
    fn apply_overrides(&mut self) {
        for (k, v) in &self.overrides {
            apply_override(&mut self.config, k, v);
        }
    }
}

/// Shallow dotted-path override application (e.g. `index.nlist=8192`).
fn apply_override(config: &mut L2Config, key: &str, value: &str) {
    let mut parts = key.split('.');
    let section = parts.next().unwrap_or("");
    let field = parts.next().unwrap_or("");
    let parsed_u = |s: &str| s.parse::<usize>().ok();
    let parsed_f = |s: &str| s.parse::<f64>().ok();
    match (section, field) {
        ("index", "nlist") => {
            if let Some(v) = parsed_u(value) {
                config.index.nlist = v
            } else {
                config.index.nlist = value.parse().unwrap_or(config.index.nlist);
            }
        }
        ("index", "train_sample") => {
            if let Some(v) = parsed_u(value) {
                config.index.train_sample = v
            }
        }
        ("index", "kmeans_iters") => {
            if let Some(v) = parsed_u(value) {
                config.index.kmeans_iters = v
            }
        }
        ("index", "pq_iters") => {
            if let Some(v) = parsed_u(value) {
                config.index.pq_iters = v
            }
        }
        ("index", "index_memory_budget_mb") => {
            if let Some(v) = parsed_f(value) {
                config.index.index_memory_budget_mb = v
            }
        }
        ("quant", "plan") => {
            config.quant.plan = match value {
                "pq4" => QuantPlan::Pq4,
                "pq8" => QuantPlan::Pq8,
                _ => QuantPlan::Dpq,
            }
        }
        ("quant", "store_binary") => config.quant.store_binary = value == "true",
        ("quant", "two_tier") => config.quant.two_tier = value == "true",
        ("quant", "two_tier_pool_target") => {
            if let Some(v) = parsed_u(value) {
                config.quant.two_tier_pool_target = v
            }
        }
        ("quant", "two_tier_keep_min") => {
            if let Some(v) = parsed_f(value) {
                config.quant.two_tier_keep_min = v as f32
            }
        }
        ("quant", "two_tier_keep_max") => {
            if let Some(v) = parsed_f(value) {
                config.quant.two_tier_keep_max = v as f32
            }
        }
        ("quant", "two_tier_min_keep_per_list") => {
            if let Some(v) = parsed_u(value) {
                config.quant.two_tier_min_keep_per_list = v
            }
        }
        ("quant", "two_tier_rerank_bits") => {
            if let Ok(v) = value.parse::<u8>() {
                config.quant.two_tier_rerank_bits = v
            }
        }
        ("opq", "enabled") => config.opq.enabled = value == "true",
        ("opq", "iterations") => {
            if let Some(v) = parsed_u(value) {
                config.opq.iterations = v
            }
        }
        ("opq", "kmeans_iters") => {
            if let Some(v) = parsed_u(value) {
                config.opq.kmeans_iters = v
            }
        }
        ("opq", "train_sample") => {
            if let Some(v) = parsed_u(value) {
                config.opq.train_sample = v
            }
        }
        ("opq", "seed") => {
            if let Ok(v) = value.parse::<u64>() {
                config.opq.seed = v
            }
        }
        ("opq", "subdim") => {
            if let Some(v) = parsed_u(value) {
                config.opq.subdim = v
            }
        }
        ("opq", "train_residual") => config.opq.train_residual = value == "true",
        ("paths", "fast_nprobe") => {
            if let Some(v) = parsed_u(value) {
                config.paths.fast_nprobe = v
            }
        }
        ("paths", "balanced_nprobe") => {
            if let Some(v) = parsed_u(value) {
                config.paths.balanced_nprobe = v
            }
        }
        ("paths", "safety_nprobe") => {
            if let Some(v) = parsed_u(value) {
                config.paths.safety_nprobe = v
            }
        }
        ("paths", "balanced_rerank") => {
            if let Some(v) = parsed_u(value) {
                config.paths.balanced_rerank = v
            }
        }
        ("paths", "safety_rerank") => {
            if let Some(v) = parsed_u(value) {
                config.paths.safety_rerank = v
            }
        }
        ("routing", "fallback_difficulty") => {
            if let Some(v) = parsed_f(value) {
                config.routing.fallback_difficulty = v as f32
            }
        }
        ("routing", "hierarchical") => config.routing.hierarchical = value == "true",
        ("routing", "hier_nsuper") => {
            if let Some(v) = parsed_u(value) {
                config.routing.hier_nsuper = v
            }
        }
        ("routing", "hier_iters") => {
            if let Some(v) = parsed_u(value) {
                config.routing.hier_iters = v
            }
        }
        ("predictive", "enabled") => config.predictive.enabled = value == "true",
        ("predictive", "min_nprobe") => {
            if let Some(v) = parsed_u(value) {
                config.predictive.min_nprobe = v
            }
        }
        ("predictive", "max_nprobe") => {
            if let Some(v) = parsed_u(value) {
                config.predictive.max_nprobe = v
            }
        }
        ("predictive", "escalation_margin_ratio") => {
            if let Some(v) = parsed_f(value) {
                config.predictive.escalation_margin_ratio = v as f32
            }
        }
        ("predictive", "escalation_lists") => {
            if let Some(v) = parsed_u(value) {
                config.predictive.escalation_lists = v
            }
        }
        ("predictive", "early_stop_ratio") => {
            if let Some(v) = parsed_f(value) {
                config.predictive.early_stop_ratio = v as f32
            }
        }
        ("runtime", "workers") => {
            if let Some(v) = parsed_u(value) {
                config.runtime.workers = v
            }
        }
        ("bench", "dataset_dir") => config.bench.dataset_dir = value.to_string(),
        ("bench", "queries") => {
            if let Some(v) = parsed_u(value) {
                config.bench.queries = v
            }
        }
        ("bench", "out_path") => config.bench.out_path = value.to_string(),
        ("storage", "index_path") => config.storage.index_path = value.to_string(),
        ("storage", "shadow_path") => config.storage.shadow_path = value.to_string(),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let cfg = L2Config::default();
        assert!(cfg.index.nlist >= 1024);
        assert!(cfg.paths.balanced_nprobe > cfg.paths.fast_nprobe);
        assert!(cfg.paths.safety_nprobe > cfg.paths.balanced_nprobe);
        assert!(cfg.runtime.workers >= 1);
    }
    #[test]
    fn predictive_fast_path_guard_is_production_default() {
        // 2026-08-12 production decision regression lock: the predictive
        // fast-path guard is ON by default (recall@100 +0.17pp vs off in 6/6
        // interleaved reps on sift1m AND +0.18pp on deep1m OPQ 0.9806 ->
        // 0.9824; QPS within noise; see PredictiveConfig docs). A silent
        // revert to `enabled: false` is a quality regression risk.
        let cfg = L2Config::default();
        assert!(cfg.predictive.enabled, "predictive guard must default ON");
        // Two-level routing stays OFF by default (2026-08-12 A/B: deep1m OPQ
        // regresses recall below contract; see RoutingConfig docs).
        assert!(
            !cfg.routing.hierarchical,
            "hierarchical routing must default OFF"
        );
        assert!(cfg.routing.hier_nsuper >= 2);
        // The cap must still track the balanced probe so the controller can
        // never probe past the balanced budget.
        assert_eq!(cfg.predictive.max_nprobe, cfg.paths.balanced_nprobe);
    }

    #[test]
    fn default_operating_point_is_measured_pareto_point() {
        // 2026-08-11 precision campaign regression lock: balanced 144/1200 is
        // the measured sift1m default that holds the recall@100 >= 0.989
        // contract at the full 10,000-query scale (0.9904, deterministic) with
        // the best QPS16 of the passing set. The prior 120/1000 point (0.9844)
        // fails that contract; deep1m OPQ keeps explicit 128/2000. A silent
        // change to this default is a quality/perf regression risk.
        let cfg = L2Config::default();
        assert_eq!(cfg.paths.balanced_nprobe, 144);
        assert_eq!(cfg.paths.balanced_rerank, 1200);
        // The rerank budget must stay below the exact-rerank hard cap so the
        // bounded heap bound is honored without clamping surprises.
        assert!(cfg.paths.balanced_rerank <= cfg.pipeline.exact_rerank_top);
        // The predictive cap must track the balanced probe so an enabled
        // controller can never probe past the balanced budget.
        assert_eq!(cfg.predictive.max_nprobe, cfg.paths.balanced_nprobe);
    }

    #[test]
    fn exact_rerank_cap_honors_requested_rerank_budget() {
        // 2026-10-16 audit regression lock (CONFIRMED, artifacts/new_scripts/
        // run_sift_deep): L2_BALANCED_RERANK=4000 with the default cap 2000
        // silently measured a 2000-deep rerank — the "rerank=2000" and
        // "rerank=4000" grid rows were identical to five decimals with
        // avg_scored pinned at 2000.0. Without an explicit cap, the requested
        // budget must be applied in full.
        let mut cfg = L2Config::default();
        cfg.paths.balanced_rerank = 4000;
        let r = cfg.resolve_exact_rerank_cap(None);
        assert!(r.raised, "cap must be raised to cover the requested budget");
        assert!(!r.clamped);
        assert_eq!(cfg.pipeline.exact_rerank_top, 4000);
        assert_eq!(r.effective, cfg.paths.balanced_rerank);
    }

    #[test]
    fn exact_rerank_cap_defaults_are_unchanged() {
        // The fix must not move the measured production point: with default
        // budgets (512/1200/2000) the widest budget equals the default cap,
        // so resolution is a no-op and the exact stage behaves byte-identical.
        let mut cfg = L2Config::default();
        let before = cfg.pipeline.exact_rerank_top;
        let r = cfg.resolve_exact_rerank_cap(None);
        assert!(!r.raised);
        assert!(!r.clamped);
        assert_eq!(cfg.pipeline.exact_rerank_top, before);
        assert_eq!(r.widest_budget, cfg.paths.safety_rerank);
    }

    #[test]
    fn explicit_exact_rerank_cap_wins_and_is_flagged() {
        // The recall-ceiling experiment knob (L2_EXACT_RERANK_TOP) must keep
        // its exact meaning: an explicit cap truncates even a larger
        // requested budget, and the truncation is reported, not hidden.
        let mut cfg = L2Config::default();
        cfg.paths.balanced_rerank = 4000;
        let r = cfg.resolve_exact_rerank_cap(Some(200));
        assert_eq!(cfg.pipeline.exact_rerank_top, 200);
        assert!(r.clamped);
        assert!(!r.raised);
        assert_eq!(r.widest_budget, 4000);
    }

    /// The profile table is a contract: names unique, every row coherent
    /// (a rerank budget must be able to hold the k=100 answer, and a profile
    /// may not have been given zero work), and an unknown name must be an
    /// error rather than a silent fallback to the default.
    #[test]
    fn search_profiles_are_coherent_and_named_uniquely() {
        use super::{apply_search_profile, search_profile, SEARCH_PROFILES};
        assert!(!SEARCH_PROFILES.is_empty());
        let mut seen = std::collections::BTreeSet::new();
        for p in SEARCH_PROFILES {
            assert!(seen.insert(p.name), "duplicate profile name {}", p.name);
            assert!(!p.name.is_empty() && !p.note.is_empty());
            assert!(p.fast_nprobe >= 1 && p.balanced_nprobe >= 1);
            assert!(p.fast_rerank >= 100, "{}: rerank must hold k=100", p.name);
            assert!(
                p.balanced_rerank >= 100,
                "{}: rerank must hold k=100",
                p.name
            );
            assert!(
                p.fast_nprobe <= p.balanced_nprobe,
                "{}: the fast lane must not probe deeper than balanced",
                p.name
            );
        }
        // Lookup is exact and never guesses.
        assert_eq!(search_profile("latency").map(|p| p.name), Some("latency"));
        assert!(
            search_profile("latency ").is_some(),
            "lookup trims whitespace"
        );
        assert!(search_profile("nope").is_none());
        assert!(search_profile("").is_none());

        let mut cfg = L2Config::default();
        let applied = apply_search_profile(&mut cfg, "recall").expect("known profile");
        assert_eq!(cfg.paths.balanced_nprobe, applied.balanced_nprobe);
        assert_eq!(cfg.paths.balanced_rerank, applied.balanced_rerank);
        assert_eq!(cfg.paths.fast_nprobe, applied.fast_nprobe);
        assert_eq!(cfg.paths.fast_rerank, applied.fast_rerank);
        // A profile may only touch search-time parameters.
        let base = L2Config::default();
        assert_eq!(cfg.index.nlist, base.index.nlist);
        assert_eq!(cfg.quant.plan, base.quant.plan);
        assert_eq!(cfg.quant.subdim, base.quant.subdim);
        assert_eq!(cfg.opq.enabled, base.opq.enabled);

        // An unknown name is an error that lists the valid names.
        let err = apply_search_profile(&mut cfg, "bogus").unwrap_err();
        assert!(err.contains("bogus") && err.contains("latency"), "{err}");
        // ...and a failed apply must not have mutated the config.
        assert_eq!(cfg.paths.balanced_rerank, applied.balanced_rerank);
    }

    /// The `recall` profile exists precisely because the historical default
    /// cannot meet the 0.98 recall@100 contract on 96-d OPQ data: the exact
    /// rerank pool (not the probe depth) is the binding constraint, so the
    /// profile must widen the *rerank* budget materially.
    #[test]
    fn recall_profile_widens_the_rerank_pool_not_just_probing() {
        use super::search_profile;
        let latency = search_profile("latency").unwrap();
        let recall = search_profile("recall").unwrap();
        assert!(
            recall.balanced_rerank >= 2 * latency.balanced_rerank,
            "recall profile must materially widen the exact-rerank pool ({} vs {})",
            recall.balanced_rerank,
            latency.balanced_rerank
        );
        assert!(recall.balanced_nprobe >= latency.balanced_nprobe);
        // The deepest point must be at least as accurate as `recall`.
        let max = search_profile("recall_max").unwrap();
        assert!(max.balanced_nprobe >= recall.balanced_nprobe);
        assert!(max.balanced_rerank >= recall.balanced_rerank);
    }

    #[test]
    fn overrides_apply() {
        let mut engine = ConfigEngineImpl::new(L2Config::default());
        engine.set("index.nlist", "8192".into()).unwrap();
        engine.reload().unwrap();
        assert_eq!(engine.config().index.nlist, 8192);
    }

    #[test]
    fn json_roundtrip() {
        let cfg = L2Config::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: L2Config = serde_json::from_str(&json).unwrap();
        assert_eq!(back.index.nlist, cfg.index.nlist);
        assert_eq!(back.paths.safety_nprobe, cfg.paths.safety_nprobe);
    }
}
