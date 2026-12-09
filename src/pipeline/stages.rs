//! Retrieval pipeline stages (blueprint §17.1 / §17.3).
//!
//! The blueprint's `Stage::process(CandidateSet) -> CandidateSet` interface is
//! realized over an internal `Vec<Scored>` that carries the probed list id with
//! every candidate, so later stages can re-score a candidate from its stored
//! codes without an id->list map (which would cost index memory).
//!
//! Stage ladder (blueprint §17.1):
//!   1. Binary filter     10M -> 5K   (Hamming, optional store)
//!   2. Coarse PQ         5K  -> 2K   (4-bit subquantizer LUT only)
//!   3. Refined PQ        2K  -> 500  (full residual LUT)
//!   4. Residual refine   500 -> 200  (f64 codebook re-score)
//!   5. Exact rerank      200 -> 10   (compressed rerank store)

use crate::engines::config::PipelineConfig;
use crate::engines::index::IvfIndex;
use crate::pipeline::cascade::{self, CascadeTrace};

/// A scanned candidate with its probed list and in-list position.
///
/// The in-list position is captured at scan time so later stages can read the
/// candidate's stored codes in O(1) instead of linearly searching the list's
/// id block (which costs ~list_len per candidate on large lists).
#[derive(Debug, Clone, Copy)]
pub struct Scored {
    pub id: u32,
    pub list: u32,
    pub pos: u32,
    pub dist: f32,
}

/// Per-query context shared by every stage.
pub struct StageRuntime<'a> {
    pub index: &'a IvfIndex,
    pub query: &'a [f32],
}

pub trait Stage {
    fn name(&self) -> &'static str;
    fn process(&self, candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored>;
}

// ---------------------------------------------------------------------------
// Stage 1: binary Hamming filter (optional store)
// ---------------------------------------------------------------------------

pub struct BinaryFilterStage {
    pub top: usize,
}

impl Stage for BinaryFilterStage {
    fn name(&self) -> &'static str {
        "binary_filter"
    }

    fn process(&self, candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored> {
        let Some((bq, offsets, codes)) = rt.index.binary() else {
            return candidates;
        };
        if candidates.len() <= self.top {
            return candidates;
        }
        let qcode = bq.encode(rt.query);
        let words = bq.words * 8;
        use rayon::prelude::*;
        let mut scored: Vec<(u32, u32, u32, u32)> = if candidates.len() >= 256 {
            candidates
                .par_iter()
                .map(|c| {
                    let list = c.list as usize;
                    let start = offsets[list] as usize;
                    let pos = c.pos as usize;
                    let code = &codes[start + pos * words..start + pos * words + words];
                    let h = bq.hamming(&qcode, code);
                    (h, c.id, c.list, c.pos)
                })
                .collect()
        } else {
            candidates
                .iter()
                .map(|c| {
                    let list = c.list as usize;
                    let start = offsets[list] as usize;
                    let pos = c.pos as usize;
                    let code = &codes[start + pos * words..start + pos * words + words];
                    let h = bq.hamming(&qcode, code);
                    (h, c.id, c.list, c.pos)
                })
                .collect()
        };
        if scored.len() > self.top {
            scored.select_nth_unstable_by(self.top, |a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });
            scored.truncate(self.top);
        }
        scored.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        scored
            .into_iter()
            // Carry the Hamming distance as the ordering distance. Every
            // downstream consumer (`PqRefinedStage`, the exact stage's
            // pre-select) ranks by `dist`; a constant 0.0 collapsed both keys
            // to `id` order, silently handing the exact rerank the lowest-id
            // survivors of the Hamming filter instead of the closest ones.
            .map(|(h, id, list, pos)| Scored {
                id,
                list,
                pos,
                dist: h as f32,
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Stage 2: coarse PQ (4-bit subquantizers only)
// ---------------------------------------------------------------------------

pub struct PqCoarseStage {
    pub top: usize,
}

impl Stage for PqCoarseStage {
    fn name(&self) -> &'static str {
        "pq_coarse"
    }

    fn process(&self, candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored> {
        if candidates.len() <= self.top {
            return candidates;
        }
        // This stage re-scores with a per-list *residual* coarse LUT; it is
        // only meaningful for residual-PQ indexes (the shared-LUT fast lane
        // encodes raw vectors, so centroid subtraction would mis-score).
        if !rt.index.residual || rt.index.quant.m4 == 0 {
            return candidates;
        }
        // Build one tiny coarse LUT (m4*16 entries) per unique list on demand.
        let nlist = rt.index.nlist;
        let mut lut_cache: Vec<Option<Vec<f32>>> = vec![None; nlist];
        let mut scored: Vec<(f32, u32, u32, u32)> = Vec::with_capacity(candidates.len());
        for c in &candidates {
            let list = c.list as usize;
            let coarse = if let Some(lut) = &lut_cache[list] {
                coarse_distance(rt, c, lut)
            } else {
                let lut = coarse_lut_for(rt, c.list);
                let d = coarse_distance(rt, c, &lut);
                lut_cache[list] = Some(lut);
                d
            };
            scored.push((coarse, c.id, c.list, c.pos));
        }
        scored.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        scored.truncate(self.top);
        scored
            .into_iter()
            .map(|(d, id, list, pos)| Scored {
                id,
                list,
                pos,
                dist: d,
            })
            .collect()
    }
}

/// Build the coarse (4-bit-only) LUT for one list.
fn coarse_lut_for(rt: &StageRuntime, list: u32) -> Vec<f32> {
    let index = rt.index;
    let list = list as usize;
    let centroid = &index.centroids()[list * index.dim..(list + 1) * index.dim];
    let mut qres = vec![0.0f32; index.dim];
    for d in 0..index.dim {
        qres[d] = rt.query[d] - centroid[d];
    }
    index.quant.coarse_lut(&qres)
}

/// Distance contribution from the 4-bit subquantizers only (the 8-bit groups
/// are skipped, so this is a cheap coarse ranking). `lut` is the compact
/// coarse LUT (`m4*16` entries ordered by 4-bit group index).
fn coarse_distance(rt: &StageRuntime, c: &Scored, lut: &[f32]) -> f32 {
    let quant = &rt.index.quant;
    let pos = c.pos as usize;
    let list_len = list_len_of(rt.index, c.list);
    let stride4 = list_len.div_ceil(2);
    let codes = rt.index.list_codes();
    let code_off = rt.index.list_code_offsets()[c.list as usize] as usize;
    let mut dist = 0.0f32;
    for s in 0..quant.m {
        if quant.bits[s] != 4 {
            continue;
        }
        let g4 = quant.m4_index[s];
        let byte = codes[code_off + quant.m8 * list_len + g4 * stride4 + pos / 2];
        let code = ((byte >> (4 * (pos % 2))) & 0x0F) as usize;
        dist += lut[g4 * 16 + code];
    }
    dist
}

// ---------------------------------------------------------------------------
// Stage 3: refined PQ (full residual LUT)
// ---------------------------------------------------------------------------

pub struct PqRefinedStage {
    pub top: usize,
}

impl Stage for PqRefinedStage {
    fn name(&self) -> &'static str {
        "pq_refined"
    }

    fn process(&self, candidates: Vec<Scored>, _rt: &StageRuntime) -> Vec<Scored> {
        // A zero cut keeps nothing; guard it before the `top - 1` selection
        // below, which would underflow.
        if self.top == 0 {
            return Vec::new();
        }
        if candidates.len() <= self.top {
            return candidates;
        }
        let mut sorted = candidates;
        // Distances are non-negative squared-L2, so `to_bits` orders like f32.
        // Pack (dist bits | id) into one u64 key: cheaper than a 4-key
        // total_cmp chain, and id is unique so ordering stays deterministic.
        sorted.select_nth_unstable_by_key(self.top - 1, |c| {
            ((c.dist.to_bits() as u64) << 32) | c.id as u64
        });
        sorted.truncate(self.top);
        sorted.sort_unstable_by_key(|c| ((c.dist.to_bits() as u64) << 32) | c.id as u64);
        sorted
    }
}

// ---------------------------------------------------------------------------
// Stage 4: residual refinement (f64 codebook re-score)
// ---------------------------------------------------------------------------

pub struct ResidualRefineStage {
    pub top: usize,
}

impl Stage for ResidualRefineStage {
    fn name(&self) -> &'static str {
        "residual_refine"
    }

    fn process(&self, candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored> {
        if candidates.len() <= self.top {
            return candidates;
        }
        // f64 re-score subtracts centroids, valid only for residual-PQ indexes.
        if !rt.index.residual {
            return candidates;
        }
        let mut scored: Vec<(f64, u32, u32, u32)> = Vec::with_capacity(candidates.len());
        for c in &candidates {
            scored.push((residual_codebook_distance(rt, c), c.id, c.list, c.pos));
        }
        scored.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        scored.truncate(self.top);
        scored
            .into_iter()
            .map(|(d, id, list, pos)| Scored {
                id,
                list,
                pos,
                dist: d as f32,
            })
            .collect()
    }
}

/// f64-accumulated distance from the query residual to the candidate's stored
/// codewords — removes f32 LUT-add error, tightening near-tie ordering.
fn residual_codebook_distance(rt: &StageRuntime, c: &Scored) -> f64 {
    let index = rt.index;
    let quant = &index.quant;
    let list = c.list as usize;
    let centroid = &index.centroids()[list * index.dim..(list + 1) * index.dim];
    let pos = c.pos as usize;
    let list_len = list_len_of(index, c.list);
    let stride4 = list_len.div_ceil(2);
    let codes = index.list_codes();
    let code_off = index.list_code_offsets()[list] as usize;
    let mut total = 0.0f64;
    for s in 0..quant.m {
        let code = if quant.bits[s] == 8 {
            let g8 = quant.m8_index[s];
            codes[code_off + g8 * list_len + pos] as usize
        } else {
            let g4 = quant.m4_index[s];
            let byte = codes[code_off + quant.m8 * list_len + g4 * stride4 + pos / 2];
            ((byte >> (4 * (pos % 2))) & 0x0F) as usize
        };
        let cw_base = quant.data_offsets[s] + code * quant.subdim;
        let mut d = 0.0f64;
        for d2 in 0..quant.subdim {
            let residual = rt.query[s * quant.subdim + d2] - centroid[s * quant.subdim + d2];
            let diff = residual as f64 - quant.data[cw_base + d2] as f64;
            d += diff * diff;
        }
        total += d;
    }
    total
}

// ---------------------------------------------------------------------------
// Stage 5: exact rerank
// ---------------------------------------------------------------------------

pub struct ExactRerankStage {
    pub k: usize,
    /// Max candidates to exact-score (see `PipelineConfig::exact_rerank_top`).
    pub exact_top: usize,
}

impl Stage for ExactRerankStage {
    fn name(&self) -> &'static str {
        "exact_rerank"
    }

    fn process(&self, mut candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored> {
        // `k = 0` is a legal request with an empty answer, and `exact_top` is
        // the bound the pre-select indexes with `- 1`. Guard BOTH here: the
        // pre-select runs before the `keep == 0` check below would have
        // returned, so a zero bound panicked instead of returning empty.
        if self.k == 0 || self.exact_top == 0 {
            return Vec::new();
        }
        // Bound the work: keep only the PQ-best `exact_top` candidates (the
        // scan ordered them by the full mixed-bit LUT, so the true top-k for
        // k <= exact_top sits in this prefix with overwhelming probability).
        // `select_nth` is O(n); the incoming order may be unsorted (list
        // order) when the refined stage was a no-op, so always select.
        if candidates.len() > self.exact_top {
            let key = |c: &Scored| {
                let public_id = rt.index.public_id(c.id).unwrap_or(c.id);
                (c.dist.to_bits() as u64) << 32 | public_id as u64
            };
            candidates.select_nth_unstable_by_key(self.exact_top - 1, key);
            candidates.truncate(self.exact_top);
        }
        // Score in ascending id order: the compressed rerank store is keyed by
        // id, so sequential ids touch sequential rows (prefetch-friendly and
        // far better under many concurrent queries than random access).
        candidates.sort_unstable_by_key(|c| c.id);
        // List spilling (`IndexConfig::spill` >= 2 builds): one vector's id
        // legitimately sits in several probed lists, so the pool can carry
        // duplicate copies that would otherwise occupy exact-rerank slots AND
        // double-count in the returned top-k. The id sort above clusters the
        // copies adjacently — keep one per id at O(pool) cost. The first copy
        // is kept (copies share the id; `dist` here is the PQ pre-score and
        // is recomputed exactly below anyway).
        if rt.index.spill() >= 2 {
            candidates.dedup_by_key(|c| c.id);
        }
        // Keep the source list with each score so the fast-path guardrail can
        // count distinct lists among the returned top-k.
        // Batch rerank with software prefetching: prefetch 8 candidates ahead
        // hides L2/DRAM latency for the next batch while SIMD work is in flight.
        // Write distances directly into candidates to avoid extra Vec allocs.
        let rerank = rt.index.rerank();
        let n = candidates.len();
        // Single batch: extract ids, compute distances with prefetch, write back.
        let ids: Vec<u32> = candidates.iter().map(|c| c.id).collect();
        let mut dists: Vec<f32> = vec![0.0; n];
        rerank.dist_batch_prefetched(&ids, rt.query, &mut dists);
        // Keep the existing candidate allocation and write exact distances
        // back into it. This avoids a third full-budget allocation/copy for
        // `(distance, id, list)` tuples before selecting the final top-k.
        for (candidate, &distance) in candidates.iter_mut().zip(&dists) {
            candidate.dist = distance;
            candidate.pos = 0;
        }
        // Distances are squared-L2, hence >= 0 (and never -0.0), so `to_bits`
        // orders exactly like f32; pack (dist bits | id) into one u64 key for
        // a cheap keyed partial selection. Non-finite distances are clamped
        // (can only arise from NaN queries, which the safety guard filters).
        let keep = self.k.min(candidates.len());
        if keep == 0 {
            return Vec::new();
        }
        let key = |c: &Scored| {
            let distance = if c.dist.is_finite() {
                c.dist
            } else {
                f32::INFINITY
            };
            let public_id = rt.index.public_id(c.id).unwrap_or(c.id);
            (distance.to_bits() as u64) << 32 | public_id as u64
        };
        candidates.select_nth_unstable_by_key(keep - 1, key);
        candidates.truncate(keep);
        candidates.sort_unstable_by_key(key);
        for candidate in &mut candidates {
            candidate.id = rt.index.public_id(candidate.id).unwrap_or(candidate.id);
        }
        candidates
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn list_len_of(index: &IvfIndex, list: u32) -> usize {
    (index.list_offsets()[list as usize + 1] - index.list_offsets()[list as usize]) as usize
}

/// Build the default stage ladder for a query (`k` = requested neighbors).
///
/// The scan already scores every probed candidate with the *full* mixed-bit
/// ADC LUT, so a separate 4-bit-only coarse re-ranking stage would be pure
/// redundant work (its subset signal is strictly weaker). The ladder is thus:
/// binary filter (optional) -> refined PQ (partial select, only when the
/// binary filter zeroed distances or the f64 residual refine needs a bound)
/// -> [residual refine (optional)] -> exact rerank.
/// Candidate-cascade stage (audit contract): staged candidate refinement
/// between the scan output and the exact rerank. The policy is resolved from
/// the environment once per process (`cascade::query_policy`); the executed
/// steps land in `trace` for the orchestrator's accounting.
pub struct CascadeStage {
    pub policy: cascade::CascadePolicy,
    /// The steps executed by the most recent `process` call (read by the
    /// orchestrator; stages are built per query, so no cross-query state).
    pub trace: CascadeTrace,
}

impl CascadeStage {
    pub fn new(policy: cascade::CascadePolicy) -> Self {
        Self {
            policy,
            trace: CascadeTrace::default(),
        }
    }
}

/// Concrete pipeline stage enum - eliminates Box<dyn Stage> dynamic dispatch
/// and per-query heap allocation.
pub enum PipelineStage {
    BinaryFilter(BinaryFilterStage),
    PqRefined(PqRefinedStage),
    ResidualRefine(ResidualRefineStage),
    Cascade(CascadeStage),
    ExactRerank(ExactRerankStage),
}

impl PipelineStage {
    pub fn name(&self) -> &'static str {
        match self {
            Self::BinaryFilter(s) => s.name(),
            Self::PqRefined(s) => s.name(),
            Self::ResidualRefine(s) => s.name(),
            Self::Cascade(_) => "cascade",
            Self::ExactRerank(s) => s.name(),
        }
    }

    pub fn process(&mut self, candidates: Vec<Scored>, rt: &StageRuntime) -> Vec<Scored> {
        match self {
            Self::BinaryFilter(s) => s.process(candidates, rt),
            Self::PqRefined(s) => s.process(candidates, rt),
            Self::ResidualRefine(s) => s.process(candidates, rt),
            Self::Cascade(s) => {
                // The cascade records its per-step trace on the stage (the
                // orchestrator reads it for the accounting; stages are built
                // per query, so no cross-query state).
                let (next, trace) = cascade::run(candidates, rt, &s.policy);
                s.trace = trace;
                next
            }
            Self::ExactRerank(s) => s.process(candidates, rt),
        }
    }
}

pub fn default_stages(
    k: usize,
    cfg: &PipelineConfig,
    exact_top: usize,
    has_binary: bool,
) -> Vec<PipelineStage> {
    let mut stages: Vec<PipelineStage> = Vec::with_capacity(5);
    stages.push(PipelineStage::BinaryFilter(BinaryFilterStage {
        top: cfg.binary_top,
    }));
    if has_binary || cfg.residual_refine {
        stages.push(PipelineStage::PqRefined(PqRefinedStage {
            top: cfg.refined_top,
        }));
    }
    if cfg.residual_refine {
        stages.push(PipelineStage::ResidualRefine(ResidualRefineStage {
            top: cfg.residual_top,
        }));
    }
    // Candidate cascade (audit contract): the staged refinement sits between
    // the scan output and the exact rerank. Env-gated (`L2_CASCADE=1`);
    // disabled by default, and a disabled policy's stage is never pushed so
    // the default ladder is byte-identical to the pre-cascade pipeline.
    let cascade_policy = cascade::query_policy();
    if cascade_policy.enabled {
        stages.push(PipelineStage::Cascade(CascadeStage::new(
            cascade_policy.clone(),
        )));
    }
    stages.push(PipelineStage::ExactRerank(ExactRerankStage {
        k,
        exact_top: exact_top.max(k),
    }));
    stages
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::L2Config;
    use crate::engines::index::{IvfIndex, RerankPrecision};

    fn build_spilled_index() -> IvfIndex {
        let dim = 32;
        let n = 3000;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 6) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 8.0 + rng.gen::<f32>();
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 64;
        cfg.index.train_sample = 1500;
        cfg.index.kmeans_iters = 5;
        cfg.index.pq_iters = 5;
        cfg.index.spill = 2;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap()
    }

    /// RA-002 closure: on a spill>=2 index the scan pool legitimately carries
    /// duplicate id copies (one per probed list that spilled the vector). The
    /// exact stage must yield EXACTLY ONE output row per id, and each row's
    /// distance must be the exact F16 distance recomputed from the id-keyed
    /// store (copies share the id; the kept copy's pre-score is irrelevant).
    #[test]
    fn exact_rerank_dedups_a_spilled_pool_to_one_row_per_id() {
        let index = build_spilled_index();
        assert!(index.spill() >= 2, "test requires a spilled index");
        let query = index.rerank().row_f32(17);
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        // A pool with duplicates: take every member of a few lists (a spill>=2
        // build places each id in several lists, so probed lists share ids)
        // and add explicit second copies on top.
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let mut pool: Vec<Scored> = Vec::new();
        for l in 0..4u32 {
            let s = offsets[l as usize] as usize;
            let e = offsets[l as usize + 1] as usize;
            for (pos, &id) in ids[s..e].iter().enumerate() {
                pool.push(Scored {
                    id,
                    list: l,
                    pos: pos as u32,
                    dist: (id as f32) * 0.25,
                });
            }
        }
        let unique_ids: std::collections::HashSet<u32> = pool.iter().map(|c| c.id).collect();
        // Duplicate every copy (the second occurrence carries a different
        // list/pos and a different pre-score, like a real spill pool).
        let dups: Vec<Scored> = pool
            .iter()
            .map(|c| Scored {
                id: c.id,
                list: (c.list + 1) % index.nlist as u32,
                pos: 0,
                dist: c.dist + 1.5,
            })
            .collect();
        pool.extend(dups);
        assert!(
            pool.len() > unique_ids.len(),
            "test pool must actually carry duplicate copies"
        );
        let k = 10;
        let stage = ExactRerankStage {
            k,
            exact_top: pool.len(), // no pre-select truncation: isolate the dedup
        };
        let out = stage.process(pool.clone(), &rt);
        // One row per id, and only k rows total.
        assert_eq!(out.len(), k.min(unique_ids.len()));
        let mut seen = std::collections::HashSet::new();
        for c in &out {
            assert!(seen.insert(c.id), "id {} returned twice", c.id);
            // The distance is the EXACT distance of the id (recomputed from
            // the id-keyed store), not a pre-score riding on a copy.
            let exact = index.rerank().dist(c.id, &query);
            assert_eq!(c.dist, exact, "row {} distance must be the exact one", c.id);
        }
        // Every returned id came from the pool's id set.
        for c in &out {
            assert!(unique_ids.contains(&c.id));
        }
        // Baseline equality (the closure spec's "identical exact distances"
        // pin, second reading): the answer must equal what a MANUALLY deduped
        // pool yields — the stage's dedup changes nothing about the top-k
        // except removing the duplicate rows. Distances are id-keyed (every
        // copy of an id shares the same exact distance), so the (id, dist)
        // sequences must match exactly, order included.
        let manual: Vec<Scored> = {
            let mut seen = std::collections::HashSet::new();
            pool.iter().filter(|c| seen.insert(c.id)).copied().collect()
        };
        let baseline = ExactRerankStage {
            k,
            exact_top: manual.len(),
        }
        .process(manual, &rt);
        let key = |c: &Scored| (c.id, c.dist.to_bits());
        let a: Vec<_> = out.iter().map(key).collect();
        let b: Vec<_> = baseline.iter().map(key).collect();
        assert_eq!(
            a, b,
            "the deduped answer must equal the manually deduped baseline \
             (one row per id, identical exact distances)"
        );
    }

    /// A zero request is a legal empty answer, never an underflow. Both the
    /// pre-select (`exact_top - 1`) and `truncate_top`-style cuts index with
    /// `n - 1`, so a zero bound must short-circuit before any selection.
    #[test]
    fn exact_rerank_zero_k_or_zero_bound_is_empty_not_a_panic() {
        let index = build_spilled_index();
        let query = index.rerank().row_f32(0);
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let pool: Vec<Scored> = (0..10u32)
            .map(|i| Scored {
                id: i,
                list: 0,
                pos: i,
                dist: i as f32,
            })
            .collect();
        let out = ExactRerankStage {
            k: 0,
            exact_top: 100,
        }
        .process(pool.clone(), &rt);
        assert!(out.is_empty(), "k=0 must return an empty result");
        let out = ExactRerankStage { k: 5, exact_top: 0 }.process(pool, &rt);
        assert!(out.is_empty(), "exact_top=0 must score nothing");
        let out = PqRefinedStage { top: 0 }.process(
            vec![Scored {
                id: 0,
                list: 0,
                pos: 0,
                dist: 1.0,
            }],
            &rt,
        );
        assert!(out.is_empty(), "top=0 must keep nothing");
    }
}
