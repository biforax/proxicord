//! Oracle Gap Diagnostics — WHERE recall leaks, per query (audit contract;
//! the reliability triad's measurement arm).
//!
//! The existing oracle machinery (`ValidationEngine::oracle_gap_report`,
//! the gate harness's brute-force oracle, the diagnostics mode) already
//! answers HOW MUCH recall leaks and at WHICH rank. This component
//! formalizes that machinery under one name and adds the audited breakdown:
//! for every missed true neighbor, attribute the loss to a location in the
//! audited pipeline —
//!
//! | Location | Meaning | Signal |
//!|---|---|---|
//!| `Routing` | the neighbor's list was never probed | id absent from the probed lists' id blocks |
//!| `Scan` | probed, but the bounded-heap PQ cut dropped it | PQ distance worse than `SearchStats::pool_cut_pq_dist` |
//!| `Cascade` | survived the scan cut, dropped by a cascade keep-cut | partial-F16 distance worse than `SearchStats::cascade_cut_dist` (when `cascade_ran`) |
//!| `PreSelect` | in the scan pool, but the exact stage's PQ pre-select dropped it (pool larger than the exact budget) — never exact-scored | PQ rank in the probed pool >= `SearchStats::exact_scored` |
//!| `Rerank` | exact-scored yet still missing from the returned top-k | reached the exact stage (expected ~0; nonzero = dedup/tie/k-cut artifact worth investigating) |
//!| `Unknown` | the stats needed for attribution were unavailable | binary-store lanes (pool cut 0), empty scans |
//!
//! Attribution inputs are the ordinary per-query artifacts the search path
//! already produces (`SearchStats` + the hits) plus the probed-list prefix —
//! re-derived exactly as the execution path does (`coarse_distances` ->
//! `probe_order`, sliced to `cells_searched`). Attribution never re-runs the
//! scan, never mutates the index, and never feeds back into search decisions:
//! it is measurement, not policy. Small FP differences between the LUT-based
//! scan accumulation and this module's direct codeword scoring can move a
//! candidate EXACTLY at a cut either way; that is a documented explainability
//! limitation, not a correctness claim.
//!
//! # Caveated lanes (RA-007 + F9) — read the locations with these active
//!
//! | Lane | Caveat |
//!|---|---|
//!| Hierarchical routing (`L2_ROUTING_HIER=1`) | `derive_probe_order` re-derives the FLAT probe order; when the execution routed hierarchically the derived probed set can differ from the real one, so `Routing`/`Scan` attribution is unreliable for that query. Pass the execution's OWN probe order (sliced to `cells_searched`, reduced to list ids) via `analyze`'s `probed_orders` to attribute hier runs correctly. |
//!| Full-buffer fused lane (`L2_FUSED_BOUNDED=0`) | the fused lane buffers the whole scan, so `pool_cut_pq_dist` is the worst SCANNED distance — nearly every pool member satisfies `pq <= cut`, and before `SearchStats::exact_scored` existed every miss attributed to `Rerank` (F9). With `exact_scored` populated (the engine writes it on every live lane) the pre-select losses are now separated; legacy artifacts without the field degrade to the old behavior. |
//!| Legacy artifacts (no `exact_scored` / `cascade_ran`) | pre-select detection is disabled (everything in-pool stays `Rerank`) and the cascade is detected by the `kept > 0 && cut > 0` heuristic — a genuine zero-distance keep-cut (self-query) is attributed as if the cascade had not run. |

use crate::core::types::{Candidate, SearchStats};
use crate::engines::index::IvfIndex;
use crate::engines::routing::probe_order;
use serde::{Deserialize, Serialize};

/// Recall-loss location (the audited breakdown: routing / scan / cascade /
/// pre-select / rerank).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GapLocation {
    /// The neighbor's list was not in the probed set (routing failure).
    Routing,
    /// Probed but dropped by the bounded-heap PQ cut (scan/candidate failure).
    Scan,
    /// In the pool but dropped by a candidate-cascade keep-cut.
    Cascade,
    /// In the pool (made the scan cut) but dropped by the exact stage's
    /// PQ pre-select — its PQ rank exceeded the exact budget, so it was
    /// NEVER exact-scored (Breaking F-closure: the old logic labeled these
    /// `Rerank`, which claims an exact score that never happened).
    PreSelect,
    /// Exact-scored yet missing from the returned top-k (rerank limitation).
    Rerank,
    /// Attribution inputs unavailable for this query (documented lanes).
    Unknown,
}

impl GapLocation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Routing => "routing",
            Self::Scan => "scan",
            Self::Cascade => "cascade",
            Self::PreSelect => "pre_select",
            Self::Rerank => "rerank",
            Self::Unknown => "unknown",
        }
    }
}

/// One missed true neighbor: its rank, id, and where the pipeline lost it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MissedNeighbor {
    /// Rank of the true neighbor in the ground-truth row (0-based).
    pub rank: usize,
    pub id: u32,
    pub location: GapLocation,
}

/// Per-query gap attribution.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueryGapAttribution {
    pub query_index: usize,
    pub k: usize,
    /// The missed true neighbors with their loss locations.
    pub missed: Vec<MissedNeighbor>,
    /// recall@k actually achieved by this query (|returned ∩ gt[:k]| / k).
    pub recall_at_k: f64,
}

/// Aggregate gap diagnostics over a query set (the formalized oracle report
/// plus the location breakdown).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GapDiagnosticsReport {
    pub queries: usize,
    pub k: usize,
    /// Miss rate at rank 1..=k (the existing oracle report's per-rank view).
    pub miss_at_rank: Vec<f64>,
    /// Total missed neighbors per location.
    pub location_counts: Vec<(GapLocation, usize)>,
    /// Fraction of queries with at least one missed true neighbor.
    pub queries_with_loss: f64,
    /// Per-query attribution (the explainability detail).
    pub per_query: Vec<QueryGapAttribution>,
}

pub struct GapDiagnostics;

impl GapDiagnostics {
    /// The probed-list prefix for a query, re-derived exactly as the
    /// execution path derives it (flat routing; `max_probe` = the largest
    /// probe any path can request, sliced to the lists actually scanned —
    /// `SearchStats::cells_searched`). The caller passes the same
    /// `max_probe` recipe the execution engine used
    /// (`max(safety_nprobe, balanced_nprobe)` clamped to `COARSE_KEEP`).
    ///
    /// Returns the probed LIST IDS in probe order (the execution's
    /// `(dist_bits, list)` order reduced to its list ids — attribution only
    /// needs membership).
    pub fn derive_probe_order(
        index: &IvfIndex,
        query: &[f32],
        max_probe: usize,
        cells_searched: usize,
    ) -> Vec<u32> {
        let dists = index.coarse_distances(query);
        let order = probe_order(&dists, max_probe);
        let n = order.len().min(cells_searched.max(1));
        order[..n].iter().map(|&(_, list)| list as u32).collect()
    }

    /// PQ (ADC) distance of the stored code at `(list, pos)` against the
    /// (already rotated, for OPQ indexes) query — the same mixed-bit sum the
    /// scan's LUT accumulates, computed directly from the codewords.
    fn pq_distance_at(index: &IvfIndex, q_eff: &[f32], list: u32, pos: usize) -> f32 {
        let quant = &index.quant;
        let list_len = (index.list_offsets()[list as usize + 1]
            - index.list_offsets()[list as usize]) as usize;
        let stride4 = list_len.div_ceil(2);
        let code_off = index.list_code_offsets()[list as usize] as usize;
        let codes = index.list_codes();
        let centroid = index.centroids();
        let residual = index.residual;
        let mut total = 0.0f32;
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
            for d in 0..quant.subdim {
                let dim = s * quant.subdim + d;
                // Residual-PQ codes store centroid-subtracted codewords; the
                // shared-LUT lane stores raw-space codewords.
                let target = if residual {
                    let c = centroid[list as usize * index.dim + dim];
                    q_eff[dim] - c
                } else {
                    q_eff[dim]
                };
                let diff = target - quant.data[cw_base + d];
                total += diff * diff;
            }
        }
        total
    }

    /// Locate an id within the probed lists and return its best (minimum)
    /// PQ distance across occurrences (a spilled id legitimately sits in
    /// several probed lists; the scan kept it if ANY occurrence made the
    /// heap, so attribution uses the best occurrence).
    fn probed_pq_distance(
        index: &IvfIndex,
        q_eff: &[f32],
        probed: &[u32],
        target_id: u32,
    ) -> Option<f32> {
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let mut best: Option<f32> = None;
        for &list in probed {
            let list = list as usize;
            let start = offsets[list] as usize;
            let end = offsets[list + 1] as usize;
            // Linear id search inside the probed block: diagnostics-only
            // cost, bounded by the actually scanned vectors.
            for (pos, &id) in ids[start..end].iter().enumerate() {
                if id == target_id {
                    let d = Self::pq_distance_at(index, q_eff, list as u32, pos);
                    if !d.is_finite() {
                        return Some(f32::INFINITY);
                    }
                    best = Some(best.map_or(d, |b: f32| b.min(d)));
                }
            }
        }
        best
    }

    /// The target's PQ rank within the scan pool, approximated by counting
    /// the probed-block occurrences of OTHER ids whose PQ distance beats the
    /// target's best occurrence (each occurrence is one pool entry, exactly
    /// what the scan's bounded heap and the exact stage's pre-select rank).
    /// Diagnostics-only cost: O(probed vectors) per missed neighbor.
    ///
    /// Approximation boundaries (documented explainability limits): ties at
    /// the target's distance are not counted (strict `<`), and heap-cap ties
    /// at the pool cut can flip a member between `Scan` and `PreSelect` —
    /// the same FP/tie class as every cut comparison in this module.
    fn pool_pq_rank(
        index: &IvfIndex,
        q_eff: &[f32],
        probed: &[u32],
        target_id: u32,
        target_pq: f32,
    ) -> usize {
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let mut rank = 0usize;
        for &list in probed {
            let list = list as usize;
            let start = offsets[list] as usize;
            let end = offsets[list + 1] as usize;
            for (pos, &id) in ids[start..end].iter().enumerate() {
                if id == target_id {
                    continue; // the target's own copies do not outrank it
                }
                let d = Self::pq_distance_at(index, q_eff, list as u32, pos);
                if d.is_finite() && d < target_pq {
                    rank += 1;
                }
            }
        }
        rank
    }

    /// Attribute every missed true neighbor of one query to a pipeline
    /// location.
    ///
    /// Inputs are the ordinary per-query artifacts: the production hits, the
    /// per-query `SearchStats`, the ground-truth row, and the probed-list
    /// prefix as LIST IDS (`derive_probe_order`, or the execution's own
    /// probe order sliced to `cells_searched` and reduced to its ids).
    pub fn attribute_query(
        index: &IvfIndex,
        query: &[f32],
        prod_hits: &[Candidate],
        stats: &SearchStats,
        gt: &[i32],
        probed: &[u32],
        k: usize,
    ) -> QueryGapAttribution {
        let k = k.min(gt.len());
        let mut out = QueryGapAttribution {
            query_index: 0,
            k,
            missed: Vec::new(),
            recall_at_k: 0.0,
        };
        if k == 0 {
            return out;
        }
        let found = prod_hits
            .iter()
            .take(k)
            .filter(|c| gt[..k].contains(&(c.id as i32)))
            .count();
        out.recall_at_k = found as f64 / k as f64;
        // The rotated query for OPQ indexes (the PQ codes live in the
        // rotated space; the exact rerank store does not).
        let mut q_rot_buf: Vec<f32> = Vec::new();
        let q_eff: &[f32] = if let Some(rot) = index.opq_rotation() {
            q_rot_buf.resize(index.dim, 0.0);
            rot.apply(query, &mut q_rot_buf);
            &q_rot_buf
        } else {
            query
        };
        // Pool cut: 0.0 means "unavailable" (binary-store lane / empty scan),
        // in which case scan-vs-rerank attribution degrades to Unknown.
        let cut_available = stats.pool_cut_pq_dist > 0.0;
        // F8: the explicit flag is the source of truth for "a real keep-cut
        // ran" (0.0 is a legitimate cut value); legacy artifacts without the
        // field keep the old heuristic.
        let cascade_ran =
            stats.cascade_ran || (stats.cascade_kept > 0 && stats.cascade_cut_dist > 0.0);
        // Pre-select budget (Breaking F-closure): the exact-stage input size.
        // 0 = not captured (legacy artifacts) -> detection disabled, in-pool
        // misses keep the historical `Rerank` label.
        let preselect_budget = if stats.exact_scored > 0 {
            Some(stats.exact_scored)
        } else {
            None
        };
        for (rank, &truth) in gt.iter().take(k).enumerate() {
            let truth_id = truth as u32;
            if prod_hits.iter().take(k).any(|c| c.id == truth_id) {
                continue; // found — no gap at this rank
            }
            let location = match Self::probed_pq_distance(index, q_eff, probed, truth_id) {
                None => GapLocation::Routing,
                Some(pq) => {
                    if !cut_available {
                        GapLocation::Unknown
                    } else if pq > stats.pool_cut_pq_dist {
                        GapLocation::Scan
                    } else if cascade_ran {
                        // Survived the scan cut; did the cascade keep it?
                        let mut partial = [0.0f32; 1];
                        index.rerank().dist_partial_batch(
                            std::slice::from_ref(&truth_id),
                            query,
                            stats.cascade_sampled_dims,
                            &mut partial,
                        );
                        if partial[0] > stats.cascade_cut_dist {
                            GapLocation::Cascade
                        } else {
                            GapLocation::Rerank
                        }
                    } else if let Some(budget) = preselect_budget {
                        // Survived the scan cut, no cascade: did the exact
                        // stage even score it? Its PQ rank in the pool vs the
                        // pre-select budget separates a PRE-SELECT loss
                        // (never exact-scored) from a Rerank loss.
                        let pq_rank = Self::pool_pq_rank(index, q_eff, probed, truth_id, pq);
                        if pq_rank >= budget {
                            GapLocation::PreSelect
                        } else {
                            GapLocation::Rerank
                        }
                    } else {
                        GapLocation::Rerank
                    }
                }
            };
            out.missed.push(MissedNeighbor {
                rank,
                id: truth_id,
                location,
            });
        }
        out
    }

    /// Aggregate attribution over a query set. `probed_orders[i]` is the
    /// probed-list id prefix for query i (see `derive_probe_order`); pass an
    /// empty slice to derive it internally from the stats
    /// (`cells_searched`) with the standard `max_probe` recipe.
    #[allow(clippy::too_many_arguments)] // the analysis context is genuinely 8-wide
    pub fn analyze(
        index: &IvfIndex,
        queries: &[Vec<f32>],
        prod_results: &[Vec<Candidate>],
        stats_list: &[SearchStats],
        gt_rows: &[Vec<i32>],
        probed_orders: &[Vec<u32>],
        max_probe: usize,
        k: usize,
    ) -> GapDiagnosticsReport {
        let n = queries
            .len()
            .min(prod_results.len())
            .min(stats_list.len())
            .min(gt_rows.len());
        let mut report = GapDiagnosticsReport {
            queries: n,
            k,
            miss_at_rank: vec![0.0; k],
            location_counts: vec![
                (GapLocation::Routing, 0),
                (GapLocation::Scan, 0),
                (GapLocation::Cascade, 0),
                (GapLocation::PreSelect, 0),
                (GapLocation::Rerank, 0),
                (GapLocation::Unknown, 0),
            ],
            queries_with_loss: 0.0,
            per_query: Vec::with_capacity(n),
        };
        let mut miss_rank = vec![0usize; k];
        let mut queries_with = 0usize;
        for i in 0..n {
            let probed = if i < probed_orders.len() && !probed_orders[i].is_empty() {
                probed_orders[i].clone()
            } else {
                Self::derive_probe_order(
                    index,
                    &queries[i],
                    max_probe,
                    stats_list[i].cells_searched,
                )
            };
            let mut attr = Self::attribute_query(
                index,
                &queries[i],
                &prod_results[i],
                &stats_list[i],
                &gt_rows[i],
                &probed,
                k,
            );
            attr.query_index = i;
            for m in &attr.missed {
                miss_rank[m.rank] += 1;
                for entry in report.location_counts.iter_mut() {
                    if entry.0 == m.location {
                        entry.1 += 1;
                    }
                }
            }
            if !attr.missed.is_empty() {
                queries_with += 1;
            }
            report.per_query.push(attr);
        }
        if n > 0 {
            report.miss_at_rank = miss_rank.iter().map(|&m| m as f64 / n as f64).collect();
            report.queries_with_loss = queries_with as f64 / n as f64;
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::Candidate;
    use crate::engines::config::L2Config;
    use crate::engines::index::{IvfIndex, RerankPrecision};

    fn build_test_index() -> IvfIndex {
        let dim = 32;
        let n = 3000;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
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
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    fn hits_of(ids: &[u32]) -> Vec<Candidate> {
        ids.iter()
            .enumerate()
            .map(|(i, &id)| Candidate {
                id,
                distance: i as f32,
            })
            .collect()
    }

    /// The list containing an id (the test index has spill = 1, so ids are
    /// unique per list).
    fn list_of(index: &IvfIndex, id: u32) -> Option<u32> {
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        for list in 0..index.nlist {
            let start = offsets[list] as usize;
            let end = offsets[list + 1] as usize;
            if ids[start..end].contains(&id) {
                return Some(list as u32);
            }
        }
        None
    }

    fn probed_from_lists(_index: &IvfIndex, lists: &[u32]) -> Vec<u32> {
        lists.to_vec()
    }

    #[test]
    fn routing_loss_when_list_not_probed() {
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        // A target id far from query 0's own list, probed = the query's own
        // list only. The target must not collide with the production hits
        // (ids 1-3) or the miss would not exist.
        let own = list_of(&index, 0).unwrap();
        let target = (4..index.n as u32)
            .find(|&id| list_of(&index, id) != Some(own) && id != 0)
            .expect("index spans several lists");
        let tlist = list_of(&index, target).unwrap();
        assert_ne!(tlist, own);
        let probed = probed_from_lists(&index, &[own]);
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: 1.0,
            ..Default::default()
        };
        // The target is the only "true neighbor"; the production hits miss it.
        let prod = hits_of(&[1, 2, 3]);
        let gt = vec![target as i32, 1, 2];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed.len(), 1);
        assert_eq!(attr.missed[0].location, GapLocation::Routing);
        assert_eq!(attr.missed[0].id, target);
        assert_eq!(attr.recall_at_k, 2.0 / 3.0);
    }

    #[test]
    fn scan_loss_when_pq_distance_worse_than_the_pool_cut() {
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        let target = 0u32; // the query's own vector: definitely in its list
        let probed = probed_from_lists(&index, &[own, (own + 1) % index.nlist as u32]);
        // Find the target's PQ distance and set the cut strictly below it.
        let mut q_rot = Vec::new();
        let q_eff = if let Some(rot) = index.opq_rotation() {
            q_rot.resize(index.dim, 0.0);
            rot.apply(&query, &mut q_rot);
            &q_rot
        } else {
            &query
        };
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let start = offsets[own as usize] as usize;
        let end = offsets[own as usize + 1] as usize;
        let pos = ids[start..end]
            .iter()
            .position(|&id| id == target)
            .expect("target in its own list");
        let pq = test_pq_distance(&index, q_eff, own, pos);
        let stats = SearchStats {
            cells_searched: 2,
            pool_cut_pq_dist: pq / 2.0,
            ..Default::default()
        };
        let prod = hits_of(&[1, 2, 3]);
        let gt = vec![target as i32, 1, 2];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed.len(), 1);
        assert_eq!(attr.missed[0].location, GapLocation::Scan);
    }

    #[test]
    fn rerank_loss_when_in_pool_without_cascade() {
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        let target = 0u32;
        let probed = probed_from_lists(&index, &[own]);
        // Cut above the target's PQ distance (it made the pool), cascade off.
        let mut q_rot = Vec::new();
        let q_eff = if let Some(rot) = index.opq_rotation() {
            q_rot.resize(index.dim, 0.0);
            rot.apply(&query, &mut q_rot);
            &q_rot
        } else {
            &query
        };
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let start = offsets[own as usize] as usize;
        let end = offsets[own as usize + 1] as usize;
        let pos = ids[start..end].iter().position(|&id| id == target).unwrap();
        let pq = test_pq_distance(&index, q_eff, own, pos);
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: pq * 2.0 + 1.0,
            ..Default::default()
        };
        let prod = hits_of(&[1, 2, 3]);
        let gt = vec![target as i32, 1, 2];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Rerank);
    }

    #[test]
    fn cascade_loss_when_partial_distance_worse_than_the_cascade_cut() {
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        // A target in the probed list that is NOT the query row itself (the
        // query's own row has a partial-F16 distance of exactly 0, which
        // would make the cascade cut 0 and disable cascade attribution).
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let start = offsets[own as usize] as usize;
        let end = offsets[own as usize + 1] as usize;
        let target = *ids[start..end]
            .iter()
            .find(|&&id| id != 0 && id > 3)
            .expect("own list holds other ids");
        let probed = probed_from_lists(&index, &[own]);
        let mut q_rot = Vec::new();
        let q_eff = if let Some(rot) = index.opq_rotation() {
            q_rot.resize(index.dim, 0.0);
            rot.apply(&query, &mut q_rot);
            &q_rot
        } else {
            &query
        };
        let pos = ids[start..end].iter().position(|&id| id == target).unwrap();
        let pq = test_pq_distance(&index, q_eff, own, pos);
        // The target's own partial distance: any cut strictly below it with
        // the pool cut above its PQ distance attributes to Cascade.
        let mut partial = [0.0f32; 1];
        index
            .rerank()
            .dist_partial_batch(&[target], &query, 16, &mut partial);
        assert!(partial[0] > 0.0 && partial[0].is_finite());
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: pq * 2.0 + 1.0,
            cascade_kept: 100,
            cascade_cut_dist: partial[0] / 2.0,
            cascade_sampled_dims: 16,
            ..Default::default()
        };
        let prod = hits_of(&[1, 2, 3]);
        let gt = vec![target as i32, 1, 2];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Cascade);
    }

    #[test]
    fn preselect_loss_when_pq_rank_exceeds_the_exact_budget() {
        // Breaking F-closure: a pool member the exact stage's PQ pre-select
        // dropped (rank >= exact_scored) must NOT be labeled Rerank — it was
        // never exact-scored.
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        let probed_lists: Vec<u32> = (0..index.nlist as u32)
            .filter(|&l| l != own)
            .take(2)
            .chain(std::iter::once(own))
            .collect();
        let mut q_rot = Vec::new();
        let q_eff: &[f32] = if let Some(rot) = index.opq_rotation() {
            q_rot.resize(index.dim, 0.0);
            rot.apply(&query, &mut q_rot);
            &q_rot
        } else {
            &query
        };
        // Simulate the scan pool: every probed member, PQ-scored and sorted
        // (the same total order the bounded heap and pre-select use).
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let mut pool: Vec<(u32, f32)> = Vec::new();
        for &l in &probed_lists {
            let s = offsets[l as usize] as usize;
            let e = offsets[l as usize + 1] as usize;
            for (pos, &id) in ids[s..e].iter().enumerate() {
                pool.push((id, test_pq_distance(&index, q_eff, l, pos)));
            }
        }
        pool.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let cut = pool.iter().map(|&(_, d)| d).fold(0.0f32, f32::max);
        // The deepest pool member: in the pool (pq <= cut) but ranked past
        // any realistic exact budget.
        let (target, _) = *pool.last().unwrap();
        let target_rank = pool.len() - 1;
        assert!(target_rank >= 50, "test pool must exceed the budget");
        let prod = hits_of(&[pool[0].0, pool[1].0, pool[2].0]);
        let gt = vec![target as i32, pool[0].0 as i32, pool[1].0 as i32];
        let probed = probed_from_lists(&index, &probed_lists);
        // Engine-shaped stats: exact_scored = 50 (the pre-select budget).
        let stats = SearchStats {
            cells_searched: probed_lists.len(),
            pool_cut_pq_dist: cut,
            exact_scored: 50,
            ..Default::default()
        };
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed.len(), 1);
        assert_eq!(
            attr.missed[0].location,
            GapLocation::PreSelect,
            "rank-{target_rank} member with budget 50 is a pre-select loss, not Rerank"
        );
        // A member inside the exact budget stays a Rerank loss.
        let (inside, _) = pool[10];
        let gt2 = vec![inside as i32, pool[0].0 as i32, pool[1].0 as i32];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt2, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Rerank);
        // Legacy artifacts (exact_scored = 0): detection disabled, in-pool
        // misses keep the historical Rerank label.
        let legacy = SearchStats {
            cells_searched: probed_lists.len(),
            pool_cut_pq_dist: cut,
            ..Default::default()
        };
        let attr = GapDiagnostics::attribute_query(
            &index,
            &query,
            &prod,
            &stats_legacy(&legacy),
            &gt,
            &probed,
            3,
        );
        assert_eq!(attr.missed[0].location, GapLocation::Rerank);
    }

    fn stats_legacy(s: &SearchStats) -> SearchStats {
        let mut s = s.clone();
        s.exact_scored = 0;
        s
    }

    #[test]
    fn cascade_ran_flag_separates_a_real_zero_cut_from_the_no_op_sentinel() {
        // F8 closure: a genuine keep-cut of 0.0 (a self-query boundary) must
        // attribute to Cascade via the explicit flag — the old `cut > 0`
        // heuristic collided with the no-op sentinel.
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        let ids = index.list_ids();
        let offsets = index.list_offsets();
        let start = offsets[own as usize] as usize;
        let end = offsets[own as usize + 1] as usize;
        let target = *ids[start..end]
            .iter()
            .find(|&&id| id != 0 && id > 3)
            .expect("own list holds other ids");
        let probed = probed_from_lists(&index, &[own]);
        let mut q_rot = Vec::new();
        let q_eff: &[f32] = if let Some(rot) = index.opq_rotation() {
            q_rot.resize(index.dim, 0.0);
            rot.apply(&query, &mut q_rot);
            &q_rot
        } else {
            &query
        };
        let pos = ids[start..end].iter().position(|&id| id == target).unwrap();
        let pq = test_pq_distance(&index, q_eff, own, pos);
        let mut partial = [0.0f32; 1];
        index
            .rerank()
            .dist_partial_batch(&[target], &query, 16, &mut partial);
        assert!(partial[0] > 0.0);
        // The engine-shaped stats: real cut, cut value 0.0 (legitimate),
        // cascade_ran = TRUE.
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: pq * 2.0 + 1.0,
            cascade_kept: 100,
            cascade_cut_dist: 0.0,
            cascade_ran: true,
            cascade_sampled_dims: 16,
            ..Default::default()
        };
        let prod = hits_of(&[1, 2, 3]);
        let gt = vec![target as i32, 1, 2];
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Cascade);
        // Without the flag (legacy artifact), the same stats keep the old
        // behavior (heuristic false -> no cascade attribution).
        let legacy = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: pq * 2.0 + 1.0,
            cascade_kept: 100,
            cascade_cut_dist: 0.0,
            cascade_sampled_dims: 16,
            ..Default::default()
        };
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &legacy, &gt, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Rerank);
    }

    #[test]
    fn found_neighbors_produce_no_gap_and_empty_stats_degrade_to_unknown() {
        let index = build_test_index();
        let query = index.rerank().row_f32(0);
        let own = list_of(&index, 0).unwrap();
        // All three true neighbors returned: no attribution entries.
        let prod = hits_of(&[0, 1, 2]);
        let gt = vec![0i32, 1, 2];
        let probed = probed_from_lists(&index, &[own]);
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: 10.0,
            ..Default::default()
        };
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert!(attr.missed.is_empty());
        assert!((attr.recall_at_k - 1.0).abs() < 1e-12);
        // Binary-store lanes carry no pool cut (0.0): a probed miss degrades
        // to Unknown, never to a wrong location.
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: 0.0,
            ..Default::default()
        };
        let prod = hits_of(&[1, 2, 3]);
        let attr = GapDiagnostics::attribute_query(&index, &query, &prod, &stats, &gt, &probed, 3);
        assert_eq!(attr.missed[0].location, GapLocation::Unknown);
    }

    #[test]
    fn aggregate_report_counts_locations_and_ranks() {
        let index = build_test_index();
        let own = list_of(&index, 0).unwrap();
        let far = (0..index.nlist as u32)
            .find(|&l| l != own && l != (own + 1) % index.nlist as u32)
            .unwrap();
        let far_id = {
            let offsets = index.list_offsets();
            let start = offsets[far as usize] as usize;
            let end = offsets[far as usize + 1] as usize;
            *index.list_ids()[start..end]
                .iter()
                .find(|&&id| id > 3)
                .expect("far list holds ids beyond the production hits")
        };
        let queries = vec![index.rerank().row_f32(0)];
        let stats = SearchStats {
            cells_searched: 1,
            pool_cut_pq_dist: 1.0,
            ..Default::default()
        };
        let prod = vec![hits_of(&[1, 2, 3])];
        let gt = vec![vec![far_id as i32, 1, 2]];
        let report = GapDiagnostics::analyze(&index, &queries, &prod, &[stats], &gt, &[], 64, 3);
        assert_eq!(report.queries, 1);
        assert_eq!(report.k, 3);
        // rank 0 miss (the far id is gt rank 0), ranks 1-2 found.
        assert!((report.miss_at_rank[0] - 1.0).abs() < 1e-12);
        assert_eq!(report.miss_at_rank[1], 0.0);
        let routing = report
            .location_counts
            .iter()
            .find(|(l, _)| *l == GapLocation::Routing)
            .unwrap();
        assert_eq!(routing.1, 1);
        assert!((report.queries_with_loss - 1.0).abs() < 1e-12);
        assert_eq!(report.per_query[0].query_index, 0);
    }

    /// Test-local re-implementation of the module's PQ scoring (same
    /// formula) so the tests can set cuts relative to the true distance
    /// without reaching into private helpers.
    fn test_pq_distance(index: &IvfIndex, q_eff: &[f32], list: u32, pos: usize) -> f32 {
        let quant = &index.quant;
        let list_len = (index.list_offsets()[list as usize + 1]
            - index.list_offsets()[list as usize]) as usize;
        let stride4 = list_len.div_ceil(2);
        let code_off = index.list_code_offsets()[list as usize] as usize;
        let codes = index.list_codes();
        let centroid = index.centroids();
        let mut total = 0.0f32;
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
            for d in 0..quant.subdim {
                let dim = s * quant.subdim + d;
                let target = if index.residual {
                    let c = centroid[list as usize * index.dim + dim];
                    q_eff[dim] - c
                } else {
                    q_eff[dim]
                };
                let diff = target - quant.data[cw_base + d];
                total += diff * diff;
            }
        }
        total
    }
}
