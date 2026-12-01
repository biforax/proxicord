//! Real OpenCL search backend (Proxicord Universal Compute Runtime — real
//! acceleration campaign, Phase "Intel GPU / OpenCL").
//!
//! `OpenClBackend` accelerates the actual Proxicord search path end-to-end on a
//! real OpenCL device (on this development machine: the Intel Arc 140T iGPU
//! via the Intel OpenCL runtime). The pipeline mirrors the golden CPU path
//! stage-for-stage, reusing the engine's own public algorithms so there is no
//! duplicated algorithm logic:
//!
//! ```text
//! query ─► OPQ rotation (engine opq.rs) ─► shared ADC LUT (engine fill_adc_lut)
//!       ─► centroid distances + probe order (engine routing::probe_order)
//!       ─► GPU pq_scan kernel (real clEnqueueNDRangeKernel)
//!       ─► host: PQ-best `exact_top` selection by the SAME (dist,id) key as
//!          the CPU bounded heap (retrieval.rs ScoredKey)
//!       ─► exact rerank (engine rerank store) ─► top-k
//! ```
//!
//! Candidate-set semantics are identical to the CPU bounded lane: the global
//! PQ-best `rerank_top` prefix over all probed lists, keyed by
//! `(dist_bits << 32 | id)`. The kernel reproduces the AVX2 accumulation
//! order, so distances are bit-identical for SIMD-lane vectors; the exact
//! stage re-ranks in the original space, so any ULP boundary flips are
//! absorbed before the final top-k. Recall is validated against ground truth
//! by the correctness campaign (`runtime verify` + the device-gated test).
//!
//! Constraints (honest, safe): the GPU path serves the non-residual,
//! non-binary, uniform-8-bit PQ configuration (the production default). Any
//! other configuration returns `Ok(None)` and the engine transparently runs
//! the golden CPU path.

use crate::core::types::{ExecutionPath, SearchResult, SearchStats};
use crate::engines::index::IvfIndex;
use crate::runtime::backend::{
    BackendKind, BackendStatus, ComputeBackend, GpuBatchContext, GpuSearchContext,
};
use crate::runtime::gpu::opencl::{best_compute_device, OpenClContext, OpenClDevice};
use std::sync::Mutex;
use std::time::Instant;

/// The real OpenCL backend. `ctx` is `Some` only after the context was
/// created, the PQ scan kernel JIT-built, and a smoke kernel executed — the
/// "verified kernels" state the planner requires before it may select it.
pub struct OpenClBackend {
    status: BackendStatus,
    ctx: Mutex<Option<OpenClContext>>,
    pub device: OpenClDevice,
}

impl OpenClBackend {
    /// Build + verify against the best OpenCL compute device. `Err` when no
    /// device exists or the kernel cannot build/execute — callers then simply
    /// do not register the backend (CPU stays selected).
    pub fn try_new() -> Result<Self, String> {
        let device = best_compute_device().ok_or_else(|| "no OpenCL compute device".to_string())?;
        let ctx = OpenClContext::init(&device)?; // builds + smoke-executes kernels
        let status =
            BackendStatus {
                kind: BackendKind::Opencl,
                available: true,
                reason: Some(format!(
                "OpenCL {} ({}, {} {}, {} MHz, {} MB, unified={}, kernels verified by execution)",
                device.name,
                device.vendor,
                device.max_compute_units,
                if device.device_type & 2 != 0 { "EUs" } else { "units" },
                device.clock_mhz,
                device.global_mem_bytes / (1024 * 1024),
                device.unified_memory,
            )),
            };
        Ok(Self {
            status,
            ctx: Mutex::new(Some(ctx)),
            device,
        })
    }

    /// Consume the backend and return its live OpenCL context (used by the
    /// calibration layer to measure real kernel timings).
    pub fn into_context(self) -> Option<OpenClContext> {
        self.ctx.into_inner().ok().flatten()
    }

    /// True when the device actually supports the uniform-8-bit PQ layout the
    /// kernel implements (no mixed 4/8-bit planes, no residual, no binary
    /// pre-filter). Returns the reason otherwise.
    fn supported(&self, index: &IvfIndex) -> Result<(), &'static str> {
        if index.n == 0 {
            return Err("empty index");
        }
        if index.residual {
            return Err("residual PQ is not GPU-accelerated in this build");
        }
        if index.binary().is_some() {
            return Err("binary pre-filter is not GPU-accelerated in this build");
        }
        if index.quant.m4 != 0 {
            return Err("mixed 4/8-bit codes are not GPU-accelerated in this build");
        }
        Ok(())
    }
}

impl ComputeBackend for OpenClBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Opencl
    }

    fn status(&self) -> &BackendStatus {
        &self.status
    }

    /// Diagnostic path: if a caller still invokes the closure-style hook, run
    /// the golden CPU work (never fail a search because a backend can't split
    /// work through a closure it cannot inspect).
    fn execute_query(
        &self,
        cpu_work: &dyn Fn() -> Result<SearchResult, String>,
    ) -> Result<SearchResult, String> {
        cpu_work()
    }

    /// Real end-to-end GPU search. `Ok(None)` means "this configuration is
    /// not GPU-accelerated — run the golden CPU path" (transparent fallback).
    fn accelerated_search(&self, ctx: &GpuSearchContext) -> Result<Option<SearchResult>, String> {
        if let Err(reason) = self.supported(ctx.index) {
            let _ = reason;
            return Ok(None);
        }
        // L2-003 (2026-10-16 audit): this lane builds the ADC LUT and runs
        // the probe pass with no dimension gate — a mismatched query reached
        // `fill_adc_lut` and panicked (release-mode slice OOB) BEFORE the
        // CPU path's check ever ran, because the runtime dispatches
        // GPU-first. Decline (Ok(None) -> golden CPU path) so the caller
        // gets the CPU lane's proper dim error.
        if ctx.query.len() != ctx.index.dim {
            return Ok(None);
        }
        let mut guard = self
            .ctx
            .lock()
            .map_err(|_| "opencl context lock poisoned".to_string())?;
        let Some(ocl) = guard.as_mut() else {
            return Ok(None);
        };
        let index = ctx.index;
        let query = ctx.query;
        let k = ctx.k.max(1);
        let path = ctx.path_override.unwrap_or(ExecutionPath::Balanced);
        let budget = ctx.config.path_budget(path);
        let exact_top = budget
            .rerank_top
            .min(ctx.config.pipeline.exact_rerank_top)
            .max(1);
        let nprobe = budget.nprobe.min(index.nlist).max(1);
        let nsub = index.quant.m;
        let t0 = Instant::now();
        let mut stage: Vec<(String, u64)> = Vec::new();

        // 1. OPQ rotation + shared ADC LUT (engine algorithms, host side).
        let q_eff: Vec<f32>;
        let q_slice: &[f32] = if let Some(rot) = index.opq_rotation() {
            let mut v = vec![0.0f32; index.dim];
            rot.apply(query, &mut v);
            q_eff = v;
            &q_eff
        } else {
            query
        };
        let mut lut = vec![0.0f32; index.quant.lut_size()];
        let t_lut = Instant::now();
        index.quant.fill_adc_lut(q_slice, &mut lut);
        stage.push(("lut_build".to_string(), t_lut.elapsed().as_micros() as u64));

        // 2. Probe order from centroid distances (engine routing algorithm).
        let t_route = Instant::now();
        let centroids = index.centroids();
        let mut dists = vec![0.0f32; index.nlist];
        for (c, d) in dists.iter_mut().enumerate() {
            *d = crate::utils::math::l2_sqr(query, &centroids[c * index.dim..(c + 1) * index.dim]);
        }
        let order = crate::engines::routing::probe_order(&dists, nprobe);
        stage.push(("routing".to_string(), t_route.elapsed().as_micros() as u64));

        // 3. Build the per-list GPU job (probe order, honoring the scan
        //    budget at list boundaries — the 400K default never binds).
        let max_scored = budget.max_scored_vectors.max(1);
        let mut code_off: Vec<u32> = Vec::new();
        let mut lens: Vec<u32> = Vec::new();
        let mut id_off: Vec<u32> = Vec::new();
        let mut prefix: Vec<u32> = vec![0];
        let mut total: usize = 0;
        let mut cells = 0usize;
        for &(_, c) in order.iter() {
            let start = index.list_offsets()[c] as usize;
            let end = index.list_offsets()[c + 1] as usize;
            let len = end - start;
            if len == 0 {
                continue;
            }
            if total + len > max_scored {
                break; // budget exhausted (never in production defaults)
            }
            code_off.push(index.list_code_offsets()[c]);
            lens.push(len as u32);
            id_off.push(start as u32);
            prefix.push((total + len) as u32);
            total += len;
            cells += 1;
        }
        if total == 0 {
            return Ok(None);
        }
        let nprobe_eff = cells as u32;

        // 4. GPU scan (real kernel execution).
        let t_gpu = Instant::now();
        let mut out_dist = vec![0.0f32; total];
        let mut out_id = vec![0u32; total];
        ocl.scan(
            &lut,
            index.list_codes(),
            &code_off,
            &lens,
            &id_off,
            &prefix,
            index.list_ids(),
            nsub as u32,
            nprobe_eff,
            &mut out_dist,
            &mut out_id,
        )?;
        let gpu_us = t_gpu.elapsed().as_micros() as u64;
        stage.push(("gpu_scan".to_string(), gpu_us));

        // 5. PQ-best `exact_top` selection by the same (dist,id) key as the
        //    CPU bounded heap (retrieval.rs ScoredKey).
        let mut keys: Vec<(u64, u32, f32)> = Vec::with_capacity(total);
        for i in 0..total {
            let d = out_dist[i];
            if d.is_finite() {
                let key = ((d.to_bits() as u64) << 32) | out_id[i] as u64;
                keys.push((key, out_id[i], d));
            }
        }
        let t_sel = Instant::now();
        keys.sort_unstable_by_key(|k| k.0);
        keys.truncate(exact_top);
        stage.push(("select".to_string(), t_sel.elapsed().as_micros() as u64));

        // 6. Exact rerank in the original space (engine rerank store), then
        //    final top-k by (exact dist, id).
        // F-BK-1 / F-CL-5 (2026-11-19): the kernel reports DENSE ROW indices
        // (list_ids holds `row`, not the public id), and the rerank store is
        // row-addressed — so the scoring above stays on rows. The REPORTED id
        // must be the public id (`row_to_id`; identity when the mapping is
        // absent): the facade's hard-purge tombstone filter (api/mod.rs)
        // compares result ids against purged PUBLIC ids, so row-index labels
        // let purged vectors resurface and silently dropped live rows whose
        // row index collided with a purged public id. This mirrors the CPU
        // pipeline's final mapping (pipeline/stages.rs public_id) and the
        // golden exact lane; ties break by public id exactly like the CPU
        // heap key.
        let t_exact = Instant::now();
        let mut exact: Vec<(u32, f32)> = Vec::with_capacity(keys.len());
        for (_, id, _) in &keys {
            let public = index.public_id(*id).unwrap_or(*id);
            exact.push((public, index.rerank().dist(*id, query)));
        }
        exact.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        exact.truncate(k);
        let exact_us = t_exact.elapsed().as_micros() as u64;
        stage.push(("exact_rerank".to_string(), exact_us));

        // 7. Stats (honest GPU-path accounting; stage times measured).
        let mut top16 = [0.0f32; 16];
        for (i, &(bits, _)) in order.iter().take(16).enumerate() {
            top16[i] = f32::from_bits(bits);
        }
        let mut seen: Vec<u32> = exact.iter().map(|(id, _)| *id).collect();
        seen.sort_unstable();
        seen.dedup();
        let stats = SearchStats {
            path: format!("{}:gpu", path.as_str()),
            difficulty: crate::engines::routing::difficulty_from_sorted(
                &top16[..order.len().min(16)],
            ),
            risk: "gpu".to_string(),
            cells_searched: cells,
            candidates_scored: keys.len(),
            rerank_count: keys.len(),
            exact_scored: keys.len(),
            cascade_ran: false,
            scanned_vectors: total,
            lists_used: seen.len(),
            fallback_used: false,
            budget_exhausted: false,
            stage_times_us: stage,
            predictor_overhead_us: 0,
            escalated: false,
            cert_skipped_lists: 0,
            coarse_scanned_vectors: 0,
            filter_keep_rate: 0.0,
            pool_cut_pq_dist: 0.0,
            cascade_kept: 0,
            cascade_cut_dist: 0.0,
            cascade_sampled_dims: 0,
            fine_scanned_vectors: 0,
            total_us: t0.elapsed().as_micros() as u64,
        };
        let result = SearchResult {
            query_id: ctx.query_id,
            hits: exact
                .into_iter()
                .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                .collect(),
            stats,
        };
        Ok(Some(result))
    }

    /// Real end-to-end BATCHED GPU search: all queries in ONE kernel launch,
    /// index codes/ids uploaded once per batch (the amortization that lets an
    /// integrated GPU win). Same semantics as `accelerated_search` per query;
    /// results are in the same order as `ctx.queries`. `Ok(None)` -> CPU.
    fn search_batch(&self, ctx: &GpuBatchContext) -> Result<Option<Vec<SearchResult>>, String> {
        if let Err(reason) = self.supported(ctx.index) {
            let _ = reason;
            return Ok(None);
        }
        if ctx.queries.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut guard = self
            .ctx
            .lock()
            .map_err(|_| "opencl context lock poisoned".to_string())?;
        let Some(ocl) = guard.as_mut() else {
            return Ok(None);
        };
        let index = ctx.index;
        let k = ctx.k.max(1);
        let path = ctx.path_override.unwrap_or(ExecutionPath::Balanced);
        let budget = ctx.config.path_budget(path);
        let exact_top = budget
            .rerank_top
            .min(ctx.config.pipeline.exact_rerank_top)
            .max(1);
        let nprobe_req = budget.nprobe.min(index.nlist).max(1);
        let nsub = index.quant.m;
        let max_scored = budget.max_scored_vectors.max(1);
        let nq = ctx.queries.len();
        let t0 = Instant::now();
        let mut stage: Vec<(String, u64)> = Vec::new();

        // 1. Per query: OPQ rotation + LUT, routing + probe order, per-list
        //    job metadata (padded to the same slot count for the kernel).
        let lut_plane = index.quant.lut_size();
        let mut lut_batch = vec![0.0f32; nq * lut_plane];
        let mut code_off = vec![0u32; nq * nprobe_req];
        let mut lens = vec![0u32; nq * nprobe_req];
        let mut id_off = vec![0u32; nq * nprobe_req];
        let mut prefix = vec![0u32; nq * (nprobe_req + 1)];
        let mut q_off: Vec<u32> = Vec::with_capacity(nq + 1);
        q_off.push(0);
        let mut orders: Vec<Vec<(u32, usize)>> = Vec::with_capacity(nq);
        let mut cells_list: Vec<usize> = Vec::with_capacity(nq);
        let mut totals: Vec<usize> = Vec::with_capacity(nq);
        let mut lut_t = 0u64;
        let mut route_t = 0u64;
        let centroids = index.centroids();
        let mut dists = vec![0.0f32; index.nlist];
        for (qi, q) in ctx.queries.iter().enumerate() {
            let q_eff: Vec<f32>;
            let q_slice: &[f32] = if let Some(rot) = index.opq_rotation() {
                let mut v = vec![0.0f32; index.dim];
                rot.apply(q, &mut v);
                q_eff = v;
                &q_eff
            } else {
                q
            };
            let t_lut = Instant::now();
            index.quant.fill_adc_lut(
                q_slice,
                &mut lut_batch[qi * lut_plane..(qi + 1) * lut_plane],
            );
            lut_t += t_lut.elapsed().as_micros() as u64;
            let t_route = Instant::now();
            for (c, d) in dists.iter_mut().enumerate() {
                *d = crate::utils::math::l2_sqr(q, &centroids[c * index.dim..(c + 1) * index.dim]);
            }
            let order = crate::engines::routing::probe_order(&dists, nprobe_req);
            route_t += t_route.elapsed().as_micros() as u64;
            let mut total: usize = 0;
            let mut cells = 0usize;
            for &(_, c) in order.iter() {
                let start = index.list_offsets()[c] as usize;
                let end = index.list_offsets()[c + 1] as usize;
                let len = end - start;
                if len == 0 {
                    continue;
                }
                if total + len > max_scored {
                    break;
                }
                code_off[qi * nprobe_req + cells] = index.list_code_offsets()[c];
                lens[qi * nprobe_req + cells] = len as u32;
                id_off[qi * nprobe_req + cells] = start as u32;
                cells += 1;
                total += len;
            }
            if total == 0 {
                return Ok(None); // empty query -> whole batch falls back to CPU
            }
            // Per-query cumulative prefix padded with `total` so the kernel's
            // binary search never lands on a pad slot.
            prefix[qi * (nprobe_req + 1)] = 0;
            let mut cum = 0u32;
            for c in 0..nprobe_req {
                cum += lens[qi * nprobe_req + c];
                prefix[qi * (nprobe_req + 1) + c + 1] = if c < cells { cum } else { total as u32 };
            }
            q_off.push(q_off[qi] + total as u32);
            orders.push(order);
            cells_list.push(cells);
            totals.push(total);
        }
        stage.push(("lut_build".to_string(), lut_t));
        stage.push(("routing".to_string(), route_t));

        // 2. ONE kernel launch for the whole batch (index codes/ids uploaded
        //    once here — amortized across all queries).
        let nvec = *q_off.last().unwrap() as usize;
        let mut out_dist = vec![0.0f32; nvec];
        let mut out_id = vec![0u32; nvec];
        let t_gpu = Instant::now();
        ocl.scan_batch(
            &lut_batch,
            index.list_codes(),
            &code_off,
            &lens,
            &id_off,
            &prefix,
            &q_off,
            index.list_ids(),
            nsub as u32,
            nprobe_req as u32,
            nq as u32,
            &mut out_dist,
            &mut out_id,
        )?;
        stage.push(("gpu_scan".to_string(), t_gpu.elapsed().as_micros() as u64));

        // 3. Per query: PQ-best `exact_top` by (dist,id), exact rerank, top-k.
        let mut results = Vec::with_capacity(nq);
        let mut select_t = 0u64;
        let mut exact_t = 0u64;
        for qi in 0..nq {
            let start = q_off[qi] as usize;
            let end = q_off[qi + 1] as usize;
            let t_sel = Instant::now();
            let mut keys: Vec<(u64, u32, f32)> = Vec::with_capacity(end - start);
            for i in start..end {
                let d = out_dist[i];
                if d.is_finite() {
                    let key = ((d.to_bits() as u64) << 32) | out_id[i] as u64;
                    keys.push((key, out_id[i], d));
                }
            }
            keys.sort_unstable_by_key(|k| k.0);
            keys.truncate(exact_top);
            select_t += t_sel.elapsed().as_micros() as u64;
            let t_exact = Instant::now();
            // F-BK-1 / F-CL-5 (same contract as accelerated_search): the
            // kernel's row indices stay on the rerank scoring axis; the
            // reported id is the PUBLIC id, so the facade's tombstone filter
            // and every consumer operate in the public id space.
            let mut exact: Vec<(u32, f32)> = Vec::with_capacity(keys.len());
            for (_, id, _) in &keys {
                let public = index.public_id(*id).unwrap_or(*id);
                exact.push((public, index.rerank().dist(*id, ctx.queries[qi])));
            }
            exact.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            exact.truncate(k);
            exact_t += t_exact.elapsed().as_micros() as u64;
            let order = &orders[qi];
            let cells = cells_list[qi];
            let mut top16 = [0.0f32; 16];
            for (i, &(bits, _)) in order.iter().take(16).enumerate() {
                top16[i] = f32::from_bits(bits);
            }
            let mut seen: Vec<u32> = exact.iter().map(|(id, _)| *id).collect();
            seen.sort_unstable();
            seen.dedup();
            let stats = SearchStats {
                path: format!("{}:gpu_batch", path.as_str()),
                difficulty: crate::engines::routing::difficulty_from_sorted(
                    &top16[..order.len().min(16)],
                ),
                risk: "gpu_batch".to_string(),
                cells_searched: cells,
                candidates_scored: keys.len(),
                rerank_count: keys.len(),
                exact_scored: keys.len(),
                cascade_ran: false,
                scanned_vectors: totals[qi],
                lists_used: seen.len(),
                fallback_used: false,
                budget_exhausted: false,
                stage_times_us: stage.clone(),
                predictor_overhead_us: 0,
                escalated: false,
                cert_skipped_lists: 0,
                coarse_scanned_vectors: 0,
                fine_scanned_vectors: 0,
                filter_keep_rate: 0.0,
                pool_cut_pq_dist: 0.0,
                cascade_kept: 0,
                cascade_cut_dist: 0.0,
                cascade_sampled_dims: 0,
                total_us: t0.elapsed().as_micros() as u64,
            };
            results.push(SearchResult {
                query_id: ctx.base_query_id + qi as u64,
                hits: exact
                    .into_iter()
                    .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                    .collect(),
                stats,
            });
        }
        stage.push(("select".to_string(), select_t));
        stage.push(("exact_rerank".to_string(), exact_t));
        Ok(Some(results))
    }
}

/// Convenience: does a verified OpenCL accelerator exist on this machine?
pub fn opencl_accelerator_available() -> bool {
    best_compute_device().is_some()
}

/// The name of the best compute device (empty when absent) — used by
/// diagnostics and calibration.
pub fn opencl_device_name() -> String {
    best_compute_device().map(|d| d.name).unwrap_or_default()
}

/// The device identity string used for calibration binding.
pub fn opencl_device_id() -> String {
    best_compute_device()
        .map(|d| d.id_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::L2Config;
    use crate::engines::index::RerankPrecision;

    fn build_index(n: usize, dim: usize, clusters: usize, seed: u64) -> IvfIndex {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 128;
        cfg.paths.balanced_rerank = 200;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    #[test]
    fn gpu_search_matches_cpu_on_device() {
        let Ok(backend) = OpenClBackend::try_new() else {
            eprintln!("no OpenCL compute device — skipping device-gated test");
            return;
        };
        assert!(backend.status().available);
        assert_eq!(backend.kind(), BackendKind::Opencl);
        let dim = 32;
        let n = 8000;
        let index = build_index(n, dim, 8, 42);
        // One config drives BOTH sides so the budgets match exactly.
        let mut cfg = L2Config::default();
        cfg.paths.balanced_nprobe = 128;
        cfg.paths.balanced_rerank = 200;
        cfg.pipeline.exact_rerank_top = 200;
        // 200 deterministic queries drawn from the base set; compare GPU vs
        // the golden CPU engine (recall equivalence + top-k agreement).
        let engine = crate::engines::retrieval::RetrievalEngine::default();
        let budget = crate::core::types::PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 200,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut hit_overlap = 0usize;
        let mut total = 0usize;
        for i in 0..200 {
            let id = if i % 2 == 0 {
                (i * 37) % n
            } else {
                rng.gen_range(0..n)
            };
            let q = index.rerank().row_f32(id as u32);
            let cpu = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap()
                .0;
            let gpu = backend
                .accelerated_search(&GpuSearchContext {
                    index: &index,
                    query: &q,
                    k: 10,
                    query_id: i as u64,
                    config: &cfg,
                    path_override: Some(ExecutionPath::Balanced),
                })
                .unwrap()
                .expect("gpu must handle the balanced path");
            let cpu_ids: Vec<u32> = cpu.iter().map(|(id, _)| *id).collect();
            let gpu_ids: Vec<u32> = gpu.hits.iter().map(|h| h.id).collect();
            for (j, gid) in gpu_ids.iter().enumerate() {
                if cpu_ids.contains(gid) {
                    hit_overlap += 1;
                }
                total += 1;
                let _ = j;
            }
        }
        let overlap = hit_overlap as f64 / total as f64;
        assert!(
            overlap >= 0.95,
            "GPU/CPU top-10 agreement too low: {overlap}"
        );
    }

    #[test]
    fn gpu_batch_matches_cpu_on_device() {
        let Ok(backend) = OpenClBackend::try_new() else {
            eprintln!("no OpenCL compute device — skipping device-gated test");
            return;
        };
        let dim = 32;
        let n = 8000;
        let index = build_index(n, dim, 8, 42);
        let mut cfg = L2Config::default();
        cfg.paths.balanced_nprobe = 128;
        cfg.paths.balanced_rerank = 200;
        cfg.pipeline.exact_rerank_top = 200;
        let engine = crate::engines::retrieval::RetrievalEngine::default();
        let budget = crate::core::types::PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 200,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        // 100 deterministic queries, batched 25 at a time on the GPU.
        let mut queries: Vec<Vec<f32>> = Vec::new();
        for i in 0..100 {
            let id = if i % 3 == 0 {
                (i * 41) % n
            } else {
                rng.gen_range(0..n)
            };
            queries.push(index.rerank().row_f32(id as u32));
        }
        let mut hit_overlap = 0usize;
        let mut total = 0usize;
        for chunk in queries.chunks(25) {
            let refs: Vec<&[f32]> = chunk.iter().map(|v| v.as_slice()).collect();
            let batch = backend
                .search_batch(&GpuBatchContext {
                    index: &index,
                    queries: &refs,
                    k: 10,
                    base_query_id: 0,
                    config: &cfg,
                    path_override: Some(ExecutionPath::Balanced),
                })
                .unwrap()
                .expect("batch must handle the balanced path");
            for (qi, gpu) in batch.iter().enumerate() {
                let cpu = engine
                    .search(&index, &chunk[qi], 10, &budget, ExecutionPath::Balanced)
                    .unwrap()
                    .0;
                let cpu_ids: Vec<u32> = cpu.iter().map(|(id, _)| *id).collect();
                let gpu_ids: Vec<u32> = gpu.hits.iter().map(|h| h.id).collect();
                for gid in &gpu_ids {
                    if cpu_ids.contains(gid) {
                        hit_overlap += 1;
                    }
                    total += 1;
                }
            }
        }
        let overlap = hit_overlap as f64 / total as f64;
        assert!(
            overlap >= 0.95,
            "GPU batch/CPU top-10 agreement too low: {overlap}"
        );
    }
}
