//! Kernel-opt phase attribution bench (kernel-opt lane, 2026-11-07).
//!
//! Rebuilds one realistic query from the lib's own public pieces and times
//! each phase separately, so the gap between the engine's measured phase
//! buckets (mode_cost) and the raw kernel costs has a number attached to it.
//! Uses the SAME A2 index the corner probes use (`L2_INDEX`), the same probe
//! semantics (ascending centroid distance, `L2_BALANCED_NPROBE` lists) and
//! the same rerank budget (`L2_BALANCED_RERANK`).
//!
//! Modes:
//!   `phases` — per-phase wall times across `--queries` queries.
//!   `rescore` — rescore kernel only, over sorted-random candidate batches
//!               (the production address shape), reporting ns/row.

use proxicord::engines::benchmark::Fvecs;
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::StorageEngine;
use std::time::Instant;

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "phases".into());
    let queries_n: usize = std::env::var("L2_BENCH_QUERIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let np: usize = std::env::var("L2_BALANCED_NPROBE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let rr: usize = std::env::var("L2_BALANCED_RERANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);
    let reps: usize = std::env::var("L2_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);

    let index_path = std::env::var("L2_INDEX")
        .unwrap_or_else(|_| "C:/proxicord/artifacts/pitch/deep1m.index".into());
    let dataset =
        std::env::var("L2_DATASET").unwrap_or_else(|_| "C:/proxicord/datasets/deep1m".into());
    let storage = StorageEngine::new(Default::default());
    let index: IvfIndex = storage
        .load_index(&index_path)
        .expect("load index (L2_INDEX)");
    let queries = Fvecs::load(
        &std::path::Path::new(&dataset).join("query.fvecs"),
        Some(queries_n),
    )
    .expect("load queries");
    let n = queries.n.min(queries_n);
    println!(
        "[bench] mode={mode} queries={n} np={np} rr={rr} reps={reps} nlist={} dim={} m={}",
        index.nlist, index.dim, index.quant.m
    );

    match mode.as_str() {
        "phases" => run_phases(&index, &queries, n, np, rr, reps),
        "rescore" => run_rescore(&index, &queries, n, rr, reps),
        "e2e" => run_e2e(&index, &queries, n, np, rr, reps),
        "gate" => run_gate(&index, &queries, n, np, rr, reps),
        _ => eprintln!("unknown mode {mode} (phases|rescore|e2e|gate)"),
    }
}

/// The profiler's own protocol, driven through the lib's public GateRunner:
/// worker pool + placement + per-query wall latency + pooled percentiles.
/// If this reproduces the profiler's absolute p50 and its small knob delta,
/// the difference lives in the profiler's effective_config; if not, it lives
/// in the bench environment.
fn run_gate(index: &IvfIndex, queries: &Fvecs, n: usize, np: usize, rr: usize, reps: usize) {
    use proxicord::engines::benchmark::GateRunner;
    let mut cfg = proxicord::engines::config::L2Config::default();
    cfg.paths.balanced_nprobe = np;
    cfg.paths.balanced_rerank = rr;
    cfg.pipeline.exact_rerank_top = rr;
    cfg.predictive.max_nprobe = cfg.predictive.max_nprobe.max(np);
    let runner = GateRunner::new(cfg.clone(), 1);
    let mut p50s: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let pass = runner
            .search_pass_full(index, queries, n, 100, 100)
            .expect("gate pass");
        let mut lats: Vec<u64> = pass.lats_us.clone();
        lats.sort_unstable();
        p50s.push(lats[lats.len() / 2] as f64);
        let (t_list, t_scan, t_consume, _) = proxicord::engines::retrieval::take_phase_trace();
        let (accepts, blocks, fast_blocks) = proxicord::engines::retrieval::take_consume_counters();
        println!(
            "[bench] gate pass: p50 {:.0} us | qps {:.0} | trace/query: list {:.1} scan {:.1} consume {:.1} other {:.1} | accepts/q {:.0} blocks/q {:.0} fast {:.0}",
            lats[lats.len() / 2],
            pass.qps,
            t_list as f64 / n as f64 / 1e3,
            t_scan as f64 / n as f64 / 1e3,
            t_consume as f64 / n as f64 / 1e3,
            t_list.saturating_sub(t_scan + t_consume) as f64 / n as f64 / 1e3,
            accepts as f64 / n as f64,
            blocks as f64 / n as f64,
            fast_blocks as f64 / n as f64,
        );
    }
}

/// End-to-end lane comparison: `RetrievalEngine::search` (plain search_inner)
/// vs `ExecutionEngine::execute` (the production adaptive/escalation lane),
/// reporting the engine's own per-query total_us and exact_rerank stage
/// clock, so the gap to the phase replica (mode `phases`) can be attributed.
fn run_e2e(index: &IvfIndex, queries: &Fvecs, n: usize, np: usize, rr: usize, reps: usize) {
    use proxicord::core::types::{ExecutionPath, PathBudget, Query};
    let budget = PathBudget {
        nprobe: np,
        candidate_top: 2000,
        rerank_top: rr,
        max_scored_vectors: 400_000,
        time_budget_us: 0,
    };
    let engine = proxicord::engines::retrieval::RetrievalEngine::default();
    // Warmup.
    for qi in 0..32.min(n) {
        let _ = engine.search(
            index,
            queries.row(qi),
            100,
            &budget,
            ExecutionPath::Balanced,
        );
    }
    let mut plain_tot: Vec<f64> = Vec::new();
    let mut plain_rr: Vec<f64> = Vec::new();
    for _ in 0..reps {
        for qi in 0..n {
            let t = Instant::now();
            let (_, stats) = engine
                .search(
                    index,
                    queries.row(qi),
                    100,
                    &budget,
                    ExecutionPath::Balanced,
                )
                .unwrap();
            plain_tot.push(t.elapsed().as_secs_f64() * 1e6);
            plain_rr.push(
                stats
                    .stage_times_us
                    .iter()
                    .find(|(nm, _)| nm == "exact_rerank")
                    .map(|(_, v)| *v as f64)
                    .unwrap_or(0.0),
            );
        }
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    println!(
        "[bench] plain lane (search_inner): p50 total {:.1} us | p50 exact_rerank {:.1} us | scanned {} | rerank {}",
        med(plain_tot),
        med(plain_rr),
        // one stats probe for accounting fields
        {
            let (_, s) = engine
                .search(index, queries.row(0), 100, &budget, ExecutionPath::Balanced)
                .unwrap();
            s.scanned_vectors
        },
        {
            let (_, s) = engine
                .search(index, queries.row(0), 100, &budget, ExecutionPath::Balanced)
                .unwrap();
            s.rerank_count
        },
    );
    // Production lane: ExecutionEngine::execute (routing + predictive + M4.5
    // adaptive scan + single exact pass). Uses the default config; the
    // profiler's effective_config differs only in env knobs that are set
    // identically for this process.
    let mut cfg = proxicord::engines::config::L2Config::default();
    // Match the corner probe's operating point: the profiler raises the
    // global exact-rerank cap to honor L2_BALANCED_RERANK and drives
    // balanced_nprobe from L2_BALANCED_NPROBE.
    cfg.paths.balanced_nprobe = np;
    cfg.pipeline.exact_rerank_top = rr;
    let routing = proxicord::engines::routing::RoutingEngine::new(cfg.routing.clone());
    let execution = proxicord::engines::execution::ExecutionEngine::new(
        proxicord::engines::retrieval::RetrievalEngine::new(cfg.pipeline.clone()),
        cfg.clone(),
    );
    for qi in 0..32.min(n) {
        let q = Query::new(qi as u64, queries.row(qi).to_vec(), 100);
        let _ = execution.execute(index, &routing, &q, None);
    }
    let mut prod_tot: Vec<f64> = Vec::new();
    let mut prod_rr: Vec<f64> = Vec::new();
    for qi in 0..32.min(n) {
        let q = Query::new(qi as u64, queries.row(qi).to_vec(), 100);
        let _ = execution.execute(index, &routing, &q, None);
    }
    let _ = proxicord::engines::retrieval::take_phase_trace();
    for _ in 0..reps {
        for qi in 0..n {
            let q = Query::new(qi as u64, queries.row(qi).to_vec(), 100);
            let t = Instant::now();
            let res = execution.execute(index, &routing, &q, None).unwrap();
            prod_tot.push(t.elapsed().as_secs_f64() * 1e6);
            prod_rr.push(
                res.stats
                    .stage_times_us
                    .iter()
                    .find(|(nm, _)| nm == "exact_rerank")
                    .map(|(_, v)| *v as f64)
                    .unwrap_or(0.0),
            );
        }
    }
    let (t_list, t_scan, t_consume, _t_lut) = proxicord::engines::retrieval::take_phase_trace();
    let nq = reps as f64 * n as f64;
    println!(
        "[bench] production lane (execute): p50 total {:.1} us | p50 exact_rerank {:.1} us",
        med(prod_tot),
        med(prod_rr),
    );
    println!(
        "[bench] phase trace/query: list_loop {:.1} us | scan_kernel {:.1} us | consume {:.1} us | other-in-list {:.1} us",
        t_list as f64 / nq / 1e3,
        t_scan as f64 / nq / 1e3,
        t_consume as f64 / nq / 1e3,
        (t_list.saturating_sub(t_scan + t_consume)) as f64 / nq / 1e3,
    );
}

fn run_phases(index: &IvfIndex, queries: &Fvecs, n: usize, np: usize, rr: usize, reps: usize) {
    let _dim = index.dim;
    let m = index.quant.m;
    // Warmup: touch the first 32 queries end-to-end so allocator/LUT paths
    // are hot before any timing.
    for qi in 0..32.min(n) {
        let _ = index.coarse_distances(queries.row(qi));
    }
    let mut t_coarse = 0.0f64;
    let mut t_lut = 0.0f64;
    let mut t_desc = 0.0f64;
    let mut t_scan = 0.0f64;
    let mut t_consume = 0.0f64;
    let mut t_rescore = 0.0f64;
    let mut t_select = 0.0f64;
    let mut vecs = 0u64;
    let mut cells = 0u64;
    let mut accepts = 0u64;
    for _ in 0..reps {
        for qi in 0..n {
            let q = queries.row(qi);
            // (a) coarse routing.
            let t = Instant::now();
            let dists = index.coarse_distances(q);
            t_coarse += t.elapsed().as_secs_f64();
            // Probe order: ascending (bits,id) — the routing engine's order.
            let mut order: Vec<(u32, u32)> = dists
                .iter()
                .enumerate()
                .map(|(i, &d)| (d.to_bits(), i as u32))
                .collect();
            order.select_nth_unstable_by(np - 1, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            order.truncate(np);
            order.sort_unstable();
            // (b) shared LUT.
            let t = Instant::now();
            let lut = index.quant.adc_lut(q);
            t_lut += t.elapsed().as_secs_f64();
            // (c)+(d) per-list descriptor fill + scan + (e) bounded-heap
            // consume replica (u64 keys — the ScoredKey shape).
            let cap = rr;
            let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<u64>> =
                std::collections::BinaryHeap::with_capacity(cap);
            // Reverse<u64> min-heap keeps the cap SMALLEST keys; max = peek.
            let mut dist_buf: Vec<f32> = Vec::new();
            let mut descs: Vec<(u8, u32, usize, usize)> = Vec::with_capacity(m);
            let ids_all = index.list_ids();
            for &(_, c) in &order {
                let list = c as usize;
                let start = index.list_offsets()[list] as usize;
                let end = index.list_offsets()[list + 1] as usize;
                let list_len = end - start;
                if list_len == 0 {
                    continue;
                }
                let region_start = index.list_code_offsets()[list] as usize;
                let region = &index.list_codes()
                    [region_start..region_start + index.quant.list_region_bytes(list_len)];
                let t = Instant::now();
                index.quant.group_descriptors_into(list_len, &mut descs);
                t_desc += t.elapsed().as_secs_f64();
                dist_buf.clear();
                dist_buf.resize(list_len, 0.0);
                let t = Instant::now();
                index
                    .quant
                    .scan_planes(&lut, region, &descs, list_len, &mut dist_buf);
                t_scan += t.elapsed().as_secs_f64();
                vecs += list_len as u64;
                cells += 1;
                // (e) consume replica: full-heap-max filter in scalar form
                // (measures the cost the SIMD filter removes vs a naive
                // per-candidate ScoredKey build).
                let t = Instant::now();
                let full = heap.len() >= cap;
                let max_key = if full {
                    heap.peek().map(|r| r.0).unwrap_or(u64::MAX)
                } else {
                    0
                };
                let mut local_accepts = 0u64;
                for j in 0..list_len {
                    let d = dist_buf[j];
                    if !d.is_finite() {
                        continue;
                    }
                    let id = ids_all[start + j];
                    let key = (d.to_bits() as u64) << 32 | id as u64;
                    if !full {
                        heap.push(std::cmp::Reverse(key));
                        local_accepts += 1;
                    } else if key < max_key {
                        // replace the max: pop + push (BinaryHeap Reverse has
                        // no PeekMut replace; the sift cost is comparable).
                        if let Some(mut top) = heap.peek_mut() {
                            *top = std::cmp::Reverse(key);
                        }
                        local_accepts += 1;
                    }
                }
                accepts += local_accepts;
                t_consume += t.elapsed().as_secs_f64();
            }
            // (f) rescore over the heap contents, sorted by id (production
            // order): the ids from the replica heap keys.
            let t = Instant::now();
            let mut ids: Vec<u32> = heap
                .into_vec()
                .into_iter()
                .map(|r| (r.0 & 0xFFFF_FFFF) as u32)
                .collect();
            ids.sort_unstable();
            ids.truncate(rr);
            let mut out = vec![0.0f32; ids.len()];
            index.rerank().dist_batch_prefetched(&ids, q, &mut out);
            t_rescore += t.elapsed().as_secs_f64();
            // (g) final selection shape: select_nth + sort of the top-100.
            let t = Instant::now();
            let mut keyed: Vec<(u64, u32)> = ids
                .iter()
                .zip(out.iter())
                .map(|(&id, &d)| ((d.to_bits() as u64) << 32 | id as u64, id))
                .collect();
            keyed.select_nth_unstable_by_key(99, |kv| kv.0);
            keyed.truncate(100);
            keyed.sort_unstable_by_key(|kv| kv.0);
            t_select += t.elapsed().as_secs_f64();
        }
    }
    let per = |t: f64| t / (reps as f64 * n as f64) * 1e6;
    println!(
        "[bench] per-query us: coarse {:.1} | lut {:.1} | desc {:.1} | scan {:.1} | consume {:.1} | rescore+sortid {:.1} | select {:.1}",
        per(t_coarse),
        per(t_lut),
        per(t_desc),
        per(t_scan),
        per(t_consume),
        per(t_rescore),
        per(t_select),
    );
    println!(
        "[bench] scan {:.2} ns/vec ({vecs} vecs, {cells} cells, {accepts} accepts, {:.1}% accept rate)",
        per(t_scan) * 1000.0 / (vecs as f64 / (reps as f64 * n as f64)),
        100.0 * accepts as f64 / vecs as f64,
    );
}

fn run_rescore(index: &IvfIndex, queries: &Fvecs, n: usize, rr: usize, reps: usize) {
    // Sorted-random candidate batches: the production rerank address shape
    // (PQ-best candidates are uniformly scattered over the 1M-row store, then
    // sorted ascending by the exact stage).
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let _dim = index.dim;
    let batches: Vec<Vec<u32>> = (0..n)
        .map(|_| {
            let mut ids: Vec<u32> = (0..rr).map(|_| rng.gen_range(0..index.n as u32)).collect();
            ids.sort_unstable();
            ids
        })
        .collect();
    // Warmup: one full pass untimed (pages + branch predictors).
    for (qi, ids) in batches.iter().enumerate() {
        let mut out = vec![0.0f32; ids.len()];
        index
            .rerank()
            .dist_batch_prefetched(ids, queries.row(qi % n), &mut out);
    }
    let mut total = 0.0f64;
    let mut sum_check = 0.0f64;
    for _ in 0..reps {
        for (qi, ids) in batches.iter().enumerate() {
            let mut out = vec![0.0f32; ids.len()];
            let t = Instant::now();
            index
                .rerank()
                .dist_batch_prefetched(ids, queries.row(qi), &mut out);
            total += t.elapsed().as_secs_f64();
            sum_check += out.iter().sum::<f32>() as f64;
        }
    }
    let per_row = total / (reps as f64 * n as f64 * rr as f64) * 1e9;
    println!(
        "[bench] rescore: {:.1} us/batch, {:.1} ns/row, checksum {:.3} (env-dependent kernel; nonzero checksum guards DCE)",
        total / (reps as f64 * n as f64) * 1e6,
        per_row,
        sum_check,
    );
}
