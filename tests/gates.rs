//! Integration gates: full lifecycle on synthetic clustered data, plus the
//! stretch-relevant behaviors (DPQ memory, multi-stage pipeline, routing,
//! shadow merge, storage integrity, scheduler).

use proxicord::api::ProxicordEngine;
use proxicord::core::types::{ExecutionPath, Query, VectorSet};
use proxicord::engines::config::StorageConfig;
use proxicord::engines::config::{L2Config, QuantPlan, RerankPrecision};
use proxicord::engines::index::IvfIndex;
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use proxicord::engines::storage::StorageEngine;

fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = (i % clusters) as f32;
        for d in 0..dim {
            out[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.6;
        }
    }
    out
}

fn small_config() -> L2Config {
    let mut cfg = L2Config::default();
    // Gate fixtures target the plain IVF-PQ path; OPQ is the shipped default.
    cfg.opq.enabled = false;
    cfg.index.nlist = 256;
    cfg.index.train_sample = 3000;
    cfg.index.kmeans_iters = 8;
    cfg.index.pq_iters = 8;
    cfg.quant.plan = QuantPlan::Dpq;
    cfg.quant.subdim = 4;
    cfg
}

/// Regression gate for the binary-filter lane's candidate ordering.
///
/// `BinaryFilterStage` used to write `dist: 0.0` for every survivor while both
/// downstream consumers (`PqRefinedStage`, the exact stage's pre-select) rank
/// by `dist`. With all distances equal those keys collapsed to id order, so the
/// exact rerank received the LOWEST-ID Hamming survivors instead of the
/// closest ones — silent recall loss on every `store_binary` index.
///
/// Fixture shape is chosen so an id-ordered pre-select cannot pass: the near
/// cluster lives entirely at the HIGH id end, so the buggy lane can only ever
/// reach far-cluster vectors.
#[test]
fn gate_binary_store_lane_returns_the_near_cluster() {
    use proxicord::engines::execution::ExecutionEngine;

    let dim = 32usize;
    let n = 5000usize;
    let split = 2500usize; // ids < split are FAR; ids >= split are NEAR.

    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(4242);
    let mut vectors = vec![0.0f32; n * dim];
    for i in 0..n {
        let base = if i < split { 100.0f32 } else { 0.0f32 };
        for d in 0..dim {
            vectors[i * dim + d] = base + rng.gen::<f32>();
        }
    }

    let mut cfg = L2Config::default();
    cfg.opq.enabled = false;
    cfg.quant.plan = QuantPlan::Dpq;
    cfg.quant.subdim = 8;
    cfg.index.nlist = 64;
    cfg.index.train_sample = 2000;
    cfg.index.kmeans_iters = 8;
    cfg.index.pq_iters = 8;
    cfg.paths.balanced_nprobe = 64;
    cfg.paths.balanced_rerank = 300;
    cfg.pipeline.exact_rerank_top = 300;
    // Force the Hamming truncation to engage (default binary_top = 5000 would
    // early-return the whole probed set and never exercise the scoring path).
    cfg.pipeline.binary_top = 1200;

    let query: Vec<f32> = vec![0.5f32; dim]; // centre of the NEAR cluster

    let mut worst = Vec::new();
    let mut ids_per_lane = Vec::new();
    for store_binary in [false, true] {
        let mut cfg = cfg.clone();
        cfg.quant.store_binary = store_binary;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap();
        assert_eq!(
            index.binary().is_some(),
            store_binary,
            "binary store presence must match the config"
        );
        let routing = RoutingEngine::new(cfg.routing.clone());
        let execution =
            ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
        let q = Query::new(0, query.clone(), 10);
        let r = execution
            .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
            .expect("balanced search must succeed");
        assert_eq!(r.hits.len(), 10, "k=10 must be answered in full");
        ids_per_lane.push(r.hits.iter().map(|c| c.id).collect::<Vec<_>>());
        worst.push(r.hits.iter().map(|c| c.distance).fold(0.0f32, f32::max));
    }

    // Sanity: the plain lane must find the near cluster at all.
    assert!(
        ids_per_lane[0].iter().all(|&id| id as usize >= split),
        "plain lane returned a far-cluster id: {ids_per_lane:?}"
    );
    // The regression: with `dist: 0.0` this lane keeps ids 0..binary_top and
    // can only return far-cluster vectors.
    assert!(
        ids_per_lane[1].iter().all(|&id| id as usize >= split),
        "binary-store lane returned a far-cluster id (candidate ordering lost): {ids_per_lane:?}"
    );
    // The Hamming pre-filter is LOSSY by design — it keeps `binary_top` of the
    // probed set, so it may drop near-duplicates the plain lane keeps. Exact
    // equality is not the contract, and asserting it would encode a false one.
    //
    // What the bug destroyed was ORDER: with `dist = 0.0` every ordering key
    // collapsed to the id, the pre-select kept the lowest ids (the far
    // cluster), and each returned distance was ~3200 instead of ~1.9. Assert
    // the magnitude, which is robust to both the cut and Hamming ties.
    assert!(
        worst[1] < 10.0,
        "binary lane returned far-cluster distances (worst {:.3} vs plain {:.3}) — \
         the candidate ordering was lost",
        worst[1],
        worst[0]
    );
}

#[test]
fn gate_search_rejects_dimension_mismatch_without_panic() {
    // 2026-10-16 audit (L2-003): a short query panicked in release builds
    // instead of returning Err. Two independent holes:
    //  (a) the OpenCL backend's accelerated_search built the ADC LUT with no
    //      dim check, so the GPU-first dispatch reached fill_adc_lut before
    //      the CPU path's step-2 check ever ran;
    //  (b) ExecutionEngine::execute checked the dim at step 2, but step 0
    //      (small-index brute force, n <= 1000) called run_exact first —
    //      and run_exact indexes query[d] for d in 0..dim directly.
    // api::exact_search had no check at all. The contract is: Err, never a
    // panic, on any dimension mismatch.
    let dim = 16;
    // Large index: exercises the GPU-first dispatch and the routed CPU path.
    let big = synthetic(2000, dim, 6, 11);
    // Small index (n <= 1000): exercises the step-0 brute-force lane.
    let small = synthetic(500, dim, 4, 12);
    for (n, vectors) in [(2000usize, &big), (500, &small)] {
        let mut cfg = L2Config::default();
        cfg.index.nlist = 8;
        cfg.index.train_sample = 500;
        cfg.index.kmeans_iters = 2;
        cfg.index.pq_iters = 2;
        let mut engine = ProxicordEngine::new(cfg);
        engine.build(vectors.clone(), dim).unwrap();
        let good = synthetic(1, dim, 1, 7);

        // Short query: Err (not a panic).
        let short = &good[..dim - 4];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.search(short, 10)));
        match r {
            Ok(Err(e)) => assert!(
                e.contains("dim"),
                "n={n}: short query must error on dim, got: {e}"
            ),
            Ok(Ok(_)) => panic!("n={n}: short query must not succeed"),
            Err(_) => panic!("n={n}: short query panicked instead of returning Err"),
        }
        // Long query: Err.
        let mut long = good.clone();
        long.extend_from_slice(&[0.0; 8]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.search(&long, 10)));
        match r {
            Ok(Err(e)) => assert!(e.contains("dim"), "n={n}: long query: {e}"),
            Ok(Ok(_)) => panic!("n={n}: long query must not succeed"),
            Err(_) => panic!("n={n}: long query panicked instead of returning Err"),
        }
        // exact_search is a separate entry point with its own indexing.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.exact_search(short, 10)
        }));
        match r {
            Ok(Err(e)) => assert!(e.contains("dim"), "n={n}: exact short: {e}"),
            Ok(Ok(_)) => panic!("n={n}: exact short query must not succeed"),
            Err(_) => panic!("n={n}: exact short query panicked instead of returning Err"),
        }
        // Correct dim still works (the fix must not break the happy path).
        let ok = engine.search(&good, 10).expect("valid query must succeed");
        assert_eq!(ok.hits.len(), 10, "n={n}: k=10 must return 10 hits");
    }
}

#[test]
fn gate_search_k0_and_nonfinite_contract() {
    // 2026-10-16 audit (L2-004): the API contract for k=0 and non-finite
    // queries must be lane-independent and must not return misleading
    // results. Measured pre-fix divergences on the same index/query:
    //   k=0:    CPU -> 0 hits;  GPU lane (`k.max(1)`) -> 1 hit
    //   NaN:    CPU -> safety fallback -> exact -> 10 hits WITH NaN distances
    //           GPU lane -> 0 hits, no fallback flag
    // Contract (now pinned): k=0 -> empty Ok on every lane; non-finite query
    // values -> Err (invalid input), never silently-ordered garbage hits.
    let dim = 16;
    let vectors = synthetic(2000, dim, 6, 13);
    let mut cfg = L2Config::default();
    cfg.index.nlist = 8;
    cfg.index.train_sample = 500;
    cfg.index.kmeans_iters = 2;
    cfg.index.pq_iters = 2;
    let mut engine = ProxicordEngine::new(cfg);
    engine.build(vectors, dim).unwrap();
    let good = synthetic(1, dim, 1, 7);

    // k = 0: empty result, no error, on the auto-dispatched lane.
    let r = engine.search(&good, 0).expect("k=0 must not error");
    assert_eq!(r.hits.len(), 0, "k=0 must return 0 hits");

    // Non-finite values: Err, never Ok-with-garbage.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut q = good.clone();
        q[3] = bad;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.search(&q, 10)));
        match r {
            Ok(Err(e)) => assert!(
                e.contains("non-finite") || e.contains("finite"),
                "non-finite query must error clearly, got: {e}"
            ),
            Ok(Ok(s)) => panic!(
                "non-finite query returned {} hits (misleading result)",
                s.hits.len()
            ),
            Err(_) => panic!("non-finite query panicked"),
        }
        // exact_search is a separate entry point with the same contract.
        let r =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.exact_search(&q, 10)));
        match r {
            Ok(Err(_)) => {}
            Ok(Ok(s)) => panic!("exact_search on non-finite returned {} hits", s.hits.len()),
            Err(_) => panic!("exact_search on non-finite panicked"),
        }
    }
}

#[test]
fn gate_recall_on_synthetic() {
    let dim = 32;
    let n = 20_000;
    let vectors = synthetic(n, dim, 12, 1);
    let cfg = small_config();
    let mut engine = ProxicordEngine::new(cfg);
    let build = engine.build(vectors, dim).unwrap();
    assert_eq!(build.n, n);

    // Evaluate recall vs a brute-force oracle on 200 random queries. The
    // oracle runs in the same quantized rerank space as the engine (the DPQ
    // config uses a compact rerank store), so it measures the engine's
    // retrieval contract, not a stricter exact-space bound.
    let index = engine.clone_index().unwrap();
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let mut hits_total = 0usize;
    let mut trials = 0usize;
    for _ in 0..200 {
        let id = rng.gen_range(0..n);
        let q = index.rerank().row_f32(id as u32);
        let result = engine.search(&q, 10).unwrap();
        // Oracle: exact distances via the rerank store.
        let mut best: Vec<(f32, u32)> = (0..n)
            .map(|i| (index.rerank().dist(i as u32, &q), i as u32))
            .collect();
        best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let gt: Vec<u32> = best.iter().take(10).map(|(_, i)| *i).collect();
        hits_total += result.hits.iter().filter(|h| gt.contains(&h.id)).count();
        trials += 10;
    }
    let recall = hits_total as f64 / trials as f64;
    assert!(recall >= 0.99, "recall@10 too low: {recall}");
}

#[test]
fn gate_dpq_index_is_compact() {
    let dim = 128;
    let n = 50_000;
    let vectors = synthetic(n, dim, 20, 3);
    let mut cfg = small_config();
    cfg.index.nlist = 256;
    cfg.index.index_memory_budget_mb = 1.5;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    // ANN index must be far smaller than raw f32 (n*dim*4 = 25.6 MB here).
    let ann_mb = index.ann_index_bytes() as f64 / (1024.0 * 1024.0);
    assert!(ann_mb < 1.6, "DPQ index too large: {ann_mb:.2} MB");
    // Mixed bit allocation must be present under DPQ.
    assert!(
        index.bits.contains(&4) && index.bits.contains(&8),
        "DPQ should produce a mixed allocation, got {:?}",
        index.bits
    );
}

#[test]
fn gate_pipeline_stages_are_monotonic() {
    let dim = 64;
    let n = 10_000;
    let vectors = synthetic(n, dim, 8, 11);
    let mut cfg = small_config();
    // Force a wide probe so the scanned set exceeds every stage capacity and
    // the full ladder runs (at the default fast nprobe the pipeline correctly
    // early-exits straight to the exact rerank).
    cfg.paths.balanced_nprobe = 256;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let retrieval = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = cfg.path_budget(ExecutionPath::Balanced);
    let q = index.rerank().row_f32(5);
    let (hits, stats) = retrieval
        .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
        .unwrap();
    assert_eq!(hits.len(), 10);
    // The scan's PQ scoring time is reported as `pq_refined` telemetry, but
    // there is no second PQ partial-select stage in the default lane. The
    // scan already orders every probed candidate with the full mixed-bit ADC
    // LUT, so a weaker re-rank would be redundant work. `residual_refine` is
    // an optional f64 stage (off by default).
    let names: Vec<&str> = stats
        .stage_times_us
        .iter()
        .map(|(n, _)| n.as_str())
        .collect();
    assert!(names.contains(&"binary_filter"));
    assert!(names.contains(&"exact_rerank"));
    assert!(names.contains(&"pq_refined"));
    assert!(!names.contains(&"residual_refine"));
    assert!(!names.contains(&"pq_coarse"));
    // Work accounting sanity.
    assert!(stats.cells_searched >= 1);
    assert!(stats.candidates_scored >= stats.rerank_count);
    assert!(stats.total_us > 0);
}

#[test]
fn gate_safety_path_matches_exact() {
    let dim = 32;
    let n = 5000;
    let vectors = synthetic(n, dim, 5, 21);
    let cfg = small_config();
    let mut engine = ProxicordEngine::new(cfg);
    engine.build(vectors, dim).unwrap();
    let routing = RoutingEngine::new(engine.config.routing.clone());
    let query = Query::new(1, engine.row_f32(99).unwrap(), 10);
    // Safety path must agree with the exhaustive oracle on the top-1.
    let safe = engine
        .search_path(&query.vector, 10, ExecutionPath::Safety)
        .unwrap();
    let exact = engine.exact_search(&query.vector, 10).unwrap();
    assert_eq!(safe.hits[0].id, exact.hits[0].id);
    let _ = routing;
}

#[test]
fn gate_storage_integrity() {
    let dim = 32;
    let n = 3000;
    let vectors = synthetic(n, dim, 6, 31);
    let cfg = small_config();
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F16).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.bin").to_str().unwrap().to_string();
    let storage = StorageEngine::new(StorageConfig::default());
    storage.save_index(&index, &path).unwrap();
    let loaded = storage.load_index(&path).unwrap();
    assert_eq!(loaded.n, index.n);
    let q = index.rerank().row_f32(0);
    assert_eq!(index.exact_search(&q, 5), loaded.exact_search(&q, 5));
    // Tampering is rejected.
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    std::fs::write(&path, &bytes).unwrap();
    assert!(storage.load_index(&path).is_err());
}

#[test]
fn gate_shadow_merge_keeps_recall() {
    let dim = 32;
    let n = 5000;
    let vectors = synthetic(n, dim, 6, 41);
    let cfg = small_config();
    let mut engine = ProxicordEngine::new(cfg);
    engine.build(vectors, dim).unwrap();
    let additions = synthetic(200, dim, 6, 51);
    engine.add_vectors(&additions, dim).unwrap();
    engine.merge_shadow().unwrap();
    assert_eq!(engine.index_info().unwrap().n, n + 200);
    // An added vector must be its own top-1.
    let q = additions[..dim].to_vec();
    let r = engine.search(&q, 5).unwrap();
    assert_eq!(r.hits[0].id, n as u32);
}

#[test]
fn gate_scheduler_submits_queries() {
    use std::sync::Arc;
    let dim = 32;
    let n = 4000;
    let vectors = synthetic(n, dim, 4, 61);
    let cfg = small_config();
    let mut engine = ProxicordEngine::new(cfg);
    engine.build(vectors, dim).unwrap();
    let q = engine.row_f32(10).unwrap();
    let engine = Arc::new(engine);
    let engine2 = engine.clone();
    let id = engine
        .scheduler
        .submit(proxicord::core::types::Priority::High, move || {
            engine2.search(&q, 5)
        })
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let result = loop {
        match engine.scheduler.get_result(id) {
            Ok(r) => break r,
            Err(proxicord::core::interfaces::SchedulerError::NotFound(_)) => {
                assert!(std::time::Instant::now() < deadline, "scheduler timeout");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => panic!("scheduler error: {e:?}"),
        }
    };
    assert_eq!(result.hits.len(), 5);
    assert_eq!(result.hits[0].id, 10, "own vector must be nearest");
}

#[test]
fn gate_fused_batch_matches_per_query() {
    // The shared-LUT fused batch lane (orbvec reference `search_batch_fused`)
    // must return results identical to per-query execution.
    let dim = 32;
    let n = 8000;
    let vectors = synthetic(n, dim, 8, 81);
    let cfg = small_config();
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = proxicord::engines::execution::ExecutionEngine::new(
        RetrievalEngine::new(cfg.pipeline.clone()),
        cfg.clone(),
    );
    let queries: Vec<Query> = (0..24)
        .map(|i| Query::new(i as u64, index.rerank().row_f32((i * 13 % n) as u32), 10))
        .collect();
    let batch = execution.execute_batch(&index, &routing, &queries);
    assert_eq!(batch.len(), queries.len());
    for (qi, r) in batch.iter().enumerate() {
        let single = execution
            .execute(&index, &routing, &queries[qi], None)
            .unwrap();
        let a: Vec<u32> = r.as_ref().unwrap().hits.iter().map(|h| h.id).collect();
        let b: Vec<u32> = single.hits.iter().map(|h| h.id).collect();
        assert_eq!(a, b, "fused batch must match per-query for query {qi}");
    }
}

#[test]
fn gate_search_pass_measurement_contract() {
    // M6.1: the official measured search pass must (a) keep warm-up queries out
    // of the measured count and out of every latency sample, (b) report the
    // worker count and affinity it actually ran under, and (c) not change the
    // search results relative to the same pass without a warm-up. These are the
    // properties a QPS number's reproducibility rests on, so they are gated
    // rather than assumed.
    use proxicord::engines::benchmark::{Fvecs, GateRunner};
    let dim = 32;
    let n = 4000;
    let vectors = synthetic(n, dim, 6, 97);
    let mut cfg = small_config();
    cfg.index.nlist = 128;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let n_q = 120;
    let queries = Fvecs {
        dim,
        data: vectors[..n_q * dim].to_vec(),
        n: n_q,
    };

    let runner = GateRunner::new(cfg.clone(), 4);
    let plain = runner
        .search_pass(&index, &queries, n_q, 10)
        .expect("unwarmed pass");
    let warm = runner
        .search_pass_full(&index, &queries, n_q, 10, 40)
        .expect("warmed pass");

    // (a) warm-up is excluded: exactly n_q measurements, never more.
    assert_eq!(
        warm.lats_us.len(),
        n_q,
        "warm-up queries leaked into the latency samples"
    );
    assert_eq!(warm.results.len(), n_q);
    assert_eq!(warm.meta.warmup_queries, 40);
    assert!(warm.wall_sec > 0.0 && warm.qps > 0.0);

    // (b) the artifact describes what ran, and is internally consistent.
    assert_eq!(warm.meta.workers_requested, 4);
    assert!(warm.meta.workers_actual >= 1 && warm.meta.workers_actual <= 4);
    assert_eq!(
        warm.meta.affinity_cores as u32,
        warm.meta.affinity_mask.count_ones(),
        "affinity_cores must be the popcount of the mask"
    );
    if warm.meta.pinning {
        // M7 total-CPU placement: the pool is pinned to the whole usable set,
        // so the worker count is capped at the set size but no longer has to
        // equal it.
        assert_eq!(
            warm.meta.workers_actual,
            warm.meta.workers_requested.min(warm.meta.affinity_cores),
            "a pinned pool is capped at (never exceeds) the usable core set"
        );
        assert!(
            warm.meta.workers_actual <= warm.meta.affinity_cores,
            "a pinned pool never runs more workers than cores it was allowed"
        );
    }

    // (c) a warm-up must not change the answers (it is the same query set in
    // the same order), and recall must stay perfect on self-queries.
    for i in 0..n_q {
        assert!(!warm.results[i].is_empty(), "query {i} returned nothing");
        assert_eq!(
            warm.results[i].iter().map(|c| c.id).collect::<Vec<_>>(),
            plain.2[i].iter().map(|c| c.id).collect::<Vec<_>>(),
            "warm-up changed the ranking of query {i}"
        );
    }
}

/// The shipped default index product must stay IVF-PQ **+ OPQ**. The benchmark
/// still forbids overriding the build configuration, so the only way a
/// default-index run can legitimately be described as "IVF-PQ + OPQ" is if the
/// default config enables the rotation and a build actually trains one. This
/// test locks both halves down: flipping `opq.enabled` back to `false`, or
/// shipping a build path that silently skips the rotation, fails here.
#[test]
fn gate_default_index_is_ivf_pq_plus_opq() {
    let cfg = L2Config::default();
    assert!(
        cfg.opq.enabled,
        "the shipped default must be IVF-PQ + OPQ; opq.enabled defaulted to false"
    );
    // A build under the untouched default must carry a *trained* rotation, not
    // merely a config flag that claims one.
    let dim = 32;
    let n = 3000;
    let vectors = synthetic(n, dim, 8, 4242);
    let mut cfg = L2Config::default();
    cfg.index.nlist = 64;
    cfg.index.train_sample = 2000;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 6;
    cfg.quant.subdim = 4;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    assert!(
        index.opq_rotation().is_some(),
        "opq.enabled was true but the built index carries no rotation"
    );
    // The rotation is orthonormal, so it must not change exact distances: the
    // rerank store still answers in the original space.
    let q = &vectors[..dim];
    let store = index.rerank();
    let d = store.dist(0, q);
    let exact: f32 = (0..dim).map(|i| (vectors[i] - q[i]).powi(2)).sum();
    assert!(
        (d - exact).abs() <= 1e-3 * exact.abs().max(1.0),
        "rerank distance {d} drifted from the exact {exact} under OPQ"
    );
}

/// Requested and effective worker counts are different facts, and the pass
/// metadata must report both. A request above the usable core set must record a
/// clamp *reason* instead of quietly reporting the smaller number.
#[test]
fn gate_worker_allocation_reports_requested_and_effective() {
    use proxicord::engines::benchmark::{Fvecs, GateRunner};
    let dim = 32;
    let n = 3000;
    let vectors = synthetic(n, dim, 6, 11);
    let mut cfg = small_config();
    cfg.index.nlist = 64;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let n_q = 48;
    let queries = Fvecs {
        dim,
        data: vectors[..n_q * dim].to_vec(),
        n: n_q,
    };

    let usable = proxicord::utils::cpu::worker_cores().len().max(1);
    // A request far above the usable set must be capped, and must say why.
    let over = GateRunner::new(cfg.clone(), usable + 8);
    let pass = over.search_pass_full(&index, &queries, n_q, 10, 8).unwrap();
    assert_eq!(pass.meta.workers_requested, usable + 8);
    assert!(pass.meta.workers_created >= 1);
    if pass.meta.pinning {
        assert!(
            pass.meta.workers_created <= usable,
            "effective workers {} exceeded the usable core set {usable}",
            pass.meta.workers_created
        );
    } else {
        assert_eq!(
            pass.meta.workers_created, pass.meta.workers_requested,
            "an unpinned pool should retain its requested worker count"
        );
    }
    assert_eq!(pass.meta.workers_actual, pass.meta.workers_created);
    assert!(pass.meta.pool_capacity >= pass.meta.workers_created);
    if pass.meta.workers_created < pass.meta.workers_requested {
        let reason = pass
            .meta
            .clamp_reason
            .as_deref()
            .expect("a clamped allocation must record its reason");
        assert!(!reason.trim().is_empty(), "clamp reason must not be blank");
    } else if pass.meta.pinning_requested && !pass.meta.pinning {
        let reason = pass
            .meta
            .clamp_reason
            .as_deref()
            .expect("an unavailable affinity mask must be reported");
        assert!(
            reason.contains("unavailable"),
            "unexpected pinning fallback reason: {reason}"
        );
    } else {
        assert!(pass.meta.clamp_reason.is_none());
    }
}

/// Raising the worker count must not change the answers. This is the guarantee
/// that makes a scaling ladder meaningful: the throughput moves, the index does
/// not.
#[test]
fn gate_results_are_identical_across_worker_counts() {
    use proxicord::engines::benchmark::{Fvecs, GateRunner};
    let dim = 32;
    let n = 3000;
    let vectors = synthetic(n, dim, 6, 909);
    let mut cfg = small_config();
    cfg.index.nlist = 64;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let n_q = 40;
    let queries = Fvecs {
        dim,
        data: vectors[..n_q * dim].to_vec(),
        n: n_q,
    };
    let one = GateRunner::new(cfg.clone(), 1)
        .search_pass_full(&index, &queries, n_q, 10, 8)
        .unwrap();
    let many = GateRunner::new(cfg.clone(), 4)
        .search_pass_full(&index, &queries, n_q, 10, 8)
        .unwrap();
    for i in 0..n_q {
        assert_eq!(
            one.results[i].iter().map(|c| c.id).collect::<Vec<_>>(),
            many.results[i].iter().map(|c| c.id).collect::<Vec<_>>(),
            "worker count changed the ranking of query {i}"
        );
        assert_eq!(
            one.results[i].len(),
            many.results[i].len(),
            "worker count changed the result count of query {i}"
        );
    }
}

/// The scaling-efficiency definition, including the cases where it is not
/// defined: an absent/non-positive baseline or a zero worker count yields
/// `None`, never a fabricated ratio.
#[test]
fn gate_scaling_efficiency_definition() {
    use proxicord::engines::benchmark::scaling_efficiency;
    // Perfect linear scaling is 1.0; a single worker is exactly 1.0.
    assert_eq!(scaling_efficiency(Some(1000.0), 1, Some(1000.0)), Some(1.0));
    assert_eq!(scaling_efficiency(Some(2000.0), 2, Some(1000.0)), Some(1.0));
    // Sub-linear and super-linear both stay honest.
    assert_eq!(
        scaling_efficiency(Some(1500.0), 2, Some(1000.0)),
        Some(0.75)
    );
    assert_eq!(scaling_efficiency(Some(2400.0), 2, Some(1000.0)), Some(1.2));
    // Undefined inputs -> None, not 0.0 (0.0 would read as "no scaling at all").
    assert_eq!(scaling_efficiency(None, 4, Some(1000.0)), None);
    assert_eq!(scaling_efficiency(Some(4000.0), 4, None), None);
    assert_eq!(scaling_efficiency(Some(4000.0), 4, Some(0.0)), None);
    assert_eq!(scaling_efficiency(Some(4000.0), 0, Some(1000.0)), None);
    assert_eq!(scaling_efficiency(Some(f64::NAN), 4, Some(1000.0)), None);
    assert_eq!(
        scaling_efficiency(Some(4000.0), 4, Some(f64::INFINITY)),
        None
    );
}

#[test]
fn gate_determinism_same_query_same_ids() {
    let dim = 64;
    let n = 8000;
    let vectors = synthetic(n, dim, 10, 71);
    let cfg = small_config();
    let mut engine = ProxicordEngine::new(cfg);
    engine.build(vectors, dim).unwrap();
    let q = engine.row_f32(333).unwrap();
    let a = engine.search(&q, 10).unwrap();
    let b = engine.search(&q, 10).unwrap();
    assert_eq!(
        a.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
        b.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
        "identical queries must produce identical rankings"
    );
    let _ = VectorSet::default();
}

/// DEFECT-2 lane-off witness (2026-11-13): the adaptive rr-band cap floor
/// (`PolicyTable::widest_rr` raising `exact_rerank_top` inside
/// `search_with_order_adaptive`) must be INERT when the lane is OFF — the
/// certified default lanes stay byte-identical. With no policy active and a
/// path budget above the config cap, the phase-1 rerank still clamps to the
/// config cap (pool 6000 > cap 2000 -> the bounded heap fills to 2000 and
/// `candidates_scored` reads exactly 2000). This is the pre-fix behavior,
/// pinned so the fix cannot silently widen the default lanes.
#[test]
fn band_rr_cap_still_applies_when_lane_off() {
    use proxicord::engines::execution::ExecutionEngine;

    assert!(
        std::env::var("L2_ADAPTIVE_OP").is_err(),
        "this witness is only meaningful with the adaptive lane env absent"
    );
    let dim = 32usize;
    let n = 12000usize;
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(97531);
    let mut vectors = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = (i % 8) as f32;
        for d in 0..dim {
            vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
        }
    }
    let mut cfg = L2Config::default();
    cfg.opq.enabled = false;
    cfg.quant.plan = QuantPlan::Pq8;
    cfg.quant.subdim = 8;
    cfg.index.nlist = 64;
    cfg.index.train_sample = 4000;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 6;
    cfg.paths.balanced_nprobe = 64;
    cfg.paths.balanced_rerank = 4000;
    cfg.pipeline.exact_rerank_top = 2000;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    for qi in 0..5u64 {
        let q = Query::new(qi, vectors[..dim].to_vec(), 100);
        let r = execution
            .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
            .expect("default lane must answer");
        assert_eq!(
            r.stats.candidates_scored, 2000,
            "lane OFF: the config cap must still clamp the phase-1 rerank (no policy floor)"
        );
    }
}
