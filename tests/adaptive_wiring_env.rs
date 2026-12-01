//! Shared helpers for the adaptive-wiring integration targets (each target
//! is its own process, so each resolves its own policy table).
//!
//! This file is a shared module ONLY (`#[path]`-included by
//! tests/adaptive_wiring_escalation.rs; tests/adaptive_wiring.rs carries its
//! own copy). It compiles as a (test-less) integration target too, so the
//! unused-when-standalone fns are allowed here. Do NOT add `#[test]`s: a test
//! in this file runs inside EVERY including target's process, and pinning
//! lane env from a concurrent helper test re-pins `L2_ADAPTIVE_OP_TABLE`
//! while the host target builds its fixture — the process-global
//! `active_policy()` OnceLock then resolves whatever table is on disk at
//! that moment (campaign finding F-PX-6: the escalation gate failed 6/6
//! under default parallel `cargo test` for exactly this reason). The
//! helper's own contract test lives in its dedicated target,
//! tests/adaptive_wiring_helper.rs.
#![allow(dead_code)]

use proxicord::engines::config::{L2Config, PredictiveConfig, QuantPlan};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::{IvfIndex, RerankPrecision};
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
/// The per-process lane env: `L2_ADAPTIVE_OP=1` + this file's table.
pub fn pin_lane_env(test_key: &str, table_json: &str) -> String {
    // Scrub every knob that could re-route the fixture's lane, then pin the
    // adaptive lane. Idempotent for every test in this file (same values),
    // so parallel test threads cannot race the OnceLock into a mixed state.
    for k in [
        "L2_ADAPTIVE_EXACT",
        "L2_ADAPTIVE_EXACT_THRESHOLD",
        "L2_ADAPTIVE_EXACT_INVERT",
        "L2_ADAPTIVE_OP_ORACLE",
        "L2_ADAPT_RERANK",
        "L2_CAL_RERANK",
        "L2_RERANK_TABLE",
        "L2_RERANK_MIN",
        "L2_RERANK_MAX",
        "L2_RERANK_EASY",
        "L2_RERANK_HARD",
        "L2_SCAN_BOUNDED",
        "L2_TWO_TIER",
        "L2_TT_FILTER",
        "L2_TT_KEEP",
        "L2_TT_POOL",
        "L2_CONSUME_SIMD",
        "L2_CONSUME_BUFFER",
        "L2_NORM_CORRECTION",
        "L2_PER_LIST_QUOTA",
        "L2_RESCUE_DIMS",
        "L2_RESCUE_POOL",
        "L2_BOUNDARY_TRACE",
        "L2_QUERY_TIME_CAP_US",
        "L2_CERT_PRUNE",
        "L2_FUSED_BOUNDED",
    ] {
        std::env::remove_var(k);
    }
    let dir = std::env::temp_dir().join("proxicord_adaptive_wiring_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{test_key}_table.json"));
    std::fs::write(&path, table_json).unwrap();
    std::env::set_var("L2_ADAPTIVE_OP", "1");
    std::env::set_var("L2_ADAPTIVE_OP_TABLE", path.to_str().unwrap());
    path.to_str().unwrap().to_string()
}

/// Clustered 32-d fixture: n=12000 vectors in 8 well-separated clusters,
/// nlist 64 — probing 32 of 64 lists scans a ~6000-candidate pool.
pub fn build_fixture() -> (IvfIndex, RoutingEngine, ExecutionEngine, Vec<f32>) {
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
    cfg.predictive = PredictiveConfig {
        enabled: true,
        ..PredictiveConfig::default()
    };
    // The harness shape the defect bit: a widest path budget BELOW the
    // policy's fitted rr, against the config-default cap 2000.
    cfg.paths.balanced_nprobe = 64;
    cfg.paths.balanced_rerank = 4000;
    cfg.pipeline.exact_rerank_top = 2000;

    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let probe = vectors[..dim].to_vec();
    (index, routing, execution, probe)
}

// This file is a shared module ONLY (see the header): the helper's own
// contract test lives in its dedicated integration target
// tests/adaptive_wiring_helper.rs (own process — a test here would run
// inside every including target's process and race the lane env against
// the host's fixture build, campaign finding F-PX-6).

