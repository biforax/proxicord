//! DEFECT-2 wiring tests (measured full-auto defect, 2026-11-13).
//!
//! The policy band's `(np, rr)` drives the phase-1 budget: the band's np
//! selects the probe set and the band's rr selects the exact-rerank depth.
//! The np side always reached the probe; the rr side was silently truncated
//! by the pipeline's `exact_rerank_top` cap (config default 2000) inside
//! `search_with_order_adaptive` — a fitted rr4000 table ran its phase-1 at
//! the rr2000 class whenever the harness's widest path budget was below the
//! band rr (the pure full-auto mode measured DEEP1M recall@100 0.9873, the
//! rr2000 class, instead of the fitted class). The fix: the active policy's
//! widest rr (`PolicyTable::widest_rr`) raises the effective cap inside the
//! adaptive retrieval entry; lane OFF leaves every clamp byte-identical.
//!
//! Process isolation: the policy lane resolves through a process-global
//! OnceLock keyed on the env, so this file is a DEDICATED integration target
//! (its own test process) that pins the lane env for every test in the file
//! and scrubs the other experiment knobs. The lane-OFF clamp behavior is
//! pinned by the lib-side witness test (`band_rr_cap_applies_when_lane_off`),
//! which never sets the env.
//!
//! Fixture: n=12000, nlist=64 → probing 32 lists scans a ~6000-candidate PQ
//! pool, so the bounded heap fills to the rerank cap and `candidates_scored`
//! reads the cap exactly. With the fix the policy's rr4000 is the cap
//! (candidates_scored == 4000); without it the config-default 2000 truncated
//! the phase-1 (candidates_scored == 2000).

use proxicord::core::types::{ExecutionPath, Query};
use proxicord::engines::config::{L2Config, PredictiveConfig, QuantPlan};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::{IvfIndex, RerankPrecision};
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;

/// The per-process lane env: `L2_ADAPTIVE_OP=1` + this file's table.
fn pin_lane_env(test_key: &str, table_json: &str) -> String {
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
fn build_fixture() -> (IvfIndex, RoutingEngine, ExecutionEngine, Vec<f32>) {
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

/// The defect: the band's rr4000 phase-1 must reach the exact stage at the
/// full 4000 depth even though the config cap is 2000. `candidates_scored`
/// reads the binding cap (the pool ~6000 > 4000, so the bounded heap fills
/// to the cap); before the fix this read the config-default 2000.
#[test]
fn band_rr_drives_phase1_despite_config_cap() {
    // Shipped deep1m shape: single band (np 32, rr 4000), fitted escalation
    // block (np 64, rr 4000, margin 0.9 — selective, may or may not fire per
    // query; either branch caps at 4000 under the fix).
    pin_lane_env(
        "phase1",
        r#"{
            "bands": [{"difficulty_max": 1.0, "np": 32, "rr": 4000}],
            "esc_margin_ratio": 0.25,
            "esc_lists": 1000000,
            "escalation": {"np": 64, "rr": 4000, "margin_ratio": 0.9, "lists": 1000000}
        }"#,
    );
    let (index, routing, execution, probe) = build_fixture();
    for qi in 0..10u64 {
        let q = Query::new(qi, probe.clone(), 100);
        let r = execution
            .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
            .expect("adaptive lane must answer");
        assert_eq!(r.hits.len(), 100, "k=100 must be answered in full");
        assert_eq!(
            r.stats.candidates_scored, 4000,
            "the band's rr4000 phase-1 must drive the exact stage (config cap 2000 must not truncate it)"
        );
    }
}

/// The escalation concurrency cap field parses with the serde default (every
/// pre-existing table without the field = unlimited), round-trips, and drives
/// `PolicyTable::max_concurrent`.
#[test]
fn escalation_concurrency_field_defaults_to_unlimited_and_roundtrips() {
    use proxicord::engines::adaptive_op::PolicyTable;
    // Pre-existing table shape: no `max_concurrent` field -> 0 (unlimited).
    let legacy: PolicyTable = serde_json::from_str(
        r#"{"bands":[{"difficulty_max":1.0,"np":64,"rr":4000}],"esc_margin_ratio":0.25,
            "esc_lists":1000000,"escalation":{"np":192,"rr":4000,"margin_ratio":0.72,"lists":1000000}}"#,
    )
    .expect("legacy table must parse unchanged (serde default)");
    assert_eq!(legacy.max_concurrent(), 0, "absent field = unlimited");
    // The capped shape round-trips.
    let capped: PolicyTable = serde_json::from_str(
        r#"{"bands":[{"difficulty_max":1.0,"np":64,"rr":4000}],"esc_margin_ratio":0.25,
            "esc_lists":1000000,"escalation":{"np":192,"rr":4000,"margin_ratio":0.72,
            "lists":1000000,"max_concurrent":6}}"#,
    )
    .expect("capped table must parse");
    assert_eq!(capped.max_concurrent(), 6);
    assert_eq!(
        capped.escalation_wait_us(),
        0,
        "absent wait_us = deny immediately"
    );
    let back: PolicyTable = serde_json::from_str(&serde_json::to_string(&capped).unwrap()).unwrap();
    assert_eq!(capped, back);
    // Without an escalation block at all: unlimited.
    let no_block: PolicyTable = serde_json::from_str(
        r#"{"bands":[{"difficulty_max":1.0,"np":64,"rr":2000}],"esc_margin_ratio":0.25,"esc_lists":1000000}"#,
    )
    .unwrap();
    assert_eq!(no_block.max_concurrent(), 0);
    // A capped table with the fitted wait parses and round-trips both fields.
    let waited: PolicyTable = serde_json::from_str(
        r#"{"bands":[{"difficulty_max":1.0,"np":64,"rr":4000}],"esc_margin_ratio":0.25,
            "esc_lists":1000000,"escalation":{"np":192,"rr":4000,"margin_ratio":0.72,
            "lists":1000000,"max_concurrent":10,"wait_us":2000}}"#,
    )
    .expect("the shipped deep1m shape must parse");
    assert_eq!(waited.max_concurrent(), 10);
    assert_eq!(waited.escalation_wait_us(), 2000);
}
