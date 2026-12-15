//! Phase 07: invalid vector, query and configuration tests at the public API.

use std::panic::{catch_unwind, AssertUnwindSafe};

use proxicord::api::ProxicordEngine;
use proxicord::engines::config::L2Config;

fn tiny_engine() -> ProxicordEngine {
    let dim = 8usize;
    let n = 64usize;
    let vectors: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 31 + 5) % 83) as f32 * 0.01)
        .collect();
    let mut engine = ProxicordEngine::new(L2Config::from_shape(n, dim));
    engine.build(vectors, dim).expect("tiny build");
    engine
}

#[test]
fn invalid_queries_are_named_errors_and_never_panic() {
    let engine = tiny_engine();
    assert!(engine.search(&[], 5).is_err(), "empty query");
    assert!(engine.search(&[0.0; 7], 5).is_err(), "short query");
    assert!(engine.search(&[0.0; 9], 5).is_err(), "long query");
    assert!(engine.search(&[f32::NAN; 8], 5).is_err(), "NaN query");
    assert!(
        engine.search(&[f32::INFINITY; 8], 5).is_err(),
        "infinite query"
    );
    assert!(
        engine.search(&[f32::NEG_INFINITY; 8], 5).is_err(),
        "negative infinite query"
    );
    assert!(engine.exact_search(&[0.0; 7], 5).is_err(), "exact dim");
    assert!(engine.exact_search(&[f32::NAN; 8], 5).is_err(), "exact NaN");

    // k = 0 is a documented empty answer; k > n is clamped by the engine.
    let zero = engine.search(&[0.0; 8], 0).expect("k=0 is valid");
    assert!(zero.hits.is_empty());
    let huge = engine.search(&[0.0; 8], 10_000).expect("k > n is valid");
    assert!(huge.hits.len() <= 64);
}

#[test]
fn invalid_builds_and_mutations_are_refused_without_panic() {
    let mut engine = ProxicordEngine::new(L2Config::from_shape(64, 8));
    assert!(engine.build(Vec::new(), 8).is_err(), "empty build");
    assert!(engine.build(vec![0.0; 8], 0).is_err(), "zero dim build");
    assert!(
        engine.build(vec![0.0; 9], 8).is_err(),
        "non-divisible build"
    );
    assert!(
        engine.build(vec![f32::NAN; 8], 8).is_err(),
        "non-finite build"
    );

    let vectors: Vec<f32> = (0..64 * 8).map(|i| (i % 17) as f32 * 0.1).collect();
    engine.build(vectors, 8).expect("valid build");
    assert!(engine.add_vectors(&[0.0; 7], 7).is_err(), "add dim");
    assert!(
        engine.add_vectors(&[f32::NAN; 8], 8).is_err(),
        "add non-finite"
    );
    assert!(
        engine.add_vectors_with_ids(&[0.0; 8], &[1, 2], 8).is_err(),
        "id count mismatch"
    );
    // A failed add must not leave a shadow entry behind.
    assert_eq!(engine.shadow_len(), 0);

    // The public build entry must not panic on a zero dimension either.
    let no_panic = catch_unwind(AssertUnwindSafe(|| {
        let mut e = ProxicordEngine::new(L2Config::from_shape(4, 8));
        let _ = e.build(vec![0.0; 4], 0);
    }));
    assert!(no_panic.is_ok(), "zero-dim build must not panic");
}
