//! Checklist item 174 — Panic / Exception Safety Inside Worker Thread.
//!
//! REAL: inject a bad query (NaN, then a wrong-dim query) on 1 thread while
//! 31 threads run valid queries on the SAME shared FORCED-CPU engine. The
//! refusal is a named Err (RetrievalError::NonFiniteQuery vocabulary) —
//! never a panic — and the RwLock is a std non-poisoning design point: the
//! engine's own guards use poison-recovery (`unwrap_or_else(|e| e
//! .into_inner())`), so even a hypothetical poisoned guard must not wedge
//! the surface. Pinned: (a) the bad thread gets the named refusal, no
//! panic; (b) all 31 valid threads complete correct baseline answers; (c)
//! the engine answers normally afterwards.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_174_panic_safety_bad_query_amid_readers() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 174));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| row(&corpus(n, dim, 174), dim, (i * 7) % n).to_vec())
            .collect(),
    );
    let baseline: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("baseline")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    std::thread::scope(|s| {
        // The poisoned thread: NaN query, then a wrong-dim query — both must
        // refuse BY NAME, never panic.
        {
            let e = Arc::clone(&engine);
            s.spawn(move || {
                let mut nan_q = vec![1.0f32; dim];
                nan_q[dim / 2] = f32::NAN;
                let err = e
                    .search(&nan_q, 10)
                    .expect_err("NaN query must refuse, not answer");
                assert!(
                    err.contains("non-finite"),
                    "refusal must name the non-finite contract, got: {err}"
                );
                let err = e
                    .search(&vec![0.5f32; dim + 1], 10)
                    .expect_err("wrong-dim query must refuse");
                assert!(
                    err.contains("dim"),
                    "refusal must name the dim mismatch, got: {err}"
                );
            });
        }
        // 31 valid threads amid the poisoned one.
        for t in 0..31 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            let base = &baseline;
            s.spawn(move || {
                for i in 0..24 {
                    let r = e
                        .search(&q[i % q.len()], 10)
                        .unwrap_or_else(|err| panic!("t{t}: valid query refused: {err}"));
                    let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
                    assert_eq!(
                        got,
                        base[i % q.len()],
                        "t{t}: valid answer corrupted by the concurrent poisoned query"
                    );
                }
            });
        }
    });

    // The engine surface is intact afterwards.
    let q0 = queries[0].clone();
    let post = engine
        .search(&q0, 10)
        .expect("post-injection engine intact");
    assert_eq!(
        post.hits.iter().map(|h| h.id).collect::<Vec<u32>>(),
        baseline[0]
    );
}
