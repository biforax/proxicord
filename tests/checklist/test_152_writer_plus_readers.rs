//! Checklist item 152 — Concurrent Single-Writer + N Readers.
//!
//! ADAPTATION to the build-once engine: there is no insert-into-live-index
//! surface; the real write path on a shared engine is the shadow buffer
//! (`add_vectors` auto-id adds + `merge_shadow` list splices) behind the
//! index_mgr RwLock WRITE guard, while readers share the READ guard. 1
//! writer thread (add batches + periodic merges) + 32 reader threads at max
//! rate on a FORCED-CPU engine. Pinned: zero crashes, zero reader errors,
//! every answer distance-sorted/unique/in-domain (ids stay inside
//! [0, n + total_added]) — i.e. no torn reads as the active index grows.
//! (The explicit-id write path is DEADLOCKED — finding F-CL-3, items
//! 288/292 — so the auto-id add surface is the honest write lane here.)

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_152_single_writer_n_readers() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 152));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| vec![((i % 13) as f32) * 0.3; dim])
            .collect(),
    );
    let k = 10;
    let batches = 25usize; // 25 x 8 = 200 added vectors
    let batch = 8usize;

    let q2 = queries.clone();
    let e2 = engine.clone();
    let writer = std::thread::spawn(move || {
        let adds = synthetic(batch * batches, dim, 4, 1521);
        for b in 0..batches {
            let slice = &adds[b * batch * dim..(b + 1) * batch * dim];
            e2.add_vectors(slice, dim).expect("writer add");
            if b % 4 == 3 {
                e2.merge_shadow().expect("writer merge");
            }
        }
        e2.merge_shadow().expect("final merge");
        batches * batch
    });

    let reports = run_readers(engine.clone(), q2, 32, 64, k);
    let added = writer.join().expect("writer thread must not panic");

    // Writer side: every vector landed.
    assert_eq!(added, batches * batch);
    assert_eq!(engine.shadow_len(), 0, "shadow fully merged");
    let info = engine.index_info().expect("index present");
    assert_eq!(info.n, n + added, "merged index carries every added vector");

    // Reader side: zero errors, every answer well-formed and in-domain.
    for (ti, rep) in reports.iter().enumerate() {
        assert!(
            rep.errs.is_empty(),
            "reader {ti} errored under concurrent writes: {:?}",
            rep.errs.first()
        );
        assert_eq!(rep.ok, 64, "reader {ti}: lost queries");
        for ans in &rep.answers {
            assert_hits_sorted_unique(
                &ans.iter()
                    .map(|&(id, d)| proxicord::core::types::Candidate { id, distance: d })
                    .collect::<Vec<_>>(),
            );
            for (id, dist) in ans {
                assert!(
                    (*id as usize) < n + added,
                    "reader {ti}: id {id} outside [0, {}/{})",
                    n,
                    n + added
                );
                assert!(dist.is_finite(), "reader {ti}: non-finite distance");
            }
        }
    }
}
