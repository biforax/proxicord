//! Checklist item 155 — Concurrent Upserts on Hot Key.
//!
//! ADAPTATION: proxicord has NO upsert/overwrite surface — ids are fixed at
//! build (positional rerank store), shadow adds auto-assign fresh ids, and
//! the explicit-id write path is DEADLOCKED (F-CL-3, items 288/292). The
//! real "hot key" contention surface is the SHARED SHADOW ID COUNTER: 16
//! threads simultaneously adding vectors all scan/claim ids under the same
//! write guard. Pinned: (a) absence — no overwrite contract exists (the
//! duplicate-id refusal is pinned under item 288); (b) the concurrent
//! claim storm lands every vector with a UNIQUE id and the merged index
//! carries exactly n + 16*B vectors, never short (a lost update would
//! collapse two adds onto one id).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_155_concurrent_hot_id_claim_storm() {
    const WRITERS: usize = 16;
    const PER: usize = 6; // 16 x 6 = 96 hot-path claims
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 155));

    let adds = Arc::new(synthetic(WRITERS * PER, dim, 6, 1551));

    std::thread::scope(|s| {
        for w in 0..WRITERS {
            let e = Arc::clone(&engine);
            let adds = Arc::clone(&adds);
            s.spawn(move || {
                let off = w * PER * dim;
                // One batch per writer: the id claims inside a single batch
                // AND across the 16 writers must all resolve distinct.
                e.add_vectors(&adds[off..off + PER * dim], dim)
                    .expect("hot-id claim add");
            });
        }
    });

    engine.merge_shadow().expect("merge the claim storm");
    let info = engine.index_info().expect("index present");
    assert_eq!(
        info.n,
        n + WRITERS * PER,
        "16-thread hot id-claim storm must land every vector uniquely"
    );

    // Every merged id is retrievable: the storm's ids are n..n+96.
    for id in (n as u32)..(n as u32) + WRITERS as u32 * PER as u32 {
        assert!(
            engine.row_f32(id).is_some(),
            "storm id {id} missing after merge (lost update)"
        );
    }
}
