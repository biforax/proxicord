//! Checklist item 288 — Duplicate IDs Within the Same Batch Insert.
//!
//! The engine's contract: EXPLICIT ERROR (not last-wins) with the internal
//! maps uncorrupted — the id set is validated in full BEFORE any mutation,
//! and every refusal path returns before the persistence emit. Pins:
//! build_with_ids duplicate refusal, shadow duplicate refusal (same batch +
//! duplicate of an existing id), shadow untouched after each refusal, and
//! the honest batch landing afterwards.
//!
//! FINDING (F-CL-3, CLOSED 2026-11-19): the honest with-ids batch used to
//! DEADLOCK the engine (api::add_vectors_with_ids evaluated shadow_len()
//! — a READ acquire of the same non-reentrant index_mgr RwLock — while its
//! WRITE guard was still held). The fix captures the post-add count from
//! the manager under the guard and emits after the drop, mirroring
//! remove_vectors/merge_shadow/load_index. The two bounded detectors below
//! now positively assert completion (they re-red on any regression), and
//! the second test in this file pins the reader-continues contract: a
//! concurrent reader completes searches DURING a successful with-ids add
//! on a shared engine.

use crate::common::{build_engine_locked, synthetic};
use proxicord::engines::index::{IndexError, IvfIndex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn item_288_duplicate_ids_in_batch() {
    let dim = 16;
    // 4 vectors, 4 ids — one duplicated, so the UNIQUENESS gate (not the
    // count gate) is the one that fires.
    let data = synthetic(4, dim, 2, 288);

    // Build path: duplicate ids -> named refusal (no index published).
    let err = IvfIndex::build_with_ids(
        &data,
        dim,
        &[0, 1, 1, 3],
        &crate::common::small_config(4, dim),
        proxicord::engines::config::RerankPrecision::F32,
    )
    .map(|_| ())
    .expect_err("duplicate ids must refuse");
    assert!(
        matches!(&err, IndexError::InvalidConfig(m) if m.contains("unique")),
        "named uniqueness refusal expected, got: {err}"
    );

    // Shadow path: [id=7, id=7] in ONE batch -> explicit error, shadow
    // untouched (validation precedes mutation, refusal returns before the
    // emit that carries F-CL-3).
    let e = build_engine_locked(400, dim, 288);
    let two = synthetic(2, dim, 2, 2881);
    let err = e
        .add_vectors_with_ids(&two, &[7, 7], dim)
        .expect_err("duplicate ids in one batch must refuse");
    assert!(
        err.contains("duplicate or deleted vector ID 7"),
        "named refusal expected, got: {err}"
    );
    assert_eq!(
        e.shadow_len(),
        0,
        "failed batch must leave the shadow empty"
    );

    // Duplicate against an EXISTING id too.
    let err = e
        .add_vectors_with_ids(&two, &[0, 0], dim)
        .expect_err("duplicate of an existing id must refuse");
    assert!(err.contains("duplicate or deleted vector ID"), "got: {err}");
    assert_eq!(e.shadow_len(), 0);

    // The honest batch (FRESH ids 400, 401 — the active index owns identity
    // ids 0..399) — the F-CL-3 detector, now a positive completion pin.
    let done = crate::common::completes_within(
        {
            let e2 = build_engine_locked(400, dim, 2882);
            let two2 = synthetic(2, dim, 2, 2883);
            move || {
                let _ = e2.add_vectors_with_ids(&two2, &[400, 401], dim);
            }
        },
        10,
    );
    assert!(
        done,
        "REGRESSION (F-CL-3, item 288): the HONEST add_vectors_with_ids batch \
         must COMPLETE — api::add_vectors_with_ids emitted self.shadow_len() \
         (a READ acquire of the same non-reentrant index_mgr RwLock) under its \
         own WRITE guard, self-deadlocking every successful with-ids add. The \
         fix captures the count from the manager under the guard and emits \
         after the drop. Repro: build_engine_locked(400, 16, ..) then \
         add_vectors_with_ids(&two_vectors, &[400, 401], 16)."
    );
}

/// F-CL-3 closure probe: a concurrent reader must keep completing searches
/// DURING a successful with-ids add on a SHARED engine. Pre-fix, the emit's
/// read acquire under the held write guard hung the add forever AND wedged
/// every reader behind it (success path > 8 s hang, concurrent reader > 5 s
/// block, breaker reproduction). Both lanes are bounded so a regression
/// cannot wedge the suite.
#[test]
fn item_288_reader_continues_during_with_ids_add() {
    let dim = 16;
    let e = Arc::new(build_engine_locked(400, dim, 2884));
    let q = e.row_f32(0).expect("row 0");

    // The reader hammers the shared engine's search lane until the writer's
    // completion flag is observed, counting answers. It signals after its
    // FIRST completed search so the writer is only launched against a reader
    // that is verifiably mid-sweep (ledger-based overlap, no sleeps).
    let stop = Arc::new(AtomicBool::new(false));
    let (rd_tx, rd_rx) = std::sync::mpsc::channel();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let e_r = e.clone();
    let stop_r = stop.clone();
    std::thread::spawn(move || {
        let mut reads = 0usize;
        loop {
            let r = e_r.search(&q, 10).expect("reader search must answer");
            assert!(r.hits.len() <= 10 && r.hits.iter().all(|h| h.id < 400));
            reads += 1;
            if reads == 1 {
                let _ = started_tx.send(());
            }
            if stop_r.load(Ordering::Acquire) {
                break;
            }
        }
        let _ = rd_tx.send(reads);
    });
    started_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the reader must be mid-sweep before the writer launches");

    // The writer lands an HONEST with-ids batch (fresh ids 400, 401) on the
    // SAME shared engine while the reader is mid-sweep.
    let (add_tx, add_rx) = std::sync::mpsc::channel();
    let e_w = e.clone();
    let two = synthetic(2, dim, 2, 2885);
    std::thread::spawn(move || {
        let r = e_w.add_vectors_with_ids(&two, &[400, 401], dim);
        let _ = add_tx.send(r);
    });
    let added = add_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("REGRESSION (F-CL-3): the successful with-ids add hung the shared engine");
    added.expect("the honest with-ids batch must succeed");
    stop.store(true, Ordering::Release);
    let reads = rd_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("REGRESSION (F-CL-3): a concurrent reader wedged behind the with-ids add");
    assert!(
        reads > 0,
        "the reader must complete searches during the add"
    );
    assert_eq!(
        e.shadow_len(),
        2,
        "both explicit-id rows landed in the shadow"
    );
}
