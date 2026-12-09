//! Checklist item 309 — Double-Close / Double-Free API Protection.
//!
//! ADAPTATION (honest): Rust ownership makes a double-free/double-close
//! UNREPRESENTABLE — `ProxicordEngine` has no close()/free(); the value is
//! dropped exactly once by the compiler. The engine's real "close"
//! equivalent is dropping the engine and re-loading state; the honest
//! idempotency pins: loading the same artifact twice (double-restore),
//! double OP_DELETE of the same id (honest accounting, no corruption), and
//! a clean drop after all of it.

use crate::common::{build_engine_locked, small_config};
use proxicord::api::ProxicordEngine;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_DELETE, OP_SEARCH};

#[test]
fn item_309_double_close_unrepresentable() {
    let dim = 16;
    let e = build_engine_locked(400, dim, 309);

    // Double-restore: loading the same artifact twice is idempotent.
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx309.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let mut twice = ProxicordEngine::new(small_config(400, dim));
    twice
        .load_index(Some(path.to_str().unwrap()))
        .expect("load 1");
    twice
        .load_index(Some(path.to_str().unwrap()))
        .expect("load 2 (idempotent)");
    assert_eq!(twice.index_info().map(|i| i.n), Some(400));
    let q = vec![0.5f32; dim];
    let r = twice.search(&q, 5).expect("query after double load");
    assert!(!r.hits.is_empty());

    // Double OP_DELETE of the same id: success both times; the HONEST
    // accounting lives in the vector_deletes counter (the BMP payload
    // reports the requested-id count, not the dedup) — the second delete
    // must not move it.
    let d1 =
        futures::executor::block_on(twice.execute(&EngineRequest::with_payload(OP_DELETE, "5")));
    assert!(d1.success, "{:?}", d1.message);
    let after_first = crate::common::read_counter(&twice.metrics(), "vector_deletes");
    assert_eq!(after_first, 1, "got: {}", d1.payload);
    let d2 =
        futures::executor::block_on(twice.execute(&EngineRequest::with_payload(OP_DELETE, "5")));
    assert!(
        d2.success,
        "the second delete must be a clean no-op: {:?}",
        d2.message
    );
    let after_second = crate::common::read_counter(&twice.metrics(), "vector_deletes");
    assert_eq!(
        after_second,
        after_first,
        "re-deleting the same id must be an honest no-op (counter moved by {})",
        after_second - after_first
    );

    // And the search surface stays consistent (id 5 is gone, others live).
    let resp = futures::executor::block_on(twice.execute(&EngineRequest::with_payload(
        OP_SEARCH,
        "0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5",
    )));
    assert!(resp.success, "{:?}", resp.message);
    assert!(
        !resp.payload.split(' ').any(|tok| tok.starts_with("5:")),
        "deleted id 5 resurfaced after the double delete"
    );

    // Rust closes the value exactly once — the compiler is the double-free
    // protection. Drop explicitly here to pin the clean shutdown.
    drop(twice);
    drop(e);
}
