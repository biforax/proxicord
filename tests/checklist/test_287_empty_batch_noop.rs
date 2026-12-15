//! Checklist item 287 — Empty Batch Insert (count = 0).
//!
//! insert_batch([], []) analogs: an empty shadow add is a clean no-op, an
//! empty BMP batch returns an empty response list, and an empty BMP payload
//! for OP_ADD is refused as an empty vector (never a fabricated add).

use crate::common::build_engine_locked;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_ADD, OP_SEARCH};
use std::collections::HashMap;

#[test]
fn item_287_empty_batch_noop() {
    let dim = 16;
    let e = build_engine_locked(400, dim, 287);

    // Empty flat batch: a clean no-op.
    e.add_vectors(&[], dim).expect("empty add is a no-op");
    assert_eq!(e.shadow_len(), 0, "empty add must not mutate the shadow");

    // Empty BMP request batch: an empty response list.
    let empty = futures::executor::block_on(e.execute_batch(&[]));
    assert!(empty.is_empty(), "empty batch must yield empty responses");

    // Empty OP_ADD payload (dim param present): refused as an empty vector.
    let mut req = EngineRequest::with_payload(OP_ADD, "");
    req.params.insert("dim".to_string(), dim.to_string());
    let resp = futures::executor::block_on(e.execute(&req));
    assert!(!resp.success, "empty OP_ADD payload must refuse: {resp:?}");
    assert!(
        resp.message.contains("empty query vector"),
        "got: {}",
        resp.message
    );
    assert_eq!(e.shadow_len(), 0, "refused add must not mutate the shadow");

    // And a REAL single-request batch still works (order preserved).
    let _q = vec![0.5f32; dim];
    let mut req = EngineRequest::with_payload(
        OP_SEARCH,
        "0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5",
    );
    req.params = HashMap::new();
    let out = futures::executor::block_on(e.execute_batch(std::slice::from_ref(&req)));
    assert_eq!(out.len(), 1);
    assert!(out[0].success, "{:?}", out[0]);
}
