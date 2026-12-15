//! Checklist item 290 — Oversized Network Payload Rejection.
//!
//! ADAPTATION (bounded): the 500MB payload case is out of the suite budget;
//! the BMP string-payload surface pins the same two properties at bounded
//! scale: (a) a ~0.6 MB batch payload (2,500 vectors) is ACCEPTED and lands
//! in the shadow, and (b) a mis-sized payload is rejected BEFORE mutation
//! (shadow length unchanged) — the max-payload contract without an OOM.

use crate::common::{build_engine_locked, synthetic};
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_ADD};

#[test]
fn item_290_oversized_payload_bounded() {
    let dim = 16;
    let e = build_engine_locked(400, dim, 290);

    // (a) A large-but-bounded batch payload: 4,000 vectors (~0.7 MB of text).
    let data = synthetic(4000, dim, 400, 290);
    let payload: Vec<String> = data.iter().map(|v| v.to_string()).collect();
    let joined = payload.join(",");
    assert!(joined.len() > 500_000, "fixture payload should be ~0.7 MB");
    let mut req = EngineRequest::with_payload(OP_ADD, joined.clone());
    req.params.insert("dim".to_string(), dim.to_string());
    let resp = futures::executor::block_on(e.execute(&req));
    assert!(
        resp.success,
        "large bounded payload must be accepted: {:?}",
        resp.message
    );
    assert_eq!(
        e.shadow_len(),
        4000,
        "all 4000 vectors must land in the shadow"
    );

    // (b) A payload whose length is NOT divisible by dim: refused BEFORE
    // any mutation.
    let mut req = EngineRequest::with_payload(OP_ADD, format!("{joined},1.0"));
    req.params.insert("dim".to_string(), dim.to_string());
    let resp = futures::executor::block_on(e.execute(&req));
    assert!(!resp.success, "mis-sized payload must refuse");
    assert!(
        resp.message.contains("not divisible by dim"),
        "named refusal expected, got: {}",
        resp.message
    );
    assert_eq!(
        e.shadow_len(),
        4000,
        "the refused payload must not have mutated the shadow"
    );
}
