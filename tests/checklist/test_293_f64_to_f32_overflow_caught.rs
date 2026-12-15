//! Checklist item 293 — Double (float64) to Float (float32) Downcast
//! Overflow.
//!
//! "1e100 as f32" overflows to Inf — the engine's non-finite validator must
//! catch the overflowed value at EVERY entry that accepts decimal strings
//! (the BMP payload parser: "1e100".parse::<f32>() == Ok(inf)) and at the
//! insert gate (validate_vector_batch refuses a non-finite batch).

use crate::common::{build_engine_locked, synthetic};
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_ADD, OP_SEARCH};

#[test]
fn item_293_f64_to_f32_overflow_caught() {
    // The downcast behavior itself: Rust parses overflow to Inf, never errors.
    let overflowed: f32 = "1e100".parse().expect("decimal parse");
    assert!(
        overflowed.is_infinite() && overflowed > 0.0,
        "1e100 as f32 must overflow to +Inf"
    );

    let dim = 16;
    let e = build_engine_locked(400, dim, 293);

    // Query entry: the overflowed value is refused by name.
    let mut q = vec![0.5f32; dim];
    q[0] = "1e100".parse::<f64>().expect("f64 parse") as f32; // the f64->f32 downcast
    assert!(q[0].is_infinite());
    let err = e.search(&q, 5).expect_err("overflowed query must refuse");
    assert!(err.contains("non-finite"), "got: {err}");

    // BMP query entry: the decimal string is refused by name.
    let mut payload = vec!["1e100".to_string()];
    payload.extend((1..dim).map(|_| "0.5".to_string()));
    let resp = futures::executor::block_on(
        e.execute(&EngineRequest::with_payload(OP_SEARCH, payload.join(","))),
    );
    assert!(!resp.success, "overflowed BMP query must refuse");
    assert!(resp.message.contains("non-finite"), "got: {}", resp.message);

    // Insert entry: an overflowed batch is refused by name.
    let data = synthetic(400, dim, 50, 293);
    let mut poisoned = data.clone();
    poisoned[7 * dim] = "1e100".parse::<f64>().unwrap() as f32;
    let err = e
        .add_vectors(&poisoned, dim)
        .expect_err("overflowed insert batch must refuse");
    assert!(
        err.contains("non-finite"),
        "the insert gate must name the refusal, got: {err}"
    );
    assert_eq!(
        e.shadow_len(),
        0,
        "the refused batch must not mutate the shadow"
    );

    // BMP insert entry: refused before any shadow mutation.
    let mut req = EngineRequest::with_payload(OP_ADD, "1e100,0.5");
    req.params.insert("dim".to_string(), "1".to_string());
    let resp = futures::executor::block_on(e.execute(&req));
    assert!(!resp.success, "overflowed OP_ADD must refuse");
    assert_eq!(e.shadow_len(), 0, "still no shadow mutation");
}
