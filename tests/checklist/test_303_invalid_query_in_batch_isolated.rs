//! Checklist item 303 — Graceful Degradation on Invalid Query in Batch.
//!
//! RECENTLY CLOSED (NonFiniteQuery per-item refusal): a BMP batch of 32
//! searches where query #17 (index 16) contains NaN must reject THAT item
//! by name while queries #1-16 and #18-32 succeed untouched — execute_batch
//! is sequential dispatch with per-item EngineResponse::error isolation.

use crate::common::{build_engine_locked, synthetic};
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};

#[test]
fn item_303_invalid_query_in_batch_isolated() {
    let dim = 16;
    let corpus = synthetic(400, dim, 50, 303);
    let e = build_engine_locked(400, dim, 303);

    let requests: Vec<EngineRequest> = (0..32)
        .map(|i| {
            if i == 16 {
                let mut payload = vec!["1.0".to_string(); dim];
                payload[7] = "NaN".to_string();
                EngineRequest::with_payload(OP_SEARCH, payload.join(","))
            } else {
                let row = &corpus[(i * 11 % 400) * dim..((i * 11 % 400) + 1) * dim];
                EngineRequest::with_payload(
                    OP_SEARCH,
                    row.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                )
            }
        })
        .collect();

    let batch = futures::executor::block_on(e.execute_batch(&requests));
    assert_eq!(batch.len(), 32, "one response per request, order preserved");

    // The poisoned item: refused BY NAME.
    assert!(!batch[16].success, "item #17 must refuse: {:?}", batch[16]);
    assert_eq!(batch[16].status, "error");
    assert!(
        batch[16].message.contains("non-finite"),
        "the NonFiniteQuery vocabulary must surface: {}",
        batch[16].message
    );

    // Every other item succeeded with real hits — untouched by the failure.
    for (i, resp) in batch.iter().enumerate() {
        if i == 16 {
            continue;
        }
        assert!(
            resp.success,
            "item #{i} was collateral damage: {:?}",
            resp.message
        );
        assert!(
            resp.payload.contains(':'),
            "item #{i} must carry id:distance hits, got: {}",
            resp.payload
        );
    }
}
