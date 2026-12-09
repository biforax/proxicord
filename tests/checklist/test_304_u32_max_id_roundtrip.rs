//! Checklist item 304 — Large ID Round-Trip Integrity.
//!
//! ADAPTATION: proxicord's public id space is u32 (row-ID space) — the
//! checklist's 2^53+1 JS-precision case is UNREPRESENTABLE (any id above
//! u32::MAX cannot be constructed; the type system is the validator). Pin
//! the top of the REAL id space: id = u32::MAX (4,294,967,295) must
//! round-trip exactly through build_with_ids -> search -> row_f32, and the
//! u32 boundary is enforced structurally (op DELETE parses u32; larger ids
//! are refused by the payload parser).

use crate::common::{small_config, synthetic};
use proxicord::api::ProxicordEngine;
use proxicord::engine_interface::BmpEngine;
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::IvfIndex;

#[test]
fn item_304_u32_max_id_roundtrip() {
    let dim = 8;
    let data = synthetic(3, dim, 2, 304);
    let big_id = u32::MAX;

    let idx = IvfIndex::build_with_ids(
        &data,
        dim,
        &[0, 1, big_id],
        &small_config(3, dim),
        RerankPrecision::F32,
    )
    .expect("u32::MAX id must be accepted");

    // Round-trip: the stored row under the huge id is bit-exact.
    let row = idx.row_f32_for_id(big_id).expect("huge id maps");
    assert_eq!(
        row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        data[2 * dim..3 * dim]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "id u32::MAX must map to its own vector, bit-exact"
    );

    // Search: the huge-id vector is found as its own top-1 with the EXACT id.
    let q = &data[2 * dim..3 * dim];
    let hits = idx.exact_search(q, 3);
    assert_eq!(
        hits[0].0, big_id,
        "u32::MAX must survive the ranking round-trip"
    );

    // Engine-level: the BMP DELETE payload parser enforces the u32 space —
    // a 2^53+1-style oversized id is refused by name (cannot silently
    // truncate).
    let e = ProxicordEngine::new(small_config(64, dim));
    let resp = futures::executor::block_on(e.execute(
        &proxicord::engine_interface::EngineRequest::with_payload(
            proxicord::engine_interface::OP_DELETE,
            "9007199254740993",
        ),
    ));
    assert!(!resp.success, "an id beyond the u32 space must refuse");
    assert!(
        resp.message.contains("bad id") || resp.message.contains("invalid"),
        "named refusal expected, got: {}",
        resp.message
    );
    assert!(
        !resp.message.contains("9007199254740993:"),
        "no truncation artifact"
    );
}
