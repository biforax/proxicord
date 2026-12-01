//! Checklist item 122 — Return Metadata Flag (include_payload = true).
//!
//! "Verify metadata/payloads align with the exact returned IDs."
//!
//! N/A with an executable absence pin: proxicord stores VECTORS ONLY —
/// there is no payload/metadata/attribute surface anywhere (no flag, no
/// store, no config section). The pin is structural so the N/A stays
/// honest: (a) the serialized L2Config (the engine's entire configuration
/// surface) contains no payload/metadata/attribute key anywhere; (b) the
/// capability list names no metadata surface; (c) the search result type
/// carries only (id, distance) pairs — a Candidate has no payload field.
/// Status: N/A (no metadata surface exists to align).

use crate::cx34::*;
use proxicord::engine_interface::BmpEngine;

fn collect_keys(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            for (k, sub) in map {
                out.push(k.clone());
                collect_keys(sub, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_keys(item, out);
            }
        }
        _ => {}
    }
}

#[test]
fn item_122_no_metadata_surface_exists() {
    // (a) The whole configuration surface is payload-free.
    let value = serde_json::to_value(L2Config::default()).expect("config serializes");
    let mut keys = Vec::new();
    collect_keys(&value, &mut keys);
    for k in &keys {
        let l = k.to_lowercase();
        for bad in ["payload", "metadata", "attribute", "filter"] {
            assert!(
                !l.contains(bad),
                "config key '{k}' names the '{bad}' surface — this N/A row must be revisited"
            );
        }
    }

    // (b) The capability list names no metadata surface.
    let e = ProxicordEngine::new(engine_cfg(64, 16));
    for cap in e.capabilities() {
        let l = cap.to_lowercase();
        for bad in ["payload", "metadata", "attribute"] {
            assert!(
                !l.contains(bad),
                "capability '{cap}' names the '{bad}' surface — revisit this N/A row"
            );
        }
    }

    // (c) The result type is (id, distance) only: constructing a Candidate
    // requires exactly those two fields — a payload field would not compile.
    let candidate = proxicord::core::types::Candidate {
        id: 7,
        distance: 0.5,
    };
    assert_eq!(candidate.id, 7);
    assert_eq!(candidate.distance, 0.5);
}
