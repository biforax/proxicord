//! Checklist item 282 — Negative Config Parameters (M = -5, D = -128,
//! efSearch = -1).
//!
//! ADAPTATION: all size knobs are unsigned (`usize`) — negative values are
//! UNREPRESENTABLE in the Rust type system, so the real negative-input
//! surface is the SERIALIZATION boundary: a config JSON (or env override)
//! carrying negative numbers must be refused by the deserializer / override
//! parser, never silently wrapped.

use crate::common::{build_engine_locked, small_config};
use proxicord::engines::config::L2Config;

#[test]
fn item_282_negative_config_refusals() {
    let dim = 16;
    let base = serde_json::to_string(&small_config(400, dim)).expect("serialize");

    // Negative nlist (the M-analog) in config JSON: refused by the
    // deserializer (usize cannot hold -5).
    let patched = base.replace(
        &format!("\"nlist\":{}", small_config(400, dim).index.nlist),
        "\"nlist\":-5",
    );
    let parsed: Result<L2Config, _> = serde_json::from_str(&patched);
    let err = parsed.expect_err("negative nlist must refuse deserialization");
    assert!(
        err.to_string().contains("invalid value") || err.to_string().contains("invalid type"),
        "serde must reject the negative value, got: {err}"
    );

    // Negative subdim and negative balanced_nprobe (the efSearch-analog):
    // same refusal family.
    for (field, value) in [("subdim", -1i64), ("balanced_nprobe", -1)] {
        let mut cfg = small_config(400, dim);
        let json = serde_json::to_value(&cfg).expect("to value");
        let patched = patch_field(&json, field, value);
        let parsed: Result<L2Config, _> = serde_json::from_str(&patched);
        let err = parsed
            .map(|_| ())
            .expect_err(&format!("negative {field} must refuse deserialization"));
        assert!(
            err.to_string().contains("invalid value") || err.to_string().contains("invalid type"),
            "got: {err}"
        );
        let _ = &mut cfg;
    }

    // The engine still builds and searches with an honest config after all
    // the refusals (no poisoned state).
    let e = build_engine_locked(400, dim, 282);
    let r = e
        .search(&vec![0.25f32; dim], 5)
        .expect("search after refusals");
    assert!(!r.hits.is_empty());
}

/// Replace a nested config field with a JSON number.
fn patch_field(value: &serde_json::Value, field: &str, new: i64) -> String {
    let mut text = serde_json::to_string(value).expect("reserialize");
    // The serialized field text `"field":<n>` — replace the numeric part.
    let start = format!("\"{field}\":");
    if let Some(pos) = text.find(&start) {
        let after = &text[pos + start.len()..];
        let end = after
            .find(|c: char| !(c.is_ascii_digit() || c == '-' || c == '.'))
            .unwrap_or(after.len());
        text.replace_range(pos + start.len()..pos + start.len() + end, &new.to_string());
    } else {
        panic!("field {field} not found in serialized config");
    }
    text
}
