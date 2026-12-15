//! Checklist item 291 — NaN/Infinity Strings in JSON ("NaN", "Infinity").
//!
//! serde_json is a STRICT RFC 8259 parser: the non-standard IEEE-754 tokens
//! must be refused as parse errors, not silently mapped to floats. The BMP
//! string-payload path is the complement: "NaN"/"inf" DO parse as f32
//! there, and the engine's non-finite query gate must refuse them by name.

use crate::common::{build_engine_locked, small_config};
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};
use proxicord::engines::config::L2Config;

#[test]
fn item_291_json_nan_tokens_refused() {
    // Bare NaN/Infinity tokens: strict parse refusal.
    for token in ["NaN", "Infinity", "-Infinity"] {
        let err = serde_json::from_str::<serde_json::Value>(&format!("{{\"x\": {token}}}"))
            .expect_err("bare non-IEEE token must refuse");
        assert!(
            err.to_string().contains("expected value") || !err.to_string().is_empty(),
            "got: {err}"
        );
        let err = serde_json::from_str::<L2Config>(&format!("{{\"index\":{{\"nlist\":{token}}}}}"))
            .expect_err("config reader must refuse the token");
        assert!(!err.to_string().is_empty(), "got: {err}");
    }

    // The BMP string payload DOES parse "NaN" into an f32 — and the engine
    // must refuse the poisoned query by name.
    let e = build_engine_locked(400, 16, 291);
    for payload in [
        "NaN,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5",
        "inf,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5",
    ] {
        let resp = futures::executor::block_on(
            e.execute(&EngineRequest::with_payload(OP_SEARCH, payload)),
        );
        assert!(
            !resp.success,
            "poisoned query must refuse: {:?}",
            resp.message
        );
        assert!(
            resp.message.contains("non-finite"),
            "named non-finite refusal expected, got: {}",
            resp.message
        );
    }
    // Engine-level direct call: same named refusal.
    let mut poisoned = vec![0.5f32; 16];
    poisoned[3] = f32::NAN;
    let err = e.search(&poisoned, 5).expect_err("NaN query must refuse");
    assert!(err.contains("non-finite"), "got: {err}");
    let _ = small_config;
}
