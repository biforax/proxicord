//! Checklist item 284 — Unknown Distance Metric Name/Enum.
//!
//! ADAPTATION: proxicord is a single-metric engine (squared L2) — there is
//! no metric enum to misspell. The engine's equivalent "unknown enum name"
//! surface is the retrieval-mode name (`L2_MODE`): `RetrievalMode::parse`
//! must refuse unknown names with a DESCRIPTIVE error, and the engine
//! constructor's documented lenient fallback must apply Production (never
//! panic a host process) — pinned through the real parse + the real
//! process-mode application under the global-state lock.

use crate::common::{global_lock, small_config};
use proxicord::api::ProxicordEngine;
use proxicord::pipeline::policies::{apply_process_mode, RetrievalMode};

#[test]
fn item_284_unknown_mode_name_refusal() {
    // The strict validator: unknown names are REFUSED BY NAME.
    for bad in ["manhattan_typo", "euclidean999", "cosine"] {
        let err = RetrievalMode::parse(bad).expect_err("unknown mode name must refuse");
        assert!(
            err.contains("unknown retrieval mode") && err.contains(bad) && err.contains("known:"),
            "descriptive refusal expected for '{bad}', got: {err}"
        );
    }
    // The known names parse (aliases included).
    assert_eq!(
        RetrievalMode::parse("production").unwrap(),
        RetrievalMode::Production
    );
    assert_eq!(
        RetrievalMode::parse("high-recall").unwrap(),
        RetrievalMode::HighRecall
    );
    assert_eq!(RetrievalMode::parse("").unwrap(), RetrievalMode::Production);

    // The engine-constructor contract (RA-001): a bad env value must NOT
    // panic a host process — lenient fallback to Production, warning printed.
    let _env = global_lock();
    std::env::set_var("L2_MODE", "manhattan_typo");
    let mut cfg = small_config(64, 16);
    let mode = apply_process_mode(&mut cfg);
    std::env::remove_var("L2_MODE");
    assert_eq!(
        mode,
        RetrievalMode::Production,
        "an unknown L2_MODE must fall back to Production, never panic"
    );

    // And the engine itself constructs + serves under the whole story.
    let mut e = ProxicordEngine::new(small_config(64, 16));
    crate::common::engine_build_locked(&mut e, crate::common::synthetic(64, 16, 8, 284), 16);
    let r = e.search(&vec![0.5f32; 16], 3).expect("search");
    assert!(r.hits.len() <= 3);
}
