//! Checklist item 245 — Signal Handling (SIGINT, SIGTERM).
//!
//! N/A (Windows console: no SIGTERM semantics; delivering CTRL_C to this
//! process from inside a test could kill the whole cargo run — out of
//| bounds). ADAPTED to the engine's REAL signal-adjacent surface: the
//! console ctrl handler + cooperative `CancellationToken` (events/cancel.rs,
//| SetConsoleCtrlHandler). Executable pin: a cancellation request landing
//! MID-BATCH (between shadow-add batches) is observed at the next BUILD
//| safe point with the named Cancelled error; the batch state stays
//| consistent (adds are atomic under the write guard — no half-batch), and
//| the token restore lets everything complete (the mid-batch graceful
//| shutdown contract). Absence pin: no signal/term config surface.

use crate::cx689::*;
use proxicord::events::cancel::CancellationToken;
use proxicord::events::{check_cancel, set_cancellation_token};

#[test]
fn item_245_signals_absent_cancel_surface_pinned() {
    // Absence: no signal-handling config surface (the console handler is
    // process-level runtime wiring, not config).
    assert_config_free_of(245, &["sigterm", "sigint", "signal handler"]);

    let dim = 16;
    let n = 900;
    let mut engine = ProxicordEngine::new(small_config(n, dim));
    engine.build(corpus(n, dim, 245), dim).expect("build");
    let adds = synthetic(40, dim, 4, 2451);

    // Mid-batch: half the batches land, then a cancel is requested.
    let _guard = build_lock(); // the token is process-global
    assert!(!check_cancel());
    for b in 0..3 {
        let off = b * 8 * dim;
        engine
            .add_vectors(&adds[off..off + 8 * dim], dim)
            .expect("batch add");
        engine.merge_shadow().expect("batch merge");
    }
    let n_mid = engine.index_info().unwrap().n;
    let token = CancellationToken::new();
    token.request();
    let _tok_guard = set_cancellation_token(token);
    assert!(check_cancel());

    // A BUILD under the token refuses at the next safe point — the
    // "SIGTERM mid-operation" graceful-stop analog.
    let err = engine
        .build(corpus(n, dim, 2452), dim)
        .expect_err("build under a requested token must refuse");
    assert!(err.contains("cancel"), "named cancel expected, got: {err}");

    // The landed batches are intact (no half-batch corruption).
    assert_eq!(engine.index_info().unwrap().n, n_mid);
    let r = engine
        .search(&vec![0.5f32; dim], 5)
        .expect("search after cancel");
    assert!(!r.hits.is_empty());

    // Token restored: the remaining batches land and a fresh build works.
    drop(_tok_guard);
    assert!(!check_cancel());
    for b in 3..5 {
        let off = b * 8 * dim;
        engine
            .add_vectors(&adds[off..off + 8 * dim], dim)
            .expect("post-restore add");
    }
    engine.merge_shadow().expect("post-restore merge");
    assert_eq!(engine.index_info().unwrap().n, n_mid + 16);
}
