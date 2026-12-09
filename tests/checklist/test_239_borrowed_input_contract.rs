//! Checklist item 239 — Zero-Copy Input Verification.
//!
//! ADAPTED (compile-level + behavioral pin): safe Rust cannot count
//! memcpys without instrumentation, but the API CONTRACT is checkable:
//! (a) the search surface takes the query by BORROW (`&[f32]` — pinned at
//! compile time by assigning the function pointer to the borrow-typed
//| signature); (b) the single deliberate copy happens once at the API
//! boundary (`Query::new` materializes the Vec) — pinned behaviorally: the
//! SAME borrowed slice re-searched repeatedly yields bit-identical answers
//! (no hidden mutation), and a subslice window of a larger buffer (no new
//! allocation by the caller) searches identically to the standalone copy.

use crate::cx689::*;

#[test]
fn item_239_borrowed_input_contract() {
    // (a) Compile-level pin: the API takes the query by shared borrow.
    let _borrow_sig: fn(
        &ProxicordEngine,
        &[f32],
        usize,
    ) -> Result<proxicord::core::types::SearchResult, String> = ProxicordEngine::search;

    let dim = 16;
    let n = 900;
    let engine = engine_cpu(n, dim, 239);
    let cv = corpus(n, dim, 239);

    // (b) The same borrowed slice, searched repeatedly: bit-identical.
    let q = row(&cv, dim, 239 % n).to_vec();
    let first = engine.search(&q, 10).expect("first");
    for _ in 0..5 {
        let again = engine.search(&q, 10).expect("repeat");
        assert_eq!(
            first.hits, again.hits,
            "the borrowed input must not be mutated"
        );
    }

    // A window into a LARGER buffer (no per-call materialization by the
    // caller): the window's answers equal the standalone copy's answers.
    let mut big = vec![7.77f32; dim * 3];
    big[dim..dim * 2].copy_from_slice(&q);
    let window = &big[dim..dim * 2];
    let via_window = engine.search(window, 10).expect("window");
    assert_eq!(
        first.hits, via_window.hits,
        "windowed borrow must search identically"
    );
}
