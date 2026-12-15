//! Checklist item 297 — Read-Only Mode Enforcement.
//!
//! ADAPTATION: proxicord's read-only surface is the type-state
//! `Index<Verified>` — the ONLY queryable state, reached through the
//! 12-check verified load; it has NO build/mutate methods at all (the
//! trybuild compile-fail gate tests/compile_fail.rs proves the mutation
//! entry points do not compile for non-Verified... rather: query exists
//! only on Verified). Runtime pins here: the verified index serves queries
//! at the certified point, the loaded artifact's build_ms is the stored
//! ZERO (sealed evidence — no re-measure leakage), and a second load of the
//! same artifact reproduces the same verdict.

use crate::common::{calibrated_fixture, corpus_lcg};

#[test]
fn item_297_verified_readonly_state() {
    let dir = tempfile::tempdir().expect("tmp");
    let index_path = calibrated_fixture(dir.path(), "item297");

    // The full 12-check load: the ONLY way to a queryable index.
    let (verified, _header, outcome) = proxicord::load::load_verified(&index_path, 0.0, 20_000)
        .expect("the verified load path must pass");
    assert_eq!(
        outcome.passed.len(),
        12,
        "all 12 checks: {:?}",
        outcome.passed
    );
    assert_eq!(
        verified.state(),
        "Verified",
        "the queryable state is Verified only"
    );
    assert_eq!(verified.n(), 4000);

    // Queries work, at bounded k.
    let data = corpus_lcg(4000, 16, 99);
    let q = &data[0..16];
    let hits = verified.query(q, 10).expect("query on Verified");
    assert_eq!(hits.len(), 10);

    // The sealed evidence: the loaded artifact's index carries the stored
    // ZERO build_ms (no wall-clock in hashed evidence).
    let bytes = std::fs::read(&index_path).expect("read artifact");
    let loaded = proxicord::engines::index::IvfIndex::from_bytes(&bytes).expect("parse");
    assert_eq!(
        loaded.build_ms(),
        0.0,
        "loaded indexes report the stored zero build_ms"
    );

    // The mutation surface genuinely does not exist on the state machine:
    // Verified exposes query/query_with_stats/query_batch only (compile-
    // time enforced — see tests/compile_fail.rs). A second load reproduces
    // the same verdict (deterministic, read-only).
    let (again, _h2, outcome2) =
        proxicord::load::load_verified(&index_path, 0.0, 20_000).expect("second verified load");
    assert_eq!(outcome2.passed.len(), 12);
    assert_eq!(again.state(), "Verified");
}
