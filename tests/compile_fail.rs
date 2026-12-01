//! P1 compile-fail gate: the type-state law, enforced by rustc.
//!
//! Each fixture in `tests/compile_fail/` must FAIL to compile — a query
//! through any state other than [`Index<Verified>`] is a compile error, not
//! a runtime risk. Run as part of `cargo test` (and the local gate script):
//! a regression that re-adds `query()` to an earlier state fails here
//! before it can ship.

#[test]
fn ci_type_state_law() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/compile_fail/*.rs");
}
