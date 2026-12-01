//! Checklist item 134 — Compound OR Filter (10 disjoint conditions).
//!
//! N/A — no filter compiler exists: no conditions, no OR. Executable
//! absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_134_no_compound_or_filter_surface() {
    assert_no_metadata_surface(134);
}
