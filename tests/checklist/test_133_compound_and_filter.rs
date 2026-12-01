//! Checklist item 133 — Compound AND Filter (5 restrictive conditions).
//!
//! N/A — no filter compiler exists: no conditions, no AND. Executable
//! absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_133_no_compound_and_filter_surface() {
    assert_no_metadata_surface(133);
}
