//! Checklist item 137 — Floating-Point Filter Edge Cases (NaN, -0.0, Inf
//! metadata values).
//!
//! N/A — no metadata-filter surface: metadata values themselves do not exist.
//! (Non-finite QUERY vectors are refused by name — pinned under items 291/293
//! and 303.) Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_137_no_fp_metadata_filter_surface() {
    assert_no_metadata_surface(137);
}
