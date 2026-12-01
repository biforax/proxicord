//! Checklist item 136 — Numeric Range Filter (<, <=, >, >=) boundary equality.
//!
//! N/A — no metadata-filter surface: no attribute ranges exist (L2 distance
//! thresholds are a different feature and are not exposed as filters).
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_136_no_numeric_range_filter_surface() {
    assert_no_metadata_surface(136);
}
