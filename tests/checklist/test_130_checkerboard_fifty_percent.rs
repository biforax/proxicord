//! Checklist item 130 — 50% Selectivity Filter (Checkerboard).
//!
//! N/A — no metadata-filter surface: filtered-out nodes / graph routing
//! across a filtered partition do not exist (the engine is pure vector-only
//! IVF-PQ). Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_130_no_checkerboard_filter_surface() {
    assert_no_metadata_surface(130);
}
