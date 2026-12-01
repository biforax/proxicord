//! Checklist item 129 — 1% Selectivity Filter (pre- vs post-filter crossover).
//!
//! N/A — no metadata-filter surface exists: there is no selectivity knob and
//! no pre-/post-filtering crossover point to locate. Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_129_no_filter_crossover_surface() {
    assert_no_metadata_surface(129);
}
