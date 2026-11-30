//! Checklist item 128 — 0.01% Selectivity Filter (Needle in Haystack).
//!
//! N/A — proxicord has no metadata-filter surface (the hybrid lane was
//! measured DEAD and removed): there is no filter to set to 0.01%
//! selectivity, no pre-filtered candidate set to score. This file keeps the
//! numbering alive with the EXECUTABLE absence pin, not a fake pass.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_128_no_filter_surface_for_selectivity() {
    assert_no_metadata_surface(128);
}
