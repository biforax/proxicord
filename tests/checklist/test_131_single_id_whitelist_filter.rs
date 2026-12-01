//! Checklist item 131 — Single-ID Whitelist Filter.
//!
//! N/A — no metadata-filter surface: there is no id == X filter to compile;
//! nearest-neighbor ids are produced by the scan itself. Executable absence
//! pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_131_no_whitelist_filter_surface() {
    assert_no_metadata_surface(131);
}
