//! Checklist item 138 — String Exact Match & Case Sensitivity in metadata.
//!
//! N/A — no metadata-filter surface: no string attributes, no case rules.
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_138_no_string_filter_surface() {
    assert_no_metadata_surface(138);
}
