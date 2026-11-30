//! Checklist item 145 — Low-Cardinality Metadata (boolean 50/50 split).
//!
//! N/A — no metadata-filter surface: no boolean attribute split exists.
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_145_no_boolean_split_surface() {
    assert_no_metadata_surface(145);
}
