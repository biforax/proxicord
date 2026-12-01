//! Checklist item 141 — Missing Field / Null Metadata Handling.
//!
//! N/A — no metadata-filter surface: records carry no fields that could be
//! missing, and there is no null-handling rule to verify. Executable
//! absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_141_no_missing_field_surface() {
    assert_no_metadata_surface(141);
}
