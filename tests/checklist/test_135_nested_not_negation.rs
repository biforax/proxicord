//! Checklist item 135 — Nested NOT / Negation Filter.
//!
//! N/A — no filter compiler exists: no NOT, no De Morgan surface to verify.
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_135_no_negation_filter_surface() {
    assert_no_metadata_surface(135);
}
