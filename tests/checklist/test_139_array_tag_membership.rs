//! Checklist item 139 — Array / Tag Membership (IN [...]).
//!
//! N/A — no metadata-filter surface: no tag lists, no IN operator.
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_139_no_tag_membership_surface() {
    assert_no_metadata_surface(139);
}
