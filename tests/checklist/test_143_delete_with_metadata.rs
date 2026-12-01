//! Checklist item 143 — Delete Vector With Metadata (never resurface via
//! metadata scans).
//!
//! N/A — no metadata-filter surface: there are no metadata scans. The real
//! delete contract (hard-purged ids never resurface in ANY search lane) is
//! pinned under items 188/127. Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_143_no_metadata_delete_surface() {
    assert_no_metadata_surface(143);
}
