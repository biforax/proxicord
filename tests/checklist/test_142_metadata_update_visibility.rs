//! Checklist item 142 — Update Metadata Without Changing Vector.
//!
//! N/A — no metadata-filter surface: attributes cannot be attached, so they
//! cannot be updated in place. (Vector-position updates do not exist either:
//! the write path is shadow-add + merge, pinned in the engine's own tests.)
//! Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_142_no_metadata_update_surface() {
    assert_no_metadata_surface(142);
}
