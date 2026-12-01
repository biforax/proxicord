//! Checklist item 132 — Single-ID Blacklist Filter.
//!
//! N/A — no metadata-filter surface: no id != X filter. (The nearest real
//! surface — hard-purge tombstones that ban ids from every result — is
//! pinned under item 188, not here.) Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_132_no_blacklist_filter_surface() {
    assert_no_metadata_surface(132);
}
