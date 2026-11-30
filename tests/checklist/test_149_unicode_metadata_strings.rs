//! Checklist item 149 — Unicode / Emoji / Null-Byte Strings in Metadata.
//!
//! N/A — no metadata-filter surface: metadata strings cannot be stored, so
//! UTF-8 multibyte and embedded-NUL handling has no filter surface to test.
//! (The real Unicode-path handling the engine DOES have is pinned under
//! items 207/208 in Category 7.) Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_149_no_unicode_metadata_surface() {
    assert_no_metadata_surface(149);
}
