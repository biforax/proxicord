//! Checklist item 140 — Empty IN [] List Filter.
//!
//! N/A — no metadata-filter surface: there is no IN operator whose empty
//! list could return 0 results. (The real 0-result behaviors ARE pinned
//! under item 127.) Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_140_no_empty_in_list_surface() {
    assert_no_metadata_surface(140);
}
