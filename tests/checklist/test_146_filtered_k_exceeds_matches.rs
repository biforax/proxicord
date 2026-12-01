//! Checklist item 146 — Filtered Search When K > Matching_Count.
//!
//! N/A — no metadata-filter surface: there is no matching-count concept
//! outside the whole index (where the K > N behavior is the engine's own
//! result-truncation contract). Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_146_no_filtered_k_surface() {
    assert_no_metadata_surface(146);
}
