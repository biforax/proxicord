//! Checklist item 144 — High-Cardinality Metadata (1M unique strings).
//!
//! N/A — no metadata-filter surface: no attribute store, no filter bitmap,
//! no memory-overhead surface to measure. Executable absence pin.

use crate::common::assert_no_metadata_surface;

#[test]
fn item_144_no_high_cardinality_surface() {
    assert_no_metadata_surface(144);
}
