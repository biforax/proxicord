//! Checklist item 213 — Fsync Durability Toggle Comparison.
//!
//! N/A — there is no fsync knob (and no WAL to fsync): the persisted state
//| is the build-once artifact written atomically via tmp-then-rename, and
//! StorageConfig carries no durability toggle. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_213_no_fsync_toggle_surface() {
    assert_config_free_of(213, &["fsync", "wal", "durability"]);
}
