//! Checklist item 203 — Empty WAL File Replay.
//!
//! N/A — no WAL exists (see item 200): an engine never starts with a WAL
//! file, empty or otherwise. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_203_no_empty_wal_surface() {
    assert_config_free_of(203, &["wal", "write_ahead", "journal"]);
}
