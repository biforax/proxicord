//! Checklist item 201 — Truncated Tail Record in WAL.
//!
//! N/A — no WAL exists (see item 200): there is no tail-record framing to
//! tear, and no replay loop to discard it. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_201_no_wal_tail_surface() {
    assert_config_free_of(201, &["wal", "write_ahead", "journal"]);
}
