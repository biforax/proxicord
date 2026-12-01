//! Checklist item 202 — Corrupted Checksum in Middle of WAL.
//!
//! N/A — no WAL exists (see item 200): there is no per-record CRC32 to
//! corrupt or flag. (Artifact-level checksum corruption IS pinned for the
//! index file under items 190-193 and the sidecars under 215.) Executable
//! absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_202_no_wal_checksum_surface() {
    assert_config_free_of(202, &["wal", "write_ahead", "journal"]);
}
