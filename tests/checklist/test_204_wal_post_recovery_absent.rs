//! Checklist item 204 — Post-Recovery Search & Insert.
//!
//! N/A — no WAL / crash recovery exists (see item 200). The honest adjacent
//! behavior — search AND shadow-insert keep working from a RELOADED
//! artifact — is pinned for real under item 187. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_204_no_post_recovery_wal_surface() {
    assert_config_free_of(204, &["wal", "write_ahead", "journal"]);
}
