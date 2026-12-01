//! Checklist item 214 — Snapshot Isolation During Compaction.
//!
//! N/A — proxicord is build-once: there is no compaction/vacuum pass to
//! race a snapshot against (tombstones are a query-time filter, not a
//! compacting rewrite). The honest adjacent behavior — save during ACTIVE
//! WRITES — is Category 6 item 159's territory. Executable absence pin.

use crate::common::assert_config_free_of;

#[test]
fn item_214_no_compaction_surface() {
    assert_config_free_of(214, &["compact", "vacuum", "gc"]);
}
