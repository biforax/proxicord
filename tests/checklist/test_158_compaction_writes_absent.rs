//! Checklist item 158 — Concurrent Compaction + Active Writes.
//!
//! N/A — no compaction/vacuum pass exists to race against writers (same
//! absence as item 157; the real write-path-vs-readers story is pinned
//! under 152/153). Executable absence pin, kept separate so each numbered
//! row stays alive on its own.

use crate::cx689::assert_config_free_of;

#[test]
fn item_158_compaction_writes_absent() {
    assert_config_free_of(158, &["compact", "vacuum"]);
}
