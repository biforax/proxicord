//! Checklist item 157 — Concurrent Compaction + Active Queries.
//!
//! N/A — proxicord has NO compaction/vacuum pass to trigger (the
//! build-once artifact model has no tombstone-rewriting background job;
//! hard purges are query-time tombstone filters, pinned under items
//! 154/188). Executable absence pin: neither the capabilities list nor the
//! serialized config may name a compaction surface — if one appears, this
//! N/A row must be revisited (the compaction-vs-queries story would then be
//! item 157's real territory, and 214's).

use crate::cx689::assert_config_free_of;

#[test]
fn item_157_compaction_absent() {
    assert_config_free_of(157, &["compact", "vacuum"]);
}
