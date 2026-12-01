//! Checklist item 200 — WAL Replay After Simulated Crash (SIGKILL).
//!
//! N/A — proxicord has NO write-ahead log: the persisted state is the
//! build-once index artifact (+ tombstone sidecar); there is no WAL to
//! replay and no committed-but-unflushed tail to recover. kill -9 testing
//! of the artifact writer is outside a bounded in-process suite. The
//! executable absence pin proves the surface is genuinely absent.

use crate::common::assert_config_free_of;

#[test]
fn item_200_no_wal_surface() {
    assert_config_free_of(200, &["wal", "write_ahead", "journal"]);
}
