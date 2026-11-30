//! Checklist item 162 — NUMA Cross-Socket Latency.
//!
//! N/A — (a) the checklist is conditional ("if multi-socket") and thread
//! pinning is not expressible from the test (no thread-affinity API is
//! used anywhere in the house suites on this Windows host); (b) proxicord
//! exposes NO NUMA/affinity/pinning surface to pin readers or place the
//! index — the runtime auto-tunes on detected CPU tier only. Executable
//! absence pin: neither capabilities nor the serialized config may name a
//! numa/affinity/queue-spin surface.

use crate::cx689::assert_config_free_of;

#[test]
fn item_162_numa_surface_absent() {
    assert_config_free_of(162, &["numa", "affinity", "pinning"]);
}
