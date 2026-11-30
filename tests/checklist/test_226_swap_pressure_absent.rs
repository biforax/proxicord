//! Checklist item 226 — Swap Pressure Latency Test.
//!
//! N/A (environment-controlled, unsafe on the shared host): forcing partial
//! swap or cold page caches on a shared development machine (committing
//! host memory, allocating multi-GB dead buffers to trigger paging) risks
//! destabilizing OTHER processes — out of bounds for the suite. The engine
//! exposes no swap/pressure surface. Executable absence pin; the cold-page
//! behavior that CAN be pinned hermetically (the mmap cold-vs-warm lane,
//! item 205) is pinned there.

use crate::cx689::assert_config_free_of;

#[test]
fn item_226_swap_pressure_absent() {
    assert_config_free_of(226, &["swap", "mlock", "page-out"]);
}
