//! Checklist item 238 — GIL Contention Test.
//!
//! N/A — there is no Python binding (the engine is a Rust rlib + C ABI;
//! no GIL exists anywhere in the stack). Executable absence pin: neither
//! capabilities nor the serialized config may name a python/gil/binding
//! surface. The multi-threaded query story the GIL question hunts — 16
//! threads querying concurrently without serialization — is pinned for
//! real under item 151 (read-only saturation sweep).

use crate::cx689::assert_config_free_of;

#[test]
fn item_238_gil_absent() {
    assert_config_free_of(238, &["gil", "python", "pybind"]);
}
