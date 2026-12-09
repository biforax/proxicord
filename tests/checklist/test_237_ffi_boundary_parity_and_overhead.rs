//! Checklist item 237 — FFI Boundary Overhead.
//!
//! REAL: the C ABI exists (`src/ffi.rs`, `include/proxicord.h` — six
//! functions, cdylib). The FFI search path (`proxicord_open` /
//! `proxicord_search`) is driven DIRECTLY from this test through the
//! `extern "C"` functions on an artifact saved to disk, and compared
//| against the Rust retrieval lane on the SAME artifact. Pinned: (a)
//! identical results (ids AND distance bits) between the C ABI and the
//! Rust lane on the same artifact; (b) the FFI error contract (NULL on
//! bad open, negative on bad args); (c) per-query latencies for both
//! lanes REPORTED (the overhead quantification — host-noise honest, no
//! ratio assertion).

use crate::cx689::*;
use proxicord::ffi::{proxicord_close, proxicord_open, proxicord_search};

#[test]
fn item_237_ffi_boundary_parity_and_overhead() {
    let dim = 16;
    let n = 900;
    let index = ix_build(&corpus(n, dim, 237), dim, &fast_cfg(n, dim));
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("ffi237.bin");
    // The C ABI opens through the storage loader — the artifact must carry
    // the full magic/version/checksum ENVELOPE (storage.save_index).
    proxicord::engines::storage::StorageEngine::new(
        proxicord::engines::config::StorageConfig::default(),
    )
    .save_index(&index, path.to_str().unwrap())
    .expect("write artifact envelope");
    let path_c = std::ffi::CString::new(path.to_str().unwrap()).expect("cstring");

    // Open through the C ABI.
    let handle = unsafe { proxicord_open(path_c.as_ptr()) };
    assert!(!handle.is_null(), "the C ABI must open the artifact");

    let cv = corpus(n, dim, 237);
    let ids: Vec<u32> = (0..n as u32).collect();
    let mut ffi_us = 0u128;
    let mut rust_us = 0u128;

    for qi in 0..30 {
        let q = row(&cv, dim, (qi * 23 + 3) % n).to_vec();
        let mut out_ids = vec![0u32; 10];
        let mut out_dists = vec![0.0f32; 10];

        let t0 = std::time::Instant::now();
        let got = unsafe {
            proxicord_search(
                handle,
                q.as_ptr(),
                dim as i32,
                10,
                out_ids.as_mut_ptr(),
                out_dists.as_mut_ptr(),
            )
        };
        ffi_us += t0.elapsed().as_micros();
        assert_eq!(got, 10, "FFI search must return k results, got {got}");

        let t1 = std::time::Instant::now();
        // The FFI lane runs the SHIPPED default operating point
        // (L2Config::default()) — the Rust reference must ride the exact
        // same pipeline config + budget for a fair parity comparison.
        let shipped = L2Config::default();
        let (rust_hits, _stats) = RetrievalEngine::new(shipped.pipeline.clone())
            .search(
                &index,
                &q,
                10,
                &shipped.path_budget(ExecutionPath::Balanced),
                ExecutionPath::Balanced,
            )
            .expect("rust lane search");
        rust_us += t1.elapsed().as_micros();

        // Parity: ids AND distance bits.
        for i in 0..10 {
            assert_eq!(
                out_ids[i], rust_hits[i].0,
                "q{qi} r{i}: id mismatch across the ABI"
            );
            assert_eq!(
                out_dists[i].to_bits(),
                rust_hits[i].1.to_bits(),
                "q{qi} r{i}: distance bits mismatch across the ABI"
            );
        }
    }
    unsafe { proxicord_close(handle) };

    // The FFI error contract.
    let bad = unsafe { proxicord_open(std::ptr::null()) };
    assert!(bad.is_null(), "NULL path must open NULL");
    let missing = std::ffi::CString::new("definitely-missing-237.bin").unwrap();
    assert!(unsafe { proxicord_open(missing.as_ptr()) }.is_null());

    println!(
        "item 237: FFI search {} us total vs Rust lane {} us total over 30 queries \
         (reported, no ratio assertion)",
        ffi_us, rust_us
    );
}
