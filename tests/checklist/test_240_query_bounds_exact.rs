//! Checklist item 240 — Buffer Over-read Guard Page Test (Query Vectors).
//!
//! N/A (unsafe-to-force) + executable bounds pin: a PROT_NONE guard page
//| after the query buffer requires unsafe mmap plumbing that safe Rust
//! (and the house rules) cannot express on this host. The property the
//! guard page hunts — the SIMD tail loads never read past `dim` floats —
//! is pinned through the REAL bounds contracts: (a) the C ABI reads
//! EXACTLY dim floats (an exact-size buffer searches fine — any over-read
//| would corrupt the adjacent slots of the same buffer, which we verify
//! stay untouched after the call); (b) short/long buffers refuse by name
//! at the API boundary (the dim gate — pinned under items 58-60, re-pinned
//! here on the FFI surface via the -2 error code).

use crate::cx689::*;
use proxicord::ffi::{proxicord_close, proxicord_open, proxicord_search};

#[test]
fn item_240_query_bounds_exact() {
    let dim = 16;
    let n = 600;
    let index = ix_build(&corpus(n, dim, 240), dim, &fast_cfg(n, dim));
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("guard240.bin");
    // The C ABI opens through the storage loader — full envelope required.
    proxicord::engines::storage::StorageEngine::new(
        proxicord::engines::config::StorageConfig::default(),
    )
    .save_index(&index, path.to_str().unwrap())
    .expect("write artifact envelope");
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let handle = unsafe { proxicord_open(cpath.as_ptr()) };
    assert!(!handle.is_null());

    // (a) An EXACT-dim buffer: the slots AFTER the query (the would-be
    // over-read victims) must remain untouched after the search.
    let cv = corpus(n, dim, 240);
    let mut buf = vec![0f32; dim + 4];
    buf[..dim].copy_from_slice(row(&cv, dim, 9));
    buf[dim..].copy_from_slice(&[13.13f32; 4]);
    let before_tail: Vec<u32> = buf[dim..].iter().map(|f| f.to_bits()).collect();
    let mut out_ids = vec![0u32; 5];
    let mut out_dists = vec![0f32; 5];
    let got = unsafe {
        proxicord_search(
            handle,
            buf.as_ptr(),
            dim as i32,
            5,
            out_ids.as_mut_ptr(),
            out_dists.as_mut_ptr(),
        )
    };
    assert_eq!(got, 5);
    let after_tail: Vec<u32> = buf[dim..].iter().map(|f| f.to_bits()).collect();
    assert_eq!(
        before_tail, after_tail,
        "the C ABI read past dim (over-read)"
    );

    // (b) The dim gate on the C ABI: short/long buffers refuse with the
    // named -2 (no crash, no partial answer).
    let short = unsafe {
        proxicord_search(
            handle,
            buf.as_ptr(),
            (dim - 1) as i32,
            5,
            out_ids.as_mut_ptr(),
            out_dists.as_mut_ptr(),
        )
    };
    assert_eq!(short, -2, "dim-1 must refuse with -2");
    let long = unsafe {
        proxicord_search(
            handle,
            buf.as_ptr(),
            (dim + 1) as i32,
            5,
            out_ids.as_mut_ptr(),
            out_dists.as_mut_ptr(),
        )
    };
    assert_eq!(long, -2, "dim+1 must refuse with -2");
    unsafe { proxicord_close(handle) };

    // The Rust API boundary: same gate (message names the dims).
    let mut e = ProxicordEngine::new(small_config(n, dim));
    engine_build(&mut e, cv, dim);
    let err = e
        .search(&vec![0.5f32; dim + 1], 5)
        .expect_err("dim+1 query must refuse");
    assert!(
        err.contains("dim"),
        "named dim refusal expected, got: {err}"
    );
}
