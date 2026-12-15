//! Phase 07: C ABI lifecycle and defensive-contract tests.
//!
//! The ABI cannot validate arbitrary caller pointers. These tests cover the
//! supported contract: valid pointers, null pointers, wrong dimensions, bad k,
//! malformed files, repeated close, and the verified lane's refusal.

use std::ffi::CString;
use std::ptr;

use proxicord::engines::config::{L2Config, RerankPrecision};
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::StorageEngine;
use proxicord::ffi::{
    proxicord_close, proxicord_close_verified, proxicord_open, proxicord_open_verified,
    proxicord_search, proxicord_search_verified,
};

fn tiny_index_file() -> (tempfile::TempDir, CString) {
    let dim = 8usize;
    let n = 64usize;
    let vectors: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 29 + 7) % 89) as f32 * 0.01)
        .collect();
    let mut cfg = L2Config::default();
    cfg.index.nlist = 16;
    cfg.index.train_sample = 64;
    cfg.index.kmeans_iters = 2;
    cfg.index.pq_iters = 2;
    cfg.quant.subdim = 8;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).expect("build");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ffi.index");
    StorageEngine::new(Default::default())
        .save_index(&index, path.to_str().unwrap())
        .expect("save");
    let c = CString::new(path.to_str().unwrap()).expect("cstring");
    (dir, c)
}

#[test]
fn ffi_open_search_close_and_error_codes() {
    let (_dir, path) = tiny_index_file();
    let handle = unsafe { proxicord_open(path.as_ptr()) };
    assert!(!handle.is_null(), "valid index must open");

    let query = vec![0.0f32; 8];
    let mut ids = [0u32; 5];
    let mut dists = [0f32; 5];
    let n = unsafe {
        proxicord_search(
            handle,
            query.as_ptr(),
            8,
            5,
            ids.as_mut_ptr(),
            dists.as_mut_ptr(),
        )
    };
    assert_eq!(n, 5, "k results for an index with more than k vectors");
    assert!(
        dists.windows(2).all(|w| w[0] <= w[1]),
        "ascending distances"
    );

    // Dimension mismatch and invalid k are named negative codes.
    assert_eq!(
        unsafe {
            proxicord_search(
                handle,
                query.as_ptr(),
                7,
                5,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        },
        -2
    );
    assert_eq!(
        unsafe {
            proxicord_search(
                handle,
                query.as_ptr(),
                8,
                0,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        },
        -4
    );
    // Null arguments are refused before any dereference.
    assert_eq!(
        unsafe {
            proxicord_search(
                ptr::null_mut(),
                query.as_ptr(),
                8,
                5,
                ids.as_mut_ptr(),
                dists.as_mut_ptr(),
            )
        },
        -1
    );

    unsafe { proxicord_close(handle) };
    unsafe { proxicord_close(ptr::null_mut()) };
}

#[test]
fn ffi_malformed_file_and_verified_lane_refuse_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad = dir.path().join("bad.index");
    std::fs::write(&bad, b"not a proxicord index").expect("write");
    let bad_c = CString::new(bad.to_str().unwrap()).expect("cstring");
    assert!(unsafe { proxicord_open(bad_c.as_ptr()) }.is_null());
    assert!(unsafe { proxicord_open(ptr::null()) }.is_null());

    // The verified lane requires a calibration sidecar; a bare index refuses.
    let (_tiny_dir, tiny_path) = tiny_index_file();
    let verified = unsafe { proxicord_open_verified(tiny_path.as_ptr()) };
    assert!(verified.is_null(), "bare index must not pass verified load");
    assert!(unsafe { proxicord_open_verified(ptr::null()) }.is_null());

    // Null handles are safe for both close entries and both search entries.
    unsafe { proxicord_close_verified(ptr::null_mut()) };
    let q = [0.0f32; 8];
    let mut ids = [0u32; 1];
    let mut d = [0f32; 1];
    assert_eq!(
        unsafe {
            proxicord_search_verified(
                ptr::null_mut(),
                q.as_ptr(),
                8,
                1,
                ids.as_mut_ptr(),
                d.as_mut_ptr(),
            )
        },
        -1
    );
}
