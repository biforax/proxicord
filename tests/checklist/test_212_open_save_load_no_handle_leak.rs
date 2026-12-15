//! Checklist item 212 — Unclosed File Descriptor Leak Check.
//!
//! ADAPTATION (host-honest): `lsof`/`/proc/self/fd` do not exist on the
//! Windows host; the portable equivalent used here is the process handle
//! count via `K32GetProcessHandleCount` (windows-sys is already a
//! dependency). Pin: 500 open/save/load cycles through the real storage
//! engine, all succeeding, with the process handle count staying flat
//! (generous noise bound for parallel test threads — a real per-iteration
//! leak would grow by hundreds).

use crate::common::build_index;
use proxicord::engines::config::StorageConfig;
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::StorageEngine;

#[cfg(windows)]
fn process_handle_count() -> u32 {
    // kernel32's GetProcessHandleCount, declared directly (windows-sys 0.52
    // does not expose it under the enabled features; no new dependency).
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcessHandleCount(hprocess: isize, lpdwhandlecount: *mut u32) -> i32;
        fn GetCurrentProcess() -> isize;
    }
    let mut count: u32 = 0;
    let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
    assert!(ok != 0, "GetProcessHandleCount failed");
    count
}

#[cfg(not(windows))]
fn process_handle_count() -> u32 {
    // Fallback: count open fds via /proc (linux hosts).
    std::fs::read_dir("/proc/self/fd")
        .map(|d| d.count() as u32)
        .unwrap_or(0)
}

#[test]
fn item_212_open_save_load_no_handle_leak() {
    let index: IvfIndex = build_index(400, 16, 212);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx212.bin").to_str().unwrap().to_string();
    let engine = StorageEngine::new(StorageConfig::default());

    // Warm up (lazy syscalls, allocator pools, thread pools) so the delta
    // measures the LOOP, not startup.
    for _ in 0..10 {
        engine.save_index(&index, &path).expect("warmup save");
        let _ = engine.load_index(&path).expect("warmup load");
    }

    let before = process_handle_count();
    for i in 0..500 {
        engine.save_index(&index, &path).expect("save in loop");
        let loaded = engine.load_index(&path).expect("load in loop");
        assert_eq!(
            loaded.n, 400,
            "iteration {i}: loaded index must stay intact"
        );
    }
    let after = process_handle_count();

    let growth = after.saturating_sub(before);
    assert!(
        growth < 300,
        "handle count grew by {growth} over 500 save/load cycles — a file \
         descriptor leak (a real leak would add ~1-2 per iteration)"
    );
    eprintln!("item 212 (informational): handle count {before} -> {after} over 500 cycles");
}
