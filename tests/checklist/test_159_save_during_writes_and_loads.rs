//! Checklist item 159 — Concurrent Snapshot / Save + Active Writes (+ loads).
//!
//! REAL on proxicord's surfaces: the writer thread runs shadow adds +
//! merges while a SAVER thread serializes the artifact (`save_index`, the
//! atomic tmp-then-rename writer under the index_mgr READ guard) and a
//! LOADER engine (fresh instance, own thread) loads the artifact from disk
//! concurrently. Pinned: (a) every saved snapshot loads cleanly — the
//! atomic writer never exposes a torn file; (b) every loaded engine is
//! point-in-time consistent: its n is one of the legal snapshots
//! {n0, n0+merged-so-far} and it answers searches; (c) the writer's adds
//! all land; (d) save counts complete.

use crate::cx689::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn item_159_save_during_writes_and_loads() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 159));
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("snap159.bin").to_string_lossy().to_string();

    let loads_ok = AtomicUsize::new(0);
    let loads_total = AtomicUsize::new(0);

    std::thread::scope(|s| {
        // Writer: adds + merges (the active index grows stepwise).
        let e = Arc::clone(&engine);
        let adds = synthetic(80, dim, 8, 1591);
        s.spawn(move || {
            for b in 0..10 {
                let off = b * 8 * dim;
                e.add_vectors(&adds[off..off + 8 * dim], dim)
                    .expect("writer add");
                e.merge_shadow().expect("writer merge");
            }
        });
        // Saver: serialize repeatedly DURING the writes.
        let e = Arc::clone(&engine);
        let p = path.clone();
        s.spawn(move || {
            for _ in 0..10 {
                e.save_index(Some(&p)).expect("saver save");
                std::thread::yield_now();
            }
        });
        // Loader: a dedicated engine loads the artifact concurrently.
        let p = path.clone();
        let ok_ptr = &loads_ok;
        let total_ptr = &loads_total;
        s.spawn(move || {
            let mut loader = ProxicordEngine::new(small_config(n, dim));
            for _ in 0..5 {
                // The first artifact does not exist until the saver's first
                // atomic rename lands — a not-found on early attempts is the
                // honest race (retry); ANY OTHER refusal (torn file,
                // checksum) is a real failure.
                let mut res = Err(String::new());
                for attempt in 0..20u32 {
                    std::thread::sleep(std::time::Duration::from_millis(15));
                    res = loader.load_index(Some(&p));
                    match &res {
                        Ok(_) => break,
                        Err(err)
                            if attempt < 19
                                && (err.contains("os error") || err.contains("storage io")) =>
                        {
                            continue; // artifact not published yet — keep waiting
                        }
                        Err(_) => break,
                    }
                }
                match res {
                    Ok(_) => {
                        total_ptr.fetch_add(1, Ordering::Relaxed);
                        let info = loader.index_info().expect("loaded index present");
                        // Point-in-time consistency: n must be a legal
                        // snapshot value — n0 or n0 + a merged multiple of 8.
                        assert!(
                            info.n == n
                                || (info.n > n && (info.n - n) % 8 == 0 && info.n <= n + 80),
                            "loaded snapshot n={} is not a legal point-in-time value",
                            info.n
                        );
                        let q = vec![0.25f32; dim];
                        let r = loader.search(&q, 5).expect("loaded engine answers");
                        assert!(!r.hits.is_empty());
                        ok_ptr.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(err) => panic!("loader refused a saved snapshot: {err}"),
                }
            }
        });
    });

    assert_eq!(
        loads_total.load(Ordering::Relaxed),
        5,
        "all loads attempted"
    );
    assert_eq!(
        loads_ok.load(Ordering::Relaxed),
        5,
        "all loads clean + consistent"
    );
    engine.merge_shadow().expect("final merge");
    assert_eq!(engine.index_info().unwrap().n, n + 80);
}
