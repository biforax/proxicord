//! Checklist item 160 — Concurrent Snapshot / Save + Active Readers.
//!
//! REAL: `save_index` serializes the WHOLE artifact under the index_mgr
//! READ guard — readers share the guard, so saving must never block reads
//! for seconds. 10 saves while 16 reader threads blast queries on a
//! FORCED-CPU engine. Pinned: (a) readers never error and never stall —
//! every reader's p99 stays far below a save's own wall time (bounded 5 s
//! guard; the measured p99 and save wall-times are REPORTED for the
//! breaker); (b) every save succeeds and the artifact loads.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_160_save_readers_unblocked() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 160));
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("snap160.bin").to_string_lossy().to_string();
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| row(&corpus(n, dim, 160), dim, (i * 13) % n).to_vec())
            .collect(),
    );

    let e_s = Arc::clone(&engine);
    let p = path.clone();
    let saver = std::thread::spawn(move || {
        let mut walls = Vec::new();
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            e_s.save_index(Some(&p)).expect("save during reads");
            walls.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        walls
    });

    let reports = run_readers(engine.clone(), queries, 16, 64, 10);
    let save_walls = saver.join().expect("saver thread");

    let max_save = save_walls.iter().cloned().fold(0.0f64, f64::max);
    for (ti, rep) in reports.iter().enumerate() {
        assert!(
            rep.errs.is_empty(),
            "reader {ti} errored: {:?}",
            rep.errs.first()
        );
        assert_eq!(rep.ok, 64, "reader {ti}: lost queries");
        let p99 = rep.p99_ms();
        println!("item 160: reader {ti} p99={p99:.2}ms; max save wall={max_save:.1}ms");
        assert!(
            p99 < 5000.0,
            "reader p99 {p99}ms during saving — reads were blocked by serialization"
        );
    }
    assert!(max_save > 0.0);
    // The artifact is loadable afterwards (10 overwrites, never torn).
    let mut loader = ProxicordEngine::new(small_config(n, dim));
    loader
        .load_index(Some(&path))
        .expect("final artifact loads cleanly");
}
