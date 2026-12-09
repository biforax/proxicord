//! Checklist item 243 — Re-initialization After Destruction.
//!
//! ADAPTED to the build-drop-cycle surface: 100 cycles of
//! build -> save to the SAME file path -> drop -> load from the SAME path
//| -> verify the loaded engine answers identically to the freshly built
//! one (bit-identical search answers — no path-state contamination), then
//! a fresh engine built at the same config answers identically too (the
//! determinism law). Bounded: 400-vector builds.

use crate::cx689::*;

#[test]
fn item_243_reinit_100_cycles_same_path() {
    let dim = 16;
    let n = 400;
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir
        .path()
        .join("reinit243.bin")
        .to_string_lossy()
        .to_string();
    let data = synthetic(n, dim, 4, 243);
    let q = vec![0.25f32; dim];

    // The reference answer from cycle 0.
    let reference = {
        let mut e = ProxicordEngine::new(small_config(n, dim));
        engine_build(&mut e, data.clone(), dim);
        e.search(&q, 10).expect("cycle 0 search").hits
    };

    for cycle in 0..100 {
        // Build + save to the SAME path, then drop the engine entirely.
        {
            let mut e = ProxicordEngine::new(small_config(n, dim));
            engine_build(&mut e, data.clone(), dim);
            e.save_index(Some(&path)).expect("reinit save");
        }
        // A NEW engine loads from the SAME path: identical answers.
        let mut e = ProxicordEngine::new(small_config(n, dim));
        e.load_index(Some(&path)).expect("reinit load");
        let r = e.search(&q, 10).expect("loaded search");
        assert_eq!(
            r.hits, reference,
            "cycle {cycle}: loaded engine diverged from the reference \
             (path-state contamination)"
        );
        drop(e);
    }

    // A fresh build answers identically too (the determinism law, at the
    // re-initialization boundary).
    let mut e = ProxicordEngine::new(small_config(n, dim));
    engine_build(&mut e, data, dim);
    assert_eq!(e.search(&q, 10).expect("final").hits, reference);
}
