//! Checklist item 249 — Near-Duplicate Flood.
//!
//! REAL (bounded): 1500 clones of one base vector within 1e-6 distance +
//| 100 distinct tail rows. Pinned: (a) the build completes (no
//| degree-pruning blowup — there is no graph to prune; the list assignment
//| absorbs the flood); (b) the base query returns k sorted, unique,
//| ~zero-distance hits (the flood is retrievable, not collapsed); (c) the
//| tail rows keep their own top-1 — connectivity to the rest of the index
//| survives the flood.

use crate::cx689::*;

#[test]
fn item_249_near_duplicate_flood() {
    let dim = 16;
    let n_dupes = 1500;
    let n_tail = 100;
    let n = n_dupes + n_tail;

    let mut s = 2491u64 | 1;
    let base: Vec<f32> = (0..dim).map(|_| lcg(&mut s) * 4.0).collect();
    let mut vectors = Vec::with_capacity(n * dim);
    for _ in 0..n_dupes {
        for j in 0..dim {
            vectors.push(base[j] + lcg(&mut s) * 1e-6);
        }
    }
    for _ in 0..n_tail {
        for j in 0..dim {
            vectors.push(base[j] + 50.0 + lcg(&mut s) * 4.0); // far tail rows
        }
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    // (a)+(b) The base query: k=100 all near-zero-distance, sorted, unique.
    let budget = exact_budget(built, n);
    let hits = search_exact(&index, &engine, &budget, &base, 100);
    assert_wellformed(&hits, 100, n);
    assert!(
        hits[0].1.abs() < 1e-3,
        "the base vector's own distance must be ~0, got {}",
        hits[0].1
    );
    assert!(
        hits[99].1 < 1e-2,
        "rank-100 of the flood is not a near-duplicate: {}",
        hits[99].1
    );

    // (c) The tail rows keep their own top-1 (connectivity intact).
    for i in 0..5usize {
        let row_id = n_dupes + i;
        let q = vectors[row_id * dim..(row_id + 1) * dim].to_vec();
        let h = search_exact(&index, &engine, &budget, &q, 10);
        assert_self_rank1(&h, row_id as u32);
    }

    // Parity control: the flood query's exact answer == brute force.
    let truth = brute_f64(&vectors, dim, &base, 10);
    let top10 = search_exact(&index, &engine, &budget, &base, 10);
    let got: Vec<u32> = top10.iter().map(|h| h.0).collect();
    let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
    assert_eq!(got, want, "flood top-10 diverged from brute force");
}
