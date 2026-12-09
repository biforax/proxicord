//! Checklist item 248 — Distribution Shift (Sequential Drift).
//!
//! ADAPTED to the build-once engine's honest two-stage build: cluster A is
//! built first; distant cluster B arrives via the shadow write path
//! (`add_vectors` + `merge_shadow` — the drift WITHOUT a re-index-from-
//! scratch). Pinned: (a) after the merge, cluster-B queries retrieve their
//! OWN rows (self rank 1 — B did not collapse into A's geometry); (b)
//| cluster-A recall survives the drift (exact-budget parity with brute
//| force for sampled A and B queries); (c) the merged index carries both.

use crate::cx689::*;

#[test]
fn item_248_sequential_drift_two_stage() {
    let dim = 16;
    let n_a = 600;
    let n_b = 600;

    // Stage 1: cluster A (centers 0..40 on the diagonal).
    let centers_a: Vec<Vec<f32>> = (0..4).map(|c| vec![c as f32 * 10.0; dim]).collect();
    let a = clustered_around(&centers_a, n_a, 0.25, 2481);
    let mut e = ProxicordEngine::new(small_config(n_a + n_b, dim));
    e.build(a, dim).expect("stage-1 build");

    // Stage 2: distant cluster B drifts in (centers +1000).
    let centers_b: Vec<Vec<f32>> = (0..4)
        .map(|c| {
            let mut v = vec![c as f32 * 10.0; dim];
            v[0] += 1000.0;
            v
        })
        .collect();
    let b = clustered_around(&centers_b, n_b, 0.25, 2482);
    e.add_vectors(&b, dim).expect("stage-2 shadow add");
    e.merge_shadow().expect("stage-2 merge");
    assert_eq!(e.index_info().unwrap().n, n_a + n_b, "both clusters landed");

    // (a) B self-retrieval: the drifted rows are their own top-1.
    for i in 0..20usize {
        let qb = b[i * dim..(i + 1) * dim].to_vec();
        let r = e.search(&qb, 10).expect("B query");
        assert_eq!(
            r.hits[0].id,
            (n_a + i) as u32,
            "drifted row {i} lost its own top-1 (B collapsed)"
        );
    }

    // (b) Exact-budget parity for sampled A and B queries against the
    // merged index.
    let idx = e.clone_index().expect("clone merged index");
    let built = nlist_built(&idx, dim);
    let re = RetrievalEngine::new(fast_cfg(n_a + n_b, dim).pipeline.clone());
    let budget = exact_budget(built, n_a + n_b);
    let merged = {
        let mut v = clustered_around(&centers_a, n_a, 0.25, 2481);
        v.extend(clustered_around(&centers_b, n_b, 0.25, 2482));
        v
    };
    for &qi in &[
        0usize,
        n_a / 4,
        n_a / 2,
        n_a + 5,
        n_a + n_b / 2,
        n_a + n_b - 1,
    ] {
        let q = merged[qi * dim..(qi + 1) * dim].to_vec();
        let hits = search_exact(&idx, &re, &budget, &q, 10);
        let truth = brute_f64(&merged, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(
            got, want,
            "row {qi}: merged-index exact answer diverged after the drift"
        );
    }
}
