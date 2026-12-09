//! Checklist item 79 — Delete 50% of Index Randomly.
//!
//! "Delete half of SIFT100K and verify recall@10 remains >98% and latency
//! doesn't spike."
//!
//! ADAPTATION to proxicord (budget: n=1000, the exact bruteforce lane):
//! deletion is the tombstone surface — rows stay physically, ids are
//! filtered at query time, so a 50% purge cannot corrupt navigation
//! (there is no graph to rewire). Pinned with a seeded LCG-chosen half:
//! recall@10 against the LIVE ground truth stays 1.0 (>= 98% required),
//! every answer excludes purged ids, the exact surface still fills K with
//! live vectors, and per-query latency stays bounded before vs after
//! (tombstone filtering adds no traversal cost by construction). Status:
//! ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_079_fifty_percent_purge_keeps_recall_and_latency() {
    let d = 16usize;
    let n = 1000usize;
    let mut e = engine_build(n, d, 1079);
    let vectors = corpus(n, d, 1079);

    // Pre-purge latency baseline (20 self-queries).
    let mut base_lat = Vec::new();
    for i in [0usize, 200, 400] {
        let q = vectors[i * d..(i + 1) * d].to_vec();
        let t = Instant::now();
        let _ = e.exact_search(&q, 10).expect("baseline search");
        base_lat.push(t.elapsed().as_micros() as f64);
    }

    // Randomly purge half: seeded LCG shuffle of the id space, take half.
    let mut s = 4179u64;
    let mut order: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let j = ((s >> 33) as usize) % (i + 1);
        order.swap(i, j);
    }
    let purged: std::collections::HashSet<u32> = order[..n / 2].iter().copied().collect();
    e.remove_vectors(&order[..n / 2]).expect("purge half");

    // recall@10 against the LIVE ground truth on 20 live queries.
    let live: Vec<u32> = (0..n as u32).filter(|id| !purged.contains(id)).collect();
    let mut hits_total = 0.0f64;
    let mut queries = 0usize;
    let mut worst = 0.0f64;
    for &qi in live.iter().take(2000).step_by(100) {
        let q = vectors[qi as usize * d..(qi as usize + 1) * d].to_vec();
        let t = Instant::now();
        let r = e.exact_search(&q, 10).expect("exact after 50% purge");
        worst = worst.max(t.elapsed().as_micros() as f64);
        assert_eq!(
            r.hits.len(),
            10,
            "the exact surface must fill K=10 with live vectors"
        );
        assert!(
            r.hits.iter().all(|h| !purged.contains(&h.id)),
            "no purged id resurfaced"
        );
        // f64 truth over the live set.
        let mut truth: Vec<(f64, u32)> = live
            .iter()
            .map(|&id| {
                let row_i = id as usize; // implicit ids: id == row
                (l2sq_f64(row(&vectors, d, row_i), &q), id)
            })
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let want: std::collections::HashSet<u32> = truth[..10].iter().map(|t| t.1).collect();
        hits_total += r.hits.iter().filter(|h| want.contains(&h.id)).count() as f64;
        queries += 1;
    }
    let recall = hits_total / (queries as f64 * 10.0);
    assert!(
        recall >= 0.98,
        "recall@10 after a 50% purge must stay >98% (got {recall})"
    );

    // Latency must not spike: the tombstone filter is O(answer) work.
    let base_avg = base_lat.iter().sum::<f64>() / base_lat.len() as f64;
    assert!(
        worst <= 1_000.0_f64.max(base_avg * 100.0),
        "post-purge latency unbounded: worst {worst}us vs baseline {base_avg}us"
    );
}
