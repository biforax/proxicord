//! Checklist item 277 — Orphan Node Detection After Deletes.
//!
//! N/A (no graph orphans) + the honest IVF invariant: after hard-purging
//| 20% of the rows, ZERO live rows become unreachable — the exact search
//| over the engine (tombstones filtered) still covers EXACTLY the full
//| live domain, and no purged id resurfaces. Pinned at the engine level
//| (the purge surface + the search contract together).

use crate::cx689::*;

#[test]
fn item_277_no_orphans_after_purge() {
    let dim = 16;
    let n = 1200;
    let mut e = engine_cpu(n, dim, 277);

    // Hard-purge 20% of the rows.
    let to_purge: Vec<u32> = (0..n as u32).step_by(5).collect(); // 240 ids
    e.remove_vectors(&to_purge).expect("purge 20%");
    let live = n - to_purge.len();

    // Every live row is retrievable: k = live over the exact lane returns
    // EXACTLY the live domain (no orphaned rows, no purged resurfacing).
    let q = vec![40.0f32; dim];
    let x = e.exact_search(&q, live).expect("exact sweep");
    assert_eq!(x.hits.len(), live, "k=live must return the full live set");
    let got: std::collections::HashSet<u32> = x.hits.iter().map(|h| h.id).collect();
    let purged: std::collections::HashSet<u32> = to_purge.iter().copied().collect();
    assert_eq!(got.len(), live);
    for h in &x.hits {
        assert!(
            !purged.contains(&h.id),
            "purged id {} resurfaced (orphan audit)",
            h.id
        );
    }
    // No live id missing from the answer (k = live, all unique).
    assert_eq!(got.len(), x.hits.len(), "duplicate ids in the live sweep");

    // The pipeline lane agrees: a full k=live search never returns a purged id.
    let r = e.search(&q, live).expect("pipeline sweep");
    for h in &r.hits {
        assert!(
            !purged.contains(&h.id),
            "pipeline surfaced purged id {}",
            h.id
        );
    }
}
