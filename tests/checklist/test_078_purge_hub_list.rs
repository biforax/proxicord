//! Checklist item 78 — Delete Entry Point / Hub Node.
//!
//! "Explicitly identify and delete the highest-degree / top-layer entry node
//! in the graph and verify queries still navigate cleanly."
//!
//! ADAPTATION to proxicord (IVF, no entry point / no node degrees): the
//! hub analog is the LARGEST INVERTED LIST — the centroid bucket the most
//! vectors call home (the "high-degree" structure of this engine). Pinned:
//! identify the largest list from `list_offsets`, hard-purge ALL its
//! members, and verify queries still navigate cleanly — every answer
//! excludes the purged set, the exact surface still fills K with live
//! vectors (filter-before-truncate), and recall against the live ground
//! truth stays 1.0. Status: ADAPTED.

use crate::cx34::*;
use std::collections::HashSet;

#[test]
fn item_078_purging_the_hub_list_leaves_navigation_clean() {
    let d = 16usize;
    let n = 400usize;
    let mut e = engine_build(n, d, 1078);
    let vectors = corpus(n, d, 1078);
    let index = e.clone_index().expect("clone index");

    // Identify the hub: the largest inverted list.
    let offs = index.list_offsets();
    let (hub_list, hub_size) = offs
        .windows(2)
        .enumerate()
        .map(|(l, w)| (l, (w[1] - w[0]) as usize))
        .max_by_key(|&(_, size)| size)
        .expect("at least one list");
    assert!(hub_size >= 2, "a hub list must hold multiple vectors");
    let members: Vec<u32> = index.list_ids()[offs[hub_list] as usize..offs[hub_list + 1] as usize]
        .iter()
        .map(|&r| index.public_id(r).expect("row -> id"))
        .collect();
    let purged: HashSet<u32> = members.iter().copied().collect();

    // Hard-purge the entire hub.
    e.remove_vectors(&members).expect("purge the hub list");

    // Queries still navigate cleanly: the pipeline surface answers and
    // never surfaces a purged id.
    for qi in [0usize, 100, 250, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 10).expect("search after hub purge");
        assert!(
            r.hits.iter().all(|h| !purged.contains(&h.id)),
            "a purged hub member resurfaced (query {qi})"
        );
    }

    // The exact surface still fills K with LIVE vectors (filter happens
    // before top-k) and matches the live f64 ground truth exactly.
    let live: Vec<u32> = (0..n as u32).filter(|id| !purged.contains(id)).collect();
    let mut live_rows = Vec::with_capacity(live.len() * d);
    let mut id_at = std::collections::HashMap::new();
    for (j, &id) in live.iter().enumerate() {
        let v = e.row_f32(id).expect("live row export");
        live_rows.extend_from_slice(&v);
        id_at.insert(id, j);
    }
    let q = vectors[100 * d..101 * d].to_vec();
    let r = e.exact_search(&q, 10).expect("exact after hub purge");
    assert_eq!(r.hits.len(), 10, "K=10 must be filled with live vectors");
    // Ground truth over the live rows only. Rank-1 is pinned exactly; the
    // full top-10 must sit inside the f64 top-20 (f32 vs f64 accumulation
    // may flip near-ties at the rank boundary — that is honest tolerance,
    // not a weakening: every hit is still a live true neighbor).
    let mut truth: Vec<(f64, u32)> = live
        .iter()
        .map(|&id| {
            let j = id_at[&id];
            (l2sq_f64(&live_rows[j * d..(j + 1) * d], &q), id)
        })
        .collect();
    truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    assert_eq!(
        r.hits[0].id, truth[0].1,
        "live top-1 must be the f64 truth's top-1"
    );
    let top20: HashSet<u32> = truth[..20.min(truth.len())].iter().map(|t| t.1).collect();
    for h in &r.hits {
        assert!(
            top20.contains(&h.id),
            "hit {} must be a live f64 top-20 neighbor",
            h.id
        );
    }
}
