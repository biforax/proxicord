//! Checklist item 83 — Query Deleted Vector Directly.
//!
//! "Delete vector X, then query with vector X; verify X's ID is absent from
//! results."
//!
//! Native mapping: the purged row stays physically in the store but is
//! filtered from every answer. Querying WITH X's own vector is the sharpest
//! version — X is the exact nearest neighbor of its own query, so this
//! catches any filter leak. Pinned on both lanes (exact + pipeline), plus
//! the honest consequence: the top hit becomes a LIVE neighbor, and X's
//! distance values remain internally consistent (its row still exists, so a
//! live neighbor's geometry is unchanged). Status: IMPLEMENTED (extends
//! item 188's reload pin to the direct self-query contract).

use crate::cx34::*;

#[test]
fn item_083_self_query_of_a_purged_row_never_returns_it() {
    let d = 16usize;
    let n = 300usize;
    let x = 77usize;
    let mut e = engine_build(n, d, 1083);
    let vectors = corpus(n, d, 1083);
    let xq = vectors[x * d..(x + 1) * d].to_vec();

    // Before: X answers its own query at rank 1, distance ~0.
    let r = e.exact_search(&xq, 1).expect("pre-purge exact");
    assert_eq!(r.hits[0].id, x as u32);
    assert!(r.hits[0].distance.abs() < 1e-3);

    // Delete X, then query with X itself.
    e.remove_vectors(&[x as u32]).expect("purge X");
    for k in [1usize, 5, 20] {
        let re = e.exact_search(&xq, k).expect("exact self-query post-purge");
        assert!(
            re.hits.iter().all(|h| h.id != x as u32),
            "X's id must be absent from its own query's exact answer (k={k})"
        );
        assert_eq!(
            re.hits.len(),
            k,
            "the exact surface must fill K with live rows"
        );
        let rp = e.search(&xq, k).expect("pipeline self-query post-purge");
        assert!(
            rp.hits.iter().all(|h| h.id != x as u32),
            "X's id must be absent from its own query's pipeline answer (k={k})"
        );
    }

    // The top hit is now a LIVE true neighbor (within f64 top-3 of the live
    // set — X itself excluded).
    let re = e.exact_search(&xq, 1).expect("exact");
    let mut truth: Vec<(f64, u32)> = (0..n)
        .filter(|i| *i != x)
        .map(|i| (l2sq_f64(row(&vectors, d, i), &xq), i as u32))
        .collect();
    truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    assert!(
        truth[..3].iter().any(|t| t.1 == re.hits[0].id),
        "post-purge rank 1 must be a live true neighbor, got {}",
        re.hits[0].id
    );
}
