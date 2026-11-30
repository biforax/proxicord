//! Checklist item 274 — Max Degree (M) Saturation.
//!
//! N/A (no graph degree — proxicord is IVF; there is no M parameter) + the
//| honest IVF invariant: LIST-SIZE bounds (the degree analog). Pinned via
//| the public `list_offsets`: (a) with spill = 1, every row is assigned
//| EXACTLY once (total assignments == n) — no duplicate/unbounded
//| membership; (b) no list exceeds n (the per-list ceiling) and none is
//| negative (structural); (c) the size distribution is REPORTED (the
//| saturation shape).

use crate::cx689::*;

#[test]
fn item_274_list_size_bounds() {
    let dim = 16;
    let n = 1000;
    let vectors = corpus(n, dim, 274);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    assert_eq!(index.spill, 1, "the house build config uses spill=1");

    let sizes = list_sizes(&index);
    let built = index.nlist;
    assert_eq!(sizes.len(), built, "one size slot per list");

    // (a) Total assignments == n exactly (spill=1 top-1 assignment).
    let total: usize = sizes.iter().sum();
    assert_eq!(
        total, n,
        "spill=1 assignment total {total} != n {n} (membership leaked/duplicated)"
    );

    // (b) Per-list ceilings (sizes are usize — negative is unrepresentable).
    let max_size = sizes.iter().copied().max().unwrap();
    assert!(max_size <= n, "a list exceeded the corpus size: {max_size}");
    let empty = sizes.iter().filter(|s| **s == 0).count();
    println!(
        "item 274: {built} lists, sizes min={} max={max_size} empty={empty} (reported)",
        sizes.iter().copied().min().unwrap()
    );
}
