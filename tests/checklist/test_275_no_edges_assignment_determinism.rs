//! Checklist item 275 — Bidirectional Edge Symmetry Check.
//!
//! N/A (no graph edges exist to audit — proxicord is IVF; adjacency is a
//| list-membership table). Executable absence pin; the honest IVF analog
//| (assignment determinism — the "symmetry" of the membership relation
//| under recomputation) is pinned: recomputing the nearest-centroid
//| assignment over the corpus twice yields the identical table (the
//| relation is a pure function, no state to desync).

use crate::cx689::*;

#[test]
fn item_275_no_edges_assignment_determinism() {
    assert_config_free_of(275, &["bidirectional", "neighbor links", "edge list"]);

    let dim = 16;
    let n = 800;
    let vectors = corpus(n, dim, 275);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);

    let first = assignment_audit(&index, &vectors);
    let second = assignment_audit(&index, &vectors);
    assert_eq!(
        first, second,
        "the assignment relation must be a pure function (deterministic)"
    );
}
