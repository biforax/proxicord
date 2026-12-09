//! Checklist item 273 — Graph Pruning Heuristic Edge Case (alpha parameter).
//!
//! N/A (no graph, no alpha-pruning heuristic — proxicord is IVF) + the
//| honest IVF invariant adaptation: the nearest-LIST ASSIGNMENT (the
//| graph-bridge analog: spilling keeps long-range reachability). Pinned:
//| (a) absence of the alpha/heuristic surface (executable pin); (b) the
//| assignment audit: every row sits in a list whose centroid is the row's
//| NEAREST centroid (within the f32 tie envelope) — the "long-range
//| bridge" law of IVF assignment, audited over the whole corpus via the
//| public list_ids/centroids surfaces.

use crate::cx689::*;

#[test]
fn item_273_no_alpha_assignment_audit() {
    assert_config_free_of(273, &["alpha", "heuristic prune"]);

    let dim = 16;
    let n = 1000;
    let vectors = corpus(n, dim, 273);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let audit = assignment_audit(&index, &vectors);
    assert_eq!(audit.len(), n);

    let mut exact = 0usize;
    for (row, best, engine_list) in &audit {
        assert!(
            *engine_list != usize::MAX,
            "row {row}: no list assignment (unreachable vector)"
        );
        let d = index.dim;
        let cents = index.centroids();
        let best_d = l2sq_f64(
            &cents[best * d..(best + 1) * d],
            &vectors[row * d..(row + 1) * d],
        );
        let eng_d = l2sq_f64(
            &cents[engine_list * d..(engine_list + 1) * d],
            &vectors[row * d..(row + 1) * d],
        );
        // Within the f32 tie envelope of the true nearest centroid.
        assert!(
            eng_d <= best_d + 1e-3 * best_d.max(1e-12),
            "row {row}: assigned list {engine_list} (d={eng_d}) is not its \
             nearest centroid {best} (d={best_d})"
        );
        if *engine_list == *best {
            exact += 1;
        }
    }
    println!(
        "item 273: assignment audit — {}/{} rows exactly on their nearest centroid \
         (remainder within the tie envelope)",
        exact, n
    );
}
