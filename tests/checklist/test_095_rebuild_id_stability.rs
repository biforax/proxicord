//! Checklist item 95 — Post-Compaction ID Stability.
//!
//! "Verify external IDs remain mapped to the exact right vectors after
//! internal node compaction."
//!
//! ADAPTATION: compaction == the full rebuild from live rows (item 86's
//! surface). The stability pin is BIT-EXACT: after the rebuild-with-explicit-
//! ids, EVERY surviving public id reconstructs the byte-identical vector it
//! held before compaction (`row_f32_for_id` == the original corpus row),
//! every purged id resolves to nothing, and self-retrieval still returns
//! the SAME public id at rank 1 on both the exact and the pipeline surface.
//! Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_095_ids_stay_bound_to_their_vectors_after_rebuild() {
    let d = 16usize;
    let n = 200usize;
    let mut e = engine_build(n, d, 1095);
    let vectors = corpus(n, d, 1095);

    // Purge every third id.
    let purged: Vec<u32> = (0..n as u32).step_by(3).collect();
    let purged_set: std::collections::HashSet<u32> = purged.iter().copied().collect();
    e.remove_vectors(&purged).expect("purge every third");

    // Snapshot every live id -> row BEFORE compaction (F32 store: exact).
    let live: Vec<u32> = (0..n as u32)
        .filter(|id| !purged_set.contains(id))
        .collect();
    let mut before: Vec<(u32, Vec<f32>)> = Vec::with_capacity(live.len());
    let idx = e.clone_index().expect("clone");
    for &id in &live {
        before.push((id, idx.row_f32_for_id(id).expect("pre-compaction row")));
    }

    // The compaction rebuild: explicit ids preserved.
    let mut data = Vec::with_capacity(before.len() * d);
    let ids: Vec<u32> = before.iter().map(|(id, _)| *id).collect();
    for (_, v) in &before {
        data.extend_from_slice(v);
    }
    let rebuilt = IvfIndex::build_with_ids(
        &data,
        d,
        &ids,
        &fast_cfg(ids.len(), d),
        RerankPrecision::F32,
    )
    .unwrap_or_else(|err| panic!("rebuild refused: {err}"));

    // EVERY live id maps to the EXACT right vector after compaction.
    for (id, vec_before) in &before {
        let after = rebuilt
            .row_f32_for_id(*id)
            .unwrap_or_else(|| panic!("id {id} lost"));
        assert_eq!(
            &after, vec_before,
            "id {id} must still reconstruct its exact vector after compaction"
        );
    }

    // Purged ids stay absent.
    for &id in purged.iter() {
        assert_eq!(
            rebuilt.row_for_id(id),
            None,
            "purged id {id} must stay gone"
        );
    }

    // Self-retrieval: the SAME public id answers at rank 1, on both lanes.
    let engine = RetrievalEngine::new(fast_cfg(ids.len(), d).pipeline.clone());
    let budget = exact_budget(nlist_built(&rebuilt, d), ids.len());
    for &id in live.iter().step_by(17) {
        let j = live.iter().position(|&x| x == id).expect("position");
        let q = data[j * d..(j + 1) * d].to_vec();
        assert_eq!(
            rebuilt.exact_search(&q, 3)[0].0,
            id,
            "exact self-retrieval keeps id {id}"
        );
        let hits = search_exact(&rebuilt, &engine, &budget, &q, 3);
        assert_eq!(hits[0].0, id, "pipeline self-retrieval keeps id {id}");
    }
}
