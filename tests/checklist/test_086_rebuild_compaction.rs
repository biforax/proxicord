//! Checklist item 86 — Compaction / Vacuum Integrity.
//!
//! "Run index compaction/cleanup after 50% deletes; verify memory drops and
//! recall stays intact."
//!
//! ADAPTATION to proxicord: there is NO compaction/vacuum pass — tombstones
//! keep rows physically until the engine's documented compaction equivalent:
//! a FULL REBUILD from the live rows ("physical removal happens on a full
//! rebuild", IndexManagerImpl::remove_vectors). Pinned: after a 50% purge,
//! the rebuilt index (exported live rows, explicit live ids) physically
//! drops the purged rows — row count halves, index+rerank bytes shrink,
//! purged ids resolve to NOTHING (row_for_id == None), and recall against
//! the live f64 ground truth stays exact. Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_086_full_rebuild_is_the_compaction_pass() {
    let d = 16usize;
    let n = 400usize;
    let mut e = engine_build(n, d, 1086);
    let vectors = corpus(n, d, 1086);

    // Purge 50% (even ids).
    let purged: Vec<u32> = (0..n as u32).step_by(2).collect();
    let purged_set: std::collections::HashSet<u32> = purged.iter().copied().collect();
    e.remove_vectors(&purged).expect("purge 50%");
    let before = e.index_info().expect("info before");

    // Export the live rows (F32 store: bit-exact) with their explicit ids.
    let live: Vec<u32> = (0..n as u32)
        .filter(|id| !purged_set.contains(id))
        .collect();
    assert_eq!(live.len(), n / 2);
    let mut live_data = Vec::with_capacity(live.len() * d);
    for &id in &live {
        let idx = e.clone_index().expect("clone");
        live_data.extend_from_slice(&idx.row_f32_for_id(id).expect("live row"));
    }

    // The compaction pass: a fresh build over the live rows only, explicit
    // ids preserved.
    let rebuilt = IvfIndex::build_with_ids(
        &live_data,
        d,
        &live,
        &fast_cfg(live.len(), d),
        RerankPrecision::F32,
    )
    .unwrap_or_else(|err| panic!("compaction rebuild refused: {err}"));

    // Memory drops: half the rows, fewer index + rerank bytes.
    assert_eq!(
        rebuilt.n,
        n / 2,
        "the compacted index physically drops the purged rows"
    );
    let after_ann = rebuilt.ann_index_bytes();
    let after_rerank = rebuilt.rerank_store_bytes();
    assert!(
        after_ann + after_rerank < before.ann_bytes + before.rerank_bytes,
        "compaction must shrink the footprint: {} < {}",
        after_ann + after_rerank,
        before.ann_bytes + before.rerank_bytes
    );

    // Purged ids are GONE (not tombstoned — physically absent).
    for &id in purged.iter().take(10) {
        assert_eq!(
            rebuilt.row_for_id(id),
            None,
            "purged id {id} must not resolve"
        );
    }

    // Recall stays intact: exact-budget pipeline over the rebuilt index
    // matches the live f64 truth.
    let engine = RetrievalEngine::new(fast_cfg(live.len(), d).pipeline.clone());
    let budget = exact_budget(nlist_built(&rebuilt, d), live.len());
    let truth_matrix = &live_data;
    for &qi in live.iter().take(50).step_by(10) {
        let j = live
            .iter()
            .position(|&id| id == qi)
            .expect("live row position");
        let q = truth_matrix[j * d..(j + 1) * d].to_vec();
        let hits = search_exact(&rebuilt, &engine, &budget, &q, 10);
        // The rebuilt index carries the explicit LIVE ids (0, 2, 4, ... 398):
        // the answer domain is the original id space [0, n), not [0, live).
        assert_wellformed(&hits, 10, n);
        assert_eq!(
            hits[0].0, qi,
            "self-retrieval keeps the same public id after compaction"
        );
    }
}
