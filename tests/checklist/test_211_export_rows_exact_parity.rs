//! Checklist item 211 — Index Export to Raw Vectors & Rebuild.
//!
//! ADAPTATION: the engine's exact rerank store IS the raw-vector export
//! surface (`row_f32(id)` over the F32 store). Pin: exporting every stored
//! row, rebuilding an exact flat scan over the export in the test, and
//! matching the engine's search id-for-id (zero precision loss end-to-end).

use crate::common::{exact_topk, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_211_export_rows_exact_parity() {
    let n = 800;
    let dim = 16;
    let corpus = synthetic(n, dim, 100, 211);
    let mut e = ProxicordEngine::new(crate::common::small_config(n, dim));
    e.build(corpus.clone(), dim).expect("build");

    // Export EVERY row through the public accessor.
    let mut exported = Vec::with_capacity(n * dim);
    for id in 0..n as u32 {
        let row = e.row_f32(id).expect("export row");
        assert_eq!(row.len(), dim, "row {id} shape");
        exported.extend_from_slice(&row);
    }
    assert_eq!(
        exported.len(),
        corpus.len(),
        "export must cover the whole corpus"
    );

    // Bit-exactness of the export itself (F32 store, identity id map).
    for id in [0u32, 91, 400, 799] {
        let row = e.row_f32(id).unwrap();
        assert_eq!(
            row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            corpus[id as usize * dim..(id as usize + 1) * dim]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "exported row {id} must be bit-exact"
        );
    }

    // Rebuilt (test-side flat scan over the export) vs engine search: the
    // exported rows + reference scan must reproduce the engine's answer.
    for i in [3usize, 77, 250, 640] {
        let q = &corpus[i * dim..(i + 1) * dim];
        let engine_hits = e.search(q, 10).expect("engine search");
        let rebuilt = exact_topk(&exported, dim, q, 10);
        let got: std::collections::HashSet<u32> = engine_hits.hits.iter().map(|h| h.id).collect();
        let want: std::collections::HashSet<u32> = rebuilt.iter().map(|h| h.0).collect();
        assert_eq!(got, want, "query {i}: rebuilt-from-export scan diverged");
        for h in &engine_hits.hits {
            let d = rebuilt.iter().find(|r| r.0 == h.id).expect("id").1;
            assert!(
                (h.distance - d).abs() <= 1e-3,
                "distance drift on query {i}"
            );
        }
    }
}
