//! Checklist item 73 — Sparse / Huge 64-bit IDs (2^62, UINT64_MAX - 1).
//!
//! "Verify internal ID maps don't allocate dense arrays of size max_id."
//!
//! ADAPTATION to proxicord: the public id space is u32 (type-enforced; the
//! engine's u32 row-id capacity is a documented build gate), so 2^62 and
//! UINT64_MAX-1 are UNREPRESENTABLE at compile time — the 64-bit bomb
//! cannot be constructed. The representable extremes ARE pinned: sparse ids
//! (gaps up to 4 billion) including u32::MAX-1 build and search correctly,
//! and the count/size semantics stay O(n) — `index.n` is the row count (5),
//! never max_id+1; the id map is a HashMap (dense-array allocation is
//! structurally absent). Item 304 already pins the u32::MAX round-trip; this
//! file pins the SPARSE-id semantics around it. Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_073_sparse_huge_u32_ids_build_and_search() {
    let d = 8usize;
    // Sparse id set: adjacent rows, ids light-years apart. u32::MAX-1 is the
    // representable extreme (u32::MAX itself is pinned by item 304).
    let ids = [5u32, 70_000, 1_000_000_000, u32::MAX - 1, 42];
    let vectors = corpus(ids.len(), d, 1073);
    let index = IvfIndex::build_with_ids(
        &vectors,
        d,
        &ids,
        &fast_cfg(ids.len(), d),
        RerankPrecision::F32,
    )
    .unwrap_or_else(|e| panic!("sparse-id build refused: {e}"));

    // Count semantics: O(n) rows, never a dense max_id-sized structure.
    assert_eq!(index.n, 5, "the index holds 5 rows, not max_id+1");

    // Every sparse id maps to its row, both directions.
    for (row_i, &id) in ids.iter().enumerate() {
        assert_eq!(
            index.public_id(row_i as u32),
            Some(id),
            "public_id(row {row_i})"
        );
        assert_eq!(index.row_for_id(id), Some(row_i as u32), "row_for_id({id})");
    }

    // Search answers carry the sparse ids correctly (self-retrieval for the
    // extreme id).
    let extreme_row = 3usize; // id u32::MAX-1
    let q = vectors[extreme_row * d..(extreme_row + 1) * d].to_vec();
    let hits = index.exact_search(&q, 5);
    assert_eq!(
        hits[0].0,
        u32::MAX - 1,
        "the extreme sparse id is rank 1 for its own query"
    );
    assert!(hits[0].1.abs() < 1e-3, "self distance ~0");
    // And the f64 truth in the sparse id space agrees on the full top-5.
    let mut truth: Vec<(f64, u32)> = (0..ids.len())
        .map(|i| (l2sq_f64(row(&vectors, d, i), &q), ids[i] as u32))
        .collect::<Vec<_>>();
    truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let want: Vec<u32> = truth.iter().map(|t| t.1).collect();
    let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
    assert_eq!(got, want, "sparse-id answers must match the f64 truth");
}
