//! Checklist item 32 — Integer/Binary Metric Parity (if supported).
//!
//! "Verify Hamming/Jaccard distances match bit-by-bit XOR popcount."
//!
//! Adaptation to proxicord: no Hamming/Jaccard metric exists in the engine
//! (L2 is the only first-class metric; the binary store is a scan filter,
//! not a metric). There IS an exact algebraic identity available: for
//! {0,1}-valued vectors, squared L2 == Hamming distance == popcount(XOR),
//! coordinate by coordinate. The pin: the engine's measured d2 between
//! random binary vectors equals the externally computed popcount(XOR)
//! exactly, for every pair in a 32-row binary corpus at d=64. Status:
//! ADAPTED (no Hamming metric; the XOR-popcount parity is verified through
//! the documented L2 identity).

use crate::px_common::*;

#[test]
fn binary_vectors_l2_equals_xor_popcount_exactly() {
    let d = 64usize;
    let n = 32usize;
    // Random binary corpus (values strictly 0.0 / 1.0).
    let mut s = 32001u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            if (s >> 33) % 2 == 0 {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    let popcount = |a: usize, b: usize| -> u32 {
        row(&vectors, d, a)
            .iter()
            .zip(row(&vectors, d, b).iter())
            .map(|(x, y)| if x != y { 1u32 } else { 0u32 })
            .sum()
    };

    for i in 0..n {
        for j in 0..n {
            let d2 = index.rerank().dist(i as u32, row(&vectors, d, j));
            let hamming = popcount(i, j);
            assert!(
                (d2 - hamming as f32).abs() <= 1e-4,
                "binary d2({i},{j}) = {d2} must equal popcount(XOR) = {hamming} \
                 (the L2-Hamming identity)"
            );
        }
    }

    // Pipeline: the nearest binary neighbor is the minimum popcount row.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = row(&vectors, d, 5).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 8);
    assert_wellformed(&hits, 8, n);
    assert_self_rank1(&hits, 5);
    for h in &hits {
        assert!(
            h.1.fract() == 0.0,
            "binary distances must be integers: {}",
            h.1
        );
    }
}
