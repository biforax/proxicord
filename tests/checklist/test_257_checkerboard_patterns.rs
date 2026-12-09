//! Checklist item 257 — Checkerboard / Alternating Bit Vectors.
//!
//! REAL: max-entropy alternating ±1 patterns (random phase + 5% bit flips
//| to keep rows distinct), dim 32 — the quantization codebook stress the
//| checklist targets. Pinned: (a) self rank 1 with distance == 4 * (flip
//| count) exactly (the checkerboard L2 algebra); (b) exact-budget parity
//| with brute force over sampled queries.

use crate::cx689::*;

#[test]
fn item_257_checkerboard_patterns() {
    let dim = 32;
    let n = 512;
    let mut s = 2571u64 | 1;
    let mut vectors = Vec::with_capacity(n * dim);
    let mut flip_counts = Vec::with_capacity(n);
    for i in 0..n {
        let phase = i % 2;
        let mut flips = 0;
        let mut v = Vec::with_capacity(dim);
        for j in 0..dim {
            let base = if (j + phase) % 2 == 0 { 1.0 } else { -1.0 };
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut x = base;
            if ((s >> 33) as usize) % 20 == 0 {
                x = -x;
                flips += 1;
            }
            v.push(x);
        }
        flip_counts.push(flips);
        vectors.extend(v);
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Self rank 1 with the row's own vector (distance exactly 0) —
    // only for rows with UNIQUE content: zero-flip rows of the same phase
    // are EXACT duplicates of each other (a legitimate tie broken by id,
    // item 22's law), so self-retrieval is pinned on distinct rows only.
    let mut content_counts: std::collections::HashMap<Vec<u32>, usize> =
        std::collections::HashMap::new();
    for i in 0..n {
        let key: Vec<u32> = vectors[i * dim..(i + 1) * dim]
            .iter()
            .map(|f| f.to_bits())
            .collect();
        *content_counts.entry(key).or_insert(0) += 1;
    }
    for i in (0..n).step_by(61) {
        let q = vectors[i * dim..(i + 1) * dim].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        let key: Vec<u32> = q.iter().map(|f| f.to_bits()).collect();
        if content_counts[&key] == 1 {
            assert_self_rank1(&hits, i as u32);
            assert_eq!(hits[0].1, 0.0, "row {i}: self distance must be exactly 0");
        }
        let truth = brute_f64(&vectors, dim, &q, 5);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want_ids: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want_ids, "checkerboard query {i} diverged");
    }

    // (b) The checkerboard algebra: the distance from the IDEAL (unflipped)
    // phase pattern to a flipped row is exactly 4 * flip-count (each flipped
    // bit contributes (1 - (-1))^2 = 4 to the squared L2) — pinned at the
    // store-kernel level per row.
    for i in (0..n).step_by(61) {
        let phase = i % 2;
        let ideal: Vec<f32> = (0..dim)
            .map(|j| if (j + phase) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let d = index.rerank().dist(i as u32, &ideal);
        let want = 4.0f32 * flip_counts[i] as f32;
        assert!(
            (d - want).abs() < 1e-2,
            "row {i}: ideal-pattern distance {d} != 4 * {} flips",
            flip_counts[i]
        );
    }
}
