//! Exact ground truth for the calibration sample.
//!
//! The sweep measures recall@k against exact brute-force top-k over the
//! index's stored vectors — the retrievable universe. Plain sequential f64
//! accumulation, no SIMD reassociation: the same query, corpus and k give
//! bit-identical ground truth on every platform and every run. GT is
//! computed ONCE and reused by every grid point.

#![forbid(unsafe_code)]

use rayon::prelude::*;

/// Exact top-`k` neighbors of every query row in `queries` (`n_q × dim`)
/// against `corpus` (`n × dim`), squared-L2, ascending by distance
/// (ties broken by the lower row id — the scan order, deterministic).
///
/// f64 accumulation, sequential within each distance: platform-stable
/// ground truth. Panics never: `k == 0` or empty inputs yield empty result
/// sets; `dim == 0` yields zero distances (every vector is at distance 0 —
/// the engine rejects dim 0 upstream anyway).
pub fn exact_knn(corpus: &[f32], dim: usize, queries: &[f32], k: usize) -> Vec<Vec<(u32, f64)>> {
    let n = if dim == 0 { 0 } else { corpus.len() / dim };
    let n_q = if dim == 0 { 0 } else { queries.len() / dim };
    if n == 0 || n_q == 0 || k == 0 {
        return vec![Vec::new(); n_q];
    }
    (0..n_q)
        .into_par_iter()
        .map(|qi| {
            let q = &queries[qi * dim..(qi + 1) * dim];
            // Bounded top-k via a fixed-cap insertion (k is small: ≤ 1000).
            let mut best: Vec<(u32, f64)> = Vec::with_capacity(k.min(n));
            for bi in 0..n {
                let row = &corpus[bi * dim..(bi + 1) * dim];
                let mut d = 0.0f64;
                for j in 0..dim {
                    let diff = (q[j] - row[j]) as f64;
                    d += diff * diff;
                }
                insert_bounded(&mut best, bi as u32, d, k);
            }
            best
        })
        .collect()
}

/// Insert `(id, d)` into the ascending bounded list, keeping at most `k`.
#[inline]
fn insert_bounded(best: &mut Vec<(u32, f64)>, id: u32, d: f64, k: usize) {
    if best.len() == k && (d > best[k - 1].1 || (d == best[k - 1].1 && id > best[k - 1].0)) {
        return;
    }
    let pos = best
        .partition_point(|&(bid, bd)| bd < d || (bd == d && bid < id));
    best.insert(pos, (id, d));
    if best.len() > k {
        best.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_exact_topk_deterministically() {
        // Corpus: rows 0..4 on the line [0, 10, 20, 30, 40]; queries at 1
        // and 39 → GT order 0,1,2 and 4,3,2.
        let corpus: Vec<f32> = (0..5).map(|i| (i * 10) as f32).collect();
        let queries = vec![1.0f32, 39.0];
        let gt = exact_knn(&corpus, 1, &queries, 3);
        assert_eq!(gt[0], vec![(0, 1.0), (1, 81.0), (2, 361.0)]);
        assert_eq!(gt[1], vec![(4, 1.0), (3, 81.0), (2, 361.0)]);
        // Re-run: bit-identical.
        let gt2 = exact_knn(&corpus, 1, &queries, 3);
        assert_eq!(gt, gt2);
    }

    #[test]
    fn ties_break_by_lower_row_id() {
        let corpus = vec![1.0f32, 1.0, 1.0, 1.0];
        let gt = exact_knn(&corpus, 1, &[1.0f32], 2);
        assert_eq!(gt[0], vec![(0, 0.0), (1, 0.0)]);
    }

    #[test]
    fn degenerate_inputs_are_total() {
        assert!(exact_knn(&[], 1, &[1.0], 3)[0].is_empty());
        assert!(exact_knn(&[1.0, 2.0], 1, &[], 3).is_empty());
        assert!(exact_knn(&[1.0, 2.0], 1, &[1.0], 0)[0].is_empty());
        // k > n saturates at n.
        let gt = exact_knn(&[3.0f32, 1.0], 1, &[1.0], 10);
        assert_eq!(gt[0].len(), 2);
        assert_eq!(gt[0][0].0, 1);
    }
}
