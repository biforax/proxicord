//! Checklist item 261 — Sorted Input Order vs Shuffled Input Order.
//!
//! REAL via `build_streaming_chunked` (the insertion-order lever the
//| engine actually has): the SAME corpus content is built twice — rows
//| fetched pre-sorted by first coordinate vs LCG-shuffled. Pinned: (a)
//| BOTH builds answer the exact-budget pipeline identically to brute
//| force (input order can never corrupt a full probe); (b) BOTH builds'
//| artifacts are self-consistent (exact-budget == the engine's exact
//| scan); (c) partial-budget recalls are REPORTED (the graph-quality
//| comparison — IVF list assignment is order-driven, so honest deltas are
//| reported, not asserted away).

use crate::cx689::*;

#[test]
fn item_261_sorted_vs_shuffled_order() {
    let dim = 16;
    let n = 1000;
    let vectors = corpus(n, dim, 261);

    // Order A: pre-sorted by first coordinate.
    let mut order_a: Vec<usize> = (0..n).collect();
    order_a.sort_by(|a, b| vectors[a * dim].partial_cmp(&vectors[b * dim]).unwrap());
    // Order B: LCG-shuffled.
    let mut s = 2611u64 | 1;
    let mut order_b = (0..n).collect::<Vec<usize>>();
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let j = ((s >> 33) as usize) % (i + 1);
        order_b.swap(i, j);
    }

    for (name, order) in [("sorted", order_a), ("shuffled", order_b)] {
        let cfg = fast_cfg(n, dim);
        let index = IvfIndex::build_streaming_chunked(
            n,
            dim,
            &cfg,
            RerankPrecision::F32,
            256,
            &|row_i, out| {
                let src = order[row_i];
                out.copy_from_slice(&vectors[src * dim..(src + 1) * dim]);
            },
        )
        .unwrap_or_else(|e| panic!("{name}: streaming build refused: {e}"));
        let built = nlist_built(&index, dim);
        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let budget = exact_budget(built, n);

        // (a) Exact-budget == brute force. The engine's public ids are the
        // BUILD positions (row_i of the fetch closure); map them back
        // through the presentation order before comparing with the
        // corpus-indexed ground truth.
        for &qi in &[0usize, n / 2, n - 1] {
            let q = row(&vectors, dim, qi).to_vec();
            let hits = search_exact(&index, &engine, &budget, &q, 10);
            let truth = brute_f64(&vectors, dim, &q, 10);
            let got: Vec<u32> = hits.iter().map(|h| order[h.0 as usize] as u32).collect();
            let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
            assert_eq!(got, want, "{name}: exact-budget diverged at {qi}");
            // (b) Self-consistency with the engine's exact scan (both sides
            // speak build positions).
            let bf = index.exact_search(&q, 10);
            let bf_ids: Vec<u32> = bf.iter().map(|h| h.0).collect();
            assert_eq!(
                hits.iter().map(|h| h.0).collect::<Vec<u32>>(),
                bf_ids,
                "{name}: exact-budget != exact scan"
            );
        }

        // (c) Partial-budget recall report.
        let bal = cfg.path_budget(ExecutionPath::Balanced);
        let mut recalls = Vec::new();
        for qi in (0..n).step_by(100) {
            let q = row(&vectors, dim, qi).to_vec();
            let (hits, _stats) = engine
                .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
                .expect("balanced");
            let truth = brute_f64(&vectors, dim, &q, 10);
            recalls.push(recall_at(
                &hits,
                &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
            ));
        }
        let avg = recalls.iter().sum::<f64>() / recalls.len() as f64;
        println!("item 261: {name} partial-budget recall avg={avg:.3} ({recalls:?})");
    }
}
