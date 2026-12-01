fn main() {
    use proxicord::engines::config::{L2Config, RerankPrecision};
    use proxicord::engines::index::IvfIndex;
    use std::time::Instant;

    let dim = 128;
    let n = 50_000;
    let k = 10;

    let mut rng: u64 = 42;
    let next = |rng: &mut u64| -> f32 {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*rng >> 33) as f32) / (1u32 << 31) as f32
    };

    let base: Vec<f32> = (0..n * dim).map(|_| next(&mut rng)).collect();
    let query: Vec<f32> = (0..1000 * dim).map(|_| next(&mut rng)).collect();

    // P0 constructor path: the PQ geometry is shape-derived (any dim builds —
    // no blind subdim=8), with this smoke's explicit nlist / train overrides
    // applied on top (explicit overrides win by construction).
    let mut config = L2Config::from_shape(n, dim);
    config.index.nlist = 256;
    config.index.train_sample = 10000;

    let t0 = Instant::now();
    let index = IvfIndex::build(&base, dim, &config, RerankPrecision::F32).unwrap();
    let build_s = t0.elapsed().as_secs_f64();

    // Recall on 100 queries (exact_search)
    let mut total = 0usize;
    let t0 = Instant::now();
    for qi in 0..100 {
        let q = &query[qi * dim..(qi + 1) * dim];
        let mut dists: Vec<(u32, f32)> = (0..n)
            .map(|bi| {
                let b = &base[bi * dim..(bi + 1) * dim];
                let d: f32 = q.iter().zip(b.iter()).map(|(a, c)| (a - c).powi(2)).sum();
                (bi as u32, d)
            })
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let gt: std::collections::HashSet<u32> = dists[..k].iter().map(|(id, _)| *id).collect();

        let results = index.exact_search(q, k);
        let found = results.iter().filter(|(id, _)| gt.contains(id)).count();
        total += found;
    }
    let search_s = t0.elapsed().as_secs_f64();
    let recall = total as f64 / (100 * k) as f64;
    let qps = 100.0 / search_s;
    println!(
        "IVF-PQ | build={build_s:.1}s | recall@{k}={recall:.4} | QPS={qps:.0} | mem={:.1}MB",
        (index.ann_index_bytes() + index.rerank_store_bytes()) as f64 / 1048576.0
    );
}
