/// Quick verification that IVF-PQ gives perfect recall on small data.
/// This runs in seconds, not minutes.
fn main() {
    use proxicord::engines::ivf_pq::{IvfIndex, IvfConfig};
    use proxicord::engines::config::{L2Config, IndexConfig};
    use std::time::Instant;

    let dim = 128;
    let n_base = 50_000;
    let n_query = 100;
    let k = 10;

    println!("=== IVF-PQ Quick Verification ===\n");
    println!("  {n_base} vectors, {n_query} queries, dim={dim}, k={k}");

    // Generate random data
    let mut base: Vec<f32> = Vec::with_capacity(n_base * dim);
    let mut query: Vec<f32> = Vec::with_capacity(n_query * dim);
    let mut rng_state: u64 = 42;
    for _ in 0..(n_base + n_query) * dim {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
        base.push(((rng_state >> 33) as f32) / (1u32 << 31) as f32);
    }
    query = base[n_base * dim..(n_base + n_query) * dim].to_vec();

    // Build IVF-PQ with auto-scaled config
    let mut config = L2Config::default();
    // Scale nlist down for small dataset
    let max_nlist = (n_base as f64 / 4.0).sqrt() as usize;
    config.index.nlist = max_nlist.min(config.index.nlist);
    config.index.train_sample = (n_base as f64 * 0.5) as usize;
    
    println!("  nlist={}, train_sample={}", config.index.nlist, config.index.train_sample);
    
    println!("\nBuilding IVF-PQ index...");
    let t0 = Instant::now();
    let index = IvfIndex::build(&base, dim, &config).expect("build failed");
    println!("  Build: {:.2}s", t0.elapsed().as_secs_f64());
    println!("  Memory: {:.1}MB", index.memory_bytes() as f64 / 1024.0 / 1024.0);

    // Compute brute-force ground truth
    println!("\nComputing ground truth (brute force)...");
    let t0 = Instant::now();
    let mut gt_all: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n_query);
    for qi in 0..n_query {
        let q = &query[qi * dim..(qi + 1) * dim];
        let mut dists: Vec<(usize, f32)> = Vec::with_capacity(n_base);
        for bi in 0..n_base {
            let b = &base[bi * dim..(bi + 1) * dim];
            let d: f32 = q.iter().zip(b.iter()).map(|(a, c)| (a - c).powi(2)).sum();
            dists.push((bi, d));
        }
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        gt_all.push(dists[..k].to_vec());
    }
    println!("  GT: {:.2}s", t0.elapsed().as_secs_f64());

    // Test with different path budgets
    for (name, nprobe, rerank) in [("Fast", 64, 512), ("Balanced", 144, 1200), ("Safety", 512, 2000)] {
        let t0 = Instant::now();
        let mut total_recall = 0usize;
        for qi in 0..n_query {
            let q = &query[qi * dim..(qi + 1) * dim];
            let results = index.search_with_params(q, k, nprobe, rerank);
            let gt_set: std::collections::HashSet<usize> = gt_all[qi].iter().map(|(id, _)| *id).collect();
            let found = results.iter().filter(|(id, _)| gt_set.contains(id)).count();
            total_recall += found;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let recall = total_recall as f64 / (n_query * k) as f64;
        let qps = n_query as f64 / elapsed;
        let avg_us = elapsed * 1_000_000.0 / n_query as f64;
        println!("  {name:10} nprobe={nprobe:3} rerank={rerank:4} | recall@{k}={recall:.4} | QPS={qps:.0} | avg={avg_us:.0}us");
    }

    println!("\n=== Verification Complete ===");
}
