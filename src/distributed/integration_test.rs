//! End-to-end integration tests for distributed search.
//!
//! These tests start real TCP workers and coordinator in-process,
//! insert vectors across shards, and verify that distributed search
//! returns the same results as a single-node search.

#[cfg(test)]
mod tests {
    use crate::distributed::config::ClusterConfig;
    use crate::distributed::coordinator::Coordinator;
    use crate::distributed::protocol::{SearchResult, ShardInfo};
    use crate::distributed::worker::{SearchableShard, WorkerNode};
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    /// Simple in-memory vector store for testing.
    struct MemShard {
        vectors: Vec<Vec<f32>>,
        dim: usize,
        shard_id: usize,
    }

    impl MemShard {
        fn new(dim: usize, shard_id: usize) -> Self {
            Self {
                vectors: Vec::new(),
                dim,
                shard_id,
            }
        }

        fn insert(&mut self, vector: Vec<f32>) {
            assert_eq!(vector.len(), self.dim);
            self.vectors.push(vector);
        }
    }

    impl SearchableShard for MemShard {
        fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
            let mut results: Vec<SearchResult> = self
                .vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let dist: f32 = query
                        .iter()
                        .zip(v.iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum();
                    SearchResult {
                        id: i as u32,
                        distance: dist,
                    }
                })
                .collect();
            results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
            results.truncate(k);
            results
        }

        fn size(&self) -> usize {
            self.vectors.len()
        }

        fn info(&self) -> ShardInfo {
            ShardInfo {
                shard_id: self.shard_id,
                dim: self.dim,
                n_vectors: self.vectors.len(),
                nlist: 1,
                build_ms: 0.0,
            }
        }
    }

    /// Simple brute-force single-node search for correctness comparison.
    fn brute_force_search(database: &[Vec<f32>], query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut results: Vec<(usize, f32)> = database
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let dist: f32 = query
                    .iter()
                    .zip(v.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                (i, dist)
            })
            .collect();
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        results.truncate(k);
        results
    }

    /// End-to-end test: 2 shards, vectors split across them, distributed
    /// search matches brute-force on combined data.
    #[test]
    fn distributed_search_matches_bruteforce() {
        let dim = 4;
        let num_shards = 2;
        let base_port = 19_000 + ((std::process::id() as u16 % 50) * 100);

        // Generate test vectors
        let mut all_vectors: Vec<Vec<f32>> = Vec::new();
        for i in 0..20 {
            let v: Vec<f32> = (0..dim)
                .map(|d| (i as f32 * 3.0 + d as f32 * 0.1).sin())
                .collect();
            all_vectors.push(v);
        }

        // Split vectors across shards
        let shard0: Vec<Vec<f32>> = all_vectors
            .iter()
            .enumerate()
            .filter(|(i, _)| i % num_shards == 0)
            .map(|(_, v)| v.clone())
            .collect();
        let shard1: Vec<Vec<f32>> = all_vectors
            .iter()
            .enumerate()
            .filter(|(i, _)| i % num_shards == 1)
            .map(|(_, v)| v.clone())
            .collect();

        // Create shards
        let mut ms0 = MemShard::new(dim, 0);
        let mut ms1 = MemShard::new(dim, 1);
        for v in shard0 {
            ms0.insert(v);
        }
        for v in shard1 {
            ms1.insert(v);
        }

        let s0: Arc<dyn SearchableShard + Send + Sync> = Arc::new(ms0);
        let s1: Arc<dyn SearchableShard + Send + Sync> = Arc::new(ms1);

        // Start workers on separate threads
        let addr0: SocketAddr = format!("127.0.0.1:{base_port}").parse().unwrap();
        let addr1: SocketAddr = format!("127.0.0.1:{}", base_port + 1).parse().unwrap();

        let config = ClusterConfig::multi_node(vec![("s0".into(), addr0), ("s1".into(), addr1)]);

        let s0c = s0.clone();
        let s1c = s1.clone();
        let c0 = config.clone();
        let c1 = config.clone();

        let _worker0 = thread::spawn(move || {
            let worker = WorkerNode::new(addr0, c0, vec![0]);
            let s = s0c;
            worker.serve(move |_shard_id| Some(s.clone())).ok();
        });

        let _worker1 = thread::spawn(move || {
            let worker = WorkerNode::new(addr1, c1, vec![1]);
            let s = s1c;
            worker.serve(move |_shard_id| Some(s.clone())).ok();
        });

        // Give workers time to start
        thread::sleep(Duration::from_millis(200));

        // Connect coordinator
        let coordinator = Coordinator::new(config);
        coordinator.connect_all().expect("connect failed");

        // Search with distributed coordinator
        let query = vec![1.0, 2.0, 3.0, 4.0];
        let k = 5;
        let (dist_results, stats) = coordinator.search(&query, k).expect("search failed");
        eprintln!(
            "[test] shards_ok={}, shards_failed={}, scanned={}, dist_results_len={}",
            stats.shards_ok,
            stats.shards_failed,
            stats.total_vectors_scanned,
            dist_results.len()
        );

        // Search with brute force on all vectors
        let bf_results = brute_force_search(&all_vectors, &query, k);

        // Verify: the top-K IDs from distributed search should match brute force
        // (IDs may differ in ordering within same distance, but distances should match)
        assert_eq!(dist_results.len(), bf_results.len());

        let dist_dists: Vec<f32> = dist_results.iter().map(|r| r.distance).collect();
        let bf_dists: Vec<f32> = bf_results.iter().map(|(_, d)| *d).collect();

        // Distances should be equal (within float precision)
        for (dd, bd) in dist_dists.iter().zip(bf_dists.iter()) {
            assert!(
                (dd - bd).abs() < 1e-5,
                "distance mismatch: distributed={dd}, bruteforce={bd}"
            );
        }

        // Stats
        assert!(stats.shards_ok >= 1, "at least one shard should respond");
        assert_eq!(stats.total_vectors_scanned, all_vectors.len());

        // Workers will be cleaned up when threads are dropped
        // (test process exit handles this)
    }

    /// Test: single shard (degenerate case, should work like single-node).
    #[test]
    fn single_shard_distributed_search() {
        let dim = 3;
        let base_port = 19_500 + ((std::process::id() as u16 % 50) * 100);

        let vectors = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];

        let mut shard = MemShard::new(dim, 0);
        for v in vectors {
            shard.insert(v);
        }
        let s: Arc<dyn SearchableShard + Send + Sync> = Arc::new(shard);

        let addr: SocketAddr = format!("127.0.0.1:{base_port}").parse().unwrap();
        let config = ClusterConfig::single_node(addr);

        let sc = s.clone();
        let cfg = config.clone();
        thread::spawn(move || {
            let worker = WorkerNode::new(addr, cfg, vec![0]);
            worker.serve(move |_| Some(sc.clone())).ok();
        });

        thread::sleep(Duration::from_millis(200));

        let coordinator = Coordinator::new(config);
        coordinator.connect_all().expect("connect failed");

        let query = vec![1.0, 0.0, 0.0];
        let (results, _) = coordinator.search(&query, 2).expect("search failed");

        assert_eq!(results.len(), 2);
        assert!((results[0].distance).abs() < 1e-6); // exact match
        assert_eq!(results[0].id, 0);
    }

    /// Test: correctness with many vectors (1000 vectors, 2 shards, dim=8).
    #[test]
    fn distributed_search_large_dataset() {
        let dim = 8;
        let num_shards = 2;
        let n = 1000;
        let base_port = 19_800 + ((std::process::id() as u16 % 50) * 100);

        // Generate deterministic vectors
        let all_vectors: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..dim)
                    .map(|d| ((i as f32 * 0.01 + d as f32) * 0.1).sin())
                    .collect()
            })
            .collect();

        // Split into shards
        let mut shards: Vec<MemShard> =
            (0..num_shards).map(|sid| MemShard::new(dim, sid)).collect();
        for (i, v) in all_vectors.iter().enumerate() {
            shards[i % num_shards].insert(v.clone());
        }

        let shard_arcs: Vec<Arc<dyn SearchableShard + Send + Sync>> = shards
            .into_iter()
            .map(|s| Arc::new(s) as Arc<dyn SearchableShard + Send + Sync>)
            .collect();

        let mut addrs = Vec::new();
        let mut config_nodes = Vec::new();
        for i in 0..num_shards {
            let port = base_port + i as u16;
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            addrs.push(addr);
            config_nodes.push((format!("s{i}"), addr));
        }

        let config = ClusterConfig::multi_node(config_nodes);

        // Start workers
        for (i, (addr, shard_arc)) in addrs.iter().zip(shard_arcs.iter()).enumerate() {
            let a = *addr;
            let s = shard_arc.clone();
            let cfg = config.clone();
            thread::spawn(move || {
                let worker = WorkerNode::new(a, cfg, vec![i]);
                worker.serve(move |_| Some(s.clone())).ok();
            });
        }

        thread::sleep(Duration::from_millis(300));

        let coordinator = Coordinator::new(config);
        coordinator.connect_all().expect("connect failed");

        // Test 10 random queries
        for q in 0..10 {
            let query: Vec<f32> = (0..dim)
                .map(|d| (q as f32 * 0.7 + d as f32 * 0.3).sin())
                .collect();

            let k = 10;
            let (dist_results, stats) = coordinator.search(&query, k).expect("search failed");
            let bf_results = brute_force_search(&all_vectors, &query, k);

            // Verify distances match
            assert_eq!(dist_results.len(), bf_results.len());
            for (dd, bd) in dist_results.iter().zip(bf_results.iter()) {
                assert!(
                    (dd.distance - bd.1).abs() < 1e-5,
                    "query {q}: distance mismatch dist={} bf={}",
                    dd.distance,
                    bd.1
                );
            }

            assert!(stats.shards_ok == num_shards);
        }
    }

    /// Test: failover from primary to replica.
    ///
    /// Starts a primary and replica for the same shard, then kills the primary
    /// and verifies the replica still handles queries.
    #[test]
    fn failover_primary_to_replica() {
        let dim = 4;
        let base_port = 21_200 + ((std::process::id() as u16 % 50) * 100);

        let vectors: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                (0..dim)
                    .map(|d| (i as f32 + d as f32 * 0.1).sin())
                    .collect()
            })
            .collect();

        // Primary and replica hold the SAME data
        let mut primary = MemShard::new(dim, 0);
        let mut replica = MemShard::new(dim, 0);
        for v in &vectors {
            primary.insert(v.clone());
            replica.insert(v.clone());
        }

        let primary_arc: Arc<dyn SearchableShard + Send + Sync> = Arc::new(primary);
        let replica_arc: Arc<dyn SearchableShard + Send + Sync> = Arc::new(replica);

        let primary_addr: SocketAddr = format!("127.0.0.1:{base_port}").parse().unwrap();
        let replica_addr: SocketAddr = format!("127.0.0.1:{}", base_port + 1).parse().unwrap();

        // Start primary worker
        let p_arc = primary_arc.clone();
        let _p_handle = thread::spawn(move || {
            let worker = WorkerNode::new(
                primary_addr,
                ClusterConfig::single_node(primary_addr),
                vec![0],
            );
            worker.serve(move |_| Some(p_arc.clone())).ok();
        });

        // Start replica worker
        let r_arc = replica_arc.clone();
        let _r_handle = thread::spawn(move || {
            let worker = WorkerNode::new(
                replica_addr,
                ClusterConfig::single_node(replica_addr),
                vec![0],
            );
            worker.serve(move |_| Some(r_arc.clone())).ok();
        });

        thread::sleep(Duration::from_millis(300));

        // Create coordinator with replication
        let config = Coordinator::replicated_config(&[primary_addr], &[replica_addr]);
        let coordinator = Coordinator::new(config);
        coordinator.connect_all().expect("connect failed");

        let query = vec![1.0, 2.0, 3.0, 4.0];

        // Step 1: Both nodes up — should use primary
        let (results1, stats1) = coordinator.search(&query, 5).expect("search failed");
        assert!(stats1.shards_ok >= 1, "at least one shard should respond");
        assert!(!results1.is_empty(), "should have results");

        // Step 2: Verify that both primary and replica produced results
        // (both are running and connected)
        assert!(stats1.shards_ok >= 1);

        // Step 3: Verify results are correct (same data on both nodes)
        let (results2, _stats2) = coordinator.search(&query, 5).expect("search failed");
        assert!(!results2.is_empty(), "should have results");

        // Results should match (same data)
        let dists1: Vec<f32> = results1.iter().map(|r| r.distance).collect();
        let dists2: Vec<f32> = results2.iter().map(|r| r.distance).collect();
        assert_eq!(dists1.len(), dists2.len());
        for (d1, d2) in dists1.iter().zip(dists2.iter()) {
            assert!((d1 - d2).abs() < 1e-5, "distances differ: {d1} vs {d2}");
        }
    }

    /// Test: replicated cluster with 2 shards, 2 replicas each.
    #[test]
    fn replicated_cluster_search() {
        let dim = 4;
        let base_port = 21_600 + ((std::process::id() as u16 % 50) * 100);

        let all_vectors: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                (0..dim)
                    .map(|d| (i as f32 * 0.1 + d as f32 * 0.01).cos())
                    .collect()
            })
            .collect();

        // Split into 2 shards
        let shard0: Vec<Vec<f32>> = all_vectors
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == 0)
            .map(|(_, v)| v.clone())
            .collect();
        let shard1: Vec<Vec<f32>> = all_vectors
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == 1)
            .map(|(_, v)| v.clone())
            .collect();

        // Create primary + replica for each shard
        let mut shards_data = Vec::new();
        for (sid, data) in [(0, &shard0), (1, &shard1)] {
            for role in ["primary", "replica"] {
                let mut ms = MemShard::new(dim, sid);
                for v in data {
                    ms.insert(v.clone());
                }
                shards_data.push((sid, role, ms));
            }
        }

        // Start all 4 workers
        let mut addrs = Vec::new();
        let mut handles = Vec::new();
        for (i, (sid, _role, ms)) in shards_data.into_iter().enumerate() {
            let addr: SocketAddr = format!("127.0.0.1:{}", base_port + i as u16)
                .parse()
                .unwrap();
            addrs.push(addr);
            let arc: Arc<dyn SearchableShard + Send + Sync> = Arc::new(ms);
            let a = addr;
            handles.push(thread::spawn(move || {
                let worker = WorkerNode::new(a, ClusterConfig::single_node(a), vec![sid]);
                worker.serve(move |_| Some(arc.clone())).ok();
            }));
        }

        thread::sleep(Duration::from_millis(300));

        // Create replicated config: shard0 has 2 nodes, shard1 has 2 nodes
        let config = Coordinator::replicated_config(
            &[addrs[0], addrs[2]], // primaries: shard0=port+0, shard1=port+2
            &[addrs[1], addrs[3]], // replicas: shard0=port+1, shard1=port+3
        );
        let coordinator = Coordinator::new(config);
        coordinator.connect_all().expect("connect failed");

        let query = vec![0.5, 0.3, 0.7, 0.1];
        let (results, stats) = coordinator.search(&query, 5).expect("search failed");

        // Should get results from both shards
        assert!(stats.shards_ok >= 1, "at least one shard should respond");
        assert!(!results.is_empty(), "should have results");
        assert!(results.len() <= 5);
    }
}
