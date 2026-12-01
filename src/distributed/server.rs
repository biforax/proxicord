//! Production entry points for distributed search.
//!
//! # Quick Start
//!
//! ```text
//! // Worker node: load index, serve queries
//! serve_index("0.0.0.0:9000", "index.l2s", &cluster_config)?;
//!
//! // Client: search across cluster
//! let results = search_cluster(&query, 10, &cluster_config)?;
//! ```

use std::net::SocketAddr;
use std::sync::Arc;

use crate::engines::config::L2Config;

use super::adapter::{build_shard, IvfIndexShard};
use super::config::{ClusterConfig, ShardId};
use super::coordinator::{Coordinator, DistributedResult, DistributedStats};
use super::worker::{SearchableShard, WorkerNode};

/// Starts a distributed worker node that serves an index partition.
///
/// Loads the index from `index_path`, binds to `addr`, and serves
/// search requests in a loop. Blocks until the process is killed.
///
/// # Arguments
///
/// * `addr` - TCP address to bind (e.g., "0.0.0.0:9000")
/// * `vectors` - The raw vectors for this shard (row-major f32)
/// * `dim` - Vector dimension
/// * `shard_id` - This node's shard ID
/// * `global_offset` - Global vector ID offset for this shard
/// * `config` - Index configuration
///
/// # Example
///
/// ```ignore
/// use proxicord::distributed::server::serve_shard;
///
/// serve_shard(
///     "0.0.0.0:9000".parse().unwrap(),
///     &vectors,
///     128,
///     0,
///     0,
///     &config,
/// ).unwrap();
/// ```
pub fn serve_shard(
    addr: SocketAddr,
    vectors: &[f32],
    dim: usize,
    shard_id: ShardId,
    global_offset: u32,
    config: &L2Config,
) -> Result<(), String> {
    let shard = build_shard(vectors, dim, shard_id, global_offset, config)?;
    let shard_info = shard.info();
    eprintln!(
        "[server] shard {shard_id}: {} vectors, dim={}, nlist={}, building on {addr}",
        shard_info.n_vectors, shard_info.dim, shard_info.nlist
    );

    let shard_arc: Arc<dyn SearchableShard + Send + Sync> = Arc::new(shard);
    let cluster_config = ClusterConfig::single_node(addr);
    let worker = WorkerNode::new(addr, cluster_config, vec![shard_id]);

    worker
        .serve(move |_| Some(shard_arc.clone()))
        .map_err(|e| format!("server error: {e}"))
}

/// Starts a distributed worker node from a pre-built `IvfIndexShard`.
///
/// Use this when you've already built or loaded the shard index.
pub fn serve_shard_index(
    addr: SocketAddr,
    shard: IvfIndexShard,
    config: &ClusterConfig,
) -> Result<(), String> {
    let shard_info = shard.info();
    let shard_id = shard.shard_id();
    eprintln!(
        "[server] shard {shard_id}: {} vectors, dim={}, nlist={}, listening on {addr}",
        shard_info.n_vectors, shard_info.dim, shard_info.nlist
    );

    let shard_arc: Arc<dyn SearchableShard + Send + Sync> = Arc::new(shard);
    let worker = WorkerNode::new(addr, config.clone(), vec![shard_id]);

    worker
        .serve(move |_| Some(shard_arc.clone()))
        .map_err(|e| format!("server error: {e}"))
}

/// Searches a distributed cluster and returns the global top-K results.
///
/// Connects to all shards, sends the query in parallel, and merges results.
///
/// # Arguments
///
/// * `query` - Query vector
/// * `k` - Number of nearest neighbors
/// * `cluster_config` - Cluster configuration (addresses, shards)
///
/// # Returns
///
/// `(results, stats)` where results are sorted by distance ascending.
///
/// # Example
///
/// ```ignore
/// use proxicord::distributed::server::search_cluster;
///
/// let config = ClusterConfig::multi_node(vec![
///     ("s0".into(), "192.168.1.10:9000".parse().unwrap()),
///     ("s1".into(), "192.168.1.11:9000".parse().unwrap()),
/// ]);
///
/// let (results, stats) = search_cluster(&query, 10, &config).unwrap();
/// println!("Top-10: {:?}", results);
/// ```
pub fn search_cluster(
    query: &[f32],
    k: usize,
    cluster_config: &ClusterConfig,
) -> Result<(Vec<DistributedResult>, DistributedStats), String> {
    let coordinator = Coordinator::new(cluster_config.clone());
    coordinator
        .connect_all()
        .map_err(|e| format!("connect failed: {e}"))?;
    coordinator
        .search(query, k)
        .map_err(|e| format!("search failed: {e}"))
}

/// Builds a complete distributed cluster from raw vectors.
///
/// Partitions vectors across shards, builds an index per shard,
/// and returns the shards ready for serving.
///
/// # Arguments
///
/// * `vectors` - Row-major f32 vectors (`n * dim` elements)
/// * `dim` - Vector dimension
/// * `num_shards` - Number of shards
/// * `config` - Index configuration
///
/// # Returns
///
/// A `Vec<IvfIndexShard>` — one per shard, ready for `serve_shard_index`.
///
/// # Example
///
/// ```ignore
/// use proxicord::distributed::server::build_cluster;
///
/// let shards = build_cluster(&vectors, 128, 4, &config).unwrap();
/// for shard in &shards {
///     println!("Shard {}: {} vectors", shard.shard_id(), shard.size());
/// }
/// ```
pub fn build_cluster(
    vectors: &[f32],
    dim: usize,
    num_shards: usize,
    config: &L2Config,
) -> Result<Vec<IvfIndexShard>, String> {
    let n = vectors.len() / dim;
    eprintln!(
        "[build] partitioning {} vectors (dim={dim}) into {num_shards} shards",
        n
    );

    let shards = super::adapter::partition_and_build(vectors, dim, num_shards, config)?;

    for shard in &shards {
        eprintln!(
            "[build] shard {}: {} vectors, build_time={:.1}ms",
            shard.shard_id(),
            shard.size(),
            shard.info().build_ms
        );
    }

    Ok(shards)
}

/// Convenience: build and serve a complete cluster in one call.
///
/// Partitions vectors, builds indexes, and starts worker threads
/// for all shards. Returns handles to the worker threads.
///
/// # Arguments
///
/// * `vectors` - Row-major f32 vectors
/// * `dim` - Vector dimension
/// * `addrs` - TCP addresses for each shard (one per shard)
/// * `config` - Index configuration
///
/// # Returns
///
/// A `ClusterHandle` that can be used to query the cluster.
pub fn build_and_serve(
    vectors: &[f32],
    dim: usize,
    addrs: &[SocketAddr],
    config: &L2Config,
) -> Result<ClusterHandle, String> {
    let num_shards = addrs.len();
    let shards = build_cluster(vectors, dim, num_shards, config)?;

    let cluster_config = ClusterConfig::multi_node(
        addrs
            .iter()
            .enumerate()
            .map(|(i, &addr)| (format!("shard-{i}"), addr))
            .collect(),
    );

    // Start worker threads
    let mut handles = Vec::new();
    for (i, (shard, &addr)) in shards.into_iter().zip(addrs.iter()).enumerate() {
        let cfg = cluster_config.clone();
        let handle = std::thread::Builder::new()
            .name(format!("shard-{i}"))
            .spawn(move || {
                serve_shard_index(addr, shard, &cfg).ok();
            })
            .map_err(|e| format!("failed to spawn worker thread: {e}"))?;
        handles.push(handle);
    }

    // Wait for workers to start
    std::thread::sleep(std::time::Duration::from_millis(200));

    Ok(ClusterHandle {
        config: cluster_config,
        _handles: handles,
    })
}

/// Handle to a running distributed cluster.
///
/// Use `search()` to query the cluster.
pub struct ClusterHandle {
    config: ClusterConfig,
    _handles: Vec<std::thread::JoinHandle<()>>,
}

impl ClusterHandle {
    /// Searches the cluster and returns global top-K results.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
    ) -> Result<(Vec<DistributedResult>, DistributedStats), String> {
        search_cluster(query, k, &self.config)
    }

    /// Returns the cluster configuration.
    pub fn config(&self) -> &ClusterConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::{L2Config, QuantPlan};

    fn test_config() -> L2Config {
        let mut cfg = L2Config::default();
        cfg.index.nlist = 4;
        cfg.index.train_sample = 200;
        cfg.index.seed = 42;
        cfg.quant.plan = QuantPlan::Pq8;
        cfg.quant.subdim = 4;
        cfg.quant.pq_residual = true;
        cfg
    }

    #[test]
    fn build_cluster_returns_shards() {
        let dim = 4;
        let n = 50;
        let mut vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                vectors.push(i as f32 * 0.1 + d as f32 * 0.01);
            }
        }

        let config = test_config();
        let shards = build_cluster(&vectors, dim, 2, &config).unwrap();

        assert!(!shards.is_empty());
        let total: usize = shards.iter().map(|s| s.size()).sum();
        assert_eq!(total, n);
    }
}
