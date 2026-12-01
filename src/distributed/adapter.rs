//! Adapter: wraps Proxicord's `IvfIndex` with the `SearchableShard` trait
//! so it can be used in the distributed worker.
//!
//! # Production Flow
//!
//! ```text
//! 1. Build IvfIndex on full dataset (single machine)
//! 2. Partition vectors across N shards
//! 3. Build IvfIndex per shard
//! 4. Start WorkerNode per shard
//! 5. Coordinator routes queries → scatter-gather → global top-K
//! ```

use crate::core::types::{ExecutionPath, PathBudget};
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::RetrievalEngine;

use super::config::ShardId;
use super::protocol::SearchResult;
use super::shard::assign_shard;
use super::worker::SearchableShard;

/// Wraps an `IvfIndex` with `SearchableShard` so it can serve
/// distributed search queries.
pub struct IvfIndexShard {
    index: IvfIndex,
    retrieval: RetrievalEngine,
    shard_id: ShardId,
    /// Global offset: the first global vector ID in this shard.
    /// Local ID 0 maps to global ID `global_offset`.
    global_offset: u32,
}

impl IvfIndexShard {
    /// Creates a new shard from a pre-built index.
    pub fn new(mut index: IvfIndex, shard_id: ShardId, global_offset: u32) -> Self {
        // `global_offset` remains the legacy constructor contract. Bind it into
        // the index's public-ID map once so every downstream result is already
        // globally addressable and cannot be translated twice.
        if global_offset != 0 && index.public_id(0) == Some(0) {
            if let Some(ids) = (0..index.n)
                .map(|row| {
                    u32::try_from(row)
                        .ok()
                        .and_then(|row| global_offset.checked_add(row))
                })
                .collect::<Option<Vec<_>>>()
            {
                index
                    .set_vector_ids(&ids)
                    .expect("validated global offset IDs");
            }
        }
        let retrieval = RetrievalEngine::default();
        Self {
            index,
            retrieval,
            shard_id,
            global_offset,
        }
    }

    /// Returns a reference to the underlying index.
    pub fn index(&self) -> &IvfIndex {
        &self.index
    }

    /// Returns the shard ID.
    pub fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    /// Returns the global offset for this shard.
    pub fn global_offset(&self) -> u32 {
        self.global_offset
    }

    /// Converts a local result (local ID) to a global result.
    fn to_global(&self, local: SearchResult) -> SearchResult {
        local
    }
}

impl SearchableShard for IvfIndexShard {
    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        if query.len() != self.index.dim || self.index.n == 0 {
            return Vec::new();
        }

        // Use the retrieval engine with default budget (Fast path)
        let budget = PathBudget {
            nprobe: self.index.nlist.min(32),
            candidate_top: k.min(256),
            rerank_top: k.min(256),
            max_scored_vectors: self.index.nlist.min(64) * k,
            time_budget_us: 0,
        };

        match self
            .retrieval
            .search(&self.index, query, k, &budget, ExecutionPath::Fast)
        {
            Ok((hits, _stats)) => hits
                .into_iter()
                .map(|(id, dist)| self.to_global(SearchResult { id, distance: dist }))
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    fn size(&self) -> usize {
        self.index.n
    }

    fn info(&self) -> super::protocol::ShardInfo {
        super::protocol::ShardInfo {
            shard_id: self.shard_id,
            dim: self.index.dim,
            n_vectors: self.index.n,
            nlist: self.index.nlist,
            build_ms: self.index.build_ms(),
        }
    }
}

/// Partitions raw vectors into N shards and builds an `IvfIndex` per shard.
///
/// Returns a `Vec<IvfIndexShard>` ready for distribution.
///
/// # Partitioning Strategy
///
/// Vectors are assigned to shards by `vector_id % num_shards`.
/// Each shard gets its own `IvfIndex` trained on its partition.
///
/// # Arguments
///
/// * `vectors` - Row-major f32 vectors (`n * dim` elements)
/// * `dim` - Dimension of each vector
/// * `num_shards` - Number of shards to partition into
/// * `config` - Index configuration (nlist, subdim, etc.)
pub fn partition_and_build(
    vectors: &[f32],
    dim: usize,
    num_shards: usize,
    config: &L2Config,
) -> Result<Vec<IvfIndexShard>, String> {
    if dim == 0 || !vectors.len().is_multiple_of(dim) {
        return Err("vector buffer length must be divisible by a positive dimension".to_string());
    }
    let n = vectors.len() / dim;
    if n == 0 {
        return Err("empty dataset".to_string());
    }
    if num_shards == 0 {
        return Err("num_shards must be > 0".to_string());
    }

    // Assign each vector to a shard
    let mut per_shard: Vec<Vec<f32>> = vec![Vec::new(); num_shards];
    for i in 0..n {
        let shard = assign_shard(i as u32, num_shards);
        let row = &vectors[i * dim..(i + 1) * dim];
        per_shard[shard].extend_from_slice(row);
    }

    // Build index per shard
    let mut shards = Vec::with_capacity(num_shards);
    for (shard_id, shard_vectors) in per_shard.iter().enumerate() {
        let n_shard = shard_vectors.len() / dim;
        if n_shard == 0 {
            continue;
        }

        // Adjust nlist for small shards
        let mut shard_config = config.clone();
        if shard_config.index.nlist > n_shard {
            shard_config.index.nlist = n_shard.max(2);
        }

        let index = IvfIndex::build(
            shard_vectors,
            dim,
            &shard_config,
            crate::engines::config::RerankPrecision::F32,
        )
        .map_err(|e| format!("shard {shard_id} build failed: {e}"))?;

        let global_ids: Vec<u32> = (0..n as u32)
            .filter(|&id| assign_shard(id, num_shards) == shard_id)
            .collect();
        let mut index = index;
        index
            .set_vector_ids(&global_ids)
            .map_err(|e| e.to_string())?;
        shards.push(IvfIndexShard::new(index, shard_id, 0));
    }

    Ok(shards)
}

/// Builds an `IvfIndexShard` from a subset of vectors (already partitioned).
///
/// Use this when you want to control the partitioning externally
/// (e.g., for load balancing or custom shard assignment).
pub fn build_shard(
    vectors: &[f32],
    dim: usize,
    shard_id: ShardId,
    global_offset: u32,
    config: &L2Config,
) -> Result<IvfIndexShard, String> {
    if dim == 0 || !vectors.len().is_multiple_of(dim) {
        return Err("vector buffer length must be divisible by a positive dimension".to_string());
    }
    let n = vectors.len() / dim;
    if n == 0 {
        return Err("empty shard".to_string());
    }

    let mut shard_config = config.clone();
    if shard_config.index.nlist > n {
        shard_config.index.nlist = n.max(2);
    }

    let index = IvfIndex::build(
        vectors,
        dim,
        &shard_config,
        crate::engines::config::RerankPrecision::F32,
    )
    .map_err(|e| format!("shard {shard_id} build failed: {e}"))?;

    Ok(IvfIndexShard::new(index, shard_id, global_offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::{L2Config, QuantPlan};

    fn test_config() -> L2Config {
        let mut cfg = L2Config::default();
        cfg.index.nlist = 4;
        cfg.index.train_sample = 500;
        cfg.index.seed = 42;
        cfg.quant.plan = QuantPlan::Pq8;
        cfg.quant.subdim = 4;
        cfg.quant.pq_residual = true;
        cfg
    }

    #[test]
    fn shard_search_returns_results() {
        let dim = 4;
        let n = 100;
        let mut vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                vectors.push((i as f32 * 0.1 + d as f32).sin());
            }
        }

        let config = test_config();
        let shard = build_shard(&vectors, dim, 0, 0, &config).unwrap();

        assert_eq!(shard.size(), n);
        assert_eq!(shard.index().dim, dim);

        let query = vec![0.5, 0.3, 0.7, 0.1];
        let results = shard.search(&query, 5);
        assert!(!results.is_empty());
        assert!(results.len() <= 5);

        // Results should have global IDs (starting from offset 0)
        for r in &results {
            assert!(r.id < n as u32);
            assert!(r.distance >= 0.0);
        }
    }

    #[test]
    fn partition_and_build_works() {
        let dim = 4;
        let n = 50;
        let num_shards = 3;
        let mut vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                vectors.push((i as f32 * 0.1 + d as f32).cos());
            }
        }

        let config = test_config();
        let shards = partition_and_build(&vectors, dim, num_shards, &config).unwrap();

        assert!(!shards.is_empty());
        assert!(shards.len() <= num_shards);

        // Total vectors across shards should equal n
        let total: usize = shards.iter().map(|s| s.size()).sum();
        assert_eq!(total, n);
    }

    #[test]
    fn shard_global_ids_are_correct() {
        let dim = 4;
        let n = 20;
        let mut vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                vectors.push(i as f32 + d as f32 * 0.01);
            }
        }

        let config = test_config();
        let shard = build_shard(&vectors, dim, 0, 0, &config).unwrap();

        // Search with exact match query
        let query: Vec<f32> = (0..dim).map(|d| 0.0 + d as f32 * 0.01).collect();
        let results = shard.search(&query, 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 0); // first vector should be closest
        assert!((results[0].distance).abs() < 0.01);
    }
}
