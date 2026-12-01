//! Cluster configuration types.

use serde::{Deserialize, Serialize};
use std::net::SocketAddr;

/// Unique shard identifier (0-based).
pub type ShardId = usize;

/// Configuration for a single node in the cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Unique node identifier.
    pub id: String,
    /// TCP address to bind/connect on (e.g., "0.0.0.0:9000").
    pub addr: SocketAddr,
    /// Which shards this node hosts (a node can host multiple shards).
    pub shards: Vec<ShardId>,
}

/// Full cluster configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    /// All nodes in the cluster.
    pub nodes: Vec<NodeConfig>,
    /// Replication factor (1 = no replication, 2 = one replica per shard).
    pub replication: usize,
    /// Heartbeat interval in milliseconds.
    pub heartbeat_ms: u64,
    /// Number of shards total (max shard_id + 1).
    pub num_shards: usize,
}

impl ClusterConfig {
    /// Creates a simple single-node cluster (for testing).
    pub fn single_node(addr: SocketAddr) -> Self {
        Self {
            nodes: vec![NodeConfig {
                id: "node-0".to_string(),
                addr,
                shards: vec![0],
            }],
            replication: 1,
            heartbeat_ms: 5000,
            num_shards: 1,
        }
    }

    /// Creates a multi-node cluster with each node hosting one shard.
    pub fn multi_node(addrs: Vec<(String, SocketAddr)>) -> Self {
        let num_shards = addrs.len();
        let nodes = addrs
            .into_iter()
            .enumerate()
            .map(|(i, (id, addr))| NodeConfig {
                id,
                addr,
                shards: vec![i],
            })
            .collect();
        Self {
            nodes,
            replication: 1,
            heartbeat_ms: 5000,
            num_shards,
        }
    }

    /// Returns all addresses for a given shard (primary + replicas).
    pub fn shard_addresses(&self, shard: ShardId) -> Vec<SocketAddr> {
        self.nodes
            .iter()
            .filter(|n| n.shards.contains(&shard))
            .map(|n| n.addr)
            .collect()
    }

    /// Returns the primary address for a shard.
    pub fn shard_primary(&self, shard: ShardId) -> Option<SocketAddr> {
        self.shard_addresses(shard).into_iter().next()
    }

    /// Returns all unique node addresses.
    pub fn all_addresses(&self) -> Vec<SocketAddr> {
        self.nodes.iter().map(|n| n.addr).collect()
    }
}
