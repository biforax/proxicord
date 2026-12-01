#![allow(dead_code)]
//! Distributed vector search across multiple machines.
//!
//! # Architecture
//!
//! ```text
//! Client Query (dim=128, k=10)
//!     ↓
//! Coordinator (knows all shard addresses)
//!     ↓
//! Scatter: send query to N shards via TCP (parallel)
//!     ↓
//! Each shard: search local IvfIndex → return top-K
//!     ↓
//! Gather: coordinator merges N×K results → global top-K
//!     ↓
//! Return to client
//! ```
//!
//! # Sharding
//!
//! Vectors are partitioned by `vector_id % num_shards`. Each shard holds
//! a complete `IvfIndex` over its partition. The coordinator sends the
//! query to all shards in parallel and merges results.
//!
//! # Protocol
//!
//! All messages use a simple binary format:
//! - 1 byte: message type (QUERY=1, RESPONSE=2, HEARTBEAT=3, OK=4)
//! - 4 bytes: payload length (little-endian u32)
//! - N bytes: bincode-encoded payload
//!
//! # Usage
//!
//! ```ignore
//! // Start a worker node
//! let worker = WorkerNode::new("0.0.0.0:9000".parse()?);
//! worker.serve(index)?;
//!
//! // Start a coordinator
//! let coordinator = Coordinator::new(vec![
//!     "192.168.1.10:9000".parse()?,
//!     "192.168.1.11:9000".parse()?,
//! ]);
//! let results = coordinator.search(&query, 10)?;
//! ```

pub mod adapter;
pub mod config;
pub mod coordinator;
pub mod discovery;
pub mod protocol;
pub mod server;
pub mod shard;
pub mod worker;

pub use adapter::{build_shard, partition_and_build, IvfIndexShard};
pub use config::{ClusterConfig, NodeConfig, ShardId};
pub use coordinator::{Coordinator, DistributedResult, DistributedStats};
pub use discovery::ClusterDiscovery;
pub use server::{
    build_and_serve, build_cluster, search_cluster, serve_shard, serve_shard_index, ClusterHandle,
};
pub use worker::{SearchableShard, WorkerNode};

#[cfg(test)]
mod integration_test;
