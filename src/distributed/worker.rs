//! Worker node: serves a local IvfIndex partition over TCP.
//!
//! Each worker listens on a TCP port, accepts connections from the coordinator,
//! and executes search queries against its local index partition. Results are
//! serialized and sent back over the same connection.

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use super::config::{ClusterConfig, ShardId};
use super::protocol::{self, MsgType, SearchQuery, SearchResponse, SearchResult, ShardInfo};

/// A distributed worker node that serves an index partition.
pub struct WorkerNode {
    /// Address to listen on.
    addr: SocketAddr,
    /// Cluster configuration (for identification).
    config: ClusterConfig,
    /// This node's shard IDs.
    shard_ids: Vec<ShardId>,
}

impl WorkerNode {
    /// Creates a new worker node.
    pub fn new(addr: SocketAddr, config: ClusterConfig, shard_ids: Vec<ShardId>) -> Self {
        Self {
            addr,
            config,
            shard_ids,
        }
    }

    /// Serves search requests in a loop. Blocks until error or shutdown.
    ///
    /// `index_provider` is a closure that returns `(index, dim, nlist, build_ms)`
    /// for a given shard. This allows lazy index loading.
    pub fn serve<F>(&self, index_provider: F) -> io::Result<()>
    where
        F: Fn(ShardId) -> Option<Arc<dyn SearchableShard + Send + Sync>> + Send + Sync + 'static,
    {
        let listener = TcpListener::bind(self.addr)?;
        listener.set_nonblocking(false)?;

        eprintln!(
            "[worker] listening on {} for shards {:?}",
            self.addr, self.shard_ids
        );

        // Type-erase the closure into Arc<dyn Fn> so threads can use it
        let provider: Arc<
            dyn Fn(ShardId) -> Option<Arc<dyn SearchableShard + Send + Sync>> + Send + Sync,
        > = Arc::new(index_provider);

        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let provider = provider.clone();
                    let shard_ids = self.shard_ids.clone();
                    std::thread::spawn(move || {
                        if let Err(e) = handle_connection(stream, &provider, &shard_ids) {
                            // Connection errors are expected (client disconnects)
                            eprintln!("[worker] connection error: {e}");
                        }
                    });
                }
                Err(e) => {
                    eprintln!("[worker] accept error: {e}");
                }
            }
        }

        Ok(())
    }
}

/// Trait for anything that can execute a local search on a shard.
pub trait SearchableShard {
    /// Search this shard's index.
    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult>;

    /// Number of vectors in this shard.
    fn size(&self) -> usize;

    /// Return shard info.
    fn info(&self) -> ShardInfo;
}

/// Handles a single TCP connection from the coordinator.
fn handle_connection(
    mut stream: TcpStream,
    provider: &Arc<dyn Fn(ShardId) -> Option<Arc<dyn SearchableShard + Send + Sync>> + Send + Sync>,
    shard_ids: &[ShardId],
) -> io::Result<()> {
    // Set read/write timeouts (30 seconds for long searches)
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(std::time::Duration::from_secs(30)))?;

    loop {
        let (msg_type, payload) = match protocol::recv_message(&mut stream) {
            Ok(v) => v,
            Err(ref e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(e) => return Err(e),
        };

        match msg_type {
            MsgType::Query => {
                let query: SearchQuery = protocol::decode(&payload)?;
                handle_search_query(&mut stream, &query, provider, shard_ids)?;
            }
            MsgType::Heartbeat => {
                protocol::send(&mut stream, MsgType::Ok, &"alive".to_string())?;
            }
            MsgType::IndexInfo => {
                handle_index_info(&mut stream, provider, shard_ids)?;
            }
            _ => {
                protocol::send(
                    &mut stream,
                    MsgType::Error,
                    &"unknown message type".to_string(),
                )?;
            }
        }
    }
}

/// Execute a search query and send results back.
fn handle_search_query(
    stream: &mut TcpStream,
    query: &SearchQuery,
    provider: &Arc<dyn Fn(ShardId) -> Option<Arc<dyn SearchableShard + Send + Sync>> + Send + Sync>,
    shard_ids: &[ShardId],
) -> io::Result<()> {
    if query.query.len() != query.dim {
        protocol::send(stream, MsgType::Error, &"dimension mismatch".to_string())?;
        return Ok(());
    }

    let start = Instant::now();
    let mut all_results: Vec<SearchResult> = Vec::new();

    // Search all assigned shards
    for &shard_id in shard_ids {
        // Skip if shard filter doesn't include this shard
        if !query.shard_filter.is_empty() && !query.shard_filter.contains(&shard_id) {
            continue;
        }

        if let Some(shard) = provider(shard_id) {
            let mut results = shard.search(&query.query, query.k);
            all_results.append(&mut results);
        }
    }

    // Merge and keep top-K
    all_results.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    all_results.truncate(query.k);

    let search_time_us = start.elapsed().as_micros() as u64;
    let shard_size: usize = shard_ids
        .iter()
        .filter_map(|&sid| provider(sid).map(|s| s.size()))
        .sum();
    let response = SearchResponse {
        results: all_results,
        shard_id: shard_ids.first().copied().unwrap_or(0),
        shard_size,
        search_time_us,
    };

    protocol::send(stream, MsgType::Response, &response)
}

/// Send index info for all shards.
fn handle_index_info(
    stream: &mut TcpStream,
    provider: &Arc<dyn Fn(ShardId) -> Option<Arc<dyn SearchableShard + Send + Sync>> + Send + Sync>,
    shard_ids: &[ShardId],
) -> io::Result<()> {
    let infos: Vec<ShardInfo> = shard_ids
        .iter()
        .filter_map(|&sid| provider(sid).map(|s| s.info()))
        .collect();
    protocol::send(stream, MsgType::IndexInfoResponse, &infos)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In-memory shard for testing.
    struct TestShard {
        vectors: Vec<Vec<f32>>,
        dim: usize,
    }

    impl TestShard {
        fn new(vectors: Vec<Vec<f32>>) -> Self {
            let dim = vectors.first().map_or(0, |v| v.len());
            Self { vectors, dim }
        }
    }

    impl SearchableShard for TestShard {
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
                shard_id: 0,
                dim: self.dim,
                n_vectors: self.vectors.len(),
                nlist: 1,
                build_ms: 0.0,
            }
        }
    }

    #[test]
    fn test_shard_search_correctness() {
        let shard = TestShard::new(vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]);

        let results = shard.search(&[1.0, 0.0, 0.0], 2);
        assert_eq!(results.len(), 2);
        assert!((results[0].distance).abs() < 1e-6); // exact match
        assert_eq!(results[0].id, 0);
    }
}
