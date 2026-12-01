//! Cluster discovery and health monitoring.
//!
//! Tracks which nodes are alive, handles node join/leave events,
//! and provides cluster state for the coordinator.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::config::{ClusterConfig, ShardId};
use super::coordinator::Coordinator;

/// Health status of a single node.
#[derive(Debug, Clone)]
pub struct NodeHealth {
    pub addr: SocketAddr,
    pub shard_ids: Vec<ShardId>,
    pub alive: bool,
    pub last_heartbeat: Option<Instant>,
    pub latency_us: u64,
}

/// Cluster state snapshot.
#[derive(Debug, Clone)]
pub struct ClusterState {
    pub nodes: Vec<NodeHealth>,
    pub alive_count: usize,
    pub total_shards: usize,
    pub healthy_shards: usize,
}

/// Cluster discovery service.
///
/// Periodically sends heartbeats to all nodes and tracks their health.
/// Runs as a background thread.
pub struct ClusterDiscovery {
    config: ClusterConfig,
    state: Arc<Mutex<ClusterState>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// L2-009: set by `stop()` so the heartbeat thread's loop condition lets
    /// it exit; without it `stop()`'s `join()` blocks forever (the thread ran
    /// a bare `loop {}`). Relaxed suffices: it is only a termination signal
    /// with no data payload on either side.
    stop: Arc<AtomicBool>,
}

impl ClusterDiscovery {
    /// Creates a new discovery service but doesn't start monitoring yet.
    pub fn new(config: ClusterConfig) -> Self {
        let state = ClusterState {
            nodes: config
                .nodes
                .iter()
                .map(|n| NodeHealth {
                    addr: n.addr,
                    shard_ids: n.shards.clone(),
                    alive: false,
                    last_heartbeat: None,
                    latency_us: 0,
                })
                .collect(),
            alive_count: 0,
            total_shards: config.num_shards,
            healthy_shards: 0,
        };

        Self {
            config,
            state: Arc::new(Mutex::new(state)),
            handles: Mutex::new(Vec::new()),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Starts background health monitoring.
    ///
    /// Spawns a thread that periodically pings all nodes.
    pub fn start(&self, coordinator: Arc<Coordinator>) {
        let heartbeat_ms = self.config.heartbeat_ms;
        let state = self.state.clone();
        let stop = Arc::clone(&self.stop);
        let nodes: Vec<(String, SocketAddr, Vec<ShardId>)> = self
            .config
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.addr, n.shards.clone()))
            .collect();

        // L2-009: loop on the stop flag so `stop()` can join this thread;
        // a previous stop() clears the flag so start() remains restartable.
        self.stop.store(false, Ordering::Relaxed);
        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                for (id, addr, shard_ids) in &nodes {
                    let start = Instant::now();
                    let alive = coordinator.heartbeat(shard_ids[0]).unwrap_or(false);
                    let latency = start.elapsed().as_micros() as u64;

                    let mut s = state.lock().unwrap();
                    if let Some(node) = s.nodes.iter_mut().find(|n| n.addr == *addr) {
                        node.alive = alive;
                        node.last_heartbeat = Some(Instant::now());
                        node.latency_us = latency;
                    }

                    if alive {
                        eprintln!("[discovery] node {id} ({addr}) alive, latency={latency}µs");
                    } else {
                        eprintln!("[discovery] node {id} ({addr}) unreachable");
                    }
                }

                // Update aggregate stats
                {
                    let mut s = state.lock().unwrap();
                    s.alive_count = s.nodes.iter().filter(|n| n.alive).count();
                    s.healthy_shards = s
                        .nodes
                        .iter()
                        .filter(|n| n.alive)
                        .map(|n| n.shard_ids.len())
                        .sum();
                }

                thread::sleep(Duration::from_millis(heartbeat_ms));
            }
        });

        self.handles.lock().unwrap().push(handle);
    }

    /// Returns the current cluster state.
    pub fn state(&self) -> ClusterState {
        self.state.lock().unwrap().clone()
    }

    /// Returns only alive nodes.
    pub fn alive_nodes(&self) -> Vec<NodeHealth> {
        self.state().nodes.into_iter().filter(|n| n.alive).collect()
    }

    /// Returns shard IDs that are healthy.
    pub fn healthy_shards(&self) -> Vec<ShardId> {
        self.state()
            .nodes
            .iter()
            .filter(|n| n.alive)
            .flat_map(|n| n.shard_ids.iter().copied())
            .collect()
    }

    /// Stops all background monitoring threads.
    pub fn stop(&self) {
        // L2-009: signal the heartbeat loop first, then join. The thread
        // observes the flag within one heartbeat interval, so the join below
        // is bounded by `heartbeat_ms` instead of blocking forever.
        self.stop.store(true, Ordering::Relaxed);
        let mut handles = self.handles.lock().unwrap();
        for h in handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for ClusterDiscovery {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_initial_state() {
        let config = ClusterConfig::multi_node(vec![
            ("a".into(), "127.0.0.1:9100".parse().unwrap()),
            ("b".into(), "127.0.0.1:9101".parse().unwrap()),
        ]);
        let disc = ClusterDiscovery::new(config);
        let state = disc.state();
        assert_eq!(state.total_shards, 2);
        assert_eq!(state.alive_count, 0);
    }

    #[test]
    fn discovery_stop_returns() {
        // L2-009 (red): the heartbeat thread spawned by `start()` runs a bare
        // `loop {}` with no stop condition, so `stop()`/`Drop` blocks forever
        // on `join()`. Run stop() on a helper thread and require it to return
        // within a bounded time; the pre-fix code never returns, so this
        // fails closed instead of hanging the suite.
        let mut config =
            ClusterConfig::multi_node(vec![("a".into(), "127.0.0.1:9100".parse().unwrap())]);
        config.heartbeat_ms = 100;
        let coordinator = Arc::new(Coordinator::new(config.clone()));
        let disc = Arc::new(ClusterDiscovery::new(config));
        disc.start(coordinator);

        let stopper = Arc::clone(&disc);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            stopper.stop();
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(3))
            .expect("stop() must terminate the background monitoring thread");
    }
}
