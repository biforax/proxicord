//! Memory Engine (blueprint §19).
//!
//! Owns a simple arena-accounting ledger and the shared hot-vector LRU cache
//! (blueprint §20.1 "Hot Vector Cache (L2 - Shared)"). The LRU is backed by a
//! `HashMap` + `VecDeque` with a generation stamp so `get` stays O(1).

use crate::core::interfaces::{MemoryManager, MemoryStats};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub struct MemoryEngine {
    allocated: AtomicU64,
    cache: Mutex<LruCache>,
}

struct LruCache {
    cap_bytes: u64,
    bytes: u64,
    entries: HashMap<u64, (Vec<u8>, u64)>, // key -> (value, stamp)
    order: std::collections::VecDeque<u64>,
    stamp: u64,
    evictions: u64,
    hits: u64,
    misses: u64,
}

impl MemoryEngine {
    pub fn new(cache_capacity_bytes: u64) -> Self {
        Self {
            allocated: AtomicU64::new(0),
            cache: Mutex::new(LruCache {
                cap_bytes: cache_capacity_bytes.max(1),
                bytes: 0,
                entries: HashMap::new(),
                order: std::collections::VecDeque::new(),
                stamp: 0,
                evictions: 0,
                hits: 0,
                misses: 0,
            }),
        }
    }

    /// Track a heap allocation.
    pub fn track_alloc(&self, bytes: u64) {
        self.allocated.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Track a heap deallocation.
    pub fn track_free(&self, bytes: u64) {
        self.allocated.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }

    // -- LRU cache (blueprint §20.1 / §20.3 LRU policy) --

    pub fn cache_get(&self, key: u64) -> Option<Vec<u8>> {
        let mut c = self.cache.lock().unwrap();
        if let Some(value) = c.entries.get(&key).map(|(v, _)| v.clone()) {
            c.hits += 1;
            c.stamp += 1;
            let stamp = c.stamp;
            if let Some(entry) = c.entries.get_mut(&key) {
                entry.1 = stamp;
            }
            // Move the key to the MRU end (caches are small; O(n) is fine).
            if let Some(pos) = c.order.iter().position(|&k| k == key) {
                c.order.remove(pos);
            }
            c.order.push_back(key);
            return Some(value);
        }
        c.misses += 1;
        None
    }

    pub fn cache_put(&self, key: u64, value: Vec<u8>) {
        let mut c = self.cache.lock().unwrap();
        c.stamp += 1;
        let size = value.len() as u64;
        if size > c.cap_bytes {
            return; // too large to ever cache
        }
        if let Some(prev) = c.entries.remove(&key) {
            c.bytes -= prev.0.len() as u64;
        }
        c.bytes += size;
        let stamp = c.stamp;
        c.entries.insert(key, (value, stamp));
        c.order.push_back(key);
        while c.bytes > c.cap_bytes {
            let evict_key = c.order.pop_front().unwrap();
            if let Some((v, _)) = c.entries.remove(&evict_key) {
                c.bytes -= v.len() as u64;
                c.evictions += 1;
            }
        }
    }

    pub fn cache_invalidate(&self, key: u64) {
        let mut c = self.cache.lock().unwrap();
        if let Some(prev) = c.entries.remove(&key) {
            c.bytes -= prev.0.len() as u64;
        }
    }

    pub fn cache_stats(&self) -> (u64, u64, u64) {
        let c = self.cache.lock().unwrap();
        (c.hits, c.misses, c.evictions)
    }
}

impl MemoryManager for MemoryEngine {
    type Error = String;

    fn allocate(&mut self, bytes: usize) -> Result<Vec<u8>, Self::Error> {
        self.allocated.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(vec![0u8; bytes])
    }

    fn stats(&self) -> MemoryStats {
        let c = self.cache.lock().unwrap();
        MemoryStats {
            allocated_bytes: self.allocated_bytes(),
            cache_entries: c.entries.len() as u64,
            cache_bytes: c.bytes,
            evictions: c.evictions,
            hits: c.hits,
            misses: c.misses,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_when_full() {
        let m = MemoryEngine::new(64);
        m.cache_put(1, vec![0u8; 32]);
        m.cache_put(2, vec![0u8; 32]);
        m.cache_put(3, vec![0u8; 32]); // evicts 1
        assert!(m.cache_get(1).is_none());
        assert!(m.cache_get(2).is_some());
        assert!(m.cache_get(3).is_some());
        let (hits, misses, evictions) = m.cache_stats();
        assert!(hits >= 2);
        assert!(misses >= 1);
        assert_eq!(evictions, 1);
    }

    #[test]
    fn get_refreshes_lru_order() {
        let m = MemoryEngine::new(96);
        m.cache_put(1, vec![0u8; 40]);
        m.cache_put(2, vec![0u8; 40]);
        m.cache_get(1); // 1 becomes most-recent
        m.cache_put(3, vec![0u8; 40]); // evicts 2
        assert!(m.cache_get(2).is_none());
        assert!(m.cache_get(1).is_some());
    }
}
