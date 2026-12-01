//! Scheduler (blueprint §15.4 / §21.3).
//!
//! Submits query jobs to the worker pool, collects results into a shared map,
//! and exposes `submit / get_result / cancel / stats` (blueprint §15.4).

use crate::core::interfaces::{QueryId, SchedulerError, SchedulerStats};
use crate::core::types::{Priority, SearchResult};
use crate::runtime::worker::WorkerPool;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

type JobResult = Result<SearchResult, String>;

pub struct Scheduler {
    pool: Arc<WorkerPool>,
    results: Arc<Mutex<HashMap<QueryId, JobResult>>>,
    next_id: AtomicU64,
    stats: Mutex<SchedulerStats>,
    queue_capacity: usize,
}

impl Scheduler {
    pub fn new(workers: usize, queue_capacity: usize) -> Self {
        // M6: the adaptive pool pins workers to the efficiency-class-ordered
        // core list (LP tier excluded) and caps `workers` at the usable set;
        // `L2_PIN_WORKERS=0` / `L2_WORKER_CORES` override.
        Self {
            pool: Arc::new(WorkerPool::new_adaptive(workers)),
            results: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            stats: Mutex::new(SchedulerStats::default()),
            queue_capacity: queue_capacity.max(1),
        }
    }

    pub fn pool(&self) -> &Arc<WorkerPool> {
        &self.pool
    }

    /// Submit a query job; returns the assigned id.
    pub fn submit<F>(&self, priority: Priority, job: F) -> Result<QueryId, SchedulerError>
    where
        F: FnOnce() -> JobResult + Send + 'static,
    {
        let _ = priority;
        {
            let stats = self.stats.lock().unwrap();
            if stats.submitted - stats.completed >= self.queue_capacity as u64 {
                return Err(SchedulerError::QueueFull);
            }
        }
        let id = QueryId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let results = self.results.clone();
        self.stats.lock().unwrap().submitted += 1;
        let submitted = self.pool.submit(Box::new(move || {
            let outcome = job();
            results.lock().unwrap().insert(id, outcome);
        }));
        if !submitted {
            return Err(SchedulerError::Shutdown);
        }
        Ok(id)
    }

    /// Blocking fetch of a completed result.
    pub fn get_result(&self, id: QueryId) -> Result<SearchResult, SchedulerError> {
        let mut stats = self.stats.lock().unwrap();
        if let Some(outcome) = self.results.lock().unwrap().remove(&id) {
            match outcome {
                Ok(result) => {
                    stats.completed += 1;
                    Ok(result)
                }
                Err(e) => {
                    stats.failed += 1;
                    Err(SchedulerError::WorkerFailed(e))
                }
            }
        } else {
            Err(SchedulerError::NotFound(id))
        }
    }

    pub fn cancel(&self, id: QueryId) -> Result<(), SchedulerError> {
        self.results
            .lock()
            .unwrap()
            .insert(id, Err("cancelled".to_string()));
        self.stats.lock().unwrap().cancelled += 1;
        Ok(())
    }

    pub fn stats(&self) -> SchedulerStats {
        let stats = self.stats.lock().unwrap().clone();
        SchedulerStats {
            submitted: stats.submitted,
            completed: stats.completed,
            cancelled: stats.cancelled,
            failed: stats.failed,
            queue_depth: self.results.lock().unwrap().len(),
            active_workers: self.pool.size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_and_collect() {
        let sched = Scheduler::new(4, 100);
        let mut ids = Vec::new();
        for i in 0..20 {
            let id = sched
                .submit(Priority::Normal, move || {
                    Ok(SearchResult {
                        query_id: i as u64,
                        hits: vec![],
                        stats: Default::default(),
                    })
                })
                .unwrap();
            ids.push(id);
        }
        // Poll until all complete.
        let mut collected = 0;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while collected < ids.len() && std::time::Instant::now() < deadline {
            for id in &ids {
                if let Ok(result) = sched.get_result(*id) {
                    assert_eq!(result.query_id as usize + 1, id.0 as usize);
                    collected += 1;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(collected, ids.len(), "all jobs must complete");
        let stats = sched.stats();
        assert_eq!(stats.completed as usize, ids.len());
    }
}
