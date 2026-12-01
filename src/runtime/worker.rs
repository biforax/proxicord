//! Worker pool (blueprint §15.2 / §15.3).
//!
//! Each worker owns a FIFO job channel; the dispatcher round-robins submits
//! across workers (blueprint §21.4 "Work Distribution"). Jobs are `Send`
//! closures, so the pool is engine-agnostic.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::thread::JoinHandle;

pub type Job = Box<dyn FnOnce() + Send + 'static>;

pub struct WorkerPool {
    senders: Vec<Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
    next: AtomicUsize,
    size: usize,
}

impl WorkerPool {
    /// Create an unpinned pool of `size` workers (OS scheduler placement).
    pub fn new(size: usize) -> Self {
        Self::with_affinity(size, &[])
    }

    /// Create a pool whose workers are pinned round-robin onto `cores` (1:1
    /// when `workers <= cores.len()`, wraps otherwise). An empty `cores` list
    /// (or failed pinning) runs the OS scheduler's placement. Workers are
    /// pinned inside the spawned thread, so the affinity takes effect even
    /// when the pool is created off a pinned caller thread.
    pub fn with_affinity(size: usize, cores: &[usize]) -> Self {
        let size = size.max(1);
        let cores = cores.to_vec();
        let mut senders = Vec::with_capacity(size);
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let (tx, rx) = channel::<Job>();
            senders.push(tx);
            let pin = (!cores.is_empty()).then(|| cores[i % cores.len()]);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("proxicord-w{i}"))
                    .spawn(move || {
                        if let Some(cpu) = pin {
                            // Best-effort: a failed pin just runs unpinned.
                            let _ = crate::utils::cpu::set_thread_affinity(cpu);
                        }
                        while let Ok(job) = rx.recv() {
                            job();
                        }
                    })
                    .expect("spawn worker"),
            );
        }
        Self {
            senders,
            handles,
            next: AtomicUsize::new(0),
            size,
        }
    }

    /// Adaptive default pool (M6/M7): workers restricted to the affinity mask
    /// of the *whole* usable core set (efficiency-class ordered, LP tier
    /// excluded), so they migrate freely across every good core but never land
    /// on the slow tier. M6.1 sized the mask to the requested worker count to
    /// remove which-cores-were-used from the noise term, but on a loaded host
    /// that pinned a pass to a few (or one) contended core(s) with no way to
    /// migrate off them; M7 restores the full-set mask so the load spreads over
    /// the total usable CPU while the LP-core tail collapse stays avoided.
    /// `L2_PIN_WORKERS=0` disables pinning; `L2_WORKER_CORES` overrides the
    /// usable set. This is the production entry point used by the scheduler.
    pub fn new_adaptive(size: usize) -> Self {
        let (mask, usable) = if crate::utils::cpu::pinning_enabled() {
            crate::utils::cpu::worker_affinity_mask_for(size.max(1))
        } else {
            (0, 0)
        };
        // Cap at the usable set: extra threads on the excluded (LP) tier are
        // pure tail latency (measured 4-6x slower single-thread QPS).
        let size = if mask != 0 {
            size.max(1).min(usable)
        } else {
            size.max(1)
        };
        Self::spawn_pool(size, mask)
    }

    fn spawn_pool(size: usize, mask: usize) -> Self {
        let size = size.max(1);
        let mut senders = Vec::with_capacity(size);
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let (tx, rx) = channel::<Job>();
            senders.push(tx);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("proxicord-w{i}"))
                    .spawn(move || {
                        if mask != 0 {
                            // Best-effort: a failed pin just runs unpinned.
                            let _ = crate::utils::cpu::set_thread_affinity_mask(mask);
                        }
                        while let Ok(job) = rx.recv() {
                            job();
                        }
                    })
                    .expect("spawn worker"),
            );
        }
        Self {
            senders,
            handles,
            next: AtomicUsize::new(0),
            size,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Submit a job; returns false if the worker channel is closed (shutdown).
    pub fn submit(&self, job: Job) -> bool {
        let idx = self.next.fetch_add(1, Ordering::Relaxed) % self.senders.len();
        self.senders[idx].send(job).is_ok()
    }

    /// Shut the pool down: close the channels, then join the workers.
    pub fn shutdown(&mut self) {
        self.senders.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        // Best-effort: closing the senders lets workers exit on their own.
        self.senders.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn workers_execute_jobs() {
        let mut pool = WorkerPool::new_adaptive(4);
        let counter = Arc::new(AtomicUsize::new(0));
        for _ in 0..100 {
            let c = counter.clone();
            assert!(pool.submit(Box::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
            })));
        }
        // Wait for all jobs to drain.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(counter.load(Ordering::SeqCst), 100);
        pool.shutdown();
    }
}
