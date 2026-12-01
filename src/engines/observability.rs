//! Observability Engine (blueprint §29).
//!
//! Lock-free counters + a bounded latency histogram + a bounded event ring.
//! All queries on the critical path record into per-query traces which are
//! folded into the aggregates (blueprint §29.3).

use crate::core::interfaces::{MetricsSnapshot, Observability, Trace};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

/// Histogram buckets in microseconds (covers the stretch targets:
/// p95 < 350 us, p99 < 450 us on SIFT1M).
const HIST_BUCKETS_US: [u64; 16] = [
    10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 750, 1000, 2500, 10_000,
];

pub struct ObservabilityEngine {
    counters: std::sync::Mutex<Vec<(String, u64)>>,
    gauges: std::sync::Mutex<Vec<(String, f64)>>,
    hist: std::sync::Mutex<Histogram>,
    events: std::sync::Mutex<VecDeque<(String, String, String)>>,
    started: Instant,
}

#[derive(Default)]
struct Histogram {
    name: String,
    buckets: Vec<u64>,
    count: u64,
    sum_us: u64,
    max_us: u64,
}

impl Default for ObservabilityEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ObservabilityEngine {
    pub fn new() -> Self {
        Self {
            counters: Mutex::new(Vec::new()),
            gauges: Mutex::new(Vec::new()),
            hist: Mutex::new(Histogram {
                name: "query_latency_us".into(),
                buckets: vec![0; HIST_BUCKETS_US.len()],
                count: 0,
                sum_us: 0,
                max_us: 0,
            }),
            events: Mutex::new(VecDeque::with_capacity(2048)),
            started: Instant::now(),
        }
    }

    pub fn incr(&self, name: &str, by: u64) {
        let mut c = self.counters.lock().unwrap();
        if let Some((_, v)) = c.iter_mut().find(|(n, _)| n == name) {
            *v += by;
        } else {
            c.push((name.to_string(), by));
        }
    }

    pub fn gauge(&self, name: &str, value: f64) {
        let mut g = self.gauges.lock().unwrap();
        if let Some((_, v)) = g.iter_mut().find(|(n, _)| n == name) {
            *v = value;
        } else {
            g.push((name.to_string(), value));
        }
    }

    pub fn observe_latency_us(&self, us: u64) {
        let mut h = self.hist.lock().unwrap();
        h.count += 1;
        h.sum_us += us;
        h.max_us = h.max_us.max(us);
        for (i, &b) in HIST_BUCKETS_US.iter().enumerate() {
            if us <= b {
                h.buckets[i] += 1;
                break;
            }
        }
    }

    /// Percentile latency in microseconds (0..=100).
    pub fn percentile_us(&self, pct: usize) -> u64 {
        let h = self.hist.lock().unwrap();
        if h.count == 0 {
            return 0;
        }
        let target = (h.count as f64 * pct as f64 / 100.0).ceil() as u64;
        let mut acc = 0u64;
        for (i, &b) in HIST_BUCKETS_US.iter().enumerate() {
            acc += h.buckets[i];
            if acc >= target {
                return b;
            }
        }
        h.max_us
    }

    pub fn mean_us(&self) -> f64 {
        let h = self.hist.lock().unwrap();
        if h.count == 0 {
            return 0.0;
        }
        h.sum_us as f64 / h.count as f64
    }

    pub fn count(&self) -> u64 {
        self.hist.lock().unwrap().count
    }

    pub fn record_event(&self, name: &str, detail: &str) {
        let mut ev = self.events.lock().unwrap();
        if ev.len() >= 2048 {
            ev.pop_front();
        }
        ev.push_back((name.to_string(), detail.to_string(), iso_now()));
    }

    pub fn uptime_secs(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
}

impl Observability for ObservabilityEngine {
    type Error = String;

    fn record_metric(&self, name: &str, value: f64) -> Result<(), Self::Error> {
        self.gauge(name, value);
        Ok(())
    }

    fn record_event(&self, name: &str, detail: &str) -> Result<(), Self::Error> {
        self.record_event(name, detail);
        Ok(())
    }

    fn start_trace(&self, query_id: u64) -> Trace {
        Trace {
            query_id,
            started_at: Instant::now(),
            stages_us: Vec::new(),
        }
    }

    fn finish_trace(&self, trace: Trace) -> Result<(), Self::Error> {
        let total = trace.started_at.elapsed().as_micros() as u64;
        self.observe_latency_us(total);
        self.incr("queries_total", 1);
        for (stage, us) in &trace.stages_us {
            self.incr(&format!("stage_{stage}_us_total"), *us);
        }
        Ok(())
    }

    fn snapshot(&self) -> MetricsSnapshot {
        let counters = self.counters.lock().unwrap().clone();
        let gauges = self.gauges.lock().unwrap().clone();
        let h = self.hist.lock().unwrap();
        let events = self.events.lock().unwrap().clone();
        MetricsSnapshot {
            counters,
            gauges,
            histogram: vec![(h.name.clone(), h.buckets.clone(), h.count)],
            events: events.into_iter().collect(),
        }
    }
}

/// UTC ISO-8601 timestamp (dependency-free civil-date conversion).
fn iso_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_histogram_percentiles() {
        let o = ObservabilityEngine::new();
        for i in 0..100 {
            o.observe_latency_us(100 + i * 2); // 100..298 us
        }
        let p50 = o.percentile_us(50);
        let p95 = o.percentile_us(95);
        let p99 = o.percentile_us(99);
        assert!((100..=250).contains(&p50));
        assert!(p95 > p50);
        assert!(p99 >= p95);
        assert_eq!(o.count(), 100);
    }

    #[test]
    fn events_ring_bounded() {
        let o = ObservabilityEngine::new();
        for i in 0..5000 {
            o.record_event("evt", &format!("{i}"));
        }
        let snap = o.snapshot();
        assert!(snap.events.len() <= 2048);
    }
}
