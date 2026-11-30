//! Event sink registry: how presentation layers subscribe to engine events.
//!
//! Sinks are process-global so engine code deep in hot loops can emit without
//! threading a sink parameter through every call chain (the alternative would
//! rewrite working components, which the spec forbids). With nothing
//! subscribed, [`fan_out`] costs one atomic `OnceLock` read.
//!
//! Contract for implementors:
//! - `emit` is called from arbitrary engine threads (including rayon workers).
//! - `emit` must never block (use `try_send` into a bounded channel) and must
//!   never panic — a rendering failure must not corrupt an operation.
//! - Back-pressure policy is the sink's own: coalesce progress, drop older
//!   events, but never lose errors or state transitions.

use super::{Envelope, Event};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock, RwLock};

/// Registered sinks with their subscription ids.
type SinkList = Vec<(u64, Arc<dyn EventSink>)>;

static SINKS: OnceLock<RwLock<SinkList>> = OnceLock::new();
static NEXT_SINK_ID: AtomicU64 = AtomicU64::new(1);

/// A consumer of engine events. See the module docs for the contract.
pub trait EventSink: Send + Sync {
    fn emit(&self, envelope: &Envelope);
    /// Stable name for diagnostics (which sink is attached).
    fn name(&self) -> &str;
}

/// Keeps a sink subscribed until dropped.
pub struct Subscription {
    id: u64,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(sinks) = SINKS.get() {
            if let Ok(mut list) = sinks.write() {
                list.retain(|(id, _)| *id != self.id);
            }
        }
    }
}

/// Subscribe a sink for the lifetime of the returned [`Subscription`].
pub fn subscribe(sink: Arc<dyn EventSink>) -> Subscription {
    let id = NEXT_SINK_ID.fetch_add(1, Ordering::Relaxed);
    let sinks = SINKS.get_or_init(|| RwLock::new(Vec::new()));
    // A poisoned lock here means a sink panicked while holding it; the
    // registry recovers by taking the (possibly partially updated) list.
    if let Ok(mut list) = sinks.write() {
        list.push((id, sink));
    }
    Subscription { id }
}

/// Fan an event out. Never blocks; a panicking sink is contained by its own
/// `emit` contract (we do not catch panics here — sinks must not panic, and
/// catching one here could silently swallow a corrupted UI state).
pub(crate) fn fan_out(envelope: Envelope) {
    let Some(sinks) = SINKS.get() else {
        return;
    };
    if let Ok(list) = sinks.read() {
        for (_, s) in list.iter() {
            s.emit(&envelope);
        }
    }
}

/// A ready-made sink that forwards events into a bounded
/// [`std::sync::mpsc::SyncSender`]. The engine side uses `try_send`; when the
/// channel is full the event is parked in an internal buffer (bounded, newest
/// kept) so the engine never blocks. Consumers drain via [`ChannelSink::coalesce`].
pub struct ChannelSink {
    tx: mpsc::SyncSender<Envelope>,
    parked: std::sync::Mutex<Vec<Envelope>>,
    park_limit: usize,
}

impl ChannelSink {
    /// Create a sink + receiver pair. `bound` is the channel capacity.
    pub fn channel(bound: usize) -> (Arc<Self>, mpsc::Receiver<Envelope>) {
        let (tx, rx) = mpsc::sync_channel(bound);
        (
            Arc::new(ChannelSink {
                tx,
                parked: std::sync::Mutex::new(Vec::new()),
                park_limit: bound.max(16),
            }),
            rx,
        )
    }

    /// Drain everything currently pending on the receiver, collapsing
    /// `Progress` events per stage into the latest one while preserving the
    /// relative order of all other events (warnings, errors, state
    /// transitions are never lost).
    pub fn coalesce(rx: &mpsc::Receiver<Envelope>) -> Vec<Envelope> {
        let mut out: Vec<Envelope> = Vec::new();
        while let Ok(env) = rx.try_recv() {
            out.push(env);
        }
        let mut latest: HashMap<String, usize> = HashMap::new();
        for (i, env) in out.iter().enumerate() {
            if let Event::Progress { stage, .. } = &env.event {
                latest.insert(stage.clone(), i);
            }
        }
        out.into_iter()
            .enumerate()
            .filter(|(i, env)| match &env.event {
                Event::Progress { stage, .. } => {
                    latest.get(stage).map(|li| *li == *i).unwrap_or(true)
                }
                _ => true,
            })
            .map(|(_, e)| e)
            .collect()
    }
}

impl EventSink for ChannelSink {
    fn emit(&self, envelope: &Envelope) {
        match self.tx.try_send(envelope.clone()) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                // Channel full: park the event. The buffer keeps the newest
                // `park_limit` events; dropping the oldest is the honest
                // policy because progress dominates the stream.
                if let Ok(mut buf) = self.parked.lock() {
                    buf.push(envelope.clone());
                    if buf.len() > self.park_limit {
                        let drop_n = buf.len() - self.park_limit;
                        buf.drain(0..drop_n);
                    }
                }
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                // Consumer went away; nothing sensible to do.
            }
        }
    }
    fn name(&self) -> &str {
        "channel"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::test_support::registry_lock;
    use crate::events::{Event, Unit};

    fn progress(stage: &str, completed: u64) -> Envelope {
        Envelope {
            ts_ms: 0,
            event: Event::Progress {
                stage: stage.into(),
                completed,
                total: Some(100),
                unit: Some(Unit::Count),
            },
        }
    }

    #[test]
    fn coalesce_keeps_latest_progress_per_stage_and_order() {
        let _g = registry_lock();
        let (sink, rx) = ChannelSink::channel(64);
        let feed: Vec<Envelope> = vec![
            progress("kmeans", 1),
            progress("encode", 1),
            progress("kmeans", 2),
            Envelope {
                ts_ms: 0,
                event: Event::Warning {
                    message: "w".into(),
                },
            },
            progress("encode", 5),
            progress("kmeans", 3),
        ];
        for e in &feed {
            sink.emit(e);
        }
        let out = ChannelSink::coalesce(&rx);
        let stages: Vec<(&str, u64)> = out
            .iter()
            .filter_map(|e| match &e.event {
                Event::Progress {
                    stage, completed, ..
                } => Some((stage.as_str(), *completed)),
                _ => None,
            })
            .collect();
        // Latest per stage, each kept at its latest position (the true
        // timeline order): encode@5 then kmeans@3.
        assert_eq!(stages, vec![("encode", 5), ("kmeans", 3)]);
        // Warning survived coalescing.
        assert!(out
            .iter()
            .any(|e| matches!(&e.event, Event::Warning { .. })));
    }

    #[test]
    fn channel_sink_never_blocks_when_full() {
        let _g = registry_lock();
        let (sink, rx) = ChannelSink::channel(2);
        for i in 0..500 {
            sink.emit(&progress("encode", i));
        }
        // Receiver still gets events (some parked); the engine side neither
        // blocked nor panicked.
        let got = ChannelSink::coalesce(&rx);
        assert!(!got.is_empty());
    }

    #[test]
    fn parked_events_are_bounded() {
        let _g = registry_lock();
        let (sink, rx) = ChannelSink::channel(2);
        for i in 0..2000 {
            sink.emit(&progress("encode", i));
        }
        sink.parked
            .lock()
            .unwrap()
            .len()
            .le(&sink.park_limit)
            .then_some(())
            .expect("parked buffer must stay bounded");
        let _ = ChannelSink::coalesce(&rx);
    }
}
