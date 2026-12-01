//! Checklist item 236 — Garbage Collection Pause Audit.
//!
//! N/A — Rust has no garbage collector (no GC pause exists to audit; the
//! engine releases memory through ordinary ownership drops). Executable
//! absence pin: neither capabilities nor the serialized config may name a
//! GC/garbage surface. The adjacent real question — drop-side latency
//! spikes during a query burst — is pinned executably: a build+drop cycle
//! interleave never exceeds a bounded pause (2 s guard).

use crate::cx689::assert_config_free_of;
use crate::cx689::*;

#[test]
fn item_236_no_gc_drop_burst_bounded() {
    assert_config_free_of(236, &["garbage", "gc pause", "gc generation"]);

    // Drop-side pause bound during a live query burst.
    let dim = 16;
    let n = 1200;
    let engine = engine_cpu(n, dim, 236);
    let q = vec![0.5f32; dim];
    let mut max_drop_ms = 0.0f64;
    for cycle in 0..10 {
        let t0 = std::time::Instant::now();
        let mut victim = ProxicordEngine::new(small_config(n, dim));
        engine_build(&mut victim, synthetic(600, dim, 3, 2361 + cycle), dim);
        drop(victim); // full teardown (the "GC pause" analog)
        max_drop_ms = max_drop_ms.max(t0.elapsed().as_secs_f64() * 1000.0);
        let _ = engine.search(&q, 10).expect("burst query between drops");
    }
    println!("item 236: max build+drop pause {max_drop_ms:.1}ms across 10 cycles");
    assert!(
        max_drop_ms < 2000.0,
        "teardown pause {max_drop_ms}ms — a stop-the-world-scale stall in drop"
    );
}
