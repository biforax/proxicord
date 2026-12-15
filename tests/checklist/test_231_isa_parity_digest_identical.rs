//! Checklist item 231 — Instruction Set Fallback Parity.
//!
//! REAL (the engine's own ISA-dispatch lane): the `L2_CONSUME_SIMD` knob
//! switches the bounded scan's per-candidate consume loop between the
//! SIMD-filtered kernel and the scalar loop — documented bit-identical.
//! The knob's cache is PROCESS-GLOBAL read-once (`CONSUME_SIMD` AtomicU8,
//! first read wins), so in-process A/B is impossible; the two legs run as
//! CHILD PROCESSES of this test binary (fresh process, env set before any
//! search — the stress_concurrency env pattern, made hermetic): leg A runs
//! with the knob REMOVED (default ON), leg B with `L2_CONSUME_SIMD=0`
//! (scalar). Each leg runs the same seeded sweep and writes an id+distance
//! digest; the parent asserts the digests are BYTE-IDENTICAL — identical
//! recall AND identical distance bits across the ISA dispatch.

use crate::cx689::*;

/// The child leg: no-op in the ordinary suite; runs the sweep in child mode.
#[test]
fn item_231_digest_leg() {
    if !is_child_leg() {
        return;
    }
    let leg = std::env::var("PX_231_LEG").expect("leg id");
    let dim = 16;
    let n = 1200;
    let engine = engine_cpu(n, dim, 231);
    let cv = corpus(n, dim, 231);
    let mut digest = String::new();
    for qi in 0..40 {
        let q = row(&cv, dim, (qi * 37 + 5) % n).to_vec();
        let r = engine.search(&q, 10).expect("leg search");
        for h in &r.hits {
            digest.push_str(&format!("{}:{}\n", h.id, h.distance.to_bits()));
        }
    }
    let out = std::env::var("PX_231_OUT").expect("digest path");
    std::fs::write(format!("{out}.{leg}"), digest).expect("write digest");
}

#[test]
fn item_231_isa_parity_digest_identical() {
    let dir = tempfile::tempdir().expect("tmp");
    let out = dir.path().join("digest231").to_string_lossy().to_string();

    // Leg A: default lane (SIMD consume ON — the 2026-11-07 default flip).
    let out_str = out.as_str();
    let a_ok = run_child_leg(
        "item_231_digest_leg",
        &[("PX_231_LEG", "a"), ("PX_231_OUT", out_str)],
        &["L2_CONSUME_SIMD"],
        120,
    );
    // Leg B: scalar consume lane (`L2_CONSUME_SIMD=0`).
    let b_ok = run_child_leg(
        "item_231_digest_leg",
        &[
            ("PX_231_LEG", "b"),
            ("PX_231_OUT", out_str),
            ("L2_CONSUME_SIMD", "0"),
        ],
        &[],
        120,
    );
    assert!(a_ok && b_ok, "both ISA legs must run cleanly");

    let da = std::fs::read_to_string(format!("{out}.a")).expect("digest a");
    let db = std::fs::read_to_string(format!("{out}.b")).expect("digest b");
    assert_eq!(
        da.len(),
        db.len(),
        "digest sizes differ across the ISA lanes"
    );
    assert!(
        da == db,
        "FINDING CHECK (item 231): L2_CONSUME_SIMD=0 vs default produced \
         DIFFERENT digests — the SIMD consume lane broke bit-parity. Repro: \
         any built engine + 40 seeded queries, compare id:dist-bits digests."
    );
}
