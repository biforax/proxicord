//! Checklist item 219 — Memory Fragmentation Stress (Churn Test).
//!
//! ADAPTED (bounded) and run in a HERMETIC CHILD PROCESS (the 221/231
//! child-leg pattern): a parallel suite shares one process RSS, so the
//! alternating-size churn measurement (the checklist's allocator-reuse
//! hunt) must run ALONE: 12 cycles of build(1500) -> drop -> build(600) ->
//! drop, per-cycle RSS sampled in the child. Pinned: final RSS growth vs
//! the first-cycle baseline < 128 MB and the late-cycle average < 128 MB
//! above baseline (a fragmentation ratchet would); measured numbers
//! REPORTED.

use crate::cx689::*;

/// The child leg: runs alone in its own process; writes the RSS samples.
#[test]
fn item_219_rss_samples_child() {
    if !is_child_leg() {
        return;
    }
    let dim = 16;
    let big = corpus(1500, dim, 2191);
    let small = corpus(600, dim, 2192);
    let q = row(&small, dim, 7).to_vec();

    let mut samples = Vec::new();
    for cycle in 0..12 {
        if cycle % 2 == 0 {
            let mut e = ProxicordEngine::new(small_config(1500, dim));
            engine_build(&mut e, big.clone(), dim);
            let _ = e.search(&q, 10).expect("big search");
            drop(e);
        } else {
            let mut e = ProxicordEngine::new(small_config(600, dim));
            engine_build(&mut e, small.clone(), dim);
            let _ = e.search(&q, 10).expect("small search");
            drop(e);
        }
        samples.push(rss_mb());
    }
    let out = std::env::var("PX_219_OUT").expect("samples path");
    let text: String = samples.iter().map(|v| format!("{v}\n")).collect();
    std::fs::write(&out, text).expect("write samples");
}

#[test]
fn item_219_fragmentation_churn_rss_bounded() {
    let dir = tempfile::tempdir().expect("tmp");
    let out = dir.path().join("samples219.txt");
    let out_str = out.to_string_lossy().to_string();
    let ok = run_child_leg(
        "item_219_rss_samples_child",
        &[("PX_219_OUT", out_str.as_str())],
        &[],
        180,
    );
    assert!(
        ok,
        "item 219: the RSS-samples child leg failed to run cleanly"
    );

    let samples: Vec<f64> = std::fs::read_to_string(&out)
        .expect("samples file")
        .lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .collect();
    assert_eq!(samples.len(), 12, "12 samples expected");
    let baseline = samples[0];
    let final_rss = samples[11];
    let late_avg: f64 = samples[6..].iter().sum::<f64>() / 6.0;
    println!(
        "item 219: RSS first={baseline:.0}MB final={final_rss:.0}MB late-avg={late_avg:.0}MB \
         (hermetic child)"
    );
    assert!(
        final_rss - baseline < 128.0,
        "churn ratcheted RSS: {baseline:.0} -> {final_rss:.0} MB"
    );
    assert!(
        late_avg - baseline < 128.0,
        "late-cycle RSS average {late_avg} drifted > 128 MB — fragmentation ratchet"
    );
}
