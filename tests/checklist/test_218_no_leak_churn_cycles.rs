//! Checklist item 218 — LeakSanitizer (LSan) / Valgrind Memcheck.
//!
//! N/A (toolchain: no LSan/Valgrind on this host) + SEMANTIC ADAPT through
//! the RSS ledger. The measurement runs in a HERMETIC CHILD PROCESS of this
//! test binary (the 221/231 child-leg pattern): a parallel suite shares one
//! process RSS, so an in-suite ledger would measure the neighbors too — the
//! child runs the 30 (bounded half-scale) build/populate/query/drop cycles
//! ALONE and writes the per-cycle RSS samples. Pinned: post-churn RSS
//! growth < 128 MB absolute AND late-cycle drift < 64 MB (a per-cycle leak
//! of a 600-vector index would blow far past it in a CLEAN process); the
//! measured numbers are REPORTED. Rust ownership makes a true leak
//! unreachable without `mem::forget` (never used here).

use crate::cx689::*;

/// The child leg: runs alone in its own process; writes the RSS samples.
#[test]
fn item_218_rss_ledger_child() {
    if !is_child_leg() {
        return; // ordinary suite run: no-op
    }
    let dim = 16;
    let n = 600;
    let data = corpus(n, dim, 218);
    let q = row(&data, dim, 5).to_vec();

    let _ = rss_mb(); // prime the probe
    let mut samples = Vec::new();
    for cycle in 0..30 {
        let mut e = ProxicordEngine::new(small_config(n, dim));
        engine_build(&mut e, data.clone(), dim);
        let r = e.search(&q, 10).expect("churn search");
        assert_eq!(r.hits.len(), 10, "cycle {cycle}: broken answers");
        let idx = e.clone_index().expect("clone");
        let _ = idx.exact_search(&q, 5);
        drop(e);
        drop(idx);
        samples.push(rss_mb());
    }
    let out = std::env::var("PX_218_OUT").expect("ledger path");
    let text: String = samples.iter().map(|v| format!("{v}\n")).collect();
    std::fs::write(&out, text).expect("write ledger");
}

#[test]
fn item_218_no_leak_churn_cycles() {
    let dir = tempfile::tempdir().expect("tmp");
    let out = dir.path().join("ledger218.txt");
    let out_str = out.to_string_lossy().to_string();
    let ok = run_child_leg(
        "item_218_rss_ledger_child",
        &[("PX_218_OUT", out_str.as_str())],
        &[],
        180,
    );
    assert!(
        ok,
        "item 218: the RSS-ledger child leg failed to run cleanly"
    );

    let samples: Vec<f64> = std::fs::read_to_string(&out)
        .expect("ledger file")
        .lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .collect();
    assert_eq!(samples.len(), 30, "30 samples expected");
    let before = samples[0];
    let after = samples[29];
    let growth = after - before;
    let early = samples[..10].iter().sum::<f64>() / 10.0;
    let late = samples[20..].iter().sum::<f64>() / 10.0;
    println!(
        "item 218: 30 build/drop cycles (hermetic child), RSS {before:.0} -> {after:.0} MB \
         (growth {growth:.1} MB; early-avg {early:.0} late-avg {late:.0})"
    );
    assert!(
        growth < 128.0,
        "RSS grew {growth} MB over 30 full lifecycle cycles — leak signature"
    );
    assert!(
        late - early < 64.0,
        "late-cycle RSS average drifted {late} vs {early} — per-cycle leak ratchet"
    );
}
