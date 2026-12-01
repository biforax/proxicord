//! Checklist item 220 — Peak RSS Spike During Index Build.
//!
//! REAL (bounded) and measured in a HERMETIC CHILD PROCESS (the 221/231
//! child-leg pattern): process-wide peak RSS is meaningless in a parallel
//! suite, so the measured build (4000 x 32) runs ALONE — with a WARMUP
//! build first so the one-time runtime init (backend discovery, auto-tune,
//! arenas) stays out of the measured window. Pinned: no hidden
//! 2x-temporary-copy blowup — the measured build's peak delta < 512 MB and
//! the post-build delta < 128 MB (the corpus + index + working set is
//| ~2 MB here); the measured numbers are REPORTED.

use crate::cx689::*;

/// The child leg: runs alone in its own process; writes the RSS figures.
#[test]
fn item_220_peak_rss_child() {
    if !is_child_leg() {
        return;
    }
    let dim = 32;
    let n = 4000;
    let data = corpus(n, dim, 220);

    // Warmup: keep the one-time runtime init OUT of the measured window.
    {
        let mut warm = ProxicordEngine::new(small_config(n, dim));
        engine_build(&mut warm, data.clone(), dim);
        drop(warm);
    }
    let _ = rss_mb();
    let before = rss_mb();
    let before_peak = peak_rss_mb();

    let mut e = ProxicordEngine::new(small_config(n, dim));
    let result = e.build(data.clone(), dim).expect("measured build");
    let after = rss_mb();
    let peak = peak_rss_mb();
    drop(e);

    let out = std::env::var("PX_220_OUT").expect("figures path");
    std::fs::write(
        &out,
        format!(
            "before={before}\nafter={after}\npeak={peak}\nbefore_peak={before_peak}\nindex_bytes={}\n",
            result.index_bytes
        ),
    )
    .expect("write figures");
}

#[test]
fn item_220_peak_rss_during_build() {
    let dir = tempfile::tempdir().expect("tmp");
    let out = dir.path().join("figures220.txt");
    let out_str = out.to_string_lossy().to_string();
    let ok = run_child_leg(
        "item_220_peak_rss_child",
        &[("PX_220_OUT", out_str.as_str())],
        &[],
        180,
    );
    assert!(ok, "item 220: the peak-RSS child leg failed to run cleanly");

    let mut figs = std::collections::HashMap::new();
    for line in std::fs::read_to_string(&out).expect("figures file").lines() {
        if let Some((k, v)) = line.split_once('=') {
            figs.insert(k.to_string(), v.parse::<f64>().unwrap_or(0.0));
        }
    }
    let before = figs["before"];
    let after = figs["after"];
    let peak = figs["peak"];
    let before_peak = figs["before_peak"];
    let delta = peak - before_peak;
    println!(
        "item 220 (hermetic child): rss {before:.0}->{after:.0}MB peak-delta {delta:.1}MB, \
         index {} bytes",
        figs["index_bytes"] as u64
    );
    assert!(
        delta < 512.0,
        "build peak RSS delta {delta} MB — hidden temporary-copy blowup"
    );
    assert!(
        after - before < 128.0,
        "post-build RSS delta {} MB exceeds the fixture scale",
        after - before
    );
}
