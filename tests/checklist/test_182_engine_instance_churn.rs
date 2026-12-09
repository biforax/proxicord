//! Checklist item 182 — Connection / Client Handle Churn.
//!
//! N/A + ADAPTED: there are no connection/client handles (no network
//! server; the embedding surface is the in-process engine object). The
//! closest real churn surface: engine INSTANCE construction/destruction —
//! 200 ProxicordEngine create/drop cycles (each runs the full hardware
//! auto-tune + runtime plan) while a long-lived engine serves queries
//! concurrently. Pinned: (a) the churning engine instances never disturb
//! the live engine's answers (bit-identical); (b) the churn completes
//! cleanly (no leak wedge — bounded by construction).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_182_engine_instance_churn() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 182));
    let q = row(&corpus(n, dim, 182), dim, 9).to_vec();
    let baseline = engine.search(&q, 10).expect("baseline");
    let baseline_hits = baseline.hits.clone();

    std::thread::scope(|s| {
        // The churner: 200 construct/drop cycles.
        {
            s.spawn(move || {
                for i in 0..200 {
                    let cfg = small_config(n, dim);
                    let mut e =
                        ProxicordEngine::with_backend(cfg, proxicord::runtime::BackendKind::Cpu);
                    if i % 4 == 0 {
                        // Every 4th instance even builds + searches + drops.
                        // engine_build retries the (rare) cancel-window race.
                        engine_build(&mut e, synthetic(200, dim, 3, 1821 + i as u64), dim);
                        let _ = e.search(&vec![0.25f32; dim], 5).expect("churn search");
                    }
                    drop(e); // full runtime + plan teardown
                }
            });
        }
        // The live engine serves throughout.
        {
            let e = Arc::clone(&engine);
            let qq = q.clone();
            s.spawn(move || {
                for _ in 0..100 {
                    let r = e
                        .search(&qq, 10)
                        .unwrap_or_else(|err| panic!("live engine disturbed by churn: {err}"));
                    assert_eq!(
                        r.hits, baseline_hits,
                        "live answers must be bit-identical during instance churn"
                    );
                }
            });
        }
    });

    let post = engine.search(&q, 10).expect("post-churn");
    assert_eq!(post.hits, baseline.hits);
}
