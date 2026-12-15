//! Checklist item 278 — Average Hop Count Audit.
//!
//! N/A (no graph hops) + the honest IVF invariant: per-query LIST/CELL
//| work is bounded — across 1000 queries the per-query `cells_searched`
//| and `lists_used` stats never spike pathologically (max <= 100x median,
//| the checklist's own anomaly envelope) and stay within the budget
//| ceiling. Measured averages/maxes REPORTED.

use crate::cx689::*;

#[test]
fn item_278_cells_lists_work_audit() {
    let dim = 16;
    let n = 1200;
    let engine = engine_cpu(n, dim, 278);
    let cv = corpus(n, dim, 278);

    let mut cells = Vec::new();
    let mut lists = Vec::new();
    for i in 0..1000 {
        let q = row(&cv, dim, (i * 37 + 3) % n).to_vec();
        let r = engine.search(&q, 10).expect("audit query");
        cells.push(r.stats.cells_searched);
        lists.push(r.stats.lists_used);
    }
    let median = |v: &mut Vec<usize>| {
        v.sort_unstable();
        v[v.len() / 2]
    };
    let cells_med = median(&mut cells);
    let lists_med = median(&mut lists);
    let cells_max = *cells.iter().max().unwrap();
    let lists_max = *lists.iter().max().unwrap();
    println!(
        "item 278: cells median={cells_med} max={cells_max}; lists median={lists_med} max={lists_max}"
    );
    assert!(
        (cells_max as f64) <= (cells_med.max(1) as f64) * 100.0,
        "cells_searched spiked 100x: median {cells_med} max {cells_max}"
    );
    assert!(
        (lists_max as f64) <= (lists_med.max(1) as f64) * 100.0,
        "lists_used spiked 100x: median {lists_med} max {lists_max}"
    );
    // Budget ceiling: probed lists can never exceed the built list count.
    let idx = engine.clone_index().expect("index");
    assert!(
        lists_max <= idx.nlist,
        "lists_used {} > nlist {}",
        lists_max,
        idx.nlist
    );
}
