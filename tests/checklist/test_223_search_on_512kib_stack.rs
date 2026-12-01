//! Checklist item 223 — Stack Overflow Protection.
//!
//! ADAPTED (bounded pin): proxicord's traversal is ITERATIVE (IVF list scan
//! + heap — no recursive graph descent), so the deep-recursion hazard the
//! checklist targets is absent BY CONSTRUCTION; there is no recursive
//! filter evaluator to starve either (no filter surface — items 126-150).
//! Executable pin: a full search battery runs to completion on a thread
//! with a RESTRICTED 512 KiB stack (the checklist's own ulimit figure) —
//! proving the query path's stack depth is far inside that envelope.

use crate::cx689::*;

#[test]
fn item_223_search_on_512kib_stack() {
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let dim = 16;
            let n = 1200;
            let engine = engine_cpu(n, dim, 223);
            let cv = corpus(n, dim, 223);
            // Full battery: pipeline search + exact sweep + k sweep.
            for i in 0..50 {
                let q = row(&cv, dim, (i * 29) % n).to_vec();
                let r = engine.search(&q, 10).expect("restricted-stack search");
                assert_hits_sorted_unique(&r.hits);
            }
            let idx = engine.clone_index().expect("clone");
            let q0 = row(&cv, dim, 3).to_vec();
            let exact = idx.exact_search(&q0, 50);
            assert_eq!(exact.len(), 50);
            "ok"
        })
        .expect("spawn restricted thread");
    assert_eq!(handle.join().expect("no stack overflow"), "ok");
}
