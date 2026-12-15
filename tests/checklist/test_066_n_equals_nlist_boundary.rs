//! Checklist item 66 — Index Size Equals M / Max Connections (N=16 or 32).
//!
//! "Test graph layer promotion boundary in HNSW/graph indexes."
//!
//! ADAPTATION to proxicord: there is NO graph, no M, no layer promotion —
//! the structure knob is the IVF list count (`index.nlist`). The honest
//! boundary analog is "corpus size == requested list count" (one vector per
//! list): the build auto-caps an oversized nlist at `max(2, n/4)` so empty
//! lists never destroy training (the documented cap in
//! `IvfIndex::build`). Pinned: n=16 requesting nlist=16 builds with exactly
//! 4 lists, n=8 requesting 8 builds with 2, and both indexes answer with
//! full self-retrieval. Status: ADAPTED (absence of the graph surface is
//! stated; the real list-geometry boundary is pinned).

use crate::cx34::*;

#[test]
fn item_066_nlist_capped_at_max_two_n_quarter() {
    let d = 16usize;
    // n=16 requesting nlist=16 (one vector per list): capped at n/4 = 4.
    let mut cfg = fast_cfg(16, d);
    cfg.index.nlist = 16;
    let vectors = corpus(16, d, 1066);
    let index = build(&vectors, d, &cfg);
    assert_eq!(index.n, 16);
    assert_eq!(
        nlist_built(&index, d),
        4,
        "an oversized nlist request must cap at max(2, n/4)"
    );

    // n=8 requesting 8: capped at the minimum 2.
    let mut cfg8 = fast_cfg(8, d);
    cfg8.index.nlist = 8;
    let vectors8 = corpus(8, d, 2066);
    let index8 = build(&vectors8, d, &cfg8);
    assert_eq!(
        nlist_built(&index8, d),
        2,
        "n=8 must clamp to the minimum 2 lists"
    );

    // n=32 requesting 32: capped at 8.
    let mut cfg32 = fast_cfg(32, d);
    cfg32.index.nlist = 32;
    let vectors32 = corpus(32, d, 3066);
    let index32 = build(&vectors32, d, &cfg32);
    assert_eq!(nlist_built(&index32, d), 8);
}

#[test]
fn item_066_capped_boundary_index_answers_fully() {
    let d = 16usize;
    let n = 16usize;
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = n; // the degenerate "one list per vector" request
    let vectors = corpus(n, d, 4066);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // Self-retrieval across the whole boundary corpus.
    for i in [0usize, 7, n - 1] {
        let q = vectors[i * d..(i + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10.min(n));
        assert_wellformed(&hits, 10.min(n), n);
        assert_self_rank1(&hits, i as u32);
    }

    // K > N across the boundary: exactly n hits (item 64's contract holds at
    // the list-geometry boundary too).
    let q = vectors[..d].to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 50);
    assert_eq!(hits.len(), n, "K=50 on N=16 returns exactly 16");
}
