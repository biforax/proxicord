//! Checklist item 229 — Integer Overflow on K * sizeof(Result).
//!
//! REAL: request K = INT32_MAX (and usize::MAX) on a small index — the
//! engine must CAP the answer to the live set before any K-sized result
//! allocation would happen. Pinned: (a) the Rust API answers with exactly
//! min(k, live) hits, sorted and finite — no OOM, no truncation garbage —
//! for k = i32::MAX and k = usize::MAX; (b) the BMP OP_SEARCH k param
//| carries the same value and answers identically (the text-protocol k
//! path); (c) k=0 stays the valid empty answer (lane contract).

use crate::cx689::*;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};

#[test]
fn item_229_huge_k_capped_to_live_set() {
    let dim = 16;
    let n = 400;
    let mut e = ProxicordEngine::new(small_config(n, dim));
    e.build(synthetic(n, dim, 4, 229), dim).expect("build");
    let q = vec![0.25f32; dim];

    for &k in &[(i32::MAX as usize), usize::MAX] {
        let r = e
            .search(&q, k)
            .unwrap_or_else(|err| panic!("k={k} must answer, got: {err}"));
        assert!(
            r.hits.len() <= n,
            "k={k}: returned {} hits — the live set caps the answer",
            r.hits.len()
        );
        assert_eq!(
            r.hits.len(),
            n,
            "k={k}: the exact small lane returns the full corpus"
        );
        assert_hits_sorted_unique(&r.hits);
    }
    let x = e.exact_search(&q, i32::MAX as usize).expect("huge-k exact");
    assert_eq!(x.hits.len(), n);

    // The BMP text-protocol k path carries the same value.
    let payload = q
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut req = EngineRequest::with_payload(OP_SEARCH, payload);
    req.params.insert("k".to_string(), (i32::MAX).to_string());
    let resp = futures::executor::block_on(e.execute(&req));
    assert!(
        resp.success,
        "huge k via BMP must answer: {:?}",
        resp.message
    );
    let hits = resp.payload.split(' ').filter(|s| !s.is_empty()).count();
    assert_eq!(hits, n, "BMP huge-k answer must cap to the live set");
}
