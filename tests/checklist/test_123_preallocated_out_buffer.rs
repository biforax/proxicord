//! Checklist item 123 — Query With Pre-Allocated Output Buffer.
//!
//! "If C/C++/Rust FFI is used, test caller-owned output buffer boundaries."
//!
//! ADAPTATION: the engine is safe Rust (no FFI pointer surface — absence
/// stated), and the real caller-owned output-buffer surface is the batch
/// scoring API: `RerankStore::dist_batch_prefetched(ids, query, out)` —
/// the caller allocates `out`, the engine fills it in place. Pinned: an
/// exact-length caller buffer receives every distance == the per-id
/// `dist` (bit-exact on the F32 store); an EMPTY ids slice with an empty
/// buffer is a no-op; and the partial-dimension variant
/// (`dist_partial_batch`) honors its dimensions contract (F32 store:
/// full-row distances; F16 store: a partial sample <= the full distance).
/// The length-mismatch guard is a debug_assert (a caller programming
/// contract), documented rather than exercised (it is profile-dependent).
/// Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_123_caller_buffer_contract() {
    let d = 8usize;
    let n = 64usize;
    // A corpus with distinct rows so distances are meaningful.
    let mut s = 1123u64;
    let vectors: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 4;
    cfg.index.kmeans_iters = 2;
    cfg.index.pq_iters = 2;
    let index = build(&vectors, d, &cfg);
    let store = index.rerank();
    let q = vec![0.25f32; d];
    let ids: Vec<u32> = (0..n as u32).collect();

    // The caller-owned buffer, exact length: every slot == the per-id dist.
    let mut out = vec![f32::NAN; n];
    store.dist_batch_prefetched(&ids, &q, &mut out);
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(
            out[i],
            store.dist(id, &q),
            "caller buffer slot {i} must equal dist(id {id}) exactly"
        );
    }

    // Empty ids + empty buffer: a no-op, never a panic.
    let empty_ids: Vec<u32> = Vec::new();
    let mut empty_out: Vec<f32> = Vec::new();
    store.dist_batch_prefetched(&empty_ids, &q, &mut empty_out);

    // The partial-dimension variant on the F32 store: full-row distances.
    let mut part = vec![0.0f32; 4];
    store.dist_partial_batch(&ids[..4], &q, d / 2, &mut part);
    for (i, &id) in ids.iter().take(4).enumerate() {
        assert_eq!(
            part[i],
            store.dist(id, &q),
            "F32 partial must equal the full distance"
        );
    }
}

#[test]
fn item_123_f16_partial_sample_is_bounded_by_the_full_distance() {
    let d = 8usize;
    let n = 64usize;
    let mut s = 3123u64;
    let vectors: Vec<f32> = (0..n * d).map(|_| lcg(&mut s) * 4.0).collect();
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 4;
    cfg.index.kmeans_iters = 2;
    cfg.index.pq_iters = 2;
    cfg.quant.rerank_precision = RerankPrecision::F16;
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F16)
        .unwrap_or_else(|e| panic!("F16 build refused: {e}"));
    let store = index.rerank();
    let q = vec![0.5f32; d];
    let ids: Vec<u32> = (0..8u32).collect();
    // Partial (half the dimensions) vs full: a squared-distance SAMPLE over
    // spread dimensions is a lower bound on the full sum (all terms >= 0).
    let mut part = vec![0.0f32; 8];
    store.dist_partial_batch(&ids, &q, d / 2, &mut part);
    for (i, &id) in ids.iter().enumerate() {
        let full = store.dist(id, &q);
        assert!(
            part[i] <= full + 1e-3 * (1.0 + full),
            "partial sample {} must not exceed the full distance {full}",
            part[i]
        );
        assert!(part[i] >= 0.0, "no negative distances");
    }
}
