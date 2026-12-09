//! Checklist item 292 — Float Precision Round-Trip in API.
//!
//! Insert float32 via the API, retrieve via get(id) — ADAPTED to the real
//! surfaces: (a) `row_f32(id)` must return BIT-EXACT stored vectors (F32
//! rerank store, including subnormal values), and (b) the BMP string
//! payload (Rust's shortest-round-trip Display) must carry floats through
//! text without losing a single bit.
//!
//! The subnormal-row ADD leg used to be a FINDING (F-CL-3, CLOSED
//! 2026-11-19): a successful `add_vectors_with_ids` call DEADLOCKED the
//! engine — the api evaluated `self.shadow_len()` (a READ acquire) while
//! still holding the index_mgr WRITE guard (src/api/mod.rs, non-reentrant
//! SRWLOCK on Windows). The fix captures the count from the manager under
//! the guard and emits after the drop; the bounded detector below is now a
//! positive completion pin (it re-red on any regression).

use crate::common::{small_config, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_292_float_roundtrip_bit_exact() {
    let dim = 16;
    let n = 400;
    let corpus = synthetic(n, dim, 50, 292);
    let mut e = ProxicordEngine::new(small_config(n, dim));
    crate::common::engine_build_locked(&mut e, corpus.clone(), dim);

    // (a) get(id) bit-exactness across the whole corpus.
    for id in 0..n as u32 {
        let row = e.row_f32(id).expect("stored row");
        for (d, (got, want)) in row
            .iter()
            .zip(corpus[id as usize * dim..(id as usize + 1) * dim].iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "id {id} dim {d}: stored value lost bits ({} vs {})",
                got,
                want
            );
        }
    }

    // (b) The BMP text payload: f32 Display is shortest-round-trip — every
    // corpus float, through text and back, must be the same bits.
    let mut bits_checked = 0usize;
    for v in &corpus {
        let text = v.to_string();
        let back: f32 = text.parse().expect("shortest repr must re-parse");
        assert_eq!(
            v.to_bits(),
            back.to_bits(),
            "value {v} round-tripped through '{text}' as {back}"
        );
        bits_checked += 1;
    }
    assert!(bits_checked > 0);

    // The F-CL-3 detector, now a positive completion pin: the with-ids
    // SUCCESS path must complete (pre-fix it self-deadlocked). A subnormal
    // row inserted through add_vectors (no explicit ids) round-trips
    // bit-exactly once merged; the with-ids path is pinned to work too.
    let sub: Vec<f32> = (0..dim)
        .map(|i| if i == 0 { 1e-40f32 } else { 0.0 })
        .collect();
    e.add_vectors(&sub, dim)
        .expect("add subnormal row (auto id 400)");
    e.merge_shadow().expect("merge the subnormal row");
    let row = e.row_f32(400).expect("subnormal row under the auto id");
    assert_eq!(
        row[0].to_bits(),
        1e-40f32.to_bits(),
        "subnormal value must survive the store bit-exactly"
    );

    let done = crate::common::completes_within(
        {
            let mut e2 = ProxicordEngine::new(small_config(n, dim));
            crate::common::engine_build_locked(&mut e2, synthetic(n, dim, 50, 2921), dim);
            let sub2: Vec<f32> = (0..dim)
                .map(|i| if i == 0 { 1e-40f32 } else { 0.0 })
                .collect();
            move || {
                // The honest with-ids batch: validated, mutated, emit — must
                // return (F-CL-3 fixed: emit happens after the guard drop).
                let _ = e2.add_vectors_with_ids(&sub2, &[401], dim);
            }
        },
        10,
    );
    assert!(
        done,
        "REGRESSION (F-CL-3, item 292): add_vectors_with_ids must COMPLETE on \
         success — src/api/mod.rs used to evaluate self.shadow_len() (an \
         index_mgr READ acquire) while the index_mgr WRITE guard was still \
         held (non-reentrant SRWLOCK). The fix captures the count from the \
         manager under the guard and emits after the drop. Repro: build any \
         engine, call add_vectors_with_ids(&one_vector, &[fresh_id], dim). \
         (The refusal paths return before the emit and were always safe — \
         pinned green in test_288.)"
    );
}
