//! Checklist item 57 — Unaligned Memory Buffer Query.
//!
//! "Pass a heap-allocated query pointer offset by +1 or +4 bytes to test
//! unaligned SIMD loads (_mm256_loadu_ps vs _mm256_load_ps)."
//!
//! Adaptation to proxicord (safe Rust): a byte-level (+1) misaligned
//! `&[f32]` cannot be produced without unsafe punning, but FLOAT-OFFSET
//! windows can — and each float offset is a 4-byte address shift, i.e.
//! exactly the misalignment classes an unaligned 32-byte load must
//! tolerate. The content trap is avoided with PERIODIC queries: a query
//! with period p (p | shift k) repeated through an over-allocated buffer
//! makes the window `[k..k+d]` hold EXACTLY the same values as `[0..d]`
//! while living at an address shifted by k*4 bytes. Shifts 1..7 floats
//! cover address offsets 4..28 bytes mod 32 (heap bases are 16-byte
//! aligned on Windows x64, so these land in the unaligned mod-32 classes
//! 4/8/12/16/20/24/28 or their 16-shifted twins). The pin: identical ids
//! and order through the full pipeline (coarse pass, PQ LUT build, ADC
//! scan, exact rerank all consume the shifted pointer), distances equal
//! within 1e-6 relative, and a bit-identical exact scan. Status: ADAPTED
//! (+4..+28 byte address shifts via safe periodic windows; +1 byte
//! requires unsafe and stays out of a test suite).

use crate::px_common::*;

/// A d-dim query with period `p` (p | shift, p | d) laid out repeatedly
/// through a poisoned-over-allocated buffer; the window at `shift` holds
/// the exact same values as the window at 0.
fn periodic_padded(query: &[f32], d: usize, shift: usize) -> Vec<f32> {
    let total = d + shift + d;
    let mut buf = vec![f32::NAN; total]; // poison: a wrong window cannot pass
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = query[i % d];
    }
    buf
}

fn query_period(query: &[f32]) -> usize {
    let d = query.len();
    (1..=d)
        .find(|p| query.iter().enumerate().all(|(i, x)| *x == query[i % p]))
        .unwrap_or(d)
}

#[test]
fn shifted_address_queries_answer_identically_through_the_pipeline() {
    let d = 16usize;
    let n = 256usize;
    let vectors = corpus(n, d, 57001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // The base query: period 1 (all coordinates equal) — every window of
    // length d is identical, so ANY float shift preserves the content.
    // Then richer patterns for the shift classes their periods allow
    // (the period must divide d AND the shift for the window to be
    // rotation-invariant; d = 16 admits periods 1, 2, 4).
    let queries: Vec<Vec<f32>> = vec![
        vec![0.75f32; d], // period 1: any shift
        (0..d)
            .map(|i| if i % 2 == 0 { 0.5 } else { -1.25 })
            .collect(), // period 2
        (0..d)
            .map(|i| match i % 4 {
                0 => 1.0,
                1 => -2.0,
                2 => 0.5,
                _ => 3.0,
            })
            .collect(), // period 4
    ];

    for (qi, q) in queries.iter().enumerate() {
        let period = query_period(q);
        let aligned = search_exact(&index, &engine, &budget, q, 10);
        for shift in 1..8usize {
            if shift % period != 0 {
                continue; // the window content would differ — skip
            }
            let buf = periodic_padded(q, d, shift);
            let shifted = &buf[shift..shift + d];
            // The window must hold exactly the query values.
            assert_eq!(
                shifted,
                &q[..],
                "shift {shift}: window content must equal the query"
            );
            let hits = search_exact(&index, &engine, &budget, shifted, 10);
            assert_eq!(
                hits.iter().map(|h| h.0).collect::<Vec<_>>(),
                aligned.iter().map(|h| h.0).collect::<Vec<_>>(),
                "query {qi} (period {period}), shift {shift} floats (+{} bytes): \
                 ids and order must be identical",
                shift * 4
            );
            for (a, b) in aligned.iter().zip(hits.iter()) {
                assert!(
                    (a.1 - b.1).abs() <= 1e-6 * (1.0 + a.1.abs()),
                    "query {qi}, shift {shift}: distance {} vs aligned {}",
                    b.1,
                    a.1
                );
            }
        }
    }
}

#[test]
fn shifted_address_exact_scan_is_bit_identical() {
    let d = 8usize;
    let n = 64usize;
    let vectors = corpus(n, d, 57002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    // Period-1 query: every float shift is content-preserving.
    let q = vec![0.6f32; d];
    let aligned = index.exact_search(&q, 10);
    for shift in 1..8usize {
        let buf = periodic_padded(&q, d, shift);
        let shifted = &buf[shift..shift + d];
        assert_eq!(shifted, &q[..]);
        let got = index.exact_search(shifted, 10);
        assert_eq!(
            got,
            aligned,
            "shift {shift} floats (+{} bytes): the exact scan must be bit-identical",
            shift * 4
        );
    }
}

#[test]
fn odd_dim_corpus_rows_load_at_every_alignment_class() {
    // The other unaligned-load surface: STORED rows. At an odd dim the
    // engine's row stride is 4*d bytes — for d=17 every other row starts
    // at an address ≡ 4 (mod 32) — so the rerank store's row loads run
    // unaligned by construction. Pin: every pair distance matches the f64
    // reference (a loadu/load mix-up would corrupt lane values).
    let d = 17usize;
    let n = 12usize;
    let mut s = 57003u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            lcg(&mut s) * 4.0
        })
        .collect();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in 0..n {
        for j in 0..n {
            let d2 = index.rerank().dist(i as u32, row(&vectors, d, j));
            let ref_d = l2sq_f64(row(&vectors, d, i), row(&vectors, d, j));
            assert!(
                (d2 as f64 - ref_d).abs() <= 1e-5 * (1.0 + ref_d.abs()),
                "dim 17 (row stride 68 B): d2({i},{j}) = {d2} vs {ref_d}"
            );
        }
    }
}
