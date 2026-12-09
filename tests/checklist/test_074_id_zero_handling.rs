//! Checklist item 74 — ID 0 Handling.
//!
//! "Verify ID 0 is not confused with null/uninitialized sentinel values."
//!
//! Native mapping: 0 is a FIRST-CLASS public id. Pinned through the whole
//! surface: build_with_ids with id 0 present (reverse mapping so id 0 sits
//! on the LAST row — the least sentinel-looking spot), row_for_id(0)
//! resolves, search returns id 0 in answers, and on the engine facade
//! purging id 0 works exactly like any other id (it never resurfaces; the
//! shadow refuses to resurrect it by NAME, not by silence).
//!
//! FINDING (F-CL-5, CLOSED 2026-11-19): the accelerated (OpenCL) lane used
//! to report ROW indices instead of public ids — the GPU result assembly
//! consumed the kernel's row ids verbatim and never consulted row_to_id, so
//! on any non-identity id space purged vectors RESURFACED under their row
//! index and live rows whose row index collided with a purged public id
//! were silently dropped (the facade's tombstone filter operates in the
//! public space). The fix maps the kernel's rows through public_id at
//! result assembly (both the single-query and the batched GPU lane),
//! mirroring the CPU pipeline's final mapping. The second test below is the
//! re-red pin; the third pins the full purge×GPU contract on a reversed-id
//! build (machine-scoped: gated off where no OpenCL device claims the lane).

use crate::cx34::*;

#[test]
fn item_074_id_zero_is_a_first_class_id() {
    let d = 16usize;
    let n = 64usize;
    let vectors = corpus(n, d, 1074);
    // Row 0 gets id 63 ... row 63 gets id 0: id 0 exists, on the last row.
    let ids: Vec<u32> = (0..n as u32).rev().collect();
    let index = IvfIndex::build_with_ids(&vectors, d, &ids, &fast_cfg(n, d), RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("build refused: {e}"));

    // The mapping treats 0 as data, not a sentinel.
    assert_eq!(
        index.row_for_id(0),
        Some(n as u32 - 1),
        "id 0 resolves to the last row"
    );
    assert_eq!(
        index.public_id(n as u32 - 1),
        Some(0),
        "the last row's public id is 0"
    );

    // Search returns id 0 as an answer.
    let q = vectors[(n - 1) * d..n * d].to_vec();
    let hits = index.exact_search(&q, 5);
    assert_eq!(hits[0].0, 0, "id 0 must be rank 1 for its own query");
    assert!(hits[0].1.abs() < 1e-3, "self distance ~0");

    // The facade's EXACT surface honors id 0 with the same reversed id
    // vector: rank 1 for its own query, and the purged id 0 never
    // resurfaces there.
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build_with_ids(vectors.clone(), &ids, d)
        .expect("facade build");
    let re = e.exact_search(&q, 5).expect("facade exact search");
    assert_eq!(
        re.hits[0].id, 0,
        "facade exact: id 0 is rank 1 for its own query"
    );
    e.remove_vectors(&[0]).expect("purge id 0");
    let re = e.exact_search(&q, 5).expect("facade exact after purge");
    assert!(
        re.hits.iter().all(|h| h.id != 0),
        "purged id 0 must never resurface (exact lane)"
    );
    assert_eq!(
        re.hits.len(),
        5,
        "the exact lane still fills K with live rows"
    );

    // And the strict id space refuses to resurrect id 0 — by name.
    let fresh = vec![9.0f32; d];
    let err = e
        .add_vectors_with_ids(&fresh, &[0], d)
        .expect_err("re-inserting id 0 must refuse");
    assert!(
        err.contains("duplicate or deleted vector ID 0"),
        "the refusal must NAME id 0, got: {err}"
    );
}

#[test]
fn item_074_finding_accelerated_lane_must_report_public_ids() {
    // F-CL-5 closure pin (fixed 2026-11-19): the accelerated lane must report
    // PUBLIC ids when the id space is non-identity (build_with_ids) — the GPU
    // result assembly maps the kernel's row ids through row_to_id
    // (src/runtime/gpu/opencl_backend.rs, result assembly). With the reversed
    // mapping (row 63 -> id 0) the rank-1 hit for row 63's own query must come
    // back as id 0, not the row index 63. The CPU retrieval layer and the
    // exact surface always mapped correctly (see the green legs above); on a
    // CPU-only host the GPU lane declines (Ok(None) -> golden CPU path) and
    // this leg passes trivially.
    let d = 16usize;
    let n = 64usize;
    let vectors = corpus(n, d, 3074);
    let ids: Vec<u32> = (0..n as u32).rev().collect();
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build_with_ids(vectors.clone(), &ids, d)
        .expect("facade build");
    let q = vectors[(n - 1) * d..n * d].to_vec();
    let r = e.search(&q, 5).expect("facade search");
    assert_eq!(
        r.hits[0].id, 0,
        "REGRESSION (item 74 / F-CL-5): the accelerated lane must report PUBLIC ids —          row {}'s own query returned id {} (the ROW index) instead of public id 0.          Repro: engine_cfg build_with_ids with the reversed id vector, then          e.search(&row 63's vector, 5) on a host with an available OpenCL device          (stats.path ends with ':gpu'). The GPU result assembly must map the          kernel's rows through index.public_id.",
        n - 1,
        r.hits[0].id
    );
}

/// F-CL-5 purge×GPU closure pin: on a non-identity id space with purged
/// rows, the accelerated lane must (1) never report a purged id (or any
/// non-existent id) in an answer — the resurface direction; (2) fill k with
/// live rows for queries whose true top-k is all-live — the silent-drop
/// direction; (3) match the exact lane's answer set-for-set on those
/// queries. MACHINE-SCOPED: gated off where no OpenCL device claims the
/// lane (the backend then declines `Ok(None)` to the golden CPU path),
/// mirroring the machine note on the finding leg above.
#[test]
fn item_074_gpu_purged_rows_never_resurface_live_ids_fill_k() {
    let d = 16usize;
    let n = 64usize;
    // 8 diagonal clusters of 8 rows (px_common::corpus): rows 48..63 are the
    // two FAR clusters. The id space is deliberately non-identity in BOTH
    // directions: live rows (0..47) carry ids 200..247, and the rows that
    // will be purged carry ids 0..15 — so pre-fix (a) live rows 0..15's ROW
    // indices collide with PURGED public ids (silent-drop direction) and
    // (b) purged rows' row-index labels (48..63) sail past the facade's
    // tombstone filter as non-existent public ids (resurface direction).
    let vectors = block_corpus(n, d, 4074);
    let mut ids: Vec<u32> = (0..n as u32).map(|r| 200 + r).collect();
    for r in 48..64 {
        ids[r] = (r - 48) as u32;
    }
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build_with_ids(vectors.clone(), &ids, d)
        .expect("facade build");

    // The machine gate: a probe search must ride the accelerated lane.
    let probe = e.search(&vectors[..d], 5).expect("probe search");
    if !probe.stats.path.ends_with(":gpu") && !probe.stats.path.ends_with(":gpu_batch") {
        eprintln!(
            "item 74 (purge x GPU leg): machine gate — no accelerated (OpenCL) lane \
             served the probe (stats.path = '{}'); the GPU-scoped pins are skipped \
             on this host",
            probe.stats.path
        );
        return;
    }

    // Hard-purge the 16 far-cluster public ids (0..15 — tombstoning rows
    // 48..63 under this mapping).
    let purged: Vec<u32> = (0..16u32).collect();
    e.remove_vectors(&purged)
        .expect("purge the far cluster ids");
    let live: std::collections::HashSet<u32> = ids[..48].iter().copied().collect();

    for row in 0..n {
        let q = vectors[row * d..(row + 1) * d].to_vec();
        let r = e.search(&q, 5).expect("GPU search");
        // (1) Every reported id is a LIVE public id: a purged id never
        //     resurfaces (under ANY label), and no non-existent id either.
        for h in &r.hits {
            assert!(
                live.contains(&h.id),
                "REGRESSION (item 74 / F-CL-5): GPU answer reported id {} for row \
                 {}'s query — not a LIVE public id (purged ids 0..15 must never \
                 resurface, and every label must be a real live id)",
                h.id,
                row
            );
        }
        if row < 48 {
            // (2) Live-row queries: k is filled with live rows (no silent
            //     drops — pre-fix, rows 0..15's labels collided with purged
            //     public ids and the facade filter shrank the answer).
            assert_eq!(
                r.hits.len(),
                5,
                "REGRESSION (item 74 / F-CL-5): live row {}'s GPU answer filled \
                 {} of 5 slots — a live row whose row index collides with a \
                 purged public id was silently dropped",
                row,
                r.hits.len()
            );
            // (3) The answer matches the exact lane set-for-set.
            let x = e.exact_search(&q, 5).expect("exact search");
            let mut got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
            got.sort_unstable();
            let mut want: Vec<u32> = x.hits.iter().map(|h| h.id).collect();
            want.sort_unstable();
            assert_eq!(
                got, want,
                "REGRESSION (item 74 / F-CL-5): row {}'s GPU answer set {:?} != \
                 the exact lane's set {:?} — the accelerated lane's labels or \
                 its tombstone handling diverged from the golden exact lane",
                row, got, want
            );
        }
    }
}

/// A BLOCK-contiguous clustered corpus for the purge x GPU leg: rows
/// 0..15 sit in cluster 0, rows 16..31 in cluster 1, ..., each cluster
/// `c` at `c * 10` on every coordinate + seeded U[-0.25, 0.25) noise
/// (px_common::corpus's shape but with contiguous blocks, so purging the
/// last two clusters leaves every live cluster's true top-5 all-live and
/// deterministic). Mirrors px_common::lcg's generator.
fn block_corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for i in 0..n {
        let c = (i / 8) as f32;
        for _ in 0..d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
            v.push(c * 10.0 + r * 0.5);
        }
    }
    v
}
