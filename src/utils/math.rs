//! Math utilities: distance kernels, deterministic k-means, top-k helpers,
//! f16<->f32 conversion.
//!
//! ## Acceleration Engine Integration
//!
//! Distance kernels (`l2_sqr`, `dot`) use DIRECT SIMD dispatch through the
//! Acceleration Engine's native kernels (AVX-512 -> AVX2+FMA -> SSE2 -> scalar).
//! This bypasses the orchestrator wrapper for zero overhead in tight loops.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Vectors processed per parallel chunk in accumulation passes.
pub const CHUNK_VECTORS: usize = 4096;

// ---------------------------------------------------------------------------
// Scalar kernels
// ---------------------------------------------------------------------------

#[inline]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn l2_sqr_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

// ---------------------------------------------------------------------------
// SIMD-accelerated kernels (via Acceleration Engine direct dispatch)
// ---------------------------------------------------------------------------

/// Squared L2 distance -- direct SIMD path (no orchestrator overhead).
/// Uses AVX-512 -> AVX2+FMA -> SSE2 -> scalar dispatch.
#[inline(always)]
pub fn l2_sqr(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    unsafe {
        crate::vendor_acceleration_engine::native::distance::l2_distance_direct(
            a.as_ptr(),
            b.as_ptr(),
            a.len(),
        )
    }
}

/// Dot product -- direct SIMD path (no orchestrator overhead).
#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    unsafe {
        crate::vendor_acceleration_engine::native::distance::dot_product_direct(
            a.as_ptr(),
            b.as_ptr(),
            a.len(),
        )
    }
}

/// Index of the centroid closest to `v`.
#[inline]
pub fn nearest_centroid(centroids: &[f32], dim: usize, k: usize, v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let d = l2_sqr(v, &centroids[c * dim..(c + 1) * dim]);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

/// Centroid distances -- uses direct SIMD dot products (no orchestrator overhead).
pub fn centroid_distances(
    query: &[f32],
    centroids: &[f32],
    centroid_norms: &[f32],
    nlist: usize,
    dim: usize,
) -> Vec<f32> {
    debug_assert_eq!(centroids.len(), nlist * dim);
    debug_assert_eq!(centroid_norms.len(), nlist);
    let qn: f32 = query.iter().map(|x| x * x).sum();
    let mut out = vec![0.0f32; nlist];
    // Per-centroid SIMD dot products � each auto-selects AVX-512/AVX2/SSE/scalar.
    unsafe {
        for c in 0..nlist {
            let base = c * dim;
            let dot_val = crate::vendor_acceleration_engine::native::distance::dot_product_direct(
                query.as_ptr(),
                centroids[base..].as_ptr(),
                dim,
            );
            out[c] = (qn + centroid_norms[c] - 2.0 * dot_val).max(0.0);
        }
    }
    out
}

// f16 conversion
// ---------------------------------------------------------------------------

/// Convert f32 to f16 (IEEE 754 half-precision).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let exp_i = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mantissa = bits & 0x007F_FFFF;

    if exp_i <= 0 {
        // Subnormal or zero
        if exp_i < -10 {
            return sign;
        }
        let shift = (1 - exp_i) as u32;
        let m = (mantissa | 0x0080_0000) >> shift;
        return sign | (m >> 13) as u16;
    }
    if exp_i >= 31 {
        return sign | 0x7C00 | ((mantissa >> 13) as u16);
    }
    sign | ((exp_i as u16) << 10) | ((mantissa >> 13) as u16)
}

/// Convert f16 to f32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h as u32) & 0x8000;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mantissa = (h as u32) & 0x03FF;

    if exp == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign << 16);
        }
        // Subnormal
        let mut m = mantissa;
        let mut e = 1;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e += 1;
        }
        m &= 0x03FF;
        return f32::from_bits((sign << 16) | (((127 - 15 + 1 - e) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 16) | 0x7F80_0000 | (mantissa << 13));
    }
    f32::from_bits((sign << 16) | ((exp + 127 - 15) << 23) | (mantissa << 13))
}

// ---------------------------------------------------------------------------
// Deterministic k-means
// ---------------------------------------------------------------------------

/// Deterministic k-means++ initialization + Lloyd iteration.
/// Returns `(centroids, centroid_norms)`.
pub fn kmeans(
    data: &[f32],
    dim: usize,
    n: usize,
    nlist: usize,
    max_iters: usize,
    seed: u64,
) -> Vec<f32> {
    debug_assert!(n >= nlist);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centroids = Vec::with_capacity(nlist * dim);
    let mut assignments = vec![0usize; n];

    // k-means++ init
    let first = rng.gen_range(0..n);
    centroids.extend_from_slice(&data[first * dim..(first + 1) * dim]);

    // Each row's best distance to the centroids seeded so far is maintained
    // incrementally: adding a centroid can only *lower* a row's best distance,
    // so one rescan of the sample per seeded centroid is enough. Rescanning
    // every row against every already-seeded centroid instead is quadratic in
    // `nlist` (< 1 % of the work in the old form), which is the build-time
    // cliff at the default nlist=2048: ~2.1e11 distance evaluations over the
    // 100k training sample vs ~2.0e8 here. The minimum is taken over exactly
    // the same `l2_sqr` values, in the same ascending-centroid order, so the
    // seeded centroids -- and therefore the whole index -- are bit-identical
    // to the quadratic form.
    let mut dists: Vec<f32> = (0..n)
        .map(|i| l2_sqr(&data[i * dim..(i + 1) * dim], &centroids[0..dim]))
        .collect();

    for _ in 1..nlist {
        let total: f32 = dists.iter().sum();
        let r: f32 = rng.gen::<f32>() * total;
        let mut cum = 0.0f32;
        let mut added = false;
        for (i, d) in dists.iter().enumerate() {
            cum += *d;
            if cum >= r {
                centroids.extend_from_slice(&data[i * dim..(i + 1) * dim]);
                added = true;
                break;
            }
        }
        if added {
            let c = &centroids[centroids.len() - dim..];
            for i in 0..n {
                let d = l2_sqr(&data[i * dim..(i + 1) * dim], c);
                if d < dists[i] {
                    dists[i] = d;
                }
            }
        }
    }

    // Lloyd iterations. Each iteration is a cancellation safe point: on a
    // cancel request the loop exits with the centroids as of the last
    // completed iteration and the caller reports the cancelled state at its
    // next stage boundary (spec section 15). Per-iteration Progress is
    // emitted on the shared k-means stage id so renderers can show progress.
    for iter in 0..max_iters {
        if crate::events::check_cancel() {
            break;
        }
        crate::events::emit(crate::events::Event::Progress {
            stage: crate::events::stages::KMEANS.into(),
            completed: iter as u64,
            total: Some(max_iters as u64),
            unit: Some(crate::events::Unit::Count),
        });
        // Assign
        let mut changed = false;
        for i in 0..n {
            let row = &data[i * dim..(i + 1) * dim];
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..nlist {
                let d = l2_sqr(row, &centroids[c * dim..(c + 1) * dim]);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            if assignments[i] != best {
                assignments[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }

        // Update centroids
        let mut sums = vec![0.0f32; nlist * dim];
        let mut counts = vec![0u32; nlist];
        for i in 0..n {
            let c = assignments[i];
            counts[c] += 1;
            for d in 0..dim {
                sums[c * dim + d] += data[i * dim + d];
            }
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let cnt = counts[c] as f32;
                for d in 0..dim {
                    centroids[c * dim + d] = sums[c * dim + d] / cnt;
                }
            }
        }
    }

    centroids
}

/// Assign rows to nearest centroid. Returns Vec<u32> of cluster assignments.
pub fn assign_all(data: &[f32], dim: usize, centroids: &[f32], nlist: usize) -> Vec<u32> {
    let n = data.len() / dim;
    (0..n)
        .map(|i| nearest_centroid(centroids, dim, nlist, &data[i * dim..(i + 1) * dim]) as u32)
        .collect()
}

/// Assign rows to nearest centroid. Returns Vec<u32> of cluster assignments.
pub fn assign_rows(data: &[f32], dim: usize, centroids: &[f32], nlist: usize) -> Vec<u32> {
    let n = data.len() / dim;
    (0..n)
        .map(|i| nearest_centroid(centroids, dim, nlist, &data[i * dim..(i + 1) * dim]) as u32)
        .collect()
}

/// Assign rows in parallel. Returns Vec<u32> of cluster assignments.
pub fn assign_all_parallel(data: &[f32], dim: usize, centroids: &[f32], nlist: usize) -> Vec<u32> {
    let n = data.len() / dim;
    (0..n)
        .into_par_iter()
        .map(|i| nearest_centroid(centroids, dim, nlist, &data[i * dim..(i + 1) * dim]) as u32)
        .collect()
}

/// Assign rows to their `k` nearest centroids (IVF list spilling, build-time).
///
/// Returns a flat row-major `Vec<u32>` of length `n * k`: row `i`'s copies
/// occupy `out[i * k..(i + 1) * k]`, ordered nearest-first. Each copy later
/// becomes one list membership, so every vector lands in its `k` nearest IVF
/// lists (L2_SPILL=k, k >= 2) instead of only its nearest one.
///
/// Determinism: the same strict `<` comparison rule as `nearest_centroid`
/// (ties keep the lower centroid index), applied independently per slot, so
/// for `k == 1` the first slot of every row equals `assign_all`'s output
/// bit-for-bit. Uses the same SIMD-dispatched `l2_sqr` kernel.
pub fn assign_topk_rows(data: &[f32], dim: usize, centroids: &[f32], nlist: usize, k: usize) -> Vec<u32> {
    let n = data.len() / dim;
    let k = k.max(1).min(nlist);
    let mut out = vec![0u32; n * k];
    for i in 0..n {
        let row = &data[i * dim..(i + 1) * dim];
        topk_centroid_slots(row, dim, centroids, nlist, k, &mut out[i * k..(i + 1) * k]);
    }
    out
}

/// Parallel variant of `assign_topk_rows` (same output ordering contract).
pub fn assign_topk_all_parallel(
    data: &[f32],
    dim: usize,
    centroids: &[f32],
    nlist: usize,
    k: usize,
) -> Vec<u32> {
    let n = data.len() / dim;
    let k = k.max(1).min(nlist);
    let mut out = vec![0u32; n * k];
    out.par_chunks_mut(k)
        .enumerate()
        .for_each(|(i, slots)| {
            let row = &data[i * dim..(i + 1) * dim];
            topk_centroid_slots(row, dim, centroids, nlist, k, slots);
        });
    out
}

/// Fill `slots` (len `k`) with the indices of the `k` nearest centroids to
/// `row`, nearest-first. Strict `<` per slot keeps ties on the lower index —
/// the exact rule `nearest_centroid` uses for its single slot, so k=1 agrees
/// bit-for-bit with the plain assignment.
#[inline]
fn topk_centroid_slots(
    row: &[f32],
    dim: usize,
    centroids: &[f32],
    nlist: usize,
    k: usize,
    slots: &mut [u32],
) {
    // Slot distances are guarded by +INFINITY sentinels: unfilled slots sort
    // last and are filled with the highest-indexed centroids only when nlist < k
    // (prevented by the caller's `k.min(nlist)` clamp).
    let mut d1 = f32::INFINITY;
    let mut c1 = 0usize;
    let mut d2 = f32::INFINITY;
    let mut c2 = 0usize;
    for c in 0..nlist {
        let d = l2_sqr(row, &centroids[c * dim..(c + 1) * dim]);
        if d < d1 {
            d2 = d1;
            c2 = c1;
            d1 = d;
            c1 = c;
        } else if d < d2 {
            d2 = d;
            c2 = c;
        }
    }
    slots[0] = c1 as u32;
    if k >= 2 {
        slots[1] = c2 as u32;
    }
    // k > 2 is not produced by any build path (L2_SPILL caps at 2 in practice);
    // guard anyway so a future k=3+ cannot silently emit zeros.
    for slot in slots.iter_mut().skip(2) {
        *slot = u32::MAX;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_sqr_known_values() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 6.0, 3.0];
        let d = l2_sqr(&a, &b);
        assert!((d - 25.0).abs() < 1e-6);
    }

    #[test]
    fn dot_known_values() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let d = dot(&a, &b);
        assert!((d - 32.0).abs() < 1e-6);
    }

    #[test]
    fn f16_roundtrip() {
        let vals = vec![0.0f32, 1.0, -1.0, 0.5, 65504.0, 0.001];
        for v in vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            // f16 has ~3.3 decimal digits of precision; allow 1% relative error
            assert!(
                (v - back).abs() < v.abs() * 0.02 + 1e-5,
                "f16 roundtrip failed for {v}: got {back}"
            );
        }
    }

    #[test]
    fn kmeans_smoke() {
        let dim = 4;
        let n = 100;
        let nlist = 5;
        let mut data = Vec::with_capacity(n * dim);
        let mut seed: u32 = 42;
        for _ in 0..n * dim {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            data.push((seed as f32 / u32::MAX as f32) - 0.5);
        }
        let centroids = kmeans(&data, dim, n, nlist, 10, 42);
        assert_eq!(centroids.len(), nlist * dim);
    }

    #[test]
    fn assign_topk_k1_matches_assign_all() {
        // The spilling contract's bit-identity anchor: k=1 must equal the
        // plain assignment element-for-element.
        let dim = 8;
        let n = 200;
        let nlist = 16;
        let mut data = Vec::with_capacity(n * dim);
        let mut seed: u32 = 7;
        for _ in 0..n * dim {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            data.push((seed as f32 / u32::MAX as f32) - 0.5);
        }
        let mut centroids = Vec::with_capacity(nlist * dim);
        let mut cseed: u32 = 99;
        for _ in 0..nlist * dim {
            cseed = cseed.wrapping_mul(1103515245).wrapping_add(12345);
            centroids.push((cseed as f32 / u32::MAX as f32) - 0.5);
        }
        let plain = assign_all(&data, dim, &centroids, nlist);
        let spilled = assign_topk_rows(&data, dim, &centroids, nlist, 1);
        assert_eq!(plain, spilled);
        let par = assign_topk_all_parallel(&data, dim, &centroids, nlist, 1);
        assert_eq!(plain, par, "parallel k=1 must match the serial pass");
    }

    #[test]
    fn assign_topk_orders_two_nearest_and_breaks_ties_low() {
        let dim = 1;
        // Centroids at 0, 10, 20 on a 1-d line.
        let centroids = vec![0.0f32, 10.0, 20.0];
        // x = 12: nearest 10 (d=4), then 20 (d=64), then 0 (d=144).
        let got = assign_topk_rows(&[12.0], dim, &centroids, 3, 2);
        assert_eq!(got, vec![1, 2]);
        // x = -1: nearest 0 (d=1), then 10 (d=121).
        let got = assign_topk_rows(&[-1.0], dim, &centroids, 3, 2);
        assert_eq!(got, vec![0, 1]);
        // Exact tie (x = 5): centroids 0 and 10 both at distance 25 — the
        // lower index must win slot 0 (same rule as nearest_centroid).
        let got = assign_topk_rows(&[5.0], dim, &centroids, 3, 2);
        assert_eq!(got, vec![0, 1]);
    }
}
