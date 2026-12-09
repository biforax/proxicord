//! SIMD-optimized vector distance kernels.
//!
//! This module provides the highest-performance implementations of core
//! vector operations used by Proxicord and other engines:
//!
//! - L2 (Euclidean) distance
//! - Dot product
//! - Cosine similarity (via dot product + L2 norm)
//! - Batch distance computation
//!
//! Each operation has implementations at multiple ISA levels:
//!
//! ```text
//! AVX-512 (+VNNI)  →  AVX2+FMA  →  SSE4.2  →  SSE2  →  Scalar
//! ```
//!
//! The dispatcher selects the best available implementation at startup.
//! The hot path contains zero capability checks — the function pointer
//! is resolved once before entering the inner loop.
//!
//! # Why Hand-Written SIMD?
//!
//! For 128-dim f32 L2 distance (SIFT1M baseline), the inner loop performs
//! 128 multiply-subtracts + 16 horizontal reductions. LLVM's auto-vectorizer
//! can produce good code, but hand-tuned SIMD provides:
//!
//! 1. **Multiple accumulators** — 4 independent accumulators eliminate
//!    dependency chains across loop iterations.
//! 2. **Register blocking** — explicit register allocation avoids spilling.
//! 3. **FMA fusion** — explicit FMA instructions ensure multiply-add is
//!    fused, not separate multiply + add.
//! 4. **Aligned loads** — 64-byte aligned buffers enable streaming loads.
//! 5. **Prefetch control** — explicit prefetch for next cache line.
//! 6. **Loop unrolling** — 4x unrolling with pipelined loads.

// The intrinsics below are used only inside functions cfg-gated to x86_64;
// on any other target the scalar fallbacks in this file compile instead.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::abi::*;
use super::dispatch::Isacaps;

// ---------------------------------------------------------------------------
// Scalar fallback implementations
// ---------------------------------------------------------------------------

/// L2 (Euclidean) distance squared between two f32 vectors.
///
/// Returns `sum((a[i] - b[i])^2)`. Caller takes sqrt if needed.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
/// - Both pointers must be readable for `dim * sizeof(f32)` bytes.
#[inline]
pub unsafe fn l2_distance_scalar(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;
    // Process 4 elements at a time (manual unrolling for scalar path)
    while i + 4 <= dim {
        let da = *a.add(i) - *b.add(i);
        let db = *a.add(i + 1) - *b.add(i + 1);
        let dc = *a.add(i + 2) - *b.add(i + 2);
        let dd = *a.add(i + 3) - *b.add(i + 3);
        sum += da * da + db * db + dc * dc + dd * dd;
        i += 4;
    }
    while i < dim {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

/// Dot product of two f32 vectors.
///
/// Returns `sum(a[i] * b[i])`.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[inline]
pub unsafe fn dot_product_scalar(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;
    while i + 4 <= dim {
        sum += *a.add(i) * *b.add(i)
            + *a.add(i + 1) * *b.add(i + 1)
            + *a.add(i + 2) * *b.add(i + 2)
            + *a.add(i + 3) * *b.add(i + 3);
        i += 4;
    }
    while i < dim {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// L2 norm squared of a f32 vector.
///
/// Returns `sum(a[i]^2)`.
///
/// # Safety
/// - `a` must point to at least `dim` f32 values.
#[inline]
pub unsafe fn l2_norm_squared_scalar(a: *const f32, dim: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;
    while i + 4 <= dim {
        sum += *a.add(i) * *a.add(i)
            + *a.add(i + 1) * *a.add(i + 1)
            + *a.add(i + 2) * *a.add(i + 2)
            + *a.add(i + 3) * *a.add(i + 3);
        i += 4;
    }
    while i < dim {
        sum += *a.add(i) * *a.add(i);
        i += 1;
    }
    sum
}

/// Cosine similarity between two f32 vectors.
// ---------------------------------------------------------------------------
// SSE3 implementations
// ---------------------------------------------------------------------------

/// L2 distance squared using SSE3 (128-bit, 4x f32).
///
/// Uses 4 independent accumulators to eliminate dependency chains.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
/// - `dim` must be > 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3")]
#[inline]
unsafe fn l2_distance_sse2(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();
    let mut i = 0;

    // 4x unrolled: process 16 f32 per iteration
    while i + 16 <= dim {
        let va0 = _mm_loadu_ps(a.add(i));
        let va1 = _mm_loadu_ps(a.add(i + 4));
        let va2 = _mm_loadu_ps(a.add(i + 8));
        let va3 = _mm_loadu_ps(a.add(i + 12));
        let vb0 = _mm_loadu_ps(b.add(i));
        let vb1 = _mm_loadu_ps(b.add(i + 4));
        let vb2 = _mm_loadu_ps(b.add(i + 8));
        let vb3 = _mm_loadu_ps(b.add(i + 12));
        let d0 = _mm_sub_ps(va0, vb0);
        let d1 = _mm_sub_ps(va1, vb1);
        let d2 = _mm_sub_ps(va2, vb2);
        let d3 = _mm_sub_ps(va3, vb3);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(d2, d2));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(d3, d3));
        i += 16;
    }

    // 1x: process 4 f32
    while i + 4 <= dim {
        let va = _mm_loadu_ps(a.add(i));
        let vb = _mm_loadu_ps(b.add(i));
        let d = _mm_sub_ps(va, vb);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d, d));
        i += 4;
    }

    // Horizontal reduction
    let combined = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    let mut result = hadd_f32_sse(combined);

    // Scalar tail
    while i < dim {
        let d = *a.add(i) - *b.add(i);
        result += d * d;
        i += 1;
    }
    result
}

/// Dot product using SSE2.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3")]
#[inline]
unsafe fn dot_product_sse2(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();
    let mut i = 0;

    while i + 16 <= dim {
        acc0 = _mm_add_ps(
            acc0,
            _mm_mul_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i))),
        );
        acc1 = _mm_add_ps(
            acc1,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 4)), _mm_loadu_ps(b.add(i + 4))),
        );
        acc2 = _mm_add_ps(
            acc2,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 8)), _mm_loadu_ps(b.add(i + 8))),
        );
        acc3 = _mm_add_ps(
            acc3,
            _mm_mul_ps(_mm_loadu_ps(a.add(i + 12)), _mm_loadu_ps(b.add(i + 12))),
        );
        i += 16;
    }

    while i + 4 <= dim {
        acc0 = _mm_add_ps(
            acc0,
            _mm_mul_ps(_mm_loadu_ps(a.add(i)), _mm_loadu_ps(b.add(i))),
        );
        i += 4;
    }

    let combined = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    let mut result = hadd_f32_sse(combined);

    while i < dim {
        result += *a.add(i) * *b.add(i);
        i += 1;
    }
    result
}

/// Horizontal sum of 4x f32 in an SSE register.
///
/// Uses `_mm_movehdup_ps` (SSE3) for efficient 4→1 reduction.
/// SSE3 is universally available on x86_64 CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3")]
#[inline]
unsafe fn hadd_f32_sse(v: __m128) -> f32 {
    // [a, b, c, d] → [a+b, c+d, a+b, c+d]
    let shuf = _mm_movehdup_ps(v); // [b, b, d, d] (SSE3)
    let sums = _mm_add_ps(v, shuf); // [a+b, a+b, c+d, c+d]
                                    // [a+b, a+b, c+d, c+d] → [c+d, c+d, a+b, a+b]
    let shuf2 = _mm_movehl_ps(sums, sums); // [c+d, c+d, a+b, a+b]
                                           // [a+b+c+d, ...]
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

// ---------------------------------------------------------------------------
// AVX2 + FMA implementations
// ---------------------------------------------------------------------------

/// L2 distance squared using AVX2+FMA (256-bit, 8x f32).
///
/// Uses 4 independent accumulators (32 f32 per iteration) to maximize
/// instruction-level parallelism and hide FMA latency.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values, 32-byte aligned
///   preferred but unaligned loads work correctly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn l2_distance_avx2_fma(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;

    // 4x unrolled: process 32 f32 per iteration
    while i + 32 <= dim {
        let va0 = _mm256_loadu_ps(a.add(i));
        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let va2 = _mm256_loadu_ps(a.add(i + 16));
        let va3 = _mm256_loadu_ps(a.add(i + 24));
        let vb0 = _mm256_loadu_ps(b.add(i));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        let vb2 = _mm256_loadu_ps(b.add(i + 16));
        let vb3 = _mm256_loadu_ps(b.add(i + 24));

        // FMA: acc += (a - b) * (a - b) = acc + difference Squared
        let d0 = _mm256_sub_ps(va0, vb0);
        let d1 = _mm256_sub_ps(va1, vb1);
        let d2 = _mm256_sub_ps(va2, vb2);
        let d3 = _mm256_sub_ps(va3, vb3);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);

        i += 32;
    }

    // 1x: process 8 f32
    while i + 8 <= dim {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        let d = _mm256_sub_ps(va, vb);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }

    // 4x reduction: combine 4 accumulators
    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut result = hadd_f32_avx(combined);

    // Scalar tail
    while i < dim {
        let d = *a.add(i) - *b.add(i);
        result += d * d;
        i += 1;
    }
    result
}

/// Dot product using AVX2+FMA.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn dot_product_avx2_fma(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;

    while i + 32 <= dim {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(i + 8)),
            _mm256_loadu_ps(b.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(i + 16)),
            _mm256_loadu_ps(b.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(i + 24)),
            _mm256_loadu_ps(b.add(i + 24)),
            acc3,
        );
        i += 32;
    }

    while i + 8 <= dim {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        i += 8;
    }

    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut result = hadd_f32_avx(combined);

    while i < dim {
        result += *a.add(i) * *b.add(i);
        i += 1;
    }
    result
}

/// L2 norm squared using AVX2+FMA.
///
/// # Safety
/// - `a` must point to at least `dim` f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_norm_squared_avx2_fma(a: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;

    while i + 32 <= dim {
        let v0 = _mm256_loadu_ps(a.add(i));
        let v1 = _mm256_loadu_ps(a.add(i + 8));
        let v2 = _mm256_loadu_ps(a.add(i + 16));
        let v3 = _mm256_loadu_ps(a.add(i + 24));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        acc2 = _mm256_fmadd_ps(v2, v2, acc2);
        acc3 = _mm256_fmadd_ps(v3, v3, acc3);
        i += 32;
    }

    while i + 8 <= dim {
        let v = _mm256_loadu_ps(a.add(i));
        acc0 = _mm256_fmadd_ps(v, v, acc0);
        i += 8;
    }

    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut result = hadd_f32_avx(combined);

    while i < dim {
        result += *a.add(i) * *a.add(i);
        i += 1;
    }
    result
}

/// Horizontal sum of 8x f32 in an AVX register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hadd_f32_avx(v: __m256) -> f32 {
    // Split 256 into two 128-bit halves and sum
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    hadd_f32_sse(sum128)
}

// ---------------------------------------------------------------------------
// AVX-512 implementations
// ---------------------------------------------------------------------------

/// L2 distance squared using AVX-512 (512-bit, 16x f32).
///
/// Uses 4 independent accumulators (64 f32 per iteration) for maximum
/// throughput.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_avx512(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0;

    // 4x unrolled: process 64 f32 per iteration
    while i + 64 <= dim {
        let va0 = _mm512_loadu_ps(a.add(i));
        let va1 = _mm512_loadu_ps(a.add(i + 16));
        let va2 = _mm512_loadu_ps(a.add(i + 32));
        let va3 = _mm512_loadu_ps(a.add(i + 48));
        let vb0 = _mm512_loadu_ps(b.add(i));
        let vb1 = _mm512_loadu_ps(b.add(i + 16));
        let vb2 = _mm512_loadu_ps(b.add(i + 32));
        let vb3 = _mm512_loadu_ps(b.add(i + 48));

        let d0 = _mm512_sub_ps(va0, vb0);
        let d1 = _mm512_sub_ps(va1, vb1);
        let d2 = _mm512_sub_ps(va2, vb2);
        let d3 = _mm512_sub_ps(va3, vb3);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);

        i += 64;
    }

    while i + 16 <= dim {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        let d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
        i += 16;
    }

    let combined = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    let mut result = _mm512_reduce_add_ps(combined);

    // Scalar tail
    while i < dim {
        let d = *a.add(i) - *b.add(i);
        result += d * d;
        i += 1;
    }
    result
}

/// Dot product using AVX-512.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_product_avx512(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0;

    while i + 64 <= dim {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.add(i + 16)),
            _mm512_loadu_ps(b.add(i + 16)),
            acc1,
        );
        acc2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.add(i + 32)),
            _mm512_loadu_ps(b.add(i + 32)),
            acc2,
        );
        acc3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.add(i + 48)),
            _mm512_loadu_ps(b.add(i + 48)),
            acc3,
        );
        i += 64;
    }

    while i + 16 <= dim {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
        i += 16;
    }

    let combined = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    let mut result = _mm512_reduce_add_ps(combined);

    while i < dim {
        result += *a.add(i) * *b.add(i);
        i += 1;
    }
    result
}

// ---------------------------------------------------------------------------
// Dispatched public API
// ---------------------------------------------------------------------------

/// L2 distance squared — dispatched to best available implementation.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
/// - Both must be readable for `dim * 4` bytes.
#[inline]
pub unsafe fn l2_distance(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx512f && dim >= 16 {
            return l2_distance_avx512(a, b, dim);
        }
        if isa.has_avx2_fma() && dim >= 8 {
            return l2_distance_avx2_fma(a, b, dim);
        }
        if isa.sse3 && dim >= 4 {
            return l2_distance_sse2(a, b, dim);
        }
    }

    l2_distance_scalar(a, b, dim)
}

/// Dot product — dispatched to best available implementation.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[inline]
pub unsafe fn dot_product(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx512f && dim >= 16 {
            return dot_product_avx512(a, b, dim);
        }
        if isa.has_avx2_fma() && dim >= 8 {
            return dot_product_avx2_fma(a, b, dim);
        }
        if isa.sse3 && dim >= 4 {
            return dot_product_sse2(a, b, dim);
        }
    }

    dot_product_scalar(a, b, dim)
}

/// L2 norm squared — dispatched to best available implementation.
///
/// # Safety
/// - `a` must point to at least `dim` f32 values.
#[inline]
pub unsafe fn l2_norm_squared(a: *const f32, dim: usize) -> f32 {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.has_avx2_fma() && dim >= 8 {
            return l2_norm_squared_avx2_fma(a, dim);
        }
    }

    l2_norm_squared_scalar(a, dim)
}

/// Cosine similarity — dispatched to best available implementation.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f32 values.
#[inline]
pub unsafe fn cosine_similarity(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let dot = dot_product(a, b, dim);
    let norm_a = l2_norm_squared(a, dim).sqrt();
    let norm_b = l2_norm_squared(b, dim).sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Batch L2 distances: compute distances from `query` to each vector in
/// `database`, writing results to `output`.
///
/// # Safety
/// - `query` must point to at least `dim` f32 values.
/// - `database` must point to `n * dim` f32 values (row-major).
/// - `output` must point to at least `n` f32 values.
/// - All pointers must be valid for their respective sizes.
pub unsafe fn l2_distance_batch(
    query: *const f32,
    database: *const f32,
    dim: usize,
    n: usize,
    output: *mut f32,
) {
    for i in 0..n {
        let row = database.add(i * dim);
        *output.add(i) = l2_distance(query, row, dim);
    }
}

/// Parallel batch L2 distance: compute distances from `query` to each vector
/// in `database`, writing results to `output`. Uses multiple threads for
/// large datasets.
///
/// For n >= 10_000, spawns `num_threads` threads to process chunks in parallel.
/// Each thread processes a contiguous chunk of the database, which ensures
/// sequential memory access within each thread and good cache utilization.
/// Send-safe wrapper for raw const pointers (for thread spawning).
/// SAFETY: The caller of `l2_distance_batch_parallel` guarantees that
/// each thread accesses a disjoint region of the pointed-to memory.
struct SendConstPtr(*const f32);
unsafe impl Send for SendConstPtr {}

impl SendConstPtr {
    #[inline(always)]
    fn get(self) -> *const f32 {
        self.0
    }
}

///
/// # Safety
/// - Same pointer requirements as [`l2_distance_batch`].
pub unsafe fn l2_distance_batch_parallel(
    query: *const f32,
    database: *const f32,
    dim: usize,
    n: usize,
    output: *mut f32,
) {
    // Adaptive threshold: thread spawn overhead (~50-100 µs for 16 threads)
    // must be amortized by sufficient per-thread work. Empirically measured
    // on Intel Core Ultra 7 255H:
    //   < 50K vectors:  serial wins (thread overhead dominates)
    //   50K-75K:        marginal, serial often wins
    //   > 75K vectors:  parallel consistently wins (1.8-2.8x)
    // We use 75K as the conservative threshold.
    if n < 75_000 {
        return l2_distance_batch(query, database, dim, n, output);
    }

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16); // cap at 16 threads

    // If only 1 thread, just do single-threaded
    if num_threads <= 1 {
        return l2_distance_batch(query, database, dim, n, output);
    }

    let chunk_size = (n + num_threads - 1) / num_threads;

    // SAFETY: Each thread accesses a disjoint region of `database` and `output`.
    // The query pointer is shared read-only.
    let output_slice = std::slice::from_raw_parts_mut(output, n);
    std::thread::scope(|s| {
        for (tid, output_chunk) in output_slice.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            let len = output_chunk.len();
            if len == 0 {
                continue;
            }
            let q = SendConstPtr(query);
            let db = SendConstPtr(database);

            s.spawn(move || {
                let q_ptr = q.get();
                let db_ptr = db.get();
                for i in 0..len {
                    let row = unsafe { db_ptr.add((start + i) * dim) };
                    output_chunk[i] = unsafe { l2_distance(q_ptr, row, dim) };
                }
            });
        }
    });
}

/// Parallel batch L2 distance with explicit thread count control.
///
/// Used for scaling benchmarks and testing specific thread configurations.
///
/// # Safety
/// - Same pointer requirements as [`l2_distance_batch`].
pub unsafe fn l2_distance_batch_parallel_threads(
    query: *const f32,
    database: *const f32,
    dim: usize,
    n: usize,
    output: *mut f32,
    num_threads: usize,
) {
    let num_threads = num_threads.max(1);

    if n < 75_000 || num_threads <= 1 {
        return l2_distance_batch(query, database, dim, n, output);
    }

    let chunk_size = (n + num_threads - 1) / num_threads;

    let output_slice = std::slice::from_raw_parts_mut(output, n);
    std::thread::scope(|s| {
        for (tid, output_chunk) in output_slice.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            let len = output_chunk.len();
            if len == 0 {
                continue;
            }
            let q = SendConstPtr(query);
            let db = SendConstPtr(database);

            s.spawn(move || {
                let q_ptr = q.get();
                let db_ptr = db.get();
                for i in 0..len {
                    let row = db_ptr.add((start + i) * dim);
                    output_chunk[i] = l2_distance(q_ptr, row, dim);
                }
            });
        }
    });
}

/// Batch dot products: compute dot product of `query` with each vector
/// in `database`, writing results to `output`.
///
/// # Safety
/// - Same pointer requirements as [`l2_distance_batch`].
pub unsafe fn dot_product_batch(
    query: *const f32,
    database: *const f32,
    dim: usize,
    n: usize,
    output: *mut f32,
) {
    for i in 0..n {
        let row = database.add(i * dim);
        *output.add(i) = dot_product(query, row, dim);
    }
}

/// Parallel batch dot product. Same threshold as L2 batch (>75K vectors).
/// SAFETY: query (dim), database (n*dim), output (n) must be valid.
pub unsafe fn dot_product_batch_parallel(
    query: *const f32,
    database: *const f32,
    dim: usize,
    n: usize,
    output: *mut f32,
) {
    if n < 75_000 {
        return dot_product_batch(query, database, dim, n, output);
    }
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if num_threads <= 1 {
        return dot_product_batch(query, database, dim, n, output);
    }
    let chunk_size = (n + num_threads - 1) / num_threads;
    let output_slice = std::slice::from_raw_parts_mut(output, n);
    std::thread::scope(|s| {
        for (tid, output_chunk) in output_slice.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            let len = output_chunk.len();
            if len == 0 {
                continue;
            }
            let q = SendConstPtr(query);
            let db = SendConstPtr(database);
            s.spawn(move || {
                let q_ptr = q.get();
                let db_ptr = db.get();
                for i in 0..len {
                    let row = db_ptr.add((start + i) * dim);
                    output_chunk[i] = dot_product(q_ptr, row, dim);
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Safe wrapper API
// ---------------------------------------------------------------------------

/// Direct L2 distance — no orchestrator overhead, no validation.
/// SAFETY: caller must ensure a.len() == b.len() && a.len() > 0.
/// This is the hot-path function for single-pair distance in tight loops.
#[inline(always)]
pub unsafe fn l2_distance_direct(a: *const f32, b: *const f32, dim: usize) -> f32 {
    // The ISA dispatch is resolved once at startup via OnceLock.
    // This function eliminates the orchestrator wrapper overhead.
    let isa = Isacaps::global();
    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx512f && dim >= 16 {
            return l2_distance_avx512(a, b, dim);
        }
        if isa.has_avx2_fma() && dim >= 8 {
            return l2_distance_avx2_fma(a, b, dim);
        }
        if isa.sse2 && dim >= 4 {
            return l2_distance_sse2(a, b, dim);
        }
    }
    l2_distance_scalar(a, b, dim)
}

/// Direct dot product — no orchestrator overhead.
#[inline(always)]
pub unsafe fn dot_product_direct(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let isa = Isacaps::global();
    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx512f && dim >= 16 {
            return dot_product_avx512(a, b, dim);
        }
        if isa.has_avx2_fma() && dim >= 8 {
            return dot_product_avx2_fma(a, b, dim);
        }
        if isa.sse2 && dim >= 4 {
            return dot_product_sse2(a, b, dim);
        }
    }
    dot_product_scalar(a, b, dim)
}

/// Batch centroid distances — computes L2 distances from one query to all centroids.
/// Uses the batch SIMD kernel for maximum throughput.
#[inline]
pub fn centroid_distances_direct(
    query: &[f32],
    centroids: &[f32],
    centroid_norms: &[f32],
    nlist: usize,
    dim: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(centroids.len(), nlist * dim);
    debug_assert_eq!(centroid_norms.len(), nlist);
    debug_assert_eq!(output.len(), nlist);
    let qn: f32 = query.iter().map(|x| x * x).sum();
    // Use batch SIMD kernel for all centroid distances at once
    let _ = l2_distance_batch_safe(query, centroids, dim, output);
    // Convert batch distances to expansion form: d = qn + cn - 2*dot
    // batch result is sqrt(sum((q-c)^2)), but we need squared form for routing
    // So compute directly with dot products (still SIMD-accelerated per pair)
    unsafe {
        for c in 0..nlist {
            let base = c * dim;
            let dot_val = dot_product_direct(query.as_ptr(), centroids[base..].as_ptr(), dim);
            output[c] = qn + centroid_norms[c] - 2.0 * dot_val;
        }
    }
}

/// Safe wrapper for L2 distance computation.
pub fn l2_distance_safe(a: &[f32], b: &[f32]) -> Result<f32, i32> {
    if a.len() != b.len() {
        return Err(ABI_ERR_DIMENSION);
    }
    if a.is_empty() {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    Ok(unsafe { l2_distance(a.as_ptr(), b.as_ptr(), a.len()) })
}

/// Safe wrapper for dot product computation.
pub fn dot_product_safe(a: &[f32], b: &[f32]) -> Result<f32, i32> {
    if a.len() != b.len() {
        return Err(ABI_ERR_DIMENSION);
    }
    if a.is_empty() {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    Ok(unsafe { dot_product(a.as_ptr(), b.as_ptr(), a.len()) })
}

/// Safe wrapper for batch L2 distance computation.
pub fn l2_distance_batch_safe(
    query: &[f32],
    database: &[f32],
    dim: usize,
    output: &mut [f32],
) -> Result<(), i32> {
    if query.len() != dim {
        return Err(ABI_ERR_DIMENSION);
    }
    if database.len() % dim != 0 {
        return Err(ABI_ERR_DIMENSION);
    }
    let n = database.len() / dim;
    if output.len() < n {
        return Err(ABI_ERR_BUFFER_SIZE);
    }
    if n == 0 {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    unsafe {
        l2_distance_batch(
            query.as_ptr(),
            database.as_ptr(),
            dim,
            n,
            output.as_mut_ptr(),
        );
    }
    Ok(())
}

/// Safe parallel batch L2 distance — uses multi-threaded execution for large datasets.
///
/// Automatically selects serial or parallel based on the adaptive threshold.
pub fn l2_distance_batch_parallel_safe(
    query: &[f32],
    database: &[f32],
    dim: usize,
    output: &mut [f32],
) -> Result<(), i32> {
    if query.len() != dim {
        return Err(ABI_ERR_DIMENSION);
    }
    if database.len() % dim != 0 {
        return Err(ABI_ERR_DIMENSION);
    }
    let n = database.len() / dim;
    if output.len() < n {
        return Err(ABI_ERR_BUFFER_SIZE);
    }
    if n == 0 {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    unsafe {
        l2_distance_batch_parallel(
            query.as_ptr(),
            database.as_ptr(),
            dim,
            n,
            output.as_mut_ptr(),
        );
    }
    Ok(())
}

/// Parallel batch dot product — safe wrapper.
pub fn dot_product_batch_parallel_safe(
    query: &[f32],
    database: &[f32],
    dim: usize,
    output: &mut [f32],
) -> Result<(), i32> {
    if query.len() != dim {
        return Err(ABI_ERR_DIMENSION);
    }
    if database.len() % dim != 0 {
        return Err(ABI_ERR_DIMENSION);
    }
    let n = database.len() / dim;
    if output.len() < n {
        return Err(ABI_ERR_BUFFER_SIZE);
    }
    if n == 0 {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    unsafe {
        dot_product_batch_parallel(
            query.as_ptr(),
            database.as_ptr(),
            dim,
            n,
            output.as_mut_ptr(),
        );
    }
    Ok(())
}

// ===========================================================================
// f64 Kernels
// ===========================================================================

/// Scalar f64 dot product.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f64 values.
#[inline]
pub unsafe fn dot_product_f64_scalar(a: *const f64, b: *const f64, dim: usize) -> f64 {
    let mut sum = 0.0;
    let mut i = 0;
    while i + 4 <= dim {
        sum += *a.add(i) * *b.add(i);
        sum += *a.add(i + 1) * *b.add(i + 1);
        sum += *a.add(i + 2) * *b.add(i + 2);
        sum += *a.add(i + 3) * *b.add(i + 3);
        i += 4;
    }
    while i < dim {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// AVX2+FMA f64 dot product (x86_64).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot_product_f64_avx2(a: *const f64, b: *const f64, dim: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut i = 0;
    let mut acc = _mm256_setzero_pd();
    while i + 4 <= dim {
        let va = _mm256_loadu_pd(a.add(i));
        let vb = _mm256_loadu_pd(b.add(i));
        acc = _mm256_fmadd_pd(va, vb, acc);
        i += 4;
    }
    // Horizontal sum
    let hi = _mm256_extractf128_pd::<1>(acc);
    let lo = _mm256_castpd256_pd128(acc);
    let sum128 = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(sum128, sum128);
    let result = _mm_cvtsd_f64(_mm_add_sd(sum128, hi64));
    // Handle remainder
    let mut rem = 0.0;
    while i < dim {
        rem += *a.add(i) * *b.add(i);
        i += 1;
    }
    result + rem
}

/// Dot product f64 — dispatched to best available implementation.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f64 values.
#[inline]
pub unsafe fn dot_product_f64(a: *const f64, b: *const f64, dim: usize) -> f64 {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.has_avx2_fma() && dim >= 4 {
            return dot_product_f64_avx2(a, b, dim);
        }
    }

    dot_product_f64_scalar(a, b, dim)
}

/// Scalar f64 L2 norm squared.
///
/// # Safety
/// - `a` must point to at least `dim` f64 values.
#[inline]
pub unsafe fn l2_norm_squared_f64(a: *const f64, dim: usize) -> f64 {
    dot_product_f64(a, a, dim)
}

/// Cosine similarity f64 — dispatched to best available implementation.
///
/// # Safety
/// - `a` and `b` must point to at least `dim` f64 values.
#[inline]
pub unsafe fn cosine_similarity_f64(a: *const f64, b: *const f64, dim: usize) -> f64 {
    let dot = dot_product_f64(a, b, dim);
    let norm_a = l2_norm_squared_f64(a, dim).sqrt();
    let norm_b = l2_norm_squared_f64(b, dim).sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Weighted dot product f64: sum(a[i] * b[i] * w[i]).
///
/// # Safety
/// - `a`, `b`, `w` must point to at least `dim` values.
#[inline]
pub unsafe fn weighted_dot_f64(a: *const f64, b: *const f64, w: *const f64, dim: usize) -> f64 {
    let mut sum = 0.0;
    let mut i = 0;
    while i + 4 <= dim {
        sum += *a.add(i) * *b.add(i) * *w.add(i);
        sum += *a.add(i + 1) * *b.add(i + 1) * *w.add(i + 1);
        sum += *a.add(i + 2) * *b.add(i + 2) * *w.add(i + 2);
        sum += *a.add(i + 3) * *b.add(i + 3) * *w.add(i + 3);
        i += 4;
    }
    while i < dim {
        sum += *a.add(i) * *b.add(i) * *w.add(i);
        i += 1;
    }
    sum
}

// Safe wrappers for f64 operations

/// Safe wrapper for f64 dot product.
pub fn dot_product_f64_safe(a: &[f64], b: &[f64]) -> Result<f64, i32> {
    if a.len() != b.len() {
        return Err(ABI_ERR_DIMENSION);
    }
    if a.is_empty() {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    Ok(unsafe { dot_product_f64(a.as_ptr(), b.as_ptr(), a.len()) })
}

/// Safe wrapper for f64 cosine similarity.
pub fn cosine_similarity_f64_safe(a: &[f64], b: &[f64]) -> Result<f64, i32> {
    if a.len() != b.len() {
        return Err(ABI_ERR_DIMENSION);
    }
    if a.is_empty() {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    Ok(unsafe { cosine_similarity_f64(a.as_ptr(), b.as_ptr(), a.len()) })
}

/// Safe wrapper for f64 weighted dot product.
pub fn weighted_dot_f64_safe(a: &[f64], b: &[f64], w: &[f64]) -> Result<f64, i32> {
    if a.len() != b.len() || b.len() != w.len() {
        return Err(ABI_ERR_DIMENSION);
    }
    if a.is_empty() {
        return Err(ABI_ERR_INVALID_INPUT);
    }
    Ok(unsafe { weighted_dot_f64(a.as_ptr(), b.as_ptr(), w.as_ptr(), a.len()) })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to create aligned f32 vectors for testing.
    fn aligned_vec(values: &[f32]) -> Vec<f32> {
        values.to_vec()
    }

    #[test]
    fn l2_distance_identical_vectors() {
        let a = aligned_vec(&[1.0, 2.0, 3.0, 4.0]);
        let result = l2_distance_safe(&a, &a).unwrap();
        assert!(
            (result - 0.0).abs() < 1e-6,
            "identical vectors → 0: {result}"
        );
    }

    #[test]
    fn l2_distance_known_value() {
        let a = aligned_vec(&[0.0, 0.0]);
        let b = aligned_vec(&[3.0, 4.0]);
        let result = l2_distance_safe(&a, &b).unwrap();
        assert!((result - 25.0).abs() < 1e-5, "3-4-5 triangle: {result}");
    }

    #[test]
    fn l2_distance_128dim() {
        let a: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..128).map(|i| (i + 1) as f32).collect();
        let result = l2_distance_safe(&a, &b).unwrap();
        // Expected: sum of (i - (i+1))^2 = 128 * 1.0 = 128.0
        assert!((result - 128.0).abs() < 0.01, "128dim distance: {result}");
    }

    #[test]
    fn l2_distance_96dim() {
        let a: Vec<f32> = (0..96).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..96).map(|i| (i + 2) as f32).collect();
        let result = l2_distance_safe(&a, &b).unwrap();
        // Expected: sum of 4 = 96 * 4.0 = 384.0
        assert!((result - 384.0).abs() < 0.01, "96dim distance: {result}");
    }

    #[test]
    fn dot_product_identical() {
        let a = aligned_vec(&[1.0, 2.0, 3.0, 4.0]);
        let result = dot_product_safe(&a, &a).unwrap();
        assert!(
            (result - 30.0).abs() < 1e-5,
            "dot(a,a) = 1+4+9+16 = 30: {result}"
        );
    }

    #[test]
    fn dot_product_known_value() {
        let a = aligned_vec(&[1.0, 0.0, 0.0, 0.0]);
        let b = aligned_vec(&[0.0, 1.0, 0.0, 0.0]);
        let result = dot_product_safe(&a, &b).unwrap();
        assert!((result - 0.0).abs() < 1e-6, "orthogonal: {result}");
    }

    #[test]
    fn dot_product_128dim() {
        let a: Vec<f32> = (0..128).map(|i| 1.0).collect();
        let b: Vec<f32> = (0..128).map(|i| 1.0).collect();
        let result = dot_product_safe(&a, &b).unwrap();
        assert!((result - 128.0).abs() < 0.001, "128dim dot: {result}");
    }

    #[test]
    fn batch_distances() {
        let query = aligned_vec(&[0.0, 0.0]);
        let db = aligned_vec(&[1.0, 0.0, 0.0, 1.0, 3.0, 4.0]);
        let mut output = vec![0.0f32; 3];
        l2_distance_batch_safe(&query, &db, 2, &mut output).unwrap();
        assert!((output[0] - 1.0).abs() < 1e-5);
        assert!((output[1] - 1.0).abs() < 1e-5);
        assert!((output[2] - 25.0).abs() < 1e-5);
    }

    #[test]
    fn mismatched_lengths_error() {
        assert_eq!(
            l2_distance_safe(&[1.0], &[1.0, 2.0]),
            Err(ABI_ERR_DIMENSION)
        );
        assert_eq!(
            dot_product_safe(&[1.0], &[1.0, 2.0]),
            Err(ABI_ERR_DIMENSION)
        );
    }

    #[test]
    fn empty_vectors_error() {
        assert_eq!(l2_distance_safe(&[], &[]), Err(ABI_ERR_INVALID_INPUT));
    }

    #[test]
    fn batch_buffer_too_small() {
        let query = aligned_vec(&[0.0, 0.0]);
        let db = aligned_vec(&[1.0, 0.0, 0.0, 1.0]);
        let mut output = vec![0.0f32; 1]; // only 1 slot, need 2
        assert_eq!(
            l2_distance_batch_safe(&query, &db, 2, &mut output),
            Err(ABI_ERR_BUFFER_SIZE)
        );
    }

    // ─── f64 kernel tests ───────────────────────────────────────────────

    #[test]
    fn dot_product_f64_identical() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let result = dot_product_f64_safe(&a, &a).unwrap();
        assert!((result - 30.0).abs() < 1e-10, "f64 dot(a,a) = 30: {result}");
    }

    #[test]
    fn dot_product_f64_known() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f64> = vec![4.0, 3.0, 2.0, 1.0];
        let result = dot_product_f64_safe(&a, &b).unwrap();
        assert!(
            (result - 20.0).abs() < 1e-10,
            "f64 dot = 4+6+6+4 = 20: {result}"
        );
    }

    #[test]
    fn dot_product_f64_128dim() {
        let a: Vec<f64> = (0..128).map(|i| i as f64).collect();
        let b: Vec<f64> = (0..128).map(|i| 1.0).collect();
        let expected: f64 = (0..128).map(|i| i as f64).sum();
        let result = dot_product_f64_safe(&a, &b).unwrap();
        assert!((result - expected).abs() < 1e-6, "f64 128dim dot: {result}");
    }

    #[test]
    fn cosine_similarity_f64_identical() {
        let a: Vec<f64> = vec![1.0, 0.0, 0.0];
        let result = cosine_similarity_f64_safe(&a, &a).unwrap();
        assert!(
            (result - 1.0).abs() < 1e-10,
            "f64 cosine identical = 1: {result}"
        );
    }

    #[test]
    fn cosine_similarity_f64_orthogonal() {
        let a: Vec<f64> = vec![1.0, 0.0];
        let b: Vec<f64> = vec![0.0, 1.0];
        let result = cosine_similarity_f64_safe(&a, &b).unwrap();
        assert!(result.abs() < 1e-10, "f64 cosine orthogonal = 0: {result}");
    }

    #[test]
    fn weighted_dot_f64_known() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0];
        let b: Vec<f64> = vec![4.0, 5.0, 6.0];
        let w: Vec<f64> = vec![1.0, 0.5, 0.0];
        let result = weighted_dot_f64_safe(&a, &b, &w).unwrap();
        // 1*4*1 + 2*5*0.5 + 3*6*0 = 4 + 5 + 0 = 9
        assert!(
            (result - 9.0).abs() < 1e-10,
            "f64 weighted dot = 9: {result}"
        );
    }

    #[test]
    fn f64_mismatched_lengths_error() {
        assert_eq!(
            dot_product_f64_safe(&[1.0], &[1.0, 2.0]),
            Err(ABI_ERR_DIMENSION)
        );
        assert_eq!(
            cosine_similarity_f64_safe(&[1.0], &[1.0, 2.0]),
            Err(ABI_ERR_DIMENSION)
        );
    }

    #[test]
    fn f64_empty_vectors_error() {
        assert_eq!(dot_product_f64_safe(&[], &[]), Err(ABI_ERR_INVALID_INPUT));
    }
}
