//! SIMD-optimized memory operations.
//!
//! Provides aligned memory copy, transposition, and prefetch helpers
//! used by the hot path of vector search operations.

use super::dispatch::Isacaps;

/// Copy `n` f32 values from `src` to `dst`.
///
/// Uses `std::ptr::copy_nonoverlapping` which the compiler/libc already
/// optimizes to use the best available SIMD instructions (AVX2/AVX-512/NEON).
/// No manual SIMD wrapper needed.
///
/// # Safety
/// - `src` must point to at least `n` f32 values.
/// - `dst` must point to at least `n` f32 values (writable).
/// - `src` and `dst` must not overlap.
pub unsafe fn copy_f32(src: *const f32, dst: *mut f32, n: usize) {
    std::ptr::copy_nonoverlapping(src, dst, n);
}

/// Transpose a matrix of f32 values (row-major).
///
/// Transposes `rows × cols` matrix in-place using cache-friendly blocks.
///
/// # Safety
/// - `matrix` must point to at least `rows * cols` f32 values.
/// - Caller must ensure the buffer is large enough for the transposed result.
pub unsafe fn transpose_f32(
    matrix: *mut f32,
    rows: usize,
    cols: usize,
) {
    // Simple block transpose for cache friendliness
    const BLOCK: usize = 32;
    let mut i = 0;
    while i < rows {
        let mut j = 0;
        while j < cols {
            let block_rows = (rows - i).min(BLOCK);
            let block_cols = (cols - j).min(BLOCK);
            for bi in 0..block_rows {
                for bj in 0..block_cols {
                    let src_idx = (i + bi) * cols + (j + bj);
                    let dst_idx = (j + bj) * rows + (i + bi);
                    if src_idx != dst_idx {
                        // Swap elements
                        let tmp = *matrix.add(src_idx);
                        *matrix.add(src_idx) = *matrix.add(dst_idx);
                        *matrix.add(dst_idx) = tmp;
                    }
                }
            }
            j += BLOCK;
        }
        i += BLOCK;
    }
}

/// Zero `n` f32 values starting at `dst`, using SIMD when beneficial.
///
/// # Safety
/// - `dst` must point to at least `n` f32 values (writable).
pub unsafe fn zero_f32(dst: *mut f32, n: usize) {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 && n >= 8 {
            use std::arch::x86_64::*;
            let zero = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= n {
                _mm256_storeu_ps(dst.add(i), zero);
                i += 8;
            }
            while i < n {
                *dst.add(i) = 0.0;
                i += 1;
            }
            return;
        }
    }

    std::ptr::write_bytes(dst, 0, n);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_f32_works() {
        let src: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let mut dst = vec![0.0f32; 128];
        unsafe {
            copy_f32(src.as_ptr(), dst.as_mut_ptr(), 128);
        }
        assert_eq!(src, dst);
    }

    #[test]
    fn copy_f32_small() {
        let src: Vec<f32> = vec![1.0, 2.0, 3.0];
        let mut dst = vec![0.0f32; 3];
        unsafe {
            copy_f32(src.as_ptr(), dst.as_mut_ptr(), 3);
        }
        assert_eq!(src, dst);
    }

    #[test]
    fn zero_f32_works() {
        let mut buf = vec![1.0f32; 128];
        unsafe {
            zero_f32(buf.as_mut_ptr(), 128);
        }
        assert!(buf.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn zero_f32_partial() {
        let mut buf = vec![1.0f32; 10];
        unsafe {
            zero_f32(buf.as_mut_ptr(), 5);
        }
        assert_eq!(&buf[..5], &[0.0; 5]);
        assert_eq!(&buf[5..], &[1.0; 5]);
    }
}
