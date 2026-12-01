//! Quantized vector operations for INT8 and INT4 packed data.
//!
//! Provides SIMD-optimized operations for quantized vectors:
//!
//! - INT8 dot product with AVX2 VNNI support
//! - INT8 → f32 dequantization
//! - Packed INT4 nibble extraction and dequantization
//! - Fused quantized distance computation
//!
//! # INT8 Representation
//!
//! Each INT8 value is stored as a signed 8-bit integer with a zero point
//! and scale: `float_value = int_value * scale + zero_point`.
//!
//! # INT4 Representation
//!
//! INT4 values are packed 2 per byte (high nibble, low nibble). Each nibble
//! is an unsigned 4-bit value [0, 15] with a zero point and scale.

use super::dispatch::Isacaps;

/// Dequantize an INT8 vector to f32.
///
/// `output[i] = input[i] * scale + zero_point`
///
/// # Safety
/// - `input` must point to at least `dim` i8 values.
/// - `output` must point to at least `dim` f32 values.
pub unsafe fn dequantize_int8_to_f32(
    input: *const i8,
    output: *mut f32,
    dim: usize,
    scale: f32,
    zero_point: f32,
) {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 && dim >= 8 {
            unsafe {
                dequantize_int8_avx2(input, output, dim, scale, zero_point);
                return;
            }
        }
    }

    // Scalar fallback
    let scale_v = scale;
    let zp_v = zero_point;
    for i in 0..dim {
        *output.add(i) = *input.add(i) as f32 * scale_v + zp_v;
    }
}

/// AVX2-accelerated INT8 dequantization.
///
/// Processes 8 INT8 values at a time using sign-extend and multiply.
///
/// # Safety
/// Caller must ensure dim >= 8 and avx2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_int8_avx2(
    input: *const i8,
    output: *mut f32,
    dim: usize,
    scale: f32,
    zero_point: f32,
) {
    use std::arch::x86_64::*;

    let scale_v = _mm256_set1_ps(scale);
    let zp_v = _mm256_set1_ps(zero_point);
    let mut i = 0;

    // Process 8 INT8 values at a time
    while i + 8 <= dim {
        // Load 8 bytes (i8 values)
        let bytes = _mm_loadl_epi64(input.add(i) as *const __m128i);
        // Sign-extend i8 → i16, then i16 → i32
        let words = _mm_cvtepi8_epi16(bytes);
        let lo_i32 = _mm_cvtepi16_epi32(words);
        let hi_words = _mm_srli_si128(words, 8);
        let hi_i32 = _mm_cvtepi16_epi32(hi_words);

        // Convert i32 → f32
        let lo_f32 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi_i32, lo_i32));
        // Multiply by scale and add zero_point
        let result = _mm256_add_ps(_mm256_mul_ps(lo_f32, scale_v), zp_v);
        _mm256_storeu_ps(output.add(i), result);

        i += 8;
    }

    // Scalar tail
    let s = scale;
    let z = zero_point;
    while i < dim {
        *output.add(i) = *input.add(i) as f32 * s + z;
        i += 1;
    }
}

/// INT8 dot product: compute `sum(input_a[i] * input_b[i]) * scale_a * scale_b`.
///
/// Returns the floating-point dot product of two quantized INT8 vectors.
///
/// # Safety
/// - `input_a` and `input_b` must point to at least `dim` i8 values.
pub unsafe fn dot_product_int8(
    input_a: *const i8,
    input_b: *const i8,
    dim: usize,
    scale_a: f32,
    scale_b: f32,
) -> f32 {
    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 && dim >= 16 {
            return dot_product_int8_avx2(input_a, input_b, dim, scale_a, scale_b);
        }
    }

    // Scalar fallback
    let mut sum: i32 = 0;
    for i in 0..dim {
        sum += (*input_a.add(i) as i32) * (*input_b.add(i) as i32);
    }
    sum as f32 * scale_a * scale_b
}

/// AVX2 INT8 dot product using pmadd_epi16 (multiply-and-add horizontal).
///
/// Processes 16 INT8 values at a time.
///
/// # Safety
/// Caller must ensure dim >= 16 and avx2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_product_int8_avx2(
    input_a: *const i8,
    input_b: *const i8,
    dim: usize,
    scale_a: f32,
    scale_b: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_si256();
    let mut i = 0;

    // Process 16 INT8 values at a time (pmadd_epi16 processes 8 pairs → 8 i16 sums)
    while i + 16 <= dim {
        let a = _mm_loadu_si128(input_a.add(i) as *const __m128i);
        let b = _mm_loadu_si128(input_b.add(i) as *const __m128i);

        // pmaddubsbw: unsigned8 * signed8 → signed16 pairs, then horizontal add
        // But we have signed*signed, so use pmadd_epi16 approach:
        // Sign-extend i8 → i16, multiply, then horizontal add
        let a_lo = _mm_cvtepi8_epi16(a);
        let a_hi = _mm_cvtepi8_epi16(_mm_srli_si128(a, 8));
        let b_lo = _mm_cvtepi8_epi16(b);
        let b_hi = _mm_cvtepi8_epi16(_mm_srli_si128(b, 8));

        // Multiply i16 pairs
        let mul_lo = _mm_mullo_epi16(a_lo, b_lo);
        let mul_hi = _mm_mullo_epi16(a_hi, b_hi);

        // Sum adjacent pairs (i16 → i32) — zero-extend each i16 to i32 then add
        let zero = _mm_setzero_si128();
        let lo_sum = _mm_add_epi32(
            _mm_cvtepi16_epi32(_mm_unpacklo_epi16(mul_lo, zero)),
            _mm_cvtepi16_epi32(_mm_unpackhi_epi16(mul_lo, zero)),
        );
        let hi_sum = _mm_add_epi32(
            _mm_cvtepi16_epi32(_mm_unpacklo_epi16(mul_hi, zero)),
            _mm_cvtepi16_epi32(_mm_unpackhi_epi16(mul_hi, zero)),
        );
        let sum32 = _mm_add_epi32(lo_sum, hi_sum);

        // Accumulate into 256-bit register
        let sum256 = _mm256_set_m128i(_mm_setzero_si128(), sum32);
        acc = _mm256_add_epi32(acc, sum256);

        i += 16;
    }

    // Horizontal sum of 256-bit accumulator
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0xEE));
    let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, 0x55));
    let mut result = _mm_cvtsi128_si32(sum32) as i32;

    // Scalar tail
    while i < dim {
        result += (*input_a.add(i) as i32) * (*input_b.add(i) as i32);
        i += 1;
    }

    result as f32 * scale_a * scale_b
}

/// Extract a nibble (4-bit value) from a packed byte.
///
/// `nibble_index` 0 = high nibble, 1 = low nibble.
#[inline(always)]
pub fn extract_nibble(byte: u8, nibble_index: usize) -> u8 {
    match nibble_index {
        0 => (byte >> 4) & 0x0F,
        1 => byte & 0x0F,
        _ => 0,
    }
}

/// Dequantize a packed INT4 vector to f32.
///
/// Each byte contains 2 INT4 values (high nibble first).
///
/// # Safety
/// - `packed` must point to at least `(dim + 1) / 2` bytes.
/// - `output` must point to at least `dim` f32 values.
pub unsafe fn dequantize_int4_to_f32(
    packed: *const u8,
    output: *mut f32,
    dim: usize,
    scale: f32,
    zero_point: f32,
) {
    let _n_bytes = (dim + 1) / 2;
    let s = scale;
    let z = zero_point;

    for i in 0..dim {
        let byte_idx = i / 2;
        let nibble_idx = i % 2;
        let byte = *packed.add(byte_idx);
        let nibble = extract_nibble(byte, nibble_idx);
        // INT4 is unsigned [0,15], subtract zero_point (typically 7 or 8)
        *output.add(i) = nibble as f32 * s + z;
    }
}

/// Compute L2 distance between a query (f32) and a quantized database
/// vector (INT8).
///
/// This fuses dequantization and distance computation in a single pass,
/// avoiding the need to materialize the full dequantized vector.
///
/// # Safety
/// - `query` must point to at least `dim` f32 values.
/// - `db_vec` must point to at least `dim` i8 values.
pub unsafe fn l2_distance_int8_fused(
    query: *const f32,
    db_vec: *const i8,
    dim: usize,
    db_scale: f32,
    db_zero_point: f32,
) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;

    // Process 8 at a time when possible
    #[cfg(target_arch = "x86_64")]
    {
        let isa = Isacaps::global();
        if isa.avx2 && dim >= 8 {
            // AVX2 fused path
            let scale_v = _mm256_set1_ps(db_scale);
            let zp_v = _mm256_set1_ps(db_zero_point);
            let mut acc = _mm256_setzero_ps();

            while i + 8 <= dim {
                let bytes = _mm_loadl_epi64(db_vec.add(i) as *const __m128i);
                let words = _mm_cvtepi8_epi16(bytes);
                let lo = _mm_cvtepi16_epi32(words);
                let hi = _mm_cvtepi16_epi32(_mm_srli_si128(words, 8));
                let int_f32 = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
                let deq = _mm256_add_ps(_mm256_mul_ps(int_f32, scale_v), zp_v);
                let q = _mm256_loadu_ps(query.add(i));
                let diff = _mm256_sub_ps(q, deq);
                acc = _mm256_fmadd_ps(diff, diff, acc);
                i += 8;
            }

            // Horizontal sum
            use std::arch::x86_64::*;
            let hi256 = _mm256_extractf128_ps(acc, 1);
            let lo128 = _mm256_castps256_ps128(acc);
            let sum128 = _mm_add_ps(lo128, hi256);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        }
    }

    // Scalar tail
    while i < dim {
        let deq = *db_vec.add(i) as f32 * db_scale + db_zero_point;
        let d = *query.add(i) - deq;
        sum += d * d;
        i += 1;
    }

    sum
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_nibble_high() {
        assert_eq!(extract_nibble(0xAB, 0), 0xA);
    }

    #[test]
    fn extract_nibble_low() {
        assert_eq!(extract_nibble(0xAB, 1), 0xB);
    }

    #[test]
    fn dequantize_int8_known_values() {
        let input: Vec<i8> = vec![-128, -1, 0, 1, 127];
        let mut output = vec![0.0f32; 5];
        unsafe {
            dequantize_int8_to_f32(input.as_ptr(), output.as_mut_ptr(), 5, 1.0, 0.0);
        }
        assert!((output[0] - (-128.0)).abs() < 1e-5);
        assert!((output[1] - (-1.0)).abs() < 1e-5);
        assert!((output[2] - 0.0).abs() < 1e-5);
        assert!((output[3] - 1.0).abs() < 1e-5);
        assert!((output[4] - 127.0).abs() < 1e-5);
    }

    #[test]
    fn dequantize_int8_with_scale_and_zp() {
        let input: Vec<i8> = vec![0, 1, -1];
        let mut output = vec![0.0f32; 3];
        unsafe {
            dequantize_int8_to_f32(input.as_ptr(), output.as_mut_ptr(), 3, 0.5, 1.0);
        }
        // 0 * 0.5 + 1.0 = 1.0
        assert!((output[0] - 1.0).abs() < 1e-5);
        // 1 * 0.5 + 1.0 = 1.5
        assert!((output[1] - 1.5).abs() < 1e-5);
        // -1 * 0.5 + 1.0 = 0.5
        assert!((output[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn dot_product_int8_known() {
        let a: Vec<i8> = vec![1, 2, 3, 4];
        let b: Vec<i8> = vec![1, 1, 1, 1];
        let result = unsafe {
            dot_product_int8(a.as_ptr(), b.as_ptr(), 4, 1.0, 1.0)
        };
        // 1*1 + 2*1 + 3*1 + 4*1 = 10
        assert!((result - 10.0).abs() < 0.01);
    }

    #[test]
    fn dot_product_int8_with_scales() {
        let a: Vec<i8> = vec![1, 2];
        let b: Vec<i8> = vec![3, 4];
        let result = unsafe {
            dot_product_int8(a.as_ptr(), b.as_ptr(), 2, 0.5, 0.5)
        };
        // (1*3 + 2*4) * 0.5 * 0.5 = 11 * 0.25 = 2.75
        assert!((result - 2.75).abs() < 0.01);
    }

    #[test]
    fn dequantize_int4_known() {
        // Packed: 0x12 → high=1, low=2; 0x34 → high=3, low=4
        let packed: Vec<u8> = vec![0x12, 0x34];
        let mut output = vec![0.0f32; 4];
        unsafe {
            dequantize_int4_to_f32(packed.as_ptr(), output.as_mut_ptr(), 4, 1.0, 0.0);
        }
        assert!((output[0] - 1.0).abs() < 1e-5);
        assert!((output[1] - 2.0).abs() < 1e-5);
        assert!((output[2] - 3.0).abs() < 1e-5);
        assert!((output[3] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn dequantize_int4_with_zp() {
        // packed: 0xFF → high=15, low=15; zero_point=8, scale=1.0
        let packed: Vec<u8> = vec![0xFF];
        let mut output = vec![0.0f32; 2];
        unsafe {
            dequantize_int4_to_f32(packed.as_ptr(), output.as_mut_ptr(), 2, 1.0, -8.0);
        }
        // 15 * 1.0 + (-8.0) = 7.0
        assert!((output[0] - 7.0).abs() < 1e-5);
        assert!((output[1] - 7.0).abs() < 1e-5);
    }

    #[test]
    fn l2_distance_int8_fused_known() {
        let query: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        // db_vec: dequantized with scale=1.0, zp=0.0 → same as query
        let db: Vec<i8> = vec![1, 2, 3, 4];
        let result = unsafe {
            l2_distance_int8_fused(query.as_ptr(), db.as_ptr(), 4, 1.0, 0.0)
        };
        assert!((result - 0.0).abs() < 1e-5, "identical: {result}");
    }

    #[test]
    fn l2_distance_int8_fused_different() {
        let query: Vec<f32> = vec![0.0, 0.0];
        let db: Vec<i8> = vec![3, 4]; // dequantized: [3, 4]
        let result = unsafe {
            l2_distance_int8_fused(query.as_ptr(), db.as_ptr(), 2, 1.0, 0.0)
        };
        assert!((result - 25.0).abs() < 0.01, "3-4-5: {result}");
    }

    #[test]
    fn dequantize_int8_128dim() {
        let input: Vec<i8> = (0..128).map(|i| (i % 256) as i8).collect();
        let mut output = vec![0.0f32; 128];
        unsafe {
            dequantize_int8_to_f32(input.as_ptr(), output.as_mut_ptr(), 128, 1.0, 0.0);
        }
        for i in 0..128 {
            assert!((output[i] - input[i] as f32).abs() < 1e-5);
        }
    }
}
