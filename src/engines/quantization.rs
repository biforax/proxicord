//! Quantization Engine (blueprint §16).
//!
//! Three quantizers:
//! - `BinaryQuantizer` (L1, blueprint §16.2): 1 bit/dimension sign codes scored
//!   by Hamming distance — the stage-1 filter.
//! - `PqQuantizer` (L2/L3): product quantization with *variable* bits per
//!   subquantizer (4 or 8). This generalizes classic 8-bit PQ.
//! - Dynamic precision quantization (DPQ, blueprint §16.1): `analyze_dimensions`
//!   -> per-subquantizer residual variance; `allocate_bits` spends 8-bit groups
//!   on the highest-variance subquantizers until a code-memory budget is hit,
//!   the rest stay 4-bit. This is the lever that meets the < 25 MB index
//!   stretch gate on SIFT1M.

use crate::core::interfaces::{DimensionAnalysis, DynamicQuantizer};
use crate::utils::math::kmeans;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};

/// Maximum number of PQ subquantizers supported by the plane scan.
pub const MAX_M: usize = 64;

/// Read-once cache for the M5 `L2_SCAN_PREFETCH` knob (0 = unset, 1 = off,
/// 2 = on; default ON). The plane-stream prefetch measured faster on SIFT1M
/// (see PROXICORD_X_M5_REPORT); the knob exists so the experiment is
/// A/B-able in one binary and can be disabled on oddball layouts.
static SCAN_PREFETCH_ENABLED: AtomicU8 = AtomicU8::new(0);

fn scan_prefetch_enabled() -> bool {
    match SCAN_PREFETCH_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // Parsing mirrors the other L2_* knobs ("true"/"1"/"on" all
            // enable). Default is ON (measured faster on SIFT1M; the knob
            // only exists for A/B and oddball layouts).
            let on = std::env::var("L2_SCAN_PREFETCH")
                .map(|v| v == "true" || v == "1" || v == "on")
                .unwrap_or(true);
            SCAN_PREFETCH_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// Read-once cache for the `L2_SCAN_KERNEL=scalar` knob (0 = unset, 1 = auto,
/// 2 = force scalar). `scan_planes` runs once per probed list per query, and
/// `std::env::var` takes a process-global lock on every call: with several
/// concurrent searchers probing ~100 lists each, that global lock serialized
/// the entire scan stage. The same knob is cached atomically everywhere else
/// (`SCAN_PREFETCH_ENABLED` above, `EARLY_EXIT_ENABLED` in retrieval.rs) —
/// this site was simply missed. Resolved on first use, then served from the
/// atomic; setting the variable after the first scan has no effect, exactly
/// like the other cached knobs.
static SCAN_KERNEL_SCALAR: AtomicU8 = AtomicU8::new(0);

fn scan_kernel_force_scalar() -> bool {
    match SCAN_KERNEL_SCALAR.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let force = std::env::var("L2_SCAN_KERNEL")
                .map(|v| v.eq_ignore_ascii_case("scalar"))
                .unwrap_or(false);
            SCAN_KERNEL_SCALAR.store(if force { 2 } else { 1 }, AtomicOrdering::Relaxed);
            force
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware-adaptive kernel selection (kernel-opt lane, 2026-11-07)
// ---------------------------------------------------------------------------

/// The bounded-scan kernels the dispatcher can choose from. The selection is
/// a pure function of (force_scalar, detected features, layout) so the wiring
/// is unit-testable on EVERY machine, including machines whose feature set
/// differs from the dev box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedScanKernel {
    /// 16-lane masked gather with exact per-lane early exit
    /// (`scan_planes_avx512_bounded`). Compiled into every stock x86-64
    /// build; reached only when `avx512f` is runtime-detected.
    Avx512,
    /// 8-lane gather with group-level early exit (`scan_planes_avx2_bounded`).
    Avx2,
    /// 8-wide scalar with per-candidate early exit
    /// (`scan_planes_bounded_scalar`).
    Scalar,
}

/// Pure selection rule for the bounded scan, split from the dispatcher so
/// tests can pin it for every hardware class. Order encodes the measured
/// preference: AVX-512's per-lane masked gather is the only bounded kernel
/// whose early exit skips memory traffic; AVX2 is the production default on
/// this dev box; scalar is the universal fallback (and the `L2_SCAN_KERNEL=
/// scalar` override). Non-uniform layouts (mixed 4/8-bit, `m4 > 0`) only have
/// the scalar bounded kernel.
pub fn bounded_scan_selection(
    force_scalar: bool,
    avx512f: bool,
    avx2: bool,
    m4: usize,
) -> BoundedScanKernel {
    if force_scalar || m4 != 0 {
        return BoundedScanKernel::Scalar;
    }
    if avx512f {
        BoundedScanKernel::Avx512
    } else if avx2 {
        BoundedScanKernel::Avx2
    } else {
        BoundedScanKernel::Scalar
    }
}

// ---------------------------------------------------------------------------
// Binary quantizer (blueprint §16.2 L1)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BinaryQuantizer {
    pub dim: usize,
    /// Number of u64 words per code: ceil(dim / 64).
    pub words: usize,
    /// Per-dimension means over the training set (the 0/1 threshold).
    pub mean: Vec<f32>,
}

impl BinaryQuantizer {
    pub fn train(vectors: &[f32], dim: usize, n: usize) -> Self {
        let mut mean = vec![0.0f32; dim];
        for i in 0..n {
            let row = &vectors[i * dim..(i + 1) * dim];
            for d in 0..dim {
                mean[d] += row[d];
            }
        }
        let inv = 1.0 / n.max(1) as f32;
        for d in 0..dim {
            mean[d] *= inv;
        }
        Self {
            dim,
            words: dim.div_ceil(64),
            mean,
        }
    }

    /// Streaming mean over `n` rows pulled through `fetch(i, out)` (chunked
    /// build path). The sum is serial in row order — the identical addition
    /// sequence as `train` on the same rows — so the mean (and therefore every
    /// code) is bit-identical to the whole-array build.
    pub fn train_rows(n: usize, dim: usize, fetch: &dyn Fn(usize, &mut [f32])) -> Self {
        let mut mean = vec![0.0f32; dim];
        let mut row = vec![0.0f32; dim];
        for i in 0..n {
            fetch(i, &mut row);
            for d in 0..dim {
                mean[d] += row[d];
            }
        }
        let inv = 1.0 / n.max(1) as f32;
        for d in 0..dim {
            mean[d] *= inv;
        }
        Self {
            dim,
            words: dim.div_ceil(64),
            mean,
        }
    }

    /// Sign code: bit d = 1 when v[d] >= mean[d]. Padded bits are 0.
    pub fn encode(&self, v: &[f32]) -> Vec<u8> {
        debug_assert_eq!(v.len(), self.dim);
        let mut out = vec![0u8; self.words * 8];
        for d in 0..self.dim {
            if v[d] >= self.mean[d] {
                out[d / 8] |= 1 << (d % 8);
            }
        }
        out
    }

    #[inline]
    pub fn hamming(&self, a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let mut dist = 0u32;
        for w in 0..self.words {
            let wa = u64::from_le_bytes(a[w * 8..w * 8 + 8].try_into().unwrap());
            let wb = u64::from_le_bytes(b[w * 8..w * 8 + 8].try_into().unwrap());
            dist += (wa ^ wb).count_ones();
        }
        dist
    }
}

// ---------------------------------------------------------------------------
// PQ quantizer with variable bits per subquantizer
// ---------------------------------------------------------------------------

/// Codebook layout: `data[group][codeword][subdim]`.
#[derive(Debug, Clone)]
pub struct PqQuantizer {
    pub dim: usize,
    pub m: usize,
    pub subdim: usize,
    /// Bits per subquantizer, each in {4, 8}.
    pub bits: Vec<usize>,
    /// Codewords per subquantizer: 1 << bits[s].
    pub ks: Vec<usize>,
    /// Flat codebooks: `data[s * (ks[s] * subdim) ...]`.
    pub data: Vec<f32>,
    /// Flat-LUT bases: `lut_base[s]` = sum_{t<s} ks[t].
    pub lut_bases: Vec<u32>,
    /// Byte offsets of each subquantizer's codebook within `data` (cumulative,
    /// because groups have different sizes under DPQ).
    pub data_offsets: Vec<usize>,
    /// Packed bytes per encoded vector (serialization / DPQ interface).
    pub bytes_per_vector: usize,
    /// Number of 8-bit subquantizers.
    pub m8: usize,
    /// Number of 4-bit subquantizers.
    pub m4: usize,
    /// For each subquantizer, its index among the 8-bit groups (plane layout).
    pub m8_index: Vec<usize>,
    /// For each subquantizer, its index among the 4-bit groups (plane layout).
    pub m4_index: Vec<usize>,
}

impl PqQuantizer {
    pub fn from_bits(dim: usize, subdim: usize, bits: Vec<usize>) -> Self {
        assert!(
            dim.is_multiple_of(subdim),
            "dim {dim} not divisible by subdim {subdim}"
        );
        let m = dim / subdim;
        assert!(m > 0 && m <= MAX_M, "m={m} out of [1, {MAX_M}]");
        assert_eq!(
            bits.len(),
            m,
            "bits vec must have one entry per subquantizer"
        );
        let mut ks = Vec::with_capacity(m);
        let mut lut_bases = Vec::with_capacity(m);
        let mut data_offsets = Vec::with_capacity(m);
        let mut base = 0u32;
        let mut data_cursor = 0usize;
        let mut m8 = 0usize;
        for &b in &bits {
            assert!(
                b == 4 || b == 8,
                "only 4-bit and 8-bit subquantizers supported"
            );
            let k = 1usize << b;
            ks.push(k);
            lut_bases.push(base);
            base += k as u32;
            data_offsets.push(data_cursor);
            data_cursor += k * subdim;
            if b == 8 {
                m8 += 1;
            }
        }
        let m4 = m - m8;
        let n8_bytes = m8; // 1 byte per 8-bit group
        let n4_bytes = m4.div_ceil(2); // 1 byte per two 4-bit groups
        let mut m8_index = vec![0usize; m];
        let mut m4_index = vec![0usize; m];
        let (mut g8, mut g4) = (0usize, 0usize);
        for (s, &b) in bits.iter().enumerate() {
            if b == 8 {
                m8_index[s] = g8;
                g8 += 1;
            } else {
                m4_index[s] = g4;
                g4 += 1;
            }
        }
        Self {
            dim,
            m,
            subdim,
            bits,
            ks,
            data: Vec::new(),
            lut_bases,
            data_offsets,
            bytes_per_vector: n8_bytes + n4_bytes,
            m8,
            m4,
            m8_index,
            m4_index,
        }
    }

    /// Train codebooks over residual vectors (`n` rows of `dim`).
    pub fn train(&mut self, residuals: &[f32], n: usize, iters: usize, seed: u64) {
        debug_assert_eq!(residuals.len(), n * self.dim);
        let m = self.m;
        let subdim = self.subdim;
        let dim = self.dim;
        let bits = self.bits.clone();
        let ks = self.ks.clone();
        let mut data = vec![0.0f32; m * (256 * subdim)]; // worst-case 8-bit groups
                                                         // Per-group Progress (one event per subquantizer, not per vector).
        let trained = std::sync::atomic::AtomicU64::new(0);
        data.par_chunks_mut(256 * subdim)
            .take(m)
            .enumerate()
            .for_each(|(s, out)| {
                let mut sub = vec![0.0f32; n * subdim];
                for i in 0..n {
                    let base = i * dim + s * subdim;
                    for d in 0..subdim {
                        sub[i * subdim + d] = residuals[base + d];
                    }
                }
                // Cap clusters to available samples: when the training set
                // is smaller than the codebook size (e.g. 50 samples for a
                // 256-entry 8-bit codebook), use at most n clusters so
                // k-means receives a valid (n >= nlist) input. The resulting
                // codebook has fewer entries, but the PQ scan still works
                // correctly — it just maps more vectors to the same codeword.
                // When the training set is smaller than the codebook size
                // (e.g. 50 samples for a 256-entry 8-bit codebook), use at
                // most n clusters. The remaining entries stay zeroed — the
                // PQ scan still works (zero-distance codeword maps to the
                // origin, which is a valid approximation for small sets).
                let actual_ks = ks[s].min(n);
                let cents = kmeans(
                    &sub,
                    subdim,
                    n,
                    actual_ks,
                    iters,
                    seed.wrapping_add((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                // Zero the full slot, then write the actual centroids.
                out[..ks[s] * subdim].fill(0.0);
                out[..actual_ks * subdim].copy_from_slice(&cents);
                let _ = bits[s];
                let done = trained.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                crate::events::emit(crate::events::Event::Progress {
                    stage: crate::events::stages::PQ_TRAIN.into(),
                    completed: done,
                    total: Some(m as u64),
                    unit: Some(crate::events::Unit::Count),
                });
            });
        // Compact to exact layout: group s has ks[s]*subdim entries.
        let mut compact = Vec::with_capacity(self.m * (16 * subdim).max(1));
        let mut cursor = 0usize;
        for s in 0..m {
            let group_len = ks[s] * subdim;
            compact.extend_from_slice(&data[cursor..cursor + group_len]);
            cursor += 256 * subdim;
        }
        self.data = compact;
    }

    /// Encode one residual into the packed per-vector layout.
    /// 8-bit groups use one byte; 4-bit groups are packed two-per-byte
    /// (low nibble first).
    pub fn encode_one(&self, residual: &[f32]) -> Vec<u8> {
        debug_assert_eq!(residual.len(), self.dim);
        let mut out = vec![0u8; self.bytes_per_vector];
        let mut byte_cursor = 0usize;
        let mut nibble_cursor = 0usize;
        for s in 0..self.m {
            let base = s * self.subdim;
            let code = nearest_codeword(
                &self.data,
                self.data_offsets[s],
                self.ks[s],
                self.subdim,
                &residual[base..base + self.subdim],
            );
            if self.bits[s] == 8 {
                out[byte_cursor] = code as u8;
                byte_cursor += 1;
            } else {
                let byte = nibble_cursor / 2;
                let shift = 4 * (nibble_cursor % 2);
                out[byte_cursor + byte] |= (code as u8 & 0x0F) << shift;
                nibble_cursor += 1;
            }
        }
        out
    }

    /// Decode a packed per-vector code into an approximate vector.
    pub fn decode_one(&self, code: &[u8]) -> Vec<f32> {
        debug_assert_eq!(code.len(), self.bytes_per_vector);
        let mut out = vec![0.0f32; self.dim];
        let mut byte_cursor = 0usize;
        let mut nibble_cursor = 0usize;
        for s in 0..self.m {
            let c = if self.bits[s] == 8 {
                let v = code[byte_cursor] as usize;
                byte_cursor += 1;
                v
            } else {
                let byte = code[byte_cursor + nibble_cursor / 2];
                let shift = 4 * (nibble_cursor % 2);
                nibble_cursor += 1;
                ((byte >> shift) & 0x0F) as usize
            };
            let base = self.data_offsets[s] + c * self.subdim;
            out[s * self.subdim..(s + 1) * self.subdim]
                .copy_from_slice(&self.data[base..base + self.subdim]);
        }
        out
    }

    /// Total number of flat LUT entries (one reusable buffer per query).
    pub fn lut_size(&self) -> usize {
        self.lut_bases.last().copied().unwrap_or(0) as usize + self.ks.last().copied().unwrap_or(0)
    }

    /// Build the ADC lookup table for a query residual into `out` (which must
    /// have `lut_size()` entries): flat `lut[lut_base[s] + code]` = squared-L2
    /// to codeword `code` of group `s`. Fills in place so a query reuses one
    /// buffer across all probed lists (no per-list allocation churn).
    pub fn fill_adc_lut(&self, query_residual: &[f32], out: &mut [f32]) {
        debug_assert_eq!(query_residual.len(), self.dim);
        for s in 0..self.m {
            let qs = &query_residual[s * self.subdim..(s + 1) * self.subdim];
            let base = self.data_offsets[s];
            let out = &mut out[self.lut_bases[s] as usize..self.lut_bases[s] as usize + self.ks[s]];
            let cws = &self.data[base..base + self.ks[s] * self.subdim];
            adc_lut_group(qs, cws, self.ks[s], self.subdim, out);
        }
    }

    /// Build the ADC lookup table for a query residual:
    /// flat `lut[lut_base[s] + code]` = squared-L2 to codeword `code` of group `s`.
    pub fn adc_lut(&self, query_residual: &[f32]) -> Vec<f32> {
        let mut lut = vec![0.0f32; self.lut_size()];
        self.fill_adc_lut(query_residual, &mut lut);
        lut
    }

    /// Compact coarse LUT for the stage-2 filter: `m4 * 16` entries ordered by
    /// the 4-bit group index (`m4_index`), so entry `[g4 * 16 + code]` is the
    /// squared-L2 to codeword `code` of the g4-th 4-bit group. Tiny (vs the
    /// full LUT) and built per list on demand by the coarse stage.
    pub fn coarse_lut(&self, query_residual: &[f32]) -> Vec<f32> {
        let mut lut = vec![0.0f32; self.m4 * 16];
        for s in 0..self.m {
            if self.bits[s] != 4 {
                continue;
            }
            let qs = &query_residual[s * self.subdim..(s + 1) * self.subdim];
            let base = self.data_offsets[s];
            let g4 = self.m4_index[s];
            let out = &mut lut[g4 * 16..(g4 + 1) * 16];
            let cws = &self.data[base..base + 16 * self.subdim];
            adc_lut_group(qs, cws, 16, self.subdim, out);
        }
        lut
    }

    /// Scan one list with the best available kernel (mixed 4/8-bit layouts).
    ///
    /// `groups` describes each subquantizer's plane within the list region:
    /// `(bits, lut_base, plane_offset, plane_stride)`. On x86_64/AVX2 the
    /// mixed-bit gather kernel is used; otherwise the scalar kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_planes(
        &self,
        lut: &[f32],
        planes: &[u8],
        groups: &[(u8, u32, usize, usize)],
        n_codes: usize,
        out: &mut [f32],
    ) {
        // Kernel selection. AVX2 `vpgatherdd` is fast on cores with strong
        // gather support (Zen 4+, Intel P-cores) but microcoded and slow on
        // hybrid-core E-cores; the 8-wide scalar kernel (8 independent
        // accumulator chains, ~32 loads in flight) wins there — the orbvec
        // reference measured the same on its hybrid cores and defaults to it.
        // `L2_SCAN_KERNEL=scalar` forces the scalar kernel for hybrid boxes.
        let force_scalar = scan_kernel_force_scalar();
        #[cfg(target_arch = "x86_64")]
        {
            if !force_scalar && is_x86_feature_detected!("avx2") {
                // Uniform 8-bit layout: every group has a 256-entry LUT at
                // lut_base s*256 and a plane at s*n_codes. The dedicated
                // kernel avoids the per-group index construction of the mixed
                // kernel. SAFETY: same bounds as the scalar kernel — the
                // caller guarantees `planes` covers m*n_codes bytes and `lut`
                // covers m*256 entries.
                if self.m4 == 0 && self.m == self.m8 {
                    unsafe { scan_planes_avx2(lut, planes, self.m, n_codes, n_codes, out) }
                    return;
                }
                // SAFETY: lengths verified by the caller; the kernel reads
                // `planes` through the descriptors (within the list region for
                // n_codes vectors) and writes exactly n_codes f32s to `out`.
                unsafe { scan_planes_avx2_mixed(lut, planes, groups, n_codes, out) }
                return;
            }
        }
        self.scan_planes_scalar(lut, planes, groups, n_codes, out);
    }

    /// Exact bounded plane scan with per-candidate early exit.
    ///
    /// All LUT entries are non-negative squared distances, so once a
    /// candidate's accumulated sum reaches `bound` (the caller's current
    /// top-K max), its full distance is provably >= `bound`: it can never
    /// enter the kept prefix and the kernel stops consuming its remaining
    /// planes. Abandoned candidates are written as `f32::INFINITY`. Lossless
    /// — the set of finite outputs is exactly the candidates with full
    /// distance < `bound` — so the caller can feed it a heap-max bound and
    /// skip the ~97% of scanned vectors that never make the top-K.
    ///
    /// Uniform-8-bit layouts use the AVX2 group-level early-exit kernel
    /// (breaks the plane loop when all 8 lanes of a group exceed the bound,
    /// skipping the remaining gathers *and* code-byte DRAM reads); mixed
    /// 4/8-bit layouts use the scalar kernel.
    ///
    /// `groups` describes each subquantizer's plane within the list region:
    /// M8-P2: multi-query plane scan — `q` queries against one shared code
    /// region, interleaved in a single kernel. Uniform 8-bit layouts take the
    /// AVX2 register-interleave (the M8-P2 mechanism); mixed 4/8-bit layouts
    /// delegate to the per-query descriptor path (the interleave does not
    /// apply there). Results are bit-identical to `scan_planes` per query.
    ///
    /// `luts[q]` must cover `m * 256` f32s (uniform) and `outs[q]` at least
    /// `n_codes` f32s.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_planes_mq(
        &self,
        luts: &[&[f32]],
        planes: &[u8],
        n_codes: usize,
        outs: &mut [&mut [f32]],
    ) {
        let m = self.m;
        debug_assert_eq!(luts.len(), outs.len());
        debug_assert!(
            (2..=4).contains(&luts.len()),
            "scan_planes_mq requires 2..=4 queries, got {}",
            luts.len()
        );
        let q = luts.len();
        if self.m4 == 0 && self.m == self.m8 {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: caller guarantees the region/LUT/out bounds;
                    // plane_stride == n_codes in the uniform layout.
                    unsafe {
                        scan_planes_avx2_mq(luts, planes, m, n_codes, n_codes, outs);
                    }
                    return;
                }
            }
            scan_planes_mq_scalar(luts, planes, m, n_codes, n_codes, outs);
            return;
        } // Mixed 4/8-bit: delegate per query through the descriptor path,
          // reusing a scratch descriptor buffer (allocation-free, M5-1 parity).
        let mut descs: Vec<(u8, u32, usize, usize)> = Vec::with_capacity(m);
        self.group_descriptors_into(n_codes, &mut descs);
        for (qi, out) in outs.iter_mut().enumerate().take(q) {
            self.scan_planes(luts[qi], planes, &descs, n_codes, out);
        }
    }

    /// `(bits, lut_base, plane_offset, plane_stride)`.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_planes_bounded(
        &self,
        lut: &[f32],
        planes: &[u8],
        groups: &[(u8, u32, usize, usize)],
        n_codes: usize,
        bound: f32,
        out: &mut [f32],
    ) {
        // Kernel selection mirrors `scan_planes`: AVX-512 (masked gather +
        // per-lane early exit — the only kernel where early exit skips memory
        // traffic) if available, else AVX2 (group-level early exit), else
        // scalar. Only uniform-8 layouts take the SIMD bounded kernels.
        // Hardware adaptiveness: the AVX-512 body is COMPILED INTO EVERY
        // stock build as a `#[target_feature(enable = "avx512f")]` fn and
        // selected here at runtime — a stock binary on AVX-512 hardware gets
        // the masked-gather kernel without a special build (on this AVX2-only
        // dev box the arm is never reached, by runtime detection, which is
        // the guard that makes the call safe).
        let force_scalar = scan_kernel_force_scalar();
        #[cfg(target_arch = "x86_64")]
        {
            let avx512f = is_x86_feature_detected!("avx512f");
            let avx2 = is_x86_feature_detected!("avx2");
            match bounded_scan_selection(force_scalar, avx512f, avx2, self.m4) {
                BoundedScanKernel::Avx512 => {
                    // SAFETY: same bounds as the scalar kernel below, and
                    // avx512f was runtime-detected by the selector (calling
                    // the 512-bit body without the feature would be UB).
                    unsafe { scan_planes_avx512_bounded(lut, planes, self.m, n_codes, bound, out) }
                    return;
                }
                BoundedScanKernel::Avx2 => {
                    // SAFETY: same bounds as the scalar kernel below — `planes`
                    // covers m*n_codes bytes (each plane `s` reads n_codes bytes
                    // at s*n_codes), `lut` covers m*256 f32s, `out` has n_codes f32s.
                    unsafe { scan_planes_avx2_bounded(lut, planes, self.m, n_codes, bound, out) }
                    return;
                }
                BoundedScanKernel::Scalar => {}
            }
        }
        self.scan_planes_bounded_scalar(lut, planes, groups, n_codes, bound, out);
    }

    /// Scalar 8-wide plane scan with per-candidate early exit (mixed 4/8-bit
    /// layouts; the AVX2 kernel covers uniform-8). Abandoned candidates are
    /// written as `f32::INFINITY`.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_planes_bounded_scalar(
        &self,
        lut: &[f32],
        planes: &[u8],
        groups: &[(u8, u32, usize, usize)],
        n_codes: usize,
        bound: f32,
        out: &mut [f32],
    ) {
        let mut i = 0usize;
        while i + 8 <= n_codes {
            // Eight independent accumulator chains with an `active` flag each:
            // a chain whose sum reached the bound stops being updated, so the
            // remaining planes for that candidate are never read/gathered.
            let mut acc = [0.0f32; 8];
            let mut active = [true; 8];
            for &(bits, lut_base, off, _stride) in groups {
                let base = lut_base as usize;
                if bits == 8 {
                    for j in 0..8 {
                        if active[j] {
                            acc[j] += lut[base + planes[off + i + j] as usize];
                            if acc[j] >= bound {
                                active[j] = false;
                            }
                        }
                    }
                } else {
                    for j in 0..8 {
                        if active[j] {
                            let byte = planes[off + (i + j) / 2];
                            let shift = 4 * ((i + j) % 2);
                            acc[j] += lut[base + ((byte >> shift) & 0x0F) as usize];
                            if acc[j] >= bound {
                                active[j] = false;
                            }
                        }
                    }
                }
            }
            for j in 0..8 {
                out[i + j] = if active[j] { acc[j] } else { f32::INFINITY };
            }
            i += 8;
        }
        while i < n_codes {
            let mut d = 0.0f32;
            for &(bits, lut_base, off, _stride) in groups {
                let base = lut_base as usize;
                if bits == 8 {
                    d += lut[base + planes[off + i] as usize];
                } else {
                    let byte = planes[off + i / 2];
                    let shift = 4 * (i % 2);
                    d += lut[base + ((byte >> shift) & 0x0F) as usize];
                }
                if d >= bound {
                    d = f32::INFINITY;
                    break;
                }
            }
            out[i] = d;
            i += 1;
        }
    }

    /// Scalar 8-wide plane scan for one list (mixed 4/8 bit groups).
    ///
    /// `groups` describes each subquantizer's plane within the list region:
    /// `(bits, lut_base, plane_offset, plane_stride)`.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_planes_scalar(
        &self,
        lut: &[f32],
        planes: &[u8],
        groups: &[(u8, u32, usize, usize)],
        n_codes: usize,
        out: &mut [f32],
    ) {
        let mut i = 0usize;
        while i + 8 <= n_codes {
            let mut acc = [0.0f32; 8];
            for &(bits, lut_base, off, _stride) in groups {
                let base = lut_base as usize;
                if bits == 8 {
                    for j in 0..8 {
                        let code = planes[off + i + j] as usize;
                        acc[j] += lut[base + code];
                    }
                } else {
                    for j in 0..8 {
                        let byte = planes[off + (i + j) / 2];
                        let shift = 4 * ((i + j) % 2);
                        let code = ((byte >> shift) & 0x0F) as usize;
                        acc[j] += lut[base + code];
                    }
                }
            }
            out[i..i + 8].copy_from_slice(&acc);
            i += 8;
        }
        while i < n_codes {
            let mut d = 0.0f32;
            for &(bits, lut_base, off, _stride) in groups {
                let base = lut_base as usize;
                if bits == 8 {
                    d += lut[base + planes[off + i] as usize];
                } else {
                    let byte = planes[off + i / 2];
                    let shift = 4 * (i % 2);
                    d += lut[base + ((byte >> shift) & 0x0F) as usize];
                }
            }
            out[i] = d;
            i += 1;
        }
    }

    /// Group descriptors for one list, given the region layout:
    /// 8-bit planes first (`m8 * list_len` bytes), then 4-bit planes
    /// (`m4 * ceil(list_len / 2)` bytes).
    pub fn group_descriptors(&self, list_len: usize) -> Vec<(u8, u32, usize, usize)> {
        let mut out = Vec::with_capacity(self.m);
        self.group_descriptors_into(list_len, &mut out);
        out
    }

    /// Allocation-free group-descriptor fill (M5): the hot path builds these
    /// per probed list on every query, so the Vec version alone cost ~nprobe
    /// small heap allocations per query (measured 243 allocs/query on the
    /// SIFT1M production path, ~120 of them descriptor Vecs). `out` is
    /// cleared first, then filled with exactly `self.m` descriptors (so
    /// callers may reuse a scratch Vec across lists); returns the number of
    /// descriptors written (= `self.m`). The layout is identical to
    /// `group_descriptors`.
    pub fn group_descriptors_into(
        &self,
        list_len: usize,
        out: &mut Vec<(u8, u32, usize, usize)>,
    ) -> usize {
        let stride4 = list_len.div_ceil(2);
        let m8 = self.m8;
        let mut g8 = 0usize;
        let mut g4 = 0usize;
        out.clear();
        for s in 0..self.m {
            if self.bits[s] == 8 {
                out.push((8, self.lut_bases[s], g8 * list_len, list_len));
                g8 += 1;
            } else {
                out.push((4, self.lut_bases[s], m8 * list_len + g4 * stride4, stride4));
                g4 += 1;
            }
        }
        self.m
    }

    /// Region byte size for a list of `list_len` vectors.
    pub fn list_region_bytes(&self, list_len: usize) -> usize {
        self.m8 * list_len + self.m4 * list_len.div_ceil(2)
    }

    /// Descriptors for a *compact subset* layout of `n` vectors: 8-bit planes
    /// first (`m8 * n` bytes), then 4-bit planes (`m4 * ceil(n/2)` bytes), each
    /// plane contiguous. Mirrors `group_descriptors` but sized for the subset
    /// buffer produced by `extract_subset_planes`.
    pub fn subset_descriptors(&self, n: usize) -> Vec<(u8, u32, usize, usize)> {
        let mut out = Vec::with_capacity(self.m);
        self.subset_descriptors_into(n, &mut out);
        out
    }

    /// Allocation-free `subset_descriptors` fill (M5 parity with
    /// `group_descriptors_into`): the two-tier hot path rebuilds subset
    /// descriptors per probed list per query, so a fresh Vec per list would
    /// reintroduce the allocation churn M5 removed. `out` is cleared first,
    /// then filled with exactly `self.m` descriptors; layout identical to
    /// `subset_descriptors`.
    pub fn subset_descriptors_into(
        &self,
        n: usize,
        out: &mut Vec<(u8, u32, usize, usize)>,
    ) -> usize {
        let stride4 = n.div_ceil(2);
        out.clear();
        for s in 0..self.m {
            if self.bits[s] == 8 {
                out.push((8, self.lut_bases[s], self.m8_index[s] * n, n));
            } else {
                out.push((
                    4,
                    self.lut_bases[s],
                    self.m8 * n + self.m4_index[s] * stride4,
                    stride4,
                ));
            }
        }
        self.m
    }
}

/// Nearest codeword index for a subvector within group `s`.
pub(crate) fn nearest_codeword(
    data: &[f32],
    data_offset: usize,
    ks: usize,
    subdim: usize,
    sub: &[f32],
) -> usize {
    let base = data_offset;
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..ks {
        let cw = &data[base + c * subdim..base + (c + 1) * subdim];
        let mut d = 0.0f32;
        for d2 in 0..subdim {
            let diff = sub[d2] - cw[d2];
            d += diff * diff;
        }
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

/// ADC LUT for one subquantizer (SIMD for subdim 8/AVX2 and subdim 4/SSE).
fn adc_lut_group(qs: &[f32], cws: &[f32], ks: usize, subdim: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if subdim == 8 && is_x86_feature_detected!("avx2") && ks <= 256 {
            // SAFETY: lengths verified by caller; kernel reads `cws` (ks*8) and
            // writes `out` (ks entries).
            unsafe {
                adc_lut_sub8_avx2(qs, cws, ks, out);
            }
            return;
        }
        if subdim == 4 && is_x86_feature_detected!("sse") && ks <= 256 {
            // SAFETY: as above with 4-wide lanes.
            unsafe {
                adc_lut_sub4_sse(qs, cws, ks, out);
            }
            return;
        }
    }
    for c in 0..ks {
        let mut d = 0.0f32;
        for d2 in 0..subdim {
            let diff = qs[d2] - cws[c * subdim + d2];
            d += diff * diff;
        }
        out[c] = d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adc_lut_sub8_avx2(qs: &[f32], cws: &[f32], ks: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let qv = _mm256_loadu_ps(qs.as_ptr());
    let mut c = 0usize;
    while c + 8 <= ks {
        let mut acc = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let cv = _mm256_loadu_ps(cws.as_ptr().add((c + i) * 8));
            let d = _mm256_sub_ps(qv, cv);
            acc[i] = _mm256_add_ps(acc[i], _mm256_mul_ps(d, d));
        }
        for i in 0..8 {
            let a = acc[i];
            let hi = _mm256_castps256_ps128(_mm256_permute2f128_ps(a, a, 1));
            let a = _mm_add_ps(_mm256_castps256_ps128(a), hi);
            let a = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0x4E));
            let a = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0xB1));
            *out.get_unchecked_mut(c + i) = _mm_cvtss_f32(a);
        }
        c += 8;
    }
    while c < ks {
        let mut d = 0.0f32;
        for d2 in 0..8 {
            let diff = *qs.get_unchecked(d2) - *cws.get_unchecked(c * 8 + d2);
            d += diff * diff;
        }
        *out.get_unchecked_mut(c) = d;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse")]
unsafe fn adc_lut_sub4_sse(qs: &[f32], cws: &[f32], ks: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let qv = _mm_loadu_ps(qs.as_ptr());
    let mut c = 0usize;
    while c + 4 <= ks {
        let mut acc = [_mm_setzero_ps(); 4];
        for i in 0..4 {
            let cv = _mm_loadu_ps(cws.as_ptr().add((c + i) * 4));
            let d = _mm_sub_ps(qv, cv);
            acc[i] = _mm_add_ps(acc[i], _mm_mul_ps(d, d));
        }
        for i in 0..4 {
            let a = acc[i];
            let a = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0x4E));
            let a = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0xB1));
            *out.get_unchecked_mut(c + i) = _mm_cvtss_f32(a);
        }
        c += 4;
    }
    while c < ks {
        let mut d = 0.0f32;
        for d2 in 0..4 {
            let diff = *qs.get_unchecked(d2) - *cws.get_unchecked(c * 4 + d2);
            d += diff * diff;
        }
        *out.get_unchecked_mut(c) = d;
        c += 1;
    }
}

/// AVX2 plane scan for mixed 4/8-bit layouts (DPQ, blueprint §16.1).
///
/// Per 8-vector group: 8-bit groups gather 8 consecutive code bytes via
/// `vpgatherdd` from their 256-entry LUT; 4-bit groups extract the 8 nibbles
/// from 4 packed bytes (two vectors per byte) and gather from their 16-entry
/// LUT. All LUTs live in L1 (28*64B + 4*1KB ~ 5.8KB).
///
/// # Safety
///
/// Callers must guarantee: `planes` covers `n_codes` bytes per 8-bit plane
/// and `ceil(n_codes/2)` bytes per 4-bit plane as described by `groups`,
/// `lut` covers the LUT ranges named in `groups`, and `out` has at least
/// `n_codes` f32 entries. All reads/writes stay within those bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_planes_avx2_mixed(
    lut: &[f32],
    planes: &[u8],
    groups: &[(u8, u32, usize, usize)],
    n_codes: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n_codes {
        // Four independent accumulators break the add dependency chain
        // across the (up to 64) per-group gathers.
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for (acc, &(bits, lut_base, off, _stride)) in groups.iter().enumerate() {
            let base = lut_base as usize;
            let g = if bits == 8 {
                let p = planes.as_ptr().add(off + i);
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
                _mm256_i32gather_ps(lut.as_ptr().add(base), idx, 4)
            } else {
                // 8 vectors' nibbles live in the 4 bytes at off + i/2 .. +4
                // (two vectors per byte, low nibble first). Lane j must hold
                // the code for vector i+j, which is nibble j of the u32 load
                // (nibbles are contiguous in the bitstream). Build the index
                // vector directly from scalar nibble shifts; this avoids the
                // and/srli/unpack chain entirely (some toolchains mislower the
                // 256-bit unpack to a 128-bit op, zeroing the upper lanes).
                let p = planes.as_ptr().add(off + i / 2);
                let u = unsafe { std::ptr::read_unaligned(p as *const u32) };
                let idx = _mm256_set_epi32(
                    ((u >> 28) & 0xF) as i32,
                    ((u >> 24) & 0xF) as i32,
                    ((u >> 20) & 0xF) as i32,
                    ((u >> 16) & 0xF) as i32,
                    ((u >> 12) & 0xF) as i32,
                    ((u >> 8) & 0xF) as i32,
                    ((u >> 4) & 0xF) as i32,
                    (u & 0xF) as i32,
                );
                _mm256_i32gather_ps(lut.as_ptr().add(base), idx, 4)
            };
            match acc & 3 {
                0 => acc0 = _mm256_add_ps(acc0, g),
                1 => acc1 = _mm256_add_ps(acc1, g),
                2 => acc2 = _mm256_add_ps(acc2, g),
                _ => acc3 = _mm256_add_ps(acc3, g),
            }
        }
        let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), total);
        i += 8;
    }
    while i < n_codes {
        let mut d = 0.0f32;
        for &(bits, lut_base, off, _stride) in groups {
            let base = lut_base as usize;
            if bits == 8 {
                d += *lut.get_unchecked(base + *planes.get_unchecked(off + i) as usize);
            } else {
                let byte = *planes.get_unchecked(off + i / 2);
                let shift = 4 * (i % 2);
                d += *lut.get_unchecked(base + ((byte >> shift) & 0x0F) as usize);
            }
        }
        *out.get_unchecked_mut(i) = d;
        i += 1;
    }
}

/// AVX-512 plane scan for pure-8-bit layouts (uniform PQ8 fast path) with
/// masked gathers and **exact per-lane early exit**.
///
/// Hardware adaptiveness: this body is COMPILED INTO EVERY stock x86-64
/// build (`#[target_feature(enable = "avx512f")]` on the fn — NOT
/// `#[cfg(target_feature = ...)]`) and selected at runtime by
/// `is_x86_feature_detected!("avx512f")` via
/// `bounded_scan_selection`/`scan_planes_bounded`. The runtime detection is
/// the safety guard: executing 512-bit gather intrinsics without the feature
/// is UB, so the dispatcher must never reach this fn on pre-AVX-512 hardware
/// (the `BoundedScanKernel::Avx512` arm is only constructed when the feature
/// was detected). On CPUs without AVX-512 the fn is never called and costs
/// nothing but its text segment.
///
/// Per 16-candidate group: each plane is gathered with a k-mask that zeroes
/// the lanes already proven to exceed `bound`, so the hardware skips those
/// lanes' memory access entirely; when every lane is dead the remaining
/// planes are skipped. This is the machine where the bounded-scan early exit
/// actually wins (AVX2 must issue the gather for all lanes regardless;
/// AVX-512 does not). Lossless: the set of finite outputs is exactly the
/// candidates with full distance < `bound`. Bit-exactness across ISAs: each
/// lane accumulates its planes in the same `acc[s & 3]` rotation order as the
/// AVX2 bounded kernel, dead lanes only ever add exact zeros (`x + 0.0 == x`
/// for these non-negative sums), and the result is stored per lane — no
/// horizontal reordering — so live-lane values match the AVX2 kernel bit for
/// bit and dead lanes are `f32::INFINITY` in both.
///
/// # Safety
///
/// Callers must guarantee: the CPU supports avx512f (runtime-detected), and
/// `planes` covers `m * plane_stride` bytes, `lut` covers `m * 256` f32
/// entries, `out` has at least `n_codes` f32s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn scan_planes_avx512_bounded(
    lut: &[f32],
    planes: &[u8],
    m: usize,
    plane_stride: usize,
    bound: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut_ptr = lut.as_ptr();
    let planes_ptr = planes.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let bound_v = _mm512_set1_ps(bound);
    let inf_v = _mm512_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    while i + 16 <= plane_stride {
        // 16 independent accumulators (one per lane) keep the add chains
        // short across the plane loop.
        let mut acc: [__m512; 4] = [_mm512_setzero_ps(); 4];
        let mut dead: __mmask16 = 0;
        let mut s = 0usize;
        while s < m {
            // Expand 16 code bytes (1 per lane) to 16 dword indices.
            let codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                planes_ptr.add(s * plane_stride + i) as *const __m128i
            ));
            let g = _mm512_mask_i32gather_ps(
                _mm512_setzero_ps(),
                !dead,
                codes,
                lut_ptr.add(s * 256),
                4,
            );
            acc[s & 3] = _mm512_add_ps(acc[s & 3], g);
            s += 1;
            let total = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
            dead |= _mm512_cmp_ps_mask(total, bound_v, _CMP_GE_OQ);
            if dead == 0xFFFF {
                break;
            }
        }
        let total = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        let res = _mm512_mask_blend_ps(dead, total, inf_v);
        _mm512_storeu_ps(out_ptr.add(i), res);
        i += 16;
    }
    while i < plane_stride {
        let mut d = 0.0f32;
        for s in 0..m {
            d += *lut_ptr.add(s * 256 + *planes_ptr.add(s * plane_stride + i) as usize);
            if d >= bound {
                d = f32::INFINITY;
                break;
            }
        }
        *out_ptr.add(i) = d;
        i += 1;
    }
}

/// AVX2 plane scan for pure-8-bit layouts with **exact group-level early
/// exit** (uniform PQ8 fast path).
///
/// Per 8-candidate group: gathers proceed plane by plane; after each plane
/// the group's running total is compared against `bound`, and once *all 8*
/// lanes have provably exceeded it (every LUT entry is non-negative, so the
/// total can only grow), the remaining planes are skipped entirely — their
/// gathers and code-byte reads never happen. Dead lanes are written as
/// `f32::INFINITY`; live lanes carry their full distance. Lossless: the set
/// of finite outputs is exactly the candidates with full distance < `bound`.
///
/// # Safety
///
/// Callers must guarantee: `planes` covers `m * plane_stride` bytes (each
/// plane `s` reads bytes `[s*plane_stride, s*plane_stride + n_codes)`), `lut`
/// covers `m * 256` f32 entries, and `out` has at least `n_codes` f32s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_planes_avx2_bounded(
    lut: &[f32],
    planes: &[u8],
    m: usize,
    plane_stride: usize,
    bound: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut_ptr = lut.as_ptr();
    let planes_ptr = planes.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let bound_v = _mm256_set1_ps(bound);
    let inf_v = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    while i + 8 <= plane_stride {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut dead = _mm256_setzero_ps();
        let mut s = 0usize;
        while s < m {
            let p = planes_ptr.add(s * plane_stride + i);
            let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
            let g = _mm256_i32gather_ps(lut_ptr.add(s * 256), idx, 4);
            // Dead lanes contribute nothing further (their total already
            // reached the bound; entries are non-negative so it stays put).
            let g = _mm256_andnot_ps(dead, g);
            match s & 3 {
                0 => acc0 = _mm256_add_ps(acc0, g),
                1 => acc1 = _mm256_add_ps(acc1, g),
                2 => acc2 = _mm256_add_ps(acc2, g),
                _ => acc3 = _mm256_add_ps(acc3, g),
            }
            s += 1;
            // After each plane, mark lanes that crossed the bound; if every
            // lane is dead, this group needs no further planes.
            let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            dead = _mm256_or_ps(dead, _mm256_cmp_ps(total, bound_v, _CMP_GE_OQ));
            if _mm256_movemask_ps(dead) == 0xFF {
                break;
            }
        }
        let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        // Live lanes: full distance. Dead lanes: INFINITY (never enters heap).
        _mm256_storeu_ps(out_ptr.add(i), _mm256_blendv_ps(total, inf_v, dead));
        i += 8;
    }
    while i < plane_stride {
        let mut d = 0.0f32;
        for s in 0..m {
            d += *lut_ptr.add(s * 256 + *planes_ptr.add(s * plane_stride + i) as usize);
            if d >= bound {
                d = f32::INFINITY;
                break;
            }
        }
        *out_ptr.add(i) = d;
        i += 1;
    }
}

/// AVX2 plane scan for pure-8-bit layouts (uniform PQ8 fast path).
/// Ported from the proven orbvec kernel.
///
/// # Safety
///
/// Callers must guarantee: `planes` covers `m * plane_stride` bytes (each
/// plane `s` reads bytes `[s*plane_stride, s*plane_stride + n_codes)`), `lut`
/// covers `m * 256` f32 entries, and `out` has at least `n_codes` f32s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_planes_avx2(
    lut: &[f32],
    planes: &[u8],
    m: usize,
    plane_stride: usize,
    n_codes: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut_ptr = lut.as_ptr();
    let planes_ptr = planes.as_ptr();
    let out_ptr = out.as_mut_ptr();
    // M5: software-prefetch the code bytes 4 groups ahead for every plane
    // stream. The kernel reads 16 concurrent plane streams per list, more
    // than the hardware stream trackers (typically 8-12) can follow, so the
    // first planes of each list miss to L2/DRAM; issuing the prefetches while
    // the current group's gathers are in flight hides that latency. Bound to
    // `n_codes` so the addresses stay inside the region. The gate is read
    // once here (NOT per group) so the hottest loop pays no atomic load;
    // default ON, A/B-able via `L2_SCAN_PREFETCH`.
    let prefetch_on = scan_prefetch_enabled();
    let mut i = 0usize;
    while i + 8 <= n_codes {
        // M5: software-prefetch the code bytes 4 groups ahead for every plane
        // stream. The kernel reads 16 concurrent plane streams per list, more
        // than the hardware stream trackers (typically 8-12) can follow, so
        // the first planes of each list miss to L2/DRAM; issuing the
        // prefetches here (while the current group's gathers are in flight)
        // hides that latency. Bound to `n_codes` so the addresses stay inside
        // the region. Gated by `L2_SCAN_PREFETCH` (read once at entry, default
        // ON) so the hottest loop pays no atomic load.
        if prefetch_on && i + 40 <= n_codes {
            let pf = i + 32;
            for s in 0..m {
                _mm_prefetch::<_MM_HINT_T0>(planes_ptr.add(s * plane_stride + pf) as *const i8);
            }
        }
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut s = 0usize;
        while s + 4 <= m {
            let p0 = planes_ptr.add(s * plane_stride + i);
            let idx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p0 as *const __m128i));
            acc0 = _mm256_add_ps(acc0, _mm256_i32gather_ps(lut_ptr.add(s * 256), idx0, 4));
            let p1 = planes_ptr.add((s + 1) * plane_stride + i);
            let idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p1 as *const __m128i));
            acc1 = _mm256_add_ps(
                acc1,
                _mm256_i32gather_ps(lut_ptr.add((s + 1) * 256), idx1, 4),
            );
            let p2 = planes_ptr.add((s + 2) * plane_stride + i);
            let idx2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p2 as *const __m128i));
            acc2 = _mm256_add_ps(
                acc2,
                _mm256_i32gather_ps(lut_ptr.add((s + 2) * 256), idx2, 4),
            );
            let p3 = planes_ptr.add((s + 3) * plane_stride + i);
            let idx3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p3 as *const __m128i));
            acc3 = _mm256_add_ps(
                acc3,
                _mm256_i32gather_ps(lut_ptr.add((s + 3) * 256), idx3, 4),
            );
            s += 4;
        }
        while s < m {
            let p = planes_ptr.add(s * plane_stride + i);
            let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
            acc0 = _mm256_add_ps(acc0, _mm256_i32gather_ps(lut_ptr.add(s * 256), idx, 4));
            s += 1;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        _mm256_storeu_ps(out_ptr.add(i), acc);
        i += 8;
    }
    while i < n_codes {
        let mut d = 0.0f32;
        for s in 0..m {
            d += *lut_ptr.add(s * 256 + *planes_ptr.add(s * plane_stride + i) as usize);
        }
        *out_ptr.add(i) = d;
        i += 1;
    }
}

/// M8-P2: multi-query AVX2 plane scan (register-level query interleave).
///
/// Processes `q` queries (2..=4) against the SAME code region in one loop.
/// The gather-index vectors are built ONCE per plane and shared by all
/// queries (codes are identical); each query then gathers from its own LUT
/// (different base pointer). The q independent gather chains are issued
/// back-to-back, so the L1 gather latency of one query is hidden by the
/// others' work — the mechanism M5-3 did NOT test (it shared code reads but
/// still scanned per query, serially).
///
/// Requires a uniform 8-bit layout (m8 planes of `plane_stride` bytes,
/// `plane_stride == n_codes` in the per-list layout). Mixed 4/8-bit layouts
/// fall back to the scalar reference.
///
/// # Safety
///
/// Callers must guarantee: every `luts[q]` covers `m * 256` f32s, `planes`
/// covers `m * plane_stride` bytes, and every `outs[q]` has at least
/// `n_codes` f32s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_planes_avx2_mq(
    luts: &[&[f32]],
    planes: &[u8],
    m: usize,
    plane_stride: usize,
    n_codes: usize,
    outs: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(outs.len(), luts.len());
    let planes_ptr = planes.as_ptr();
    // M5-2 parity: software-prefetch the shared code bytes for every plane
    // stream 4 groups ahead. Codes are shared across queries, so ONE prefetch
    // set per group covers all Q queries (unlike the per-query LUT gathers,
    // which stay in L1). Gated by the same L2_SCAN_PREFETCH knob.
    let prefetch_on = scan_prefetch_enabled();
    let mut i = 0usize;
    while i + 8 <= n_codes {
        if prefetch_on && i + 40 <= n_codes {
            let pf = i + 32;
            for s in 0..m {
                _mm_prefetch::<_MM_HINT_T0>(planes_ptr.add(s * plane_stride + pf) as *const i8);
            }
        }
        // [query][accumulator]: 4 independent add chains per query keep the
        // dependency depth flat across the (up to 4q) per-group gathers.
        let mut acc = [[_mm256_setzero_ps(); 4]; 4];
        let mut s = 0usize;
        while s + 4 <= m {
            // Shared index vectors: one per plane, valid for all queries.
            let p0 = planes_ptr.add(s * plane_stride + i);
            let idx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p0 as *const __m128i));
            let p1 = planes_ptr.add((s + 1) * plane_stride + i);
            let idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p1 as *const __m128i));
            let p2 = planes_ptr.add((s + 2) * plane_stride + i);
            let idx2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p2 as *const __m128i));
            let p3 = planes_ptr.add((s + 3) * plane_stride + i);
            let idx3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p3 as *const __m128i));
            for (qi, lut) in luts.iter().enumerate() {
                let lut_ptr = lut.as_ptr();
                acc[qi][0] = _mm256_add_ps(
                    acc[qi][0],
                    _mm256_i32gather_ps(lut_ptr.add(s * 256), idx0, 4),
                );
                acc[qi][1] = _mm256_add_ps(
                    acc[qi][1],
                    _mm256_i32gather_ps(lut_ptr.add((s + 1) * 256), idx1, 4),
                );
                acc[qi][2] = _mm256_add_ps(
                    acc[qi][2],
                    _mm256_i32gather_ps(lut_ptr.add((s + 2) * 256), idx2, 4),
                );
                acc[qi][3] = _mm256_add_ps(
                    acc[qi][3],
                    _mm256_i32gather_ps(lut_ptr.add((s + 3) * 256), idx3, 4),
                );
            }
            s += 4;
        }
        while s < m {
            let p = planes_ptr.add(s * plane_stride + i);
            let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
            for (qi, lut) in luts.iter().enumerate() {
                let lut_ptr = lut.as_ptr();
                acc[qi][0] = _mm256_add_ps(
                    acc[qi][0],
                    _mm256_i32gather_ps(lut_ptr.add(s * 256), idx, 4),
                );
            }
            s += 1;
        }
        for (qi, out) in outs.iter_mut().enumerate() {
            let total = _mm256_add_ps(
                _mm256_add_ps(acc[qi][0], acc[qi][1]),
                _mm256_add_ps(acc[qi][2], acc[qi][3]),
            );
            _mm256_storeu_ps(out.as_mut_ptr().add(i), total);
        }
        i += 8;
    }
    while i < n_codes {
        for (qi, lut) in luts.iter().enumerate() {
            let mut d = 0.0f32;
            for s in 0..m {
                d += *lut
                    .get_unchecked(s * 256 + *planes.get_unchecked(s * plane_stride + i) as usize);
            }
            *outs[qi].get_unchecked_mut(i) = d;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Two-tier PQ (v5) - tier-F (filter) scan kernels (spec 9.1)
// ---------------------------------------------------------------------------
//
// The tier-F distance of a vector is the ADC sum over m4 uniform 4-bit groups
// against a 16-entry-per-group LUT. The production kernel is gather-free
// (vpgatherdd is the single largest scan cost on this CPU - see the
// `scan_planes` note): a pshufb nibble lookup against u16 fixed-point tables,
// with the lo/hi byte halves accumulated SEPARATELY so every u16 lane stays
// at <= m4 * 255 = 3060 < 65535 (no overflow - the per-plane value is
// lo + 256*hi and the sums distribute), combined once per block. The scalar
// kernel is bit-exact with the AVX2 kernel (integer math, no reassociation).

/// Read-once cache for the `L2_TT_KERNEL` knob (0 = unset, 1 = phase1, 2 =
/// u16). `phase1` forces the bring-up gather kernel (the existing mixed
/// `scan_planes` over the filter descriptors, keyed by f32 bit patterns);
/// `u16` (the default) forces the gather-free pshufb kernel. Same AtomicU8
/// discipline as every hot-path env knob.
static TT_KERNEL_MODE: AtomicU8 = AtomicU8::new(0);

pub fn coarse_kernel_phase1() -> bool {
    match TT_KERNEL_MODE.load(AtomicOrdering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let phase1 = std::env::var("L2_TT_KERNEL")
                .map(|v| v.eq_ignore_ascii_case("phase1"))
                .unwrap_or(false);
            TT_KERNEL_MODE.store(if phase1 { 1 } else { 2 }, AtomicOrdering::Relaxed);
            phase1
        }
    }
}

#[cfg(test)]
pub(crate) fn reset_coarse_kernel_cache() {
    TT_KERNEL_MODE.store(0, AtomicOrdering::Relaxed);
}

/// Convert a tier-F f32 ADC LUT (flat `[g*16 + c]`, from `fill_adc_lut` on a
/// uniform-4 quantizer) into the kernel-facing split-byte tables: the u16
/// fixed-point distance `lut_u16[i] = round(f_lut[i] * S)` with
/// `S = 65535 / max(f_lut)` (spec 9.1). A degenerate all-zero LUT (R4) gets
/// `S = 1.0`: every entry maps to 0, the filter degenerates to "keep the
/// first keep_n positions" - a safe degradation (dedicated test).
/// Entry quantization error is <= 0.5/S relative to the max entry
/// (<= 1.5e-5 relative) - orders of magnitude below the 4-bit code error.
pub fn convert_coarse_lut(f_lut: &[f32], lut_lo: &mut [u8], lut_hi: &mut [u8]) {
    debug_assert_eq!(lut_lo.len(), f_lut.len(), "lut_lo must match the f32 LUT");
    debug_assert_eq!(lut_hi.len(), f_lut.len(), "lut_hi must match the f32 LUT");
    let max = f_lut.iter().copied().fold(0.0f32, f32::max);
    debug_assert!(
        f_lut.iter().all(|v| v.is_finite() && *v >= 0.0),
        "tier-F LUT entries are non-negative squared distances"
    );
    let s = if max > 0.0 { 65535.0 / max } else { 1.0 };
    for (i, &v) in f_lut.iter().enumerate() {
        let x = ((v * s).round() as i64).clamp(0, 65535) as u16;
        lut_lo[i] = x as u8;
        lut_hi[i] = (x >> 8) as u8;
    }
}

/// Scalar tier-F scan (reference + fallback): one u32 key per code,
/// `Σ_g (lut_lo[g*16+c] + 256 * lut_hi[g*16+c])`. Bit-exact with the AVX2
/// kernel (pure integer math).
pub fn scan_coarse_u16_scalar(
    lut_lo: &[u8],
    lut_hi: &[u8],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    out: &mut [u32],
) {
    debug_assert!(lut_lo.len() >= m4 * 16 && lut_hi.len() >= m4 * 16);
    debug_assert!(planes.len() >= m4 * stride4);
    debug_assert!(out.len() >= n_codes);
    for i in 0..n_codes {
        let mut d = 0u32;
        for g in 0..m4 {
            let byte = planes[g * stride4 + i / 2];
            let c = ((byte >> (4 * (i % 2))) & 0x0F) as usize;
            d += lut_lo[g * 16 + c] as u32 + ((lut_hi[g * 16 + c] as u32) << 8);
        }
        out[i] = d;
    }
}

/// AVX2 tier-F scan (spec 9.1): gather-free pshufb nibble lookup against u16
/// fixed-point tables, 16 vectors per iteration. Per plane, the 8 code bytes
/// at `plane_base + i/2` carry the nibble codes of vectors i..i+8 (low nibble
/// = even position); `and/srli/unpacklo` builds the 16 nibble indices in
/// vector order, two `pshufb`s look the lo/hi LUT bytes up, and the byte
/// halves accumulate in separate u16 lanes (each <= m4*255 < 65535 - no
/// overflow). One widening combine per block: `d = Σlo + 256*Σhi` (exact
/// algebra: the per-plane value is `lo + 256*hi`). Bit-exact with the scalar
/// kernel.
///
/// # Safety
///
/// Callers must guarantee: `lut_lo`/`lut_hi` cover `m4 * 16` bytes each,
/// `planes` covers `m4 * stride4` bytes, `out` has at least `n_codes` u32s.
/// Every vector load is provably inside `planes` via the loop conditions
/// (`i/2 + 12 <= stride4` for the 16-block's two loads, `i/2 + 8 <= stride4`
/// for the 8-block's load) — no load crosses the region end.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_coarse_u16_avx2(
    lut_lo: &[u8],
    lut_hi: &[u8],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    out: &mut [u32],
) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let nibble_mask = _mm_set1_epi8(0x0F);
    let lut_lo_ptr = lut_lo.as_ptr();
    let lut_hi_ptr = lut_hi.as_ptr();
    let planes_ptr = planes.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    // Load-safety bounds (RA-001): each `loadl_epi64` reads 8 bytes, so the
    // 16-block (loads at i/2 and i/2+4) requires `i/2 + 12 <= stride4` and
    // the 8-block (one load at i/2) requires `i/2 + 8 <= stride4` — for the
    // LAST plane these must hold against the plane's own stride, or the load
    // crosses the end of `planes` (a real fault risk when the tier-F region
    // ends exactly at the allocation edge, e.g. after `from_bytes`). The
    // bit-exact scalar tail finishes whatever the vector loops decline.
    while i + 16 <= n_codes && i / 2 + 12 <= stride4 {
        // Two independent 8-lane accumulator pairs (vectors i..i+8 and
        // i+8..i+16 share nothing; two pairs keep 4 u16 add chains in
        // flight across the plane loop).
        let mut acc0_lo = _mm_setzero_si128();
        let mut acc0_hi = _mm_setzero_si128();
        let mut acc1_lo = _mm_setzero_si128();
        let mut acc1_hi = _mm_setzero_si128();
        let mut g = 0usize;
        while g < m4 {
            let base = planes_ptr.add(g * stride4 + i / 2);
            let tbl_lo = _mm_loadu_si128(lut_lo_ptr.add(g * 16) as *const __m128i);
            let tbl_hi = _mm_loadu_si128(lut_hi_ptr.add(g * 16) as *const __m128i);
            // First 8 vectors: bytes [i/2 .. i/2+8).
            let codes0 = _mm_loadl_epi64(base as *const __m128i);
            let lo_nib0 = _mm_and_si128(codes0, nibble_mask);
            let hi_nib0 = _mm_and_si128(_mm_srli_epi16(codes0, 4), nibble_mask);
            let idx0 = _mm_unpacklo_epi8(lo_nib0, hi_nib0);
            acc0_lo = _mm_add_epi16(
                acc0_lo,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_lo, idx0), zero),
            );
            acc0_hi = _mm_add_epi16(
                acc0_hi,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_hi, idx0), zero),
            );
            // Second 8 vectors: bytes [i/2+4 .. i/2+12).
            let codes1 = _mm_loadl_epi64(base.add(4) as *const __m128i);
            let lo_nib1 = _mm_and_si128(codes1, nibble_mask);
            let hi_nib1 = _mm_and_si128(_mm_srli_epi16(codes1, 4), nibble_mask);
            let idx1 = _mm_unpacklo_epi8(lo_nib1, hi_nib1);
            acc1_lo = _mm_add_epi16(
                acc1_lo,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_lo, idx1), zero),
            );
            acc1_hi = _mm_add_epi16(
                acc1_hi,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_hi, idx1), zero),
            );
            g += 1;
        }
        // The only widening in the loop: d = Σlo + 256·Σhi.
        // 256-bit widening: 8 u16 lanes -> 8 u32 lanes (the 128-bit
        // `_mm_cvtepu16_epi32` widens only the LOW 4 lanes - the bit-exactness
        // test caught exactly that).
        let d0 = _mm256_add_epi32(
            _mm256_cvtepu16_epi32(acc0_lo),
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(acc0_hi), 8),
        );
        let d1 = _mm256_add_epi32(
            _mm256_cvtepu16_epi32(acc1_lo),
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(acc1_hi), 8),
        );
        _mm256_storeu_si256(out_ptr.add(i) as *mut __m256i, d0);
        _mm256_storeu_si256(out_ptr.add(i + 8) as *mut __m256i, d1);
        i += 16;
    }
    while i + 8 <= n_codes && i / 2 + 8 <= stride4 {
        let mut acc_lo = _mm_setzero_si128();
        let mut acc_hi = _mm_setzero_si128();
        let mut g = 0usize;
        while g < m4 {
            let base = planes_ptr.add(g * stride4 + i / 2);
            let tbl_lo = _mm_loadu_si128(lut_lo_ptr.add(g * 16) as *const __m128i);
            let tbl_hi = _mm_loadu_si128(lut_hi_ptr.add(g * 16) as *const __m128i);
            let codes = _mm_loadl_epi64(base as *const __m128i);
            let lo_nib = _mm_and_si128(codes, nibble_mask);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble_mask);
            let idx = _mm_unpacklo_epi8(lo_nib, hi_nib);
            acc_lo = _mm_add_epi16(
                acc_lo,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_lo, idx), zero),
            );
            acc_hi = _mm_add_epi16(
                acc_hi,
                _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl_hi, idx), zero),
            );
            g += 1;
        }
        let d = _mm256_add_epi32(
            _mm256_cvtepu16_epi32(acc_lo),
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(acc_hi), 8),
        );
        _mm256_storeu_si256(out_ptr.add(i) as *mut __m256i, d);
        i += 8;
    }
    while i < n_codes {
        let mut d = 0u32;
        for g in 0..m4 {
            let byte = *planes_ptr.add(g * stride4 + i / 2);
            let c = ((byte >> (4 * (i % 2))) & 0x0F) as usize;
            d += *lut_lo_ptr.add(g * 16 + c) as u32 + ((*lut_hi_ptr.add(g * 16 + c) as u32) << 8);
        }
        *out_ptr.add(i) = d;
        i += 1;
    }
}

/// Tier-F scan dispatcher: `L2_SCAN_KERNEL=scalar` forces the scalar kernel
/// (same knob as the tier-R scan - one switch for hybrid boxes), AVX2 takes
/// the pshufb kernel, everything else falls back to scalar.
pub fn scan_coarse_u16(
    lut_lo: &[u8],
    lut_hi: &[u8],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    out: &mut [u32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if !scan_kernel_force_scalar() && is_x86_feature_detected!("avx2") {
            // SAFETY: bounds verified by the caller (same contract as the
            // scalar kernel below).
            unsafe {
                scan_coarse_u16_avx2(lut_lo, lut_hi, planes, m4, stride4, n_codes, out);
            }
            return;
        }
    }
    scan_coarse_u16_scalar(lut_lo, lut_hi, planes, m4, stride4, n_codes, out);
}

/// Scalar multi-query tier-F scan (reference + fallback for the fused lane's
/// interleave): `q` queries against one shared code region, one output lane
/// per query. Bit-exact with the AVX2 mq kernel.
pub fn scan_coarse_u16_mq_scalar(
    luts_lo: &[&[u8]],
    luts_hi: &[&[u8]],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    outs: &mut [&mut [u32]],
) {
    debug_assert_eq!(luts_lo.len(), luts_hi.len());
    debug_assert_eq!(luts_lo.len(), outs.len());
    for (qi, out) in outs.iter_mut().enumerate() {
        scan_coarse_u16_scalar(luts_lo[qi], luts_hi[qi], planes, m4, stride4, n_codes, out);
    }
}

/// AVX2 multi-query tier-F scan (spec 9.1's mq variant): the nibble index
/// vector `idx` is query-INDEPENDENT - built once per plane per block, then
/// the 6-op pshufb+accumulate sequence runs per query (2..=4), exactly the
/// amortization `scan_planes_avx2_mq` exploits for the tier-R scan. Bit-exact
/// with the per-query scalar kernel.
///
/// # Safety
///
/// Same contract as `scan_coarse_u16_avx2`, applied per query lane. Every
/// vector load is provably inside `planes` via the loop condition
/// (`i/2 + 8 <= stride4`) — no load crosses the region end.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_coarse_u16_mq_avx2(
    luts_lo: &[&[u8]],
    luts_hi: &[&[u8]],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    outs: &mut [&mut [u32]],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(luts_lo.len(), luts_hi.len());
    debug_assert_eq!(luts_lo.len(), outs.len());
    let zero = _mm_setzero_si128();
    let nibble_mask = _mm_set1_epi8(0x0F);
    let planes_ptr = planes.as_ptr();
    let q = luts_lo.len();
    // RA-003: FIXED-SIZE STACK ARRAYS, hoisted out of the block loop. The
    // query count is bounded to 2..=4 by the `scan_planes_mq` contract
    // (debug-asserted below) — the same bound `scan_planes_avx2_mq`'s
    // `[query][4]` accumulator pool relies on — so `[__m128i; 4]` /
    // `[(__m128i, __m128i); 4]` cover every lane and the fused-lane hot path
    // is allocation-free (the previous per-block `vec![]`/`collect()` pair
    // cost three heap allocations per 8-vector block per list-chunk).
    debug_assert!(
        (2..=4).contains(&q),
        "mq tier-F kernel requires 2..=4 queries"
    );
    let mut acc_lo = [_mm_setzero_si128(); 4];
    let mut acc_hi = [_mm_setzero_si128(); 4];
    let mut tbl = [(_mm_setzero_si128(), _mm_setzero_si128()); 4];
    let mut i = 0usize;
    // RA-001: the 8-byte `loadl_epi64` must stay inside the plane — bound
    // the block by `i/2 + 8 <= stride4` and let the bit-exact scalar tail
    // finish the list.
    while i + 8 <= n_codes && i / 2 + 8 <= stride4 {
        for entry in acc_lo.iter_mut().take(q) {
            *entry = _mm_setzero_si128();
        }
        for entry in acc_hi.iter_mut().take(q) {
            *entry = _mm_setzero_si128();
        }
        let mut g = 0usize;
        while g < m4 {
            for qi in 0..q {
                tbl[qi] = (
                    _mm_loadu_si128(luts_lo[qi].as_ptr().add(g * 16) as *const __m128i),
                    _mm_loadu_si128(luts_hi[qi].as_ptr().add(g * 16) as *const __m128i),
                );
            }
            let codes = _mm_loadl_epi64(planes_ptr.add(g * stride4 + i / 2) as *const __m128i);
            let lo_nib = _mm_and_si128(codes, nibble_mask);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble_mask);
            let idx = _mm_unpacklo_epi8(lo_nib, hi_nib);
            for qi in 0..q {
                acc_lo[qi] = _mm_add_epi16(
                    acc_lo[qi],
                    _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl[qi].0, idx), zero),
                );
                acc_hi[qi] = _mm_add_epi16(
                    acc_hi[qi],
                    _mm_unpacklo_epi8(_mm_shuffle_epi8(tbl[qi].1, idx), zero),
                );
            }
            g += 1;
        }
        for (qi, out) in outs.iter_mut().enumerate() {
            let d = _mm256_add_epi32(
                _mm256_cvtepu16_epi32(acc_lo[qi]),
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(acc_hi[qi]), 8),
            );
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, d);
        }
        i += 8;
    }
    while i < n_codes {
        for (qi, out) in outs.iter_mut().enumerate() {
            let mut d = 0u32;
            for g in 0..m4 {
                let byte = *planes_ptr.add(g * stride4 + i / 2);
                let c = ((byte >> (4 * (i % 2))) & 0x0F) as usize;
                d += luts_lo[qi][g * 16 + c] as u32 + ((luts_hi[qi][g * 16 + c] as u32) << 8);
            }
            *out.get_unchecked_mut(i) = d;
        }
        i += 1;
    }
}

/// Multi-query tier-F scan dispatcher (fused lane): same knob discipline as
/// the single-query dispatcher.
pub fn scan_coarse_u16_mq(
    luts_lo: &[&[u8]],
    luts_hi: &[&[u8]],
    planes: &[u8],
    m4: usize,
    stride4: usize,
    n_codes: usize,
    outs: &mut [&mut [u32]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if !scan_kernel_force_scalar() && is_x86_feature_detected!("avx2") {
            // SAFETY: bounds verified by the caller (same contract as the
            // scalar kernel below).
            unsafe {
                scan_coarse_u16_mq_avx2(luts_lo, luts_hi, planes, m4, stride4, n_codes, outs);
            }
            return;
        }
    }
    scan_coarse_u16_mq_scalar(luts_lo, luts_hi, planes, m4, stride4, n_codes, outs);
}

/// M8-P2: number of queries interleaved per scan chunk in the fused-batch
/// lane. Env `L2_MQ_GROUP` overrides (clamped to 2..=4); defaults to 2, the
/// measured best on this machine (kernel A/B: 2-way −17.6…−21.1% scan cost,
/// 4-way ≈ −18.9%; 4-way spills the per-query LUTs past L1).
pub fn mq_group_size() -> usize {
    match std::env::var("L2_MQ_GROUP") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(g) if (2..=4).contains(&g) => g,
            _ => 2,
        },
        Err(_) => 2,
    }
}

/// M8-P2: master switch for the multi-query scan in the fused-batch lane.
/// `L2_MQ_SCAN=0` restores the per-query path (the A/B control lane).
pub fn mq_scan_enabled() -> bool {
    std::env::var("L2_MQ_SCAN")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Scalar multi-query reference (equivalence testing; also the fallback for
/// mixed 4/8-bit layouts, where the SIMD interleave does not apply).
pub fn scan_planes_mq_scalar(
    luts: &[&[f32]],
    planes: &[u8],
    m: usize,
    plane_stride: usize,
    n_codes: usize,
    outs: &mut [&mut [f32]],
) {
    for (qi, lut) in luts.iter().enumerate() {
        for i in 0..n_codes {
            let mut d = 0.0f32;
            for s in 0..m {
                d += lut[s * 256 + planes[s * plane_stride + i] as usize];
            }
            outs[qi][i] = d;
        }
    }
}

// ---------------------------------------------------------------------------
// DPQ (dynamic precision quantization)
// ---------------------------------------------------------------------------

pub struct DynamicQuantizerImpl {
    pub subdim: usize,
    pub dim: usize,
    pub pq: Option<PqQuantizer>,
}

impl DynamicQuantizerImpl {
    pub fn new(dim: usize, subdim: usize) -> Self {
        Self {
            subdim,
            dim,
            pq: None,
        }
    }
}

impl DynamicQuantizer for DynamicQuantizerImpl {
    type Error = String;

    fn analyze_dimensions(&mut self, vectors: &[f32], dim: usize, n: usize) -> DimensionAnalysis {
        let mut mean = vec![0.0f32; dim];
        for i in 0..n {
            let row = &vectors[i * dim..(i + 1) * dim];
            for d in 0..dim {
                mean[d] += row[d];
            }
        }
        let inv = 1.0 / n.max(1) as f32;
        for d in 0..dim {
            mean[d] *= inv;
        }
        let mut variance = vec![0.0f32; dim];
        for i in 0..n {
            let row = &vectors[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let diff = row[d] - mean[d];
                variance[d] += diff * diff;
            }
        }
        let inv2 = 1.0 / n.max(1) as f32;
        for d in 0..dim {
            variance[d] *= inv2;
        }
        DimensionAnalysis {
            dim,
            variance,
            bits_per_dim: vec![4; dim],
        }
    }

    fn allocate_bits(
        &self,
        analysis: &DimensionAnalysis,
        code_bytes_budget: usize,
        n: usize,
    ) -> Vec<usize> {
        allocate_bits_from_variance(analysis, self.subdim, self.dim, code_bytes_budget, n)
    }

    fn train_codebooks(
        &mut self,
        residuals: &[f32],
        dim: usize,
        n: usize,
        bits: &[usize],
    ) -> Result<(), Self::Error> {
        self.dim = dim;
        let mut pq = PqQuantizer::from_bits(dim, self.subdim, bits.to_vec());
        pq.train(residuals, n, 12, 0x5eed);
        self.pq = Some(pq);
        Ok(())
    }

    fn encode(&self, residual: &[f32], out: &mut [u8]) -> Result<(), Self::Error> {
        let pq = self.pq.as_ref().ok_or("quantizer not trained")?;
        let code = pq.encode_one(residual);
        out.copy_from_slice(&code);
        Ok(())
    }

    fn decode(&self, code: &[u8]) -> Result<Vec<f32>, Self::Error> {
        let pq = self.pq.as_ref().ok_or("quantizer not trained")?;
        Ok(pq.decode_one(code))
    }
}

/// Allocate bits {4, 8} per subquantizer from residual variance.
///
/// Strategy: start all groups at 4 bits; upgrade groups with the highest
/// variance to 8 bits, in descending variance order, until the total code size
/// fits `code_bytes_budget`. Each upgrade adds 0.5 bytes/vector, so the number
/// of upgrades is bounded by `2 * (budget_per_vector - m/2)`.
pub fn allocate_bits_from_variance(
    analysis: &DimensionAnalysis,
    subdim: usize,
    dim: usize,
    code_bytes_budget: usize,
    n: usize,
) -> Vec<usize> {
    let m = dim / subdim;
    if m == 0 || n == 0 {
        return Vec::new();
    }
    // Group variance = sum of per-dim variance within the group.
    let mut group_variance: Vec<(usize, f32)> = (0..m)
        .map(|s| {
            let var: f32 = (0..subdim).map(|d| analysis.variance[s * subdim + d]).sum();
            (s, var)
        })
        .collect();
    group_variance.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Baseline: all-4-bit costs m/2 bytes/vector (packed). Each 8-bit upgrade
    // adds 0.5 bytes/vector. bytes/vector = m/2 + upgrades/2.
    let budget_per_vector = (code_bytes_budget as f64) / (n as f64).max(1.0);
    let mut upgrades = ((2.0 * budget_per_vector - m as f64) / 2.0).floor() as i64;
    upgrades = upgrades.clamp(0, m as i64);

    let mut bits = vec![4usize; m];
    for (s, _) in group_variance.iter().take(upgrades as usize) {
        bits[*s] = 8;
    }
    bits
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// RA-003 closure: a counting global allocator (test-binary only) so the
/// allocation-freedom of the hot-path mq kernel is ASSERTED, not assumed.
/// Counting is gated by a THREAD-LOCAL measuring flag, so only allocations
/// made by the measuring thread count — a process-global counter would also
/// see every other concurrently-running test's allocations and flake.
#[cfg(test)]
struct CountingAlloc;

#[cfg(test)]
static ALLOC_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static MEASURING_ALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn count_allocations_in<R>(f: impl FnOnce() -> R) -> (R, usize) {
    MEASURING_ALLOC.with(|m| m.set(true));
    let before = ALLOC_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let r = f();
    let after = ALLOC_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    MEASURING_ALLOC.with(|m| m.set(false));
    (r, after - before)
}

#[cfg(test)]
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if MEASURING_ALLOC.with(|m| m.get()) {
            ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        std::alloc::System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        std::alloc::System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        if MEASURING_ALLOC.with(|m| m.get()) {
            ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        std::alloc::System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if MEASURING_ALLOC.with(|m| m.get()) {
            ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        std::alloc::System.realloc(ptr, layout, new_size)
    }
}

#[cfg(test)]
#[global_allocator]
static COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian_clusters(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            let row = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                row[d] = c * 10.0 + rng.gen::<f32>() * 1.0;
            }
        }
        out
    }
    #[test]

    fn binary_quantizer_roundtrip_and_hamming() {
        let vectors = gaussian_clusters(500, 64, 8, 1);
        let bq = BinaryQuantizer::train(&vectors, 64, 500);
        // Vector 0 is from cluster 0 (values ~0), vector 7 from cluster 7
        // (values ~70): their sign codes must differ.
        let code = bq.encode(&vectors[..64]);
        assert_eq!(code.len(), 8);
        assert_eq!(bq.hamming(&code, &code), 0);
        // Cluster 7 (values ~70) sits above the mean (~35), so its sign code
        // differs from cluster 0 (values ~0).
        let other = bq.encode(&vectors[7 * 64..8 * 64]);
        assert!(bq.hamming(&code, &other) > 0);
    }
    #[test]

    fn pq4_encode_decode_approximation() {
        let vectors = gaussian_clusters(2000, 32, 4, 2);
        let mut pq = PqQuantizer::from_bits(32, 4, vec![4; 8]);
        pq.train(&vectors, 2000, 8, 3);
        assert_eq!(pq.bytes_per_vector, 4);
        let code = pq.encode_one(&vectors[..32]);
        let approx = pq.decode_one(&code);
        let err = crate::utils::math::l2_sqr(&vectors[..32], &approx).sqrt();
        assert!(err < 3.0, "reconstruction error too large: {err}");
    }
    #[test]

    fn dpq_allocation_fits_budget() {
        let dim = 128;
        let subdim = 4;
        let m = dim / subdim;
        let analysis = DimensionAnalysis {
            dim,
            variance: (0..dim).map(|d| (d % 7) as f32 + 1.0).collect(),
            bits_per_dim: vec![4; dim],
        };
        // Budget: 17 bytes/vector x 1M vectors.
        let bits = allocate_bits_from_variance(&analysis, subdim, dim, 17 * 1_000_000, 1_000_000);
        assert_eq!(bits.len(), m);
        let bytes: usize = bits
            .iter()
            .map(|&b| if b == 8 { 1 } else { 0 })
            .sum::<usize>()
            + bits.iter().filter(|&&b| b == 4).count().div_ceil(2);
        assert!(bytes <= 17, "bytes/vector {bytes} exceeds budget");
        // High-variance groups must be 8-bit before low-variance groups.
        let first_high = bits[0];
        let last_low = bits[m - 1];
        assert!(first_high >= last_low);
    }
    #[test]

    fn group_descriptors_into_matches_vec_version() {
        // M5: the allocation-free `group_descriptors_into` (reused scratch)
        // must produce byte-identical descriptors to the Vec version it
        // replaced on the hot path — any divergence changes scan addresses.
        let vectors = gaussian_clusters(300, 32, 4, 5);
        let mut pq = PqQuantizer::from_bits(32, 4, vec![4, 8, 4, 8, 4, 4, 8, 4]);
        pq.train(&vectors, 300, 6, 11);
        for list_len in [1usize, 2, 7, 300] {
            let expected = pq.group_descriptors(list_len);
            let mut scratch: Vec<(u8, u32, usize, usize)> = Vec::new();
            let n = pq.group_descriptors_into(list_len, &mut scratch);
            assert_eq!(n, pq.m);
            assert_eq!(scratch, expected, "list_len {list_len}");
            // Reuse must clear the previous contents.
            let n2 = pq.group_descriptors_into(list_len + 1, &mut scratch);
            assert_eq!(n2, pq.m);
            assert_eq!(scratch, pq.group_descriptors(list_len + 1));
        }
    }
    #[test]

    fn mixed_scan_matches_naive() {
        let vectors = gaussian_clusters(300, 32, 4, 5);
        let mut pq = PqQuantizer::from_bits(32, 4, vec![4, 8, 4, 8, 4, 4, 8, 4]);
        pq.train(&vectors, 300, 6, 11);
        let query = vec![5.0f32; 32];
        let lut = pq.adc_lut(&query);
        let list_len = 300;
        let region = pq.list_region_bytes(list_len);
        let mut planes = vec![0u8; region];
        // Fill planes naively.
        let descs = pq.group_descriptors(list_len);
        for i in 0..list_len {
            let code = pq.encode_one(&vectors[i * 32..(i + 1) * 32]);
            // Re-encode per group into planes using descriptor layout.
            let mut bc = 0usize;
            let mut nc = 0usize;
            for s in 0..pq.m {
                if pq.bits[s] == 8 {
                    let code_v = code[bc];
                    bc += 1;
                    let (_, _, off, _stride) = descs[s];
                    planes[off + i] = code_v;
                } else {
                    let code_v = code[bc + nc / 2];
                    let shift = 4 * (nc % 2);
                    nc += 1;
                    let (_, _, off, _stride) = descs[s];
                    let byte_idx = off + i / 2;
                    planes[byte_idx] |= (code_v >> shift) & 0x0F;
                }
            }
        }
        let mut dists = vec![0.0f32; list_len];
        pq.scan_planes_scalar(&lut, &planes, &descs, list_len, &mut dists);
        // The AVX2 dispatcher (when available) must match the scalar kernel.
        let mut dists_simd = vec![0.0f32; list_len];
        pq.scan_planes(&lut, &planes, &descs, list_len, &mut dists_simd);
        for i in 0..list_len {
            // Relative tolerance: the SIMD kernel accumulates groups into four
            // independent accumulators, so the sum differs by float rounding
            // (~1e-7 relative) from the scalar order.
            let rel = (dists_simd[i] - dists[i]).abs() / dists[i].abs().max(1.0);
            assert!(
                rel < 1e-4,
                "SIMD/scalar mismatch at {i}: {} vs {}",
                dists_simd[i],
                dists[i]
            );
        }
        // Compare against naive direct scoring.
        for i in 0..list_len {
            let mut expected = 0.0f32;
            for s in 0..pq.m {
                if pq.bits[s] == 8 {
                    let c = planes[descs[s].2 + i] as usize;
                    expected += lut[pq.lut_bases[s] as usize + c];
                } else {
                    let byte = planes[descs[s].2 + i / 2];
                    let c = ((byte >> (4 * (i % 2))) & 0x0F) as usize;
                    expected += lut[pq.lut_bases[s] as usize + c];
                }
            }
            assert!(
                (dists[i] - expected).abs() < 1e-3,
                "mismatch at {i}: {} vs {}",
                dists[i],
                expected
            );
        }
    }
    #[test]
    fn avx512_bounded_scan_matches_naive() {
        // Runtime-dispatch validation: the AVX-512 body is now COMPILED INTO
        // EVERY stock x86-64 build (no `#[cfg(target_feature ...)]`), so this
        // test exercises whichever kernel the machine supports — the 512-bit
        // masked-gather kernel on AVX-512 hardware, the AVX2 group-exit kernel
        // everywhere else. The exactness contract is identical for both:
        // finite outputs match the full scan restricted to dist < bound, and
        // dead lanes are `f32::INFINITY`. On the AVX2-only dev box this
        // validates the AVX2 arm and still proves the AVX-512 fn compiles and
        // links into a stock binary; the 512-bit arm's runtime behavior is
        // covered by the same assertions when run on AVX-512 hardware.
        #[cfg(target_arch = "x86_64")]
        {
            let vectors = gaussian_clusters(2000, 32, 4, 29);
            let mut pq = PqQuantizer::from_bits(32, 4, vec![8; 8]);
            pq.train(&vectors, 2000, 6, 31);
            let query = vec![5.0f32; 32];
            let lut = pq.adc_lut(&query);
            let list_len = 2000;
            let mut planes = vec![0u8; pq.list_region_bytes(list_len)];
            let descs = pq.group_descriptors(list_len);
            for i in 0..list_len {
                let code = pq.encode_one(&vectors[i * 32..(i + 1) * 32]);
                for s in 0..pq.m {
                    planes[descs[s].2 + i] = code[s];
                }
            }
            let bound = 5.0f32;
            let mut bounded = vec![0.0f32; list_len];
            let avx512 = is_x86_feature_detected!("avx512f");
            let avx2 = is_x86_feature_detected!("avx2");
            // The dispatcher must agree with the machine's detected features
            // (the wiring this test pins).
            let want = bounded_scan_selection(false, avx512, avx2, pq.m4);
            if avx512 {
                assert_eq!(want, BoundedScanKernel::Avx512);
                // SAFETY: bounds verified above; avx512f runtime-detected.
                unsafe {
                    scan_planes_avx512_bounded(&lut, &planes, pq.m, list_len, bound, &mut bounded)
                }
            } else if avx2 {
                assert_eq!(want, BoundedScanKernel::Avx2);
                // SAFETY: bounds verified above; avx2 runtime-detected.
                unsafe {
                    scan_planes_avx2_bounded(&lut, &planes, pq.m, list_len, bound, &mut bounded);
                }
            } else {
                assert_eq!(want, BoundedScanKernel::Scalar);
                pq.scan_planes_bounded_scalar(&lut, &planes, &descs, list_len, bound, &mut bounded);
            }
            // The bounded kernels are exact: finite outputs match the full
            // scan restricted to candidates with dist < bound.
            let mut full = vec![0.0f32; list_len];
            pq.scan_planes_scalar(&lut, &planes, &descs, list_len, &mut full);
            for i in 0..list_len {
                let finite = bounded[i].is_finite();
                let under = full[i] < bound;
                assert_eq!(
                    finite, under,
                    "lane {i}: bounded finite={finite} but full dist {} vs bound {bound}",
                    full[i]
                );
                if finite {
                    let rel = (bounded[i] - full[i]).abs() / full[i].abs().max(1.0);
                    assert!(rel < 1e-4, "lane {i} mismatch");
                }
            }
        }
    }

    #[test]
    fn bounded_scan_selection_is_pure_and_machine_correct() {
        use BoundedScanKernel::*;
        // The pure rule for every hardware class (unit-pinned, machine-free).
        assert_eq!(bounded_scan_selection(false, true, true, 0), Avx512);
        assert_eq!(bounded_scan_selection(false, true, false, 0), Avx512);
        assert_eq!(bounded_scan_selection(false, false, true, 0), Avx2);
        assert_eq!(bounded_scan_selection(false, false, false, 0), Scalar);
        // The scalar override and non-uniform layouts force the scalar arm
        // regardless of features.
        assert_eq!(bounded_scan_selection(true, true, true, 0), Scalar);
        assert_eq!(bounded_scan_selection(false, true, true, 6), Scalar);
        // Wiring: the selection must agree with THIS machine's runtime
        // detection (whichever class this box belongs to).
        #[cfg(target_arch = "x86_64")]
        {
            let avx512 = is_x86_feature_detected!("avx512f");
            let avx2 = is_x86_feature_detected!("avx2");
            let want = bounded_scan_selection(false, avx512, avx2, 0);
            let expected = if avx512 {
                Avx512
            } else if avx2 {
                Avx2
            } else {
                Scalar
            };
            assert_eq!(want, expected);
        }
    }
    #[test]

    fn uniform8_scan_matches_naive() {
        // Exercises the all-8-bit AVX2 branch of the `scan_planes` dispatcher.
        let vectors = gaussian_clusters(2000, 32, 4, 17);
        let mut pq = PqQuantizer::from_bits(32, 4, vec![8; 8]);
        pq.train(&vectors, 2000, 6, 23);
        assert_eq!(pq.m4, 0);
        let query = vec![5.0f32; 32];
        let lut = pq.adc_lut(&query);
        let list_len = 2000;
        let region = pq.list_region_bytes(list_len);
        let mut planes = vec![0u8; region];
        let descs = pq.group_descriptors(list_len);
        for i in 0..list_len {
            let code = pq.encode_one(&vectors[i * 32..(i + 1) * 32]);
            for s in 0..pq.m {
                planes[descs[s].2 + i] = code[s];
            }
        }
        let mut scalar = vec![0.0f32; list_len];
        pq.scan_planes_scalar(&lut, &planes, &descs, list_len, &mut scalar);
        let mut simd = vec![0.0f32; list_len];
        pq.scan_planes(&lut, &planes, &descs, list_len, &mut simd);
        for i in 0..list_len {
            let rel = (simd[i] - scalar[i]).abs() / scalar[i].abs().max(1.0);
            assert!(
                rel < 1e-4,
                "uniform8 SIMD/scalar mismatch at {i}: {} vs {}",
                simd[i],
                scalar[i]
            );
        }
    }

    // ------------------------------------------------------------------
    // Two-tier tier-F scan kernels (v5, spec 9.1 / 13)
    // ------------------------------------------------------------------

    /// The AVX2 pshufb kernel must be BIT-EXACT with the scalar kernel on
    /// randomized planes and LUT tables (u32 outputs) - any reassociation
    /// would silently change the keep sets and the search results.
    #[test]
    fn scan_coarse_u16_bit_exact_vs_scalar() {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x7A7A_7C15);
        // RA-001 regression closure: the n = 16*k cases are where the
        // un-bounded 16-block's second `loadl_epi64` read 4 bytes past the
        // LAST plane (outputs stayed bit-exact — the spill lands in discarded
        // lanes — so only the load-bound fix + these exact-size cases close
        // it); 488 is Deep1M's measured list_len (n ≡ 8 mod 16, exercising
        // the bounded 8-loop handoff to the scalar tail). Every case runs on
        // an EXACT-SIZE `planes` Vec, so a past-end read in release would
        // touch heap bytes outside the slice contract (ASAN is unavailable on
        // this host — no nightly toolchain — so the bound is additionally
        // proven by the loop arithmetic documented on the kernels).
        for &(m4, n) in &[
            (12usize, 1usize),
            (12, 7),
            (12, 8),
            (12, 15),
            (12, 16),
            (12, 17),
            (12, 32),
            (12, 48),
            (12, 64),
            (12, 300),
            (12, 488),
            (12, 489),
            (12, 496),
            (12, 512),
            (8, 33),
            (1, 5),
        ] {
            let stride4 = n.div_ceil(2);
            let planes: Vec<u8> = (0..m4 * stride4).map(|_| rng.gen::<u8>()).collect();
            let lut_len = m4 * 16;
            let lut_lo: Vec<u8> = (0..lut_len).map(|_| rng.gen::<u8>()).collect();
            let lut_hi: Vec<u8> = (0..lut_len).map(|_| rng.gen::<u8>()).collect();
            let mut scalar = vec![0u32; n];
            scan_coarse_u16_scalar(&lut_lo, &lut_hi, &planes, m4, stride4, n, &mut scalar);
            let mut via_dispatcher = vec![0u32; n];
            scan_coarse_u16(
                &lut_lo,
                &lut_hi,
                &planes,
                m4,
                stride4,
                n,
                &mut via_dispatcher,
            );
            assert_eq!(
                scalar, via_dispatcher,
                "dispatcher != scalar at m4={m4} n={n}"
            );
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let mut simd = vec![0u32; n];
                // SAFETY: all buffers sized to the kernel contract above.
                unsafe {
                    scan_coarse_u16_avx2(&lut_lo, &lut_hi, &planes, m4, stride4, n, &mut simd)
                };
                assert_eq!(scalar, simd, "AVX2 != scalar at m4={m4} n={n}");
            }
        }
    }

    /// The mq interleave must be bit-exact with per-query scans (the fused
    /// lane's amortization must never change a distance).
    #[test]
    fn scan_coarse_u16_mq_matches_per_query() {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x4D38_2026);
        for &(m4, n, q) in &[
            (12usize, 3usize, 2usize),
            (12, 17, 2),
            (12, 64, 3),
            (12, 300, 4),
            (12, 8, 4),
            (8, 129, 2),
        ] {
            let stride4 = n.div_ceil(2);
            let planes: Vec<u8> = (0..m4 * stride4).map(|_| rng.gen::<u8>()).collect();
            let lut_len = m4 * 16;
            let mut per_query = vec![vec![0u32; n]; q];
            let mut luts_lo = Vec::new();
            let mut luts_hi = Vec::new();
            for qi in 0..q {
                let lo: Vec<u8> = (0..lut_len).map(|_| rng.gen::<u8>()).collect();
                let hi: Vec<u8> = (0..lut_len).map(|_| rng.gen::<u8>()).collect();
                scan_coarse_u16(&lo, &hi, &planes, m4, stride4, n, &mut per_query[qi]);
                luts_lo.push(lo);
                luts_hi.push(hi);
            }
            let mut outs_mq = vec![vec![0u32; n]; q];
            {
                let lo_refs: Vec<&[u8]> = luts_lo.iter().map(|v| v.as_slice()).collect();
                let hi_refs: Vec<&[u8]> = luts_hi.iter().map(|v| v.as_slice()).collect();
                let mut out_refs: Vec<&mut [u32]> =
                    outs_mq.iter_mut().map(|v| v.as_mut_slice()).collect();
                scan_coarse_u16_mq(
                    &lo_refs,
                    &hi_refs,
                    &planes,
                    m4,
                    stride4,
                    n,
                    &mut out_refs[..q],
                );
            }
            for qi in 0..q {
                assert_eq!(
                    outs_mq[qi], per_query[qi],
                    "mq != per-query at m4={m4} n={n} q={q} qi={qi}"
                );
            }
        }
    }

    /// RA-003 closure: the mq tier-F kernel must be ALLOCATION-FREE on its
    /// hot path (the fixed-size stack arrays are bounded by the
    /// `scan_planes_mq` contract q ∈ 2..=4, debug-asserted in the kernel).
    /// Asserts zero allocation growth across the whole kernel call.
    #[test]
    fn scan_coarse_u16_mq_avx2_is_allocation_free() {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x00A1_100C);
        let (m4, n, q) = (12usize, 488usize, 2usize);
        let stride4 = n.div_ceil(2);
        let planes: Vec<u8> = (0..m4 * stride4).map(|_| rng.gen::<u8>()).collect();
        let lut_len = m4 * 16;
        let luts_lo: Vec<Vec<u8>> = (0..q)
            .map(|_| (0..lut_len).map(|_| rng.gen::<u8>()).collect())
            .collect();
        let luts_hi: Vec<Vec<u8>> = (0..q)
            .map(|_| (0..lut_len).map(|_| rng.gen::<u8>()).collect())
            .collect();
        let mut outs = vec![vec![0u32; n]; q];
        let lo_refs: Vec<&[u8]> = luts_lo.iter().map(|v| v.as_slice()).collect();
        let hi_refs: Vec<&[u8]> = luts_hi.iter().map(|v| v.as_slice()).collect();
        let mut out_refs: Vec<&mut [u32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        let ((), delta) = count_allocations_in(|| {
            scan_coarse_u16_mq(
                &lo_refs,
                &hi_refs,
                &planes,
                m4,
                stride4,
                n,
                &mut out_refs[..q],
            );
        });
        assert_eq!(
            delta, 0,
            "the mq tier-F kernel must not allocate on the hot path (RA-003)"
        );
    }

    /// End-to-end tier-F ranking agreement (spec 9.1's equivalence contract):
    /// a trained 4-bit quantizer + a real query - the u16 fixed-point keep
    /// set must agree with the f32 reference keep set at a fixed fraction
    /// (>= 99.9% of positions). The u16 entry error is <= 1.5e-5 relative,
    /// orders below the 4-bit code error, so ranking noise only appears
    /// between near-tied distances.
    #[test]
    fn coarse_u16_kept_set_matches_f32_reference() {
        let vectors = gaussian_clusters(3000, 96, 12, 41);
        let mut fq = PqQuantizer::from_bits(96, 8, vec![4; 12]);
        fq.train(&vectors, 3000, 8, 97);
        let query = vec![7.5f32; 96];
        let f_lut = fq.adc_lut(&query);
        // Realistic nibble planes: encode the sample with the filter tier.
        let n = 2000usize;
        let stride4 = n.div_ceil(2);
        let mut planes = vec![0u8; fq.list_region_bytes(n)];
        let descs = fq.group_descriptors(n);
        for i in 0..n {
            let code = fq.encode_one(&vectors[i * 96..(i + 1) * 96]);
            // uniform-4: encode_one packs the m=12 nibbles two-per-byte
            // (low nibble first) - unpack into the plane layout.
            for s in 0..fq.m {
                let byte = code[s / 2];
                let nib = (byte >> (4 * (s % 2))) & 0x0F;
                planes[s * stride4 + i / 2] |= nib << (4 * (i % 2));
            }
        }
        // f32 reference distances through the same quantizer.
        let mut f32d = vec![0.0f32; n];
        fq.scan_planes(&f_lut, &planes, &descs, n, &mut f32d);
        // u16 kernel distances via the production conversion.
        let mut lut_lo = vec![0u8; f_lut.len()];
        let mut lut_hi = vec![0u8; f_lut.len()];
        convert_coarse_lut(&f_lut, &mut lut_lo, &mut lut_hi);
        let mut u16d = vec![0u32; n];
        scan_coarse_u16(&lut_lo, &lut_hi, &planes, fq.m4, stride4, n, &mut u16d);
        // Keep the best third by each ranking; the kept sets must agree.
        let keep = n / 3;
        // Inline keep rule (same total-order selection as retrieval's
        // two_tier_keep_select): best `keep` by (dist, pos), positions sorted.
        let keep_of = |keys: &[(u32, u32)]| -> Vec<u32> {
            let mut ks = keys.to_vec();
            ks.sort_unstable();
            ks.into_iter().take(keep).map(|(_, p)| p).collect()
        };
        let ref_keys: Vec<(u32, u32)> = f32d
            .iter()
            .enumerate()
            .map(|(j, &d)| (d.to_bits(), j as u32))
            .collect();
        let tt_keys: Vec<(u32, u32)> = u16d
            .iter()
            .enumerate()
            .map(|(j, &d)| (d, j as u32))
            .collect();
        let ref_keep: std::collections::HashSet<u32> = keep_of(&ref_keys).into_iter().collect();
        let tt_keep = keep_of(&tt_keys);
        let overlap = tt_keep.iter().filter(|p| ref_keep.contains(p)).count();
        let agreement = overlap as f64 / keep as f64;
        assert!(
            agreement >= 0.999,
            "u16/f32 kept-set agreement {agreement:.6} < 0.999 (overlap {overlap}/{keep})"
        );
    }

    /// R4 safety (spec 12): a degenerate all-zero tier-F LUT must convert
    /// with S = 1.0, yield all-zero keys, and the keep rule must degrade to
    /// "keep the first keep_n positions" - never garbage, never empty.
    #[test]
    fn coarse_u16_degenerate_scale_keeps_positions() {
        let lut = vec![0.0f32; 12 * 16];
        let mut lut_lo = vec![0u8; lut.len()];
        let mut lut_hi = vec![0u8; lut.len()];
        convert_coarse_lut(&lut, &mut lut_lo, &mut lut_hi);
        assert!(lut_lo.iter().all(|&b| b == 0) && lut_hi.iter().all(|&b| b == 0));
        let n = 100usize;
        let planes = vec![0u8; 12 * n.div_ceil(2)];
        let mut out = vec![0u32; n];
        scan_coarse_u16(&lut_lo, &lut_hi, &planes, 12, n.div_ceil(2), n, &mut out);
        assert!(
            out.iter().all(|&d| d == 0),
            "degenerate LUT must give zero keys"
        );
        // All keys tie at 0: the keep rule must degrade to the first keep_n
        // positions ascending (never empty, never arbitrary).
        let keep_n = 20usize;
        let mut ks: Vec<(u32, u32)> = out
            .iter()
            .enumerate()
            .map(|(j, &d)| (d, j as u32))
            .collect();
        ks.sort_unstable();
        let keep: Vec<u32> = ks.into_iter().take(keep_n).map(|(_, p)| p).collect();
        assert_eq!(
            keep,
            (0..keep_n as u32).collect::<Vec<u32>>(),
            "all-tied keys must keep the first keep_n positions ascending"
        );
    }

    #[test]
    fn scan_planes_mq_matches_per_query() {
        // M8-P2: the multi-query interleave must produce bit-identical
        // distances to per-query `scan_planes` for the same (lut, planes).
        // Uniform-8 layout exercises the AVX2 interleave; a mixed 4/8-bit
        // layout exercises the scalar fallback.
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x_4D38_2026);
        for &(m, subdim) in &[(16usize, 8usize), (8, 4), (12, 4)] {
            let dim = m * subdim;
            for &list_len in &[3usize, 7, 64, 300] {
                // Random planes (uniform 8-bit: one byte per subquantizer).
                let planes: Vec<u8> = (0..m * list_len).map(|_| rng.gen::<u8>()).collect();
                let nq = 3usize;
                // Build a real quantizer for the layout: uniform-8 (SIMD
                // interleave) or mixed 4/8 (scalar fallback).
                let bits: Vec<usize> = if m == 16 && subdim == 8 {
                    vec![8; m]
                } else {
                    (0..m).map(|s| if s % 2 == 0 { 8 } else { 4 }).collect()
                };
                let pq = PqQuantizer::from_bits(dim, subdim, bits);
                // Real LUT sizing: 8-bit groups have 256 entries each, 4-bit
                // groups 16 each (the mixed kernel indexes by `lut_base`).
                let lut_len = pq.lut_size();
                let mut outs_mq = vec![vec![0.0f32; list_len]; nq];
                let mut outs_perq = vec![vec![0.0f32; list_len]; nq];
                // Per-query reference through the public single-query path.
                let mut lut_refs: Vec<Vec<f32>> = Vec::new();
                let descs = pq.group_descriptors(list_len);
                for qi in 0..nq {
                    let lut: Vec<f32> = (0..lut_len).map(|_| rng.gen::<f32>() * 4.0).collect();
                    lut_refs.push(lut);
                    pq.scan_planes(&lut_refs[qi], &planes, &descs, list_len, &mut outs_perq[qi]);
                }
                // Multi-query path: uniform-8 uses the SIMD interleave, mixed
                // falls back to scalar -- both must equal per-query results.
                let lut_views: Vec<&[f32]> = lut_refs.iter().map(|v| v.as_slice()).collect();
                let mut out_views: Vec<&mut [f32]> =
                    outs_mq.iter_mut().map(|v| v.as_mut_slice()).collect();
                pq.scan_planes_mq(&lut_views, &planes, list_len, &mut out_views);
                for qi in 0..nq {
                    assert_eq!(
                        outs_mq[qi], outs_perq[qi],
                        "mq != per-query at m={m} subdim={subdim} list_len={list_len} qi={qi}"
                    );
                }
            }
        }
    }
}
