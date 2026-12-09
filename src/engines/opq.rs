//! OPQ (Optimized Product Quantization, Ge et al. 2013) rotation core.
//!
//! Learns a deterministic orthonormal rotation `R` (dim x dim) that aligns the
//! data's principal directions with the PQ subspace grid, reducing product
//! quantization error for a fixed number of bits. In the Proxicord X pipeline
//! the rotation is applied to the *PQ code path only*: codes are trained and
//! scanned on `R(x - c)` (or `Rx` in the shared-LUT lane) while coarse routing
//! and the exact rerank store stay in the original space — because `R` is
//! orthonormal, every exact distance is preserved (`||Rx - Ry|| = ||x - y||`),
//! so the two spaces are interchangeable for anything that is rotation-invariant
//! (coarse distances, exact rerank, ground truth).
//!
//! Determinism contract (mission rule: deterministic training): fixed seed and
//! fixed iteration counts (all config, never random); the per-block k-means
//! uses `utils::math::kmeans` (already deterministic and thread-count-
//! independent); the alignment step is a deterministic cyclic-Jacobi
//! eigendecomposition of the symmetric Gram matrix `Y Y^T` (no BLAS/LAPACK, no
//! new dependencies). Identical data + config produce a bit-identical rotation
//! on any run.

use crate::utils::byteio::{ByteReader, ByteWriter};

/// An orthonormal rotation matrix `R`, row-major `dim x dim` f32.
#[derive(Debug, Clone)]
pub struct OpqRotation {
    pub dim: usize,
    /// PQ subquantizer width used to define the block grid during training.
    pub subdim: usize,
    /// Row-major `dim * dim` orthonormal rotation (apply: `y = R x`).
    data: Vec<f32>,
}

impl OpqRotation {
    /// The corpus floor for OPQ rotation training (campaign finding F-PX-1,
    /// 2026-11-18): OPQ trains only when the training sample carries
    /// STRICTLY more centered rows than dimensions (`train_n > dim`).
    ///
    /// Why: the parametric rotation is the eigensystem of the centered sample
    /// covariance. That matrix has rank <= train_n - 1, so with
    /// `train_n <= dim` it is rank-deficient by construction — at most
    /// train_n - 1 of the dim eigenvectors carry sample information and the
    /// rest of the "rotation" is arbitrary basis completion. On those shapes
    /// the learned rotation is statistically meaningless while its COST is
    /// not: the cyclic-Jacobi eigendecomposition is O(sweeps x dim^3) and
    /// independent of the row count, which is what made the documented
    /// one-call P0 path (`L2Config::from_shape_with_ram` + `IvfIndex::build`,
    /// also pipeline stage 06 for unknown datasets) run >15 minutes on an
    /// n=64 x d=4096 corpus without completing. Skipping the rotation there
    /// bounds the build (every remaining phase scales with the corpus or
    /// nlist, not dim^3) and loses nothing: an eigen-allocation estimated
    /// from fewer samples than dimensions is noise, not alignment.
    ///
    /// Certified-class shapes are unaffected by construction: every
    /// calibrated board trains on min(n, index.train_sample, opq.train_sample)
    /// = 32768 rows against dim <= 1536, far above the floor. The decision is
    /// pinned in `opq_corpus_floor_decisions` (this file's tests) and the
    /// bounded-build behavior end-to-end in tests/stress_suite.rs
    /// (`tiny_high_dim_corpus_builds_bounded_or_refuses_by_name`).
    pub fn trains_on_sample(train_n: usize, dim: usize) -> bool {
        dim > 0 && train_n > dim
    }

    /// Identity rotation (also the deterministic training start point).
    pub fn identity(dim: usize, subdim: usize) -> Self {
        let mut data = vec![0.0f32; dim * dim];
        for i in 0..dim {
            data[i * dim + i] = 1.0;
        }
        Self { dim, subdim, data }
    }

    /// Deterministic OPQ training over `n` row-major vectors of `dim` floats
    /// (`sample` covers `n * dim` entries).
    ///
    /// Algorithm: **parametric OPQ** (Ge et al. 2013, Thm 3 / eigenvalue
    /// allocation): eigendecompose the centered sample covariance, sort
    /// eigenvectors by descending eigenvalue, and assign eigenvalue rank `i`
    /// to block `(i % m)` at position `(i / m)` — the round-robin allocation
    /// that balances variance across the equal-capacity PQ blocks. This is the
    /// trained rotation by default (`iterations = 0`).
    ///
    /// Optional refinement (`iterations > 0`, experimental): alternate
    /// optimization rounds (a) rotate `X' = R X`; (b) per-block k-means on the
    /// block columns of `X'`, stacked into the `dim x k` centroid matrix `Y`;
    /// (c) SVD `Y = U S V^T` via the symmetric eigenproblem `Y Y^T` (cyclic
    /// Jacobi), with the alignment row-mapped through the same round-robin
    /// allocation and composed as `R <- U^T * R`. Measured on hidden
    /// anisotropy this converges to 13.8-14.0 PQ error vs 13.1 for the
    /// parametric start alone — refinement never wins, so it is off by default.
    ///
    /// `k` (codewords per block) is 256 for real training samples and clamped
    /// to the sample size for tiny test builds. Training runs on at most the
    /// first `sample_cap` rows (a deterministic subsample of the caller's
    /// already-deterministic sample), keeping the trainer cheap.
    #[allow(clippy::too_many_arguments)] // training is off the hot path; all params are fixed config
    pub fn train(
        sample: &[f32],
        dim: usize,
        n: usize,
        subdim: usize,
        iterations: usize,
        kmeans_iters: usize,
        seed: u64,
        sample_cap: usize,
    ) -> Self {
        assert!(
            dim.is_multiple_of(subdim) && dim > 0 && subdim > 0,
            "OPQ training requires dim>0, subdim>0, and subdim | dim"
        );
        let n = n.min(sample_cap).max(1).min(sample.len() / dim.max(1));
        let m = dim / subdim;
        let k = 256.min(n).max(2).min(n);
        let mut rot = OpqRotation::identity(dim, subdim);

        // --- Parametric OPQ start (one-shot) ---
        // Centered covariance of the sample (both triangles; jacobi needs a
        // symmetric storage layout).
        let mut mean = vec![0.0f32; dim];
        for i in 0..n {
            for d in 0..dim {
                mean[d] += sample[i * dim + d];
            }
        }
        let inv_n = 1.0 / n.max(1) as f32;
        for d in 0..dim {
            mean[d] *= inv_n;
        }
        let mut cov = vec![0.0f32; dim * dim];
        for i in 0..n {
            for d1 in 0..dim {
                let c1 = sample[i * dim + d1] - mean[d1];
                for d2 in 0..=d1 {
                    let c2 = sample[i * dim + d2] - mean[d2];
                    cov[d1 * dim + d2] += c1 * c2;
                }
            }
        }
        for d1 in 0..dim {
            for d2 in 0..d1 {
                cov[d2 * dim + d1] = cov[d1 * dim + d2];
            }
        }
        let (eigs, u) = jacobi_eigensystem(&cov, dim);
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&a, &b| eigs[b].total_cmp(&eigs[a]));
        let mut data = vec![0.0f32; dim * dim];
        for (rank, &col) in order.iter().enumerate() {
            // Eigenvalue rank `rank` -> block `rank % m`, position `rank / m`
            // (round-robin balances per-block variance for equal k).
            let target = (rank % m) * subdim + (rank / m);
            for c in 0..dim {
                data[target * dim + c] = u[c * dim + col];
            }
        }
        rot.data = data;

        // --- Refinement rounds (alternate optimization from the good start) ---
        let mut rotated = vec![0.0f32; n * dim];
        let mut block = vec![0.0f32; n * subdim];
        let mut y = vec![0.0f32; dim * k];
        for it in 0..iterations {
            // Cancellation safe point (spec section 15): stop the refinement
            // at the round boundary and report real progress per round.
            if crate::events::check_cancel() {
                break;
            }
            crate::events::emit(crate::events::Event::Progress {
                stage: crate::events::stages::OPQ_TRAIN.into(),
                completed: it as u64,
                total: Some(iterations as u64),
                unit: Some(crate::events::Unit::Count),
            });
            // (a) rotate the sample with the current R.
            rot.apply_rows(sample, n, &mut rotated);
            // (b) per-block k-means.
            for j in 0..m {
                let base = j * subdim;
                for i in 0..n {
                    block[i * subdim..(i + 1) * subdim]
                        .copy_from_slice(&rotated[i * dim + base..i * dim + base + subdim]);
                }
                let cw = crate::utils::math::kmeans(
                    &block,
                    subdim,
                    n,
                    k,
                    kmeans_iters,
                    seed ^ 0x51_A5_5A_5A ^ ((j as u64) << 8) ^ (it as u64),
                );
                // Stack into Y: row (j*subdim + d), column c = cw[c*subdim + d].
                for c in 0..k {
                    for d in 0..subdim {
                        y[(j * subdim + d) * k + c] = cw[c * subdim + d];
                    }
                }
            }
            // (c) SVD of Y via the symmetric eigenproblem Y Y^T, canonical
            // eigenvalue ordering. The alignment `U^T` is expressed in the
            // CURRENT frame (`X' = R X`), so it must COMPOSE with the existing
            // rotation: `R <- U^T * R`. (A non-composed assignment `R = U^T`
            // discards the accumulated rotation and empirically destroys the
            // parametric start — measured PQ error 13.1 -> 26+.)
            let gram = gram_yy(&y, dim, k);
            let (eigs2, u2) = jacobi_eigensystem(&gram, dim);
            let mut order2: Vec<usize> = (0..dim).collect();
            order2.sort_by(|&a, &b| eigs2[b].total_cmp(&eigs2[a]));
            // ut = U^T with the SAME round-robin allocation the parametric
            // start uses: rank r -> block `r % m`, position `r / m`. The raw
            // SVD sorts directions by descending singular value, which would
            // re-concentrate variance into block 0 — the opposite of the
            // balanced allocation equal-capacity PQ blocks need (measured:
            // un-permuted alignment stalls at ~20.6 vs 13.1 parametric start).
            let mut ut = vec![0.0f32; dim * dim];
            for (r, &col) in order2.iter().enumerate() {
                let target = (r % m) * subdim + (r / m);
                for c in 0..dim {
                    ut[target * dim + c] = u2[c * dim + col];
                }
            }
            // next = U^T * R_old (compose in the current frame).
            let mut next = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut s = 0.0f32;
                    for kk in 0..dim {
                        s += ut[i * dim + kk] * rot.data[kk * dim + j];
                    }
                    next[i * dim + j] = s;
                }
            }
            rot.data = next;
        }
        rot
    }

    /// `output = R * input` (both `dim` floats). Uses the AVX2 dot kernel
    /// where available (one dot per row).
    pub fn apply(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        let d = self.dim;
        for i in 0..d {
            output[i] = crate::utils::math::dot(&self.data[i * d..(i + 1) * d], input);
        }
    }

    /// `output = R^T * rotated` (the inverse rotation; diagnostics only).
    pub fn invert(&self, rotated: &[f32], output: &mut [f32]) {
        debug_assert_eq!(rotated.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        let d = self.dim;
        for i in 0..d {
            let mut sum = 0.0f32;
            for j in 0..d {
                sum += self.data[j * d + i] * rotated[j];
            }
            output[i] = sum;
        }
    }

    /// Rotate `n` row-major vectors of `dim` floats into `out` (n * dim).
    pub fn apply_rows(&self, rows: &[f32], n: usize, out: &mut [f32]) {
        debug_assert_eq!(rows.len(), n * self.dim);
        debug_assert_eq!(out.len(), n * self.dim);
        let d = self.dim;
        for i in 0..n {
            self.apply(&rows[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d]);
        }
    }

    /// Row-major rotation data (dim * dim f32s).
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// In-memory size of the rotation matrix.
    pub fn bytes_estimate(&self) -> usize {
        self.data.len() * 4 + 16
    }

    /// Serialize into a writer (dim, subdim, format tag, data).
    pub fn to_bytes(&self, w: &mut ByteWriter) {
        w.u16(1); // rotation format tag
        w.u32(self.dim as u32);
        w.u32(self.subdim as u32);
        w.u64(self.data.len() as u64);
        for &v in &self.data {
            w.f32(v);
        }
    }

    /// Read a rotation previously written by `to_bytes`. Returns `None` when
    /// the buffer ends before the tag (old-format indexes have no rotation).
    pub fn from_bytes(r: &mut ByteReader) -> Result<Option<Self>, String> {
        if r.remaining() < 2 {
            return Ok(None);
        }
        let tag = r.u16()?;
        if tag != 1 {
            return Err(format!("unsupported OPQ rotation format tag: {tag}"));
        }
        let dim = r.u32()? as usize;
        let subdim = r.u32()? as usize;
        let len = r.u64()? as usize;
        // L2-008 (2026-10-16 audit): `dim * dim` could wrap in release for a
        // forged dim (silently accepting a wrong len), and `len` directly
        // controls the allocation below — a tiny payload could demand a
        // multi-GB buffer before the read loop finds the bytes missing.
        // Validate first, then cap capacity by what can actually be read.
        let Some(sq) = dim.checked_mul(dim) else {
            return Err(format!("corrupt OPQ rotation dim: {dim} (dim^2 overflows)"));
        };
        if len != sq {
            return Err(format!("corrupt OPQ rotation length: {len} != {dim}^2"));
        }
        let mut data = Vec::with_capacity(len.min(r.remaining() / 4));
        for _ in 0..len {
            data.push(r.f32()?);
        }
        Ok(Some(Self { dim, subdim, data }))
    }
}

/// Gram matrix `M = Y Y^T` for a `dim x k` row-major matrix `y`.
fn gram_yy(y: &[f32], dim: usize, k: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut s = 0.0f32;
            for c in 0..k {
                s += y[i * k + c] * y[j * k + c];
            }
            m[i * dim + j] = s;
            m[j * dim + i] = s;
        }
    }
    m
}

/// Deterministic cyclic-Jacobi eigensystem of a symmetric `d x d` matrix.
/// Returns `(eigenvalues, eigenvectors)` where eigenvectors are the columns of
/// a `d x d` row-major matrix (the transpose of the rotation produced by the
/// SVD of `Y`). Fixed sweep order makes the result reproducible; the caller
/// sorts the columns by eigenvalue (OPQ needs canonical SVD ordering).
fn jacobi_eigensystem(a_in: &[f32], d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = a_in.to_vec();
    // Eigenvectors accumulate in `v` (identity start); columns are the basis.
    let mut v = vec![0.0f32; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    const MAX_SWEEPS: usize = 80;
    let tol = 1e-7f32;
    for _sweep in 0..MAX_SWEEPS {
        // Largest off-diagonal entry -> convergence test.
        let mut max_off = 0.0f32;
        for p in 0..d {
            for q in (p + 1)..d {
                max_off = max_off.max(a[p * d + q].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                if apq.abs() < 1e-12 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                // Jacobi rotation angle (classic formulas, stable for |theta|
                // large when the diagonal entries dominate).
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = (t * t + 1.0).sqrt().recip();
                let s = t * c;
                // Apply to rows/columns p,q of `a`.
                for k in 0..d {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * d + p];
                    let akq = a[k * d + q];
                    a[k * d + p] = c * akp - s * akq;
                    a[p * d + k] = a[k * d + p];
                    a[k * d + q] = s * akp + c * akq;
                    a[q * d + k] = a[k * d + q];
                }
                a[p * d + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q * d + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;
                // Accumulate into `v` (columns p, q).
                for k in 0..d {
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    // Diagonal now holds the eigenvalues.
    let eigs = (0..d).map(|i| a[i * d + i]).collect();
    (eigs, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;

    /// Deterministic random orthogonal matrix (test fixture: the hidden
    /// rotation that makes the synthetic anisotropy non-axis-aligned).
    fn random_orthogonal_fixture(dim: usize, seed: u64) -> OpqRotation {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut data = vec![0.0f32; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                data[i * dim + j] = rng.gen_range(-1.0f32..1.0);
            }
        }
        for i in 0..dim {
            for j in 0..i {
                let dot: f32 = (0..dim)
                    .map(|d| data[i * dim + d] * data[j * dim + d])
                    .sum();
                for d in 0..dim {
                    data[i * dim + d] -= dot * data[j * dim + d];
                }
            }
            let norm: f32 = (0..dim)
                .map(|d| data[i * dim + d] * data[i * dim + d])
                .sum();
            let inv = norm.sqrt().recip();
            for d in 0..dim {
                data[i * dim + d] *= inv;
            }
        }
        OpqRotation {
            dim,
            subdim: 1,
            data,
        }
    }

    fn sample(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            for d in 0..dim {
                // Anisotropic variance: some dims carry much more energy, which
                // is exactly the structure OPQ is designed to align.
                let amp = 1.0 + (d % 8) as f32;
                out[i * dim + d] = c * amp * 3.0 + rng.gen::<f32>() * amp;
            }
        }
        out
    }

    #[test]
    fn rotation_is_orthonormal() {
        let data = sample(4000, 32, 8, 7);
        let rot = OpqRotation::train(&data, 32, 4000, 8, 6, 6, 42, 4000);
        let d = rot.dim;
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0f32;
                for k in 0..d {
                    dot += rot.data[i * d + k] * rot.data[j * d + k];
                }
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expect).abs() < 1e-3,
                    "R^T R [{i},{j}] = {dot}, expected {expect}"
                );
            }
        }
    }

    #[test]
    fn training_is_deterministic() {
        let data = sample(4000, 32, 8, 7);
        let a = OpqRotation::train(&data, 32, 4000, 8, 6, 6, 42, 4000);
        let b = OpqRotation::train(&data, 32, 4000, 8, 6, 6, 42, 4000);
        assert_eq!(
            a.data, b.data,
            "OPQ training must be bit-identical for the same seed"
        );
    }

    /// The F-PX-1 corpus floor, pinned at both ends: certified-class shapes
    /// keep the OPQ decision (train) that every measured board relied on, and
    /// the pathological tiny-x-high-dim shapes skip it.
    #[test]
    fn opq_corpus_floor_decisions() {
        // Certified-class shapes: the actual train_n the boards see is
        // min(n, index.train_sample, opq.train_sample) = 32768 rows against
        // dim <= 1536 — OPQ trains, decision unchanged (bit-identical
        // certified paths). Shapes from the certified boards
        // (`calibrated_defaults`): deep1m 96-d / sift1m 128-d /
        // gist1m 960-d / dbpedia-openai 100k x 1536-d.
        let certified: &[(&str, usize, usize)] = &[
            ("deep1m", 1_000_000, 96),
            ("sift1m", 1_000_000, 128),
            ("gist1m", 1_000_000, 960),
            ("dbpedia-openai", 100_000, 1536),
        ];
        let base = crate::engines::config::L2Config::default();
        for &(name, n, d) in certified {
            let train_n = n
                .min(base.index.train_sample)
                .min(base.opq.train_sample.max(4));
            assert!(
                OpqRotation::trains_on_sample(train_n, d),
                "{name} (n={n}, d={d}, train_n={train_n}): the certified class must keep \
                 OPQ training — the floor must never move a certified build"
            );
        }
        // The pathological shapes from the finding: rank-deficient samples
        // skip the rotation (bounded build instead of a dim^3 Jacobi hang).
        assert!(
            !OpqRotation::trains_on_sample(64, 4096),
            "n=64 d=4096 must skip"
        );
        assert!(
            !OpqRotation::trains_on_sample(64, 1024),
            "n=64 d=1024 must skip"
        );
        assert!(
            !OpqRotation::trains_on_sample(500, 960),
            "n<d gist-class shape must skip"
        );
        // Boundary discipline: centering costs one rank, so train_n == dim is
        // still rank-deficient; the first admissible count is dim + 1.
        assert!(
            !OpqRotation::trains_on_sample(96, 96),
            "train_n == dim: centered rank <= 95 < 96"
        );
        assert!(
            OpqRotation::trains_on_sample(97, 96),
            "train_n == dim + 1: admissible"
        );
        assert!(
            OpqRotation::trains_on_sample(256, 16),
            "a normal small fixture trains"
        );
        // Totality at the degenerate edge (dim 0 is refused at build entry).
        assert!(!OpqRotation::trains_on_sample(64, 0));
        assert!(!OpqRotation::trains_on_sample(0, 0));
    }

    #[test]
    fn apply_preserves_norms_and_invert_recovers() {
        let data = sample(500, 32, 4, 3);
        let rot = OpqRotation::train(&data, 32, 500, 8, 4, 4, 9, 500);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        for _ in 0..20 {
            let x: Vec<f32> = (0..32).map(|_| rng.gen::<f32>() * 10.0 - 5.0).collect();
            let mut y = vec![0.0f32; 32];
            let mut back = vec![0.0f32; 32];
            rot.apply(&x, &mut y);
            rot.invert(&y, &mut back);
            let nx: f32 = x.iter().map(|v| v * v).sum();
            let ny: f32 = y.iter().map(|v| v * v).sum();
            assert!(
                (nx - ny).abs() <= nx.abs().max(1.0) * 1e-3,
                "rotation must preserve norms"
            );
            for d in 0..32 {
                assert!(
                    (back[d] - x[d]).abs() <= x[d].abs().max(1.0) * 1e-3,
                    "invert(apply(x)) != x at {d}"
                );
            }
        }
    }

    #[test]
    fn rotation_reduces_pq_quantization_error() {
        // The core OPQ hypothesis: rotating the data with the learned `R` must
        // reduce product-quantization reconstruction error at equal bits on
        // data with *hidden* anisotropy (variance concentrated along directions
        // that are NOT axis-aligned — the case axis-aligned PQ wastes capacity
        // on). The anisotropy is applied in a rotated coordinate system, so
        // only a learned rotation (not the identity) can re-align it.
        let dim = 32;
        let n = 4000;
        let subdim = 8;
        // Fixed hidden rotation W (deterministic, orthonormal).
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(777);
        let w = random_orthogonal_fixture(dim, 777);
        let _ = rng;
        // Axis-anisotropic clusters in the hidden frame.
        let mut data = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 8) as f32;
            for d in 0..dim {
                let amp = 1.0 + (d % 8) as f32;
                data[i * dim + d] = c * amp * 3.0 + rng.gen::<f32>() * amp;
            }
        }
        // Rotate into the observed frame: anisotropy is now hidden.
        let mut observed = vec![0.0f32; n * dim];
        w.apply_rows(&data, n, &mut observed);
        let m = dim / subdim;
        // PQ on the observed (misaligned) data.
        let mut pq = crate::engines::quantization::PqQuantizer::from_bits(dim, subdim, vec![8; m]);
        pq.train(&observed, n, 8, 99);
        let err_raw: f32 = (0..n)
            .map(|i| {
                let v = &observed[i * dim..(i + 1) * dim];
                let code = pq.encode_one(v);
                let approx = pq.decode_one(&code);
                crate::utils::math::l2_sqr(v, &approx)
            })
            .sum::<f32>()
            / n as f32;
        // PQ error on the rotated data vs raw for the SHIPPED default (the
        // parametric start, iterations = 0) and one refinement round (the
        // experimental knob) — diagnostic prints are the measured evidence.
        for &iters in &[0usize, 8] {
            let rot = OpqRotation::train(&observed, dim, n, subdim, iters, 8, 42, n);
            let mut rotated = vec![0.0f32; n * dim];
            rot.apply_rows(&observed, n, &mut rotated);
            let mut pq2 =
                crate::engines::quantization::PqQuantizer::from_bits(dim, subdim, vec![8; m]);
            pq2.train(&rotated, n, 8, 99);
            let err_rot: f32 = (0..n)
                .map(|i| {
                    let v = &rotated[i * dim..(i + 1) * dim];
                    let code = pq2.encode_one(v);
                    let approx = pq2.decode_one(&code);
                    crate::utils::math::l2_sqr(v, &approx)
                })
                .sum::<f32>()
                / n as f32;
            eprintln!(
                "PQ_ERROR hidden-anisotropy raw={err_raw:.4} rotated(iters={iters})={err_rot:.4}"
            );
        }
        // The shipped default (parametric start, iterations = 0) must
        // materially beat raw on hidden anisotropy (the OPQ hypothesis).
        let rot0 = OpqRotation::train(&observed, dim, n, subdim, 0, 8, 42, n);
        let mut rotated = vec![0.0f32; n * dim];
        rot0.apply_rows(&observed, n, &mut rotated);
        let mut pq0 = crate::engines::quantization::PqQuantizer::from_bits(dim, subdim, vec![8; m]);
        pq0.train(&rotated, n, 8, 99);
        let err_0: f32 = (0..n)
            .map(|i| {
                let v = &rotated[i * dim..(i + 1) * dim];
                let code = pq0.encode_one(v);
                let approx = pq0.decode_one(&code);
                crate::utils::math::l2_sqr(v, &approx)
            })
            .sum::<f32>()
            / n as f32;
        assert!(
            err_0 <= err_raw * 0.6,
            "OPQ default path must beat raw on hidden anisotropy: raw {err_raw:.4} -> {err_0:.4}"
        );
    }

    #[test]
    fn serialization_roundtrip() {
        let data = sample(2000, 16, 4, 5);
        let rot = OpqRotation::train(&data, 16, 2000, 4, 4, 4, 1, 2000);
        let mut w = ByteWriter::new(rot.bytes_estimate());
        rot.to_bytes(&mut w);
        let bytes = w.into_vec();
        let mut r = ByteReader::new(&bytes);
        let back = OpqRotation::from_bytes(&mut r).unwrap().unwrap();
        assert_eq!(back.data, rot.data);
        assert_eq!(back.dim, rot.dim);
        assert_eq!(back.subdim, rot.subdim);
        // Empty tail -> None (old-format compat).
        let mut r2 = ByteReader::new(&[]);
        assert!(OpqRotation::from_bytes(&mut r2).unwrap().is_none());
    }
}
