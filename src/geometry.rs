//! PQ build geometry — the dimensionality law of the engine.
//!
//! This module is the single authority for the PQ `(subdim, m)` geometry the
//! engine can build without panicking, for EVERY vector dimensionality. It
//! is the type-level home of the P0 "no panic on any dimension" fix.
//!
//! # Layering (primitive vs policy)
//!
//! - [`Subdim::for_dim`] is the **primitive**: a TOTAL function resolving
//!   `(subdim, m)` for any `(d, target_m)` — `m = largest divisor of d ≤
//!   min(clamp(target_m, 1, 64), d)`, `subdim = d / m`. The 64 cap is the
//!   SIMD plane-scan kernel limit (`quantization::MAX_M`).
//! - [`Subdim::for_dim_default`] is the **engine default target** (64).
//! - `auto_scale_params` (engines/benchmark.rs) is the **calibrated policy**:
//!   it picks the target (`min(64, max(1, d/8))` — the measured subdim-8
//!   sweet spot where the geometry allows) and resolves it THROUGH the
//!   primitive. `L2Config::from_shape` routes the constructor path through
//!   the policy. One primitive, one policy, no duplicated divisor scans.
//!
//! # The law
//!
//! The plane-scan kernels require `m ≤ 64`, `m | d`, and `subdim ≥ 1` with
//! `m × subdim == d`. For any `d ≥ 1` a valid geometry always exists: worst
//! case (d prime or d == 1) degrades to `m = 1, subdim = d` — the scalar
//! single-plane build, slower but valid. A degenerate input therefore
//! *degrades*, it never panics.
//!
//! # Safety
//!
//! Pure integer arithmetic only. This module is `#![forbid(unsafe_code)]`
//! (scoped) and must stay that way — the safety-critical geometry path may
//! not reach for intrinsics.

#![forbid(unsafe_code)]

/// The per-subquantizer dimensionality of a PQ build (`d / m`).
///
/// Constructed exclusively through [`Subdim::for_dim`], which guarantees the
/// invariant `value ≥ 1` for every `d ≥ 1` input (value 0 arises only from
/// the documented `d == 0` degradation; the engine rejects `d == 0` at build
/// before geometry is consulted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Subdim {
    value: usize,
}

impl Subdim {
    /// The subquantizer width in dimensions.
    #[inline]
    pub fn value(self) -> usize {
        self.value
    }

    /// Total PQ geometry resolution: `(subdim, m)` for vector dimension `d`
    /// and a target subquantizer count `target_m`.
    ///
    /// **Total** — defined for every `(d, target_m)` `usize` pair, including
    /// the degenerate `d == 0` (returns `subdim = 0, m = 1`; the engine's
    /// build path rejects `d == 0` with `IndexError::InvalidConfig` before
    /// this value is ever consumed). No panic on any input: no asserts, no
    /// unwraps beyond division by a proven-nonzero divisor.
    ///
    /// Resolution rule: `m = largest divisor of d ≤ min(clamp(target_m, 1,
    /// 64), d)`, `subdim = d / m` (an exact divisor by construction).
    ///
    /// Examples: `for_dim(1536, 64) → (24, 64)`, `for_dim(96, 64) → (2, 48)`,
    /// `for_dim(13, 64) → (1, 13)`, `for_dim(1, 64) → (1, 1)`,
    /// `for_dim(96, 12) → (8, 12)`, `for_dim(0, 64) → (0, 1)`.
    #[inline]
    pub fn for_dim(d: usize, target_m: usize) -> (Subdim, usize) {
        // Cap: never above the 64-plane kernel limit, never below 1, never
        // above d itself (a divisor of d cannot exceed d; for d == 0 the
        // max(1) floor keeps the divisor scan well-formed).
        let cap = target_m.clamp(1, 64).min(d.max(1));
        // Largest divisor of d in [1, cap]. O(cap) ≤ 64 steps; `1` always
        // divides every d, so the fallback is unreachable — it exists to
        // keep the function total (and handles d == 0 → m = 1).
        let m = (1..=cap).rev().find(|&m| d.is_multiple_of(m)).unwrap_or(1);
        // Exact divisor by construction for d ≥ 1. For d == 0: 0/1 = 0 — the
        // documented degenerate subdim (engine rejects d == 0 at build).
        (Subdim { value: d / m }, m)
    }

    /// `(subdim, m)` at the default target (64 — the kernel cap). The
    /// primitive one-liner most geometry callers want; the subdim-8
    /// sweet-spot *preference* lives in the policy layer
    /// (`auto_scale_params`), not here.
    #[inline]
    pub fn for_dim_default(d: usize) -> (Subdim, usize) {
        Self::for_dim(d, 64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_no_panic_over_a_matrix_of_dims_and_targets() {
        // Totality smoke: every (d, target_m) in the sweep resolves without
        // panicking and satisfies the invariants.
        for d in [
            0usize, 1, 2, 3, 7, 13, 50, 96, 100, 128, 200, 384, 768, 960, 1024, 1536, 3072,
        ] {
            for target in [0usize, 1, 2, 8, 31, 64, 65, 1000, usize::MAX] {
                let (subdim, m) = Subdim::for_dim(d, target);
                if d >= 1 {
                    assert!(
                        (1..=64).contains(&m),
                        "m out of kernel range d={d} t={target}: {m}"
                    );
                    assert_eq!(m * subdim.value(), d, "geometry must tile d exactly");
                    assert!(subdim.value() >= 1, "subdim must be >= 1 for d >= 1");
                    assert!(d % m == 0);
                } else {
                    assert_eq!((subdim.value(), m), (0, 1), "d == 0 degrades to (0, 1)");
                }
            }
        }
    }

    #[test]
    fn documented_examples_hold() {
        let cases: &[(usize, usize, usize, usize)] = &[
            // (d, target, subdim, m)
            (96, 64, 2, 48),
            (96, 12, 8, 12),
            (384, 64, 6, 64),
            (384, 48, 8, 48),
            (768, 64, 12, 64),
            (960, 64, 15, 64),
            (1024, 64, 16, 64),
            (1536, 64, 24, 64),
            (3072, 64, 48, 64),
            (7, 64, 1, 7),
            (13, 64, 1, 13),
            (1, 64, 1, 1),
            (50, 64, 1, 50),
            (100, 64, 2, 50),
            (200, 64, 4, 50),
            (128, 64, 2, 64),
            // target clamping: 0 → 1, huge → 64.
            (96, 0, 96, 1),
            (96, usize::MAX, 2, 48),
            // target above d: never m > d.
            (8, 64, 1, 8),
        ];
        for &(d, t, sd, m) in cases {
            let (subdim, got_m) = Subdim::for_dim(d, t);
            assert_eq!((subdim.value(), got_m), (sd, m), "d={d} target={t}");
        }
    }

    #[test]
    fn auto_scale_policy_through_the_primitive_matches_the_certified_matrix() {
        // The policy layer (benchmark.rs `auto_scale_params`) must resolve
        // THROUGH this primitive and stay bit-identical to its documented
        // matrix: 96→m12/s8, 384→m48/s8, 768→m64/s12, 960→m64/s15,
        // 1024→m64/s16, 1536→m64/s24, 3072→m64/s48, odd/prime → m1/sD.
        let policy_target = |d: usize| (d / 8).max(1);
        let cases: &[(usize, usize, usize)] = &[
            (96, 8, 12),
            (384, 8, 48),
            (768, 12, 64),
            (960, 15, 64),
            (1024, 16, 64),
            (1536, 24, 64),
            (3072, 48, 64),
            (7, 7, 1),
            (13, 13, 1),
            (1, 1, 1),
            (50, 10, 5),
            (100, 10, 10),
            (200, 8, 25),
            (128, 8, 16),
        ];
        for &(d, sd, m) in cases {
            let (subdim, got_m) = Subdim::for_dim(d, policy_target(d));
            assert_eq!((subdim.value(), got_m), (sd, m), "policy d={d}");
        }
    }
}
