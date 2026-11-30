//! Wilson score interval — the statistics gate of the calibration engine.
//!
//! Every recall measurement the calibration engine makes is certified by the
//! LOWER bound of the Wilson score interval at the configured confidence:
//! a candidate operating point meets the recall floor only when
//! `wilson_lower(successes, trials) >= floor`. A point estimate alone can
//! silently miss (30/30 queries at 100% is NOT 100% recall); the Wilson
//! bound makes the uncertainty explicit and gated.
//!
//! Reference: Wilson (1927), the `method='wilson'` of scipy's
//! `proportion_confint`. The SciPy-reference test below pins this
//! implementation to scipy-computed vectors (generated with scipy 1.17.1,
//! `scipy.stats.norm.ppf`) to 1e-9.

#![forbid(unsafe_code)]

/// sqrt(pi) — std::f64::consts::SQRT_PI is unstable at this toolchain.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// 1/sqrt(2·pi) — the standard normal pdf normalization.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Inverse standard normal CDF (the z-score of a two-sided confidence
/// level): `z = Phi^-1(1 - (1 - confidence)/2)`.
///
/// Acklam's rational approximation (|rel err| <= 1.15e-9) refined by two
/// Halley steps against the std `erfc`-based CDF — machine-precision output
/// (matches scipy's `norm.ppf` to ~1e-15; pinned by the reference test).
pub fn z_from_confidence(confidence: f64) -> f64 {
    // Two-sided convention: alpha = 1 - confidence, z at 1 - alpha/2.
    let p_tail = (1.0 - confidence) / 2.0; // upper tail mass
    let p = 1.0 - p_tail; // target CDF value in (0.5, 1)
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    // Acklam's coefficients.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x: f64;
    if p < p_low {
        // Lower region.
        let q = (-2.0 * p.ln()).sqrt();
        x = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    } else if p <= p_high {
        // Central region.
        let q = p - 0.5;
        let r = q * q;
        x = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
    } else {
        // Upper region.
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        x = -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }

    // Three Halley refinement steps against the exact standard normal CDF:
    // drives the ~1.15e-9 relative error of the rational approximation down
    // to machine precision (the SciPy-reference test pins 1e-12).
    for _ in 0..3 {
        // phi(x), the standard normal pdf: exp(-x²/2)/√(2π).
        let e = (-x * x / 2.0).exp() * INV_SQRT_2PI;
        if e == 0.0 {
            break;
        }
        let err = normal_cdf(x) - p; // Phi(x) - p
        if err == 0.0 {
            break;
        }
        let u = err / e; // full Newton step
        // Halley: f'' = -x·phi(x) folds the second order into the divisor.
        x -= u / (1.0 + u * x / 2.0);
    }
    x
}

/// The standard normal CDF, machine-precision: `Phi(x) = 1 - 0.5·erfc(x/√2)`
/// with `erfc(y) = Q(1/2, y²)` — the regularized upper incomplete gamma at
/// a = 1/2 via the Numerical Recipes series (small x) + modified Lentz
/// continued fraction (large x). Self-contained (std `erfc` is unstable at
/// this toolchain), accurate to ~1e-14, no transcendental deps beyond `exp`.
fn normal_cdf(x: f64) -> f64 {
    let ax = x.abs();
    let q = gamma_q_half(ax * ax / 2.0); // = erfc(|x|/sqrt(2))
    let upper = 0.5 * q; // P(|X| > |x|) tail mass
    if x >= 0.0 {
        1.0 - upper
    } else {
        upper
    }
}

/// Regularized upper incomplete gamma Q(1/2, x) = erfc(sqrt(x)).
fn gamma_q_half(x: f64) -> f64 {
    const EPS: f64 = 1e-15;
    const MAX_IT: usize = 500;
    if x < 0.0 {
        return 1.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 1.5 {
        // Series representation: Q(a,x) = 1 - P(a,x),
        // P(a,x) = x^a e^-x / Γ(a) · Σ x^t / (a(a+1)...(a+t)), a = 1/2.
        let mut sum = 1.0 / 0.5;
        let mut del = sum;
        let mut apn = 0.5;
        for _ in 0..MAX_IT {
            apn += 1.0;
            del *= x / apn;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        // Γ(1/2) = √π; x^(1/2) e^-x = sqrt(x) e^-x
        let p = x.sqrt() * (-x).exp() / SQRT_PI * sum;
        return (1.0 - p).clamp(0.0, 1.0);
    }
    // Continued fraction (modified Lentz): Q(a,x) = e^-x x^a / Γ(a) · cf.
    let tiny = 1e-300;
    let mut b = x + 1.0 - 0.5;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=MAX_IT {
        let an = -(i as f64) * (i as f64 - 0.5);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    let q = (-x).exp() * x.sqrt() / SQRT_PI * h;
    q.clamp(0.0, 1.0)
}

/// The Wilson score interval for a binomial proportion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilsonInterval {
    pub lower: f64,
    pub center: f64,
    pub upper: f64,
}

impl WilsonInterval {
    /// The Wilson score interval at an arbitrary confidence level.
    ///
    /// Total: `trials == 0` yields the full interval [0, 1] (no evidence —
    /// the honest bound is "anything is possible"), a confidence outside
    /// (0, 1) is clamped into it. Never panics.
    pub fn at(successes: usize, trials: usize, confidence: f64) -> WilsonInterval {
        let confidence = confidence.clamp(0.0, 1.0 - f64::EPSILON);
        if trials == 0 {
            return WilsonInterval {
                lower: 0.0,
                center: 0.5,
                upper: 1.0,
            };
        }
        let z = z_from_confidence(confidence);
        let n = trials as f64;
        let p = successes as f64 / n;
        let z2 = z * z;
        let denom = 1.0 + z2 / n;
        let center = (p + z2 / (2.0 * n)) / denom;
        let half = (z / denom)
            * (p * (1.0 - p) / n + z2 / (4.0 * n * n))
                .max(0.0)
                .sqrt();
        WilsonInterval {
            lower: (center - half).clamp(0.0, 1.0),
            center: center.clamp(0.0, 1.0),
            upper: (center + half).clamp(0.0, 1.0),
        }
    }

    /// The Wilson lower bound at 95% confidence — THE calibration gate.
    pub fn at_95(successes: usize, trials: usize) -> WilsonInterval {
        Self::at(successes, trials, 0.95)
    }

    /// Just the 95% lower bound (the gate value).
    pub fn lower_95(successes: usize, trials: usize) -> f64 {
        Self::at_95(successes, trials).lower
    }
}

/// The minimum number of Bernoulli trials needed so that a PERFECT sample
/// (k = n) certifies `floor` at `confidence`: the Wilson lower bound of a
/// perfect sample is `1 / (1 + z²/n)`, so the gate closes at
/// `n = ceil(z² · floor / (1 − floor))`.
///
/// This is the plan's sample-size gate: a calibration that measured fewer
/// than this many queries CANNOT certify the floor at this confidence, no
/// matter what it observed — refuse (`CalibError::TooFewVectors`), never
/// pass on a thin sample.
///
/// Reference values (scipy-checked): floor 0.99 → 381, 0.95 → 73,
/// 0.90 → 35, 0.80 → 16 (at 95% confidence).
///
/// Total: `floor <= 0` → 1 (any sample certifies zero), `floor >= 1.0` →
/// `usize::MAX` (unattainable — the Wilson bound of a finite perfect sample
/// is strictly below 1).
pub fn min_n_for_confidence(floor: f64, confidence: f64) -> usize {
    // NaN floors fail closed into the degenerate branch, like any
    // other floor that cannot bound a fraction.
    if floor.is_nan() || floor <= 0.0 {
        return 1;
    }
    if floor >= 1.0 {
        return usize::MAX;
    }
    let z = z_from_confidence(confidence);
    let n = (z * z) * floor / (1.0 - floor);
    let n = n.ceil();
    if n.is_nan() || n <= 0.0 {
        return 1;
    }
    if n >= usize::MAX as f64 {
        return usize::MAX;
    }
    n as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SciPy-reference vectors (scipy 1.17.1, `scipy.stats.norm.ppf` +
    /// the Wilson score interval formula — the `method='wilson'` of
    /// `scipy.stats.statsmodels proportion_confint`). Generated by:
    /// `norm.ppf(0.975)` and the closed form at 95% confidence.
    /// Tolerance 1e-9: the gate compares against a floor, and 1e-9 is four
    /// orders of magnitude below any meaningful recall delta.
    #[test]
    fn wilson_lower_bounds_match_scipy_reference() {
        const Z95: f64 = 1.959963984540054;
        assert!(
            (z_from_confidence(0.95) - Z95).abs() < 1e-12,
            "z(0.95) = {} vs scipy {}",
            z_from_confidence(0.95),
            Z95
        );
        // (successes, trials, scipy-computed lower bound @ 95%)
        let cases: &[(usize, usize, f64)] = &[
            (95, 100, 0.888_249_530_768_080_8),
            (99, 100, 0.945_513_803_821_294_6),
            (380, 381, 0.985_284_598_488_61),
            (381, 381, 0.990_018_074_371_545_3),
            (190, 200, 0.910_421_851_861_223_9),
            (1000, 1000, 0.996_173_241_514_445),
            (37, 37, 0.905_942_174_162_797_5),
            (73, 73, 0.950_007_992_044_268_8),
            (999, 1000, 0.994_357_441_402_042_1),
            (5000, 5000, 0.999_232_298_054_943_1),
            (240, 250, 0.927_947_276_418_733_4),
            (49, 50, 0.895_045_564_103_621_9),
            (3, 3, 0.43850296824495455),
            (1, 1, 0.20654931437723745),
            (0, 50, 0.0),
        ];
        for &(s, n, expected) in cases {
            let got = WilsonInterval::lower_95(s, n);
            assert!(
                (got - expected).abs() < 1e-9,
                "wilson_lower({s}, {n}) = {got}, scipy reference {expected}"
            );
        }
    }

    /// The min-sample-size gate: scipy-checked closed form values, and the
    /// self-consistency property (the returned n, measured perfectly, must
    /// actually certify the floor; one query fewer must not).
    #[test]
    fn min_n_for_confidence_matches_scipy_and_self_consistency() {
        for &(floor, expected) in &[
            (0.99f64, 381usize),
            (0.95, 73),
            (0.90, 35),
            (0.80, 16),
        ] {
            let n = min_n_for_confidence(floor, 0.95);
            assert_eq!(n, expected, "floor {floor}");
            // Self-consistency: a perfect n-sample certifies, n-1 does not.
            assert!(WilsonInterval::lower_95(n, n) >= floor);
            if n > 1 {
                assert!(WilsonInterval::lower_95(n - 1, n - 1) < floor);
            }
        }
        // Degenerate inputs are total.
        assert_eq!(min_n_for_confidence(0.0, 0.95), 1);
        assert_eq!(min_n_for_confidence(-1.0, 0.95), 1);
        assert_eq!(min_n_for_confidence(1.0, 0.95), usize::MAX);
    }

    /// z-scores at the named confidence levels (scipy norm.ppf references):
    /// 0.90 → 1.6448536269514722, 0.99 → 2.5758293035489004.
    #[test]
    fn z_scores_at_named_levels() {
        assert!((z_from_confidence(0.90) - 1.6448536269514722).abs() < 1e-12);
        assert!((z_from_confidence(0.99) - 2.5758293035489004).abs() < 1e-12);
        assert!((z_from_confidence(0.68) - 0.9944578832097531).abs() < 1e-9);
    }

    /// The interval brackets the point estimate and is asymmetric toward
    /// the far side of 0.5 (the Wilson property).
    #[test]
    fn interval_brackets_and_is_asymmetric() {
        let iv = WilsonInterval::at_95(95, 100);
        assert!(iv.lower <= iv.center && iv.center <= iv.upper);
        // Real property: lower distance < upper distance for p > 0.5.
        assert!(0.95 - iv.lower > iv.upper - 0.95);
    }
}
