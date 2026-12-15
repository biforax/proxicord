//! Fitted cost model — the intelligence layer of the grid sweep.
//!
//! Stage 1 of the grid sweep measures a coarse subset of the operating-point
//! grid; the cost model is fit on those measurements (work proxy → mean
//! per-query latency, ordinary least squares) and used in stage 2 to PREDICT
//! which unmeasured points are worth measuring (predicted under the latency
//! budget and cheaper than the current best feasible point). Every selected
//! point is still MEASURED before selection — the model prunes and orders,
//! it never certifies.

#![forbid(unsafe_code)]

/// A fitted linear cost model: `latency_ms ≈ slope · work + intercept`.
///
/// `work` is the scored-vectors proxy of an operating point:
/// `nprobe · (n / nlist) + rerank` — the two quantities the pipeline
/// actually touches per query (probed list rows + exact-rerank pool).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CostModel {
    pub slope: f64,
    pub intercept: f64,
    /// Coefficient of determination of the fit (1.0 = perfect; 0.0 when the
    /// work variance is zero and the fit carries no signal).
    pub r2: f64,
    /// Number of measurements the model was fit on.
    pub points: usize,
}

impl CostModel {
    /// Fit by ordinary least squares over `(work, latency_ms)` points.
    /// `None` when fewer than 2 points (a line needs two), or when any input
    /// is non-finite (a poisoned measurement must not poison the model).
    pub fn fit(points: &[(f64, f64)]) -> Option<CostModel> {
        if points.len() < 2 {
            return None;
        }
        let n = points.len() as f64;
        let mut sw = 0.0;
        let mut sl = 0.0;
        for &(w, l) in points {
            if !(w.is_finite() && l.is_finite()) {
                return None;
            }
            sw += w;
            sl += l;
        }
        let mw = sw / n;
        let ml = sl / n;
        let mut sww = 0.0;
        let mut swl = 0.0;
        for &(w, l) in points {
            let dw = w - mw;
            sww += dw * dw;
            swl += dw * (l - ml);
        }
        let slope = if sww > 0.0 { swl / sww } else { 0.0 };
        let intercept = ml - slope * mw;
        // R²: 1 - SSE/SST (SST == 0 → all latencies identical: the model is
        // exact if SSE is 0, otherwise it carries no signal → 0).
        let mut sse = 0.0;
        let mut sst = 0.0;
        for &(w, l) in points {
            let e = l - (slope * w + intercept);
            sse += e * e;
            sst += (l - ml) * (l - ml);
        }
        let r2 = if sst > 0.0 {
            (1.0 - sse / sst).clamp(0.0, 1.0)
        } else if sse <= 0.0 {
            1.0
        } else {
            0.0
        };
        Some(CostModel {
            slope,
            intercept,
            r2,
            points: points.len(),
        })
    }

    /// Predict the mean per-query latency at a work level.
    pub fn predict(&self, work: f64) -> f64 {
        self.slope * work + self.intercept
    }

    /// The scored-vectors work proxy of an operating point.
    pub fn work_of(nprobe: usize, rerank: usize, n: usize, nlist: usize) -> f64 {
        let per_list = if nlist > 0 {
            n as f64 / nlist as f64
        } else {
            n as f64
        };
        nprobe as f64 * per_list + rerank as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_a_perfect_line_exactly() {
        let pts: Vec<(f64, f64)> = (0..10)
            .map(|i| (i as f64 * 10.0, 2.0 + 0.5 * i as f64 * 10.0))
            .collect();
        let m = CostModel::fit(&pts).expect("2+ points fit");
        assert!((m.slope - 0.5).abs() < 1e-12);
        assert!((m.intercept - 2.0).abs() < 1e-9);
        assert!(m.r2 > 0.9999);
        assert!((m.predict(100.0) - 52.0).abs() < 1e-9);
    }

    #[test]
    fn noisy_data_gets_a_honest_r2() {
        let pts = vec![
            (0.0, 1.0),
            (10.0, 6.5),
            (20.0, 10.4),
            (30.0, 16.1),
            (40.0, 21.2),
        ];
        let m = CostModel::fit(&pts).expect("fit");
        assert!(m.r2 > 0.98 && m.r2 < 1.0);
    }

    #[test]
    fn degenerate_inputs_are_refused_not_guessed() {
        assert!(CostModel::fit(&[]).is_none());
        assert!(CostModel::fit(&[(1.0, 1.0)]).is_none());
        // Non-finite measurement poisons nothing — it refuses the fit.
        assert!(CostModel::fit(&[(1.0, 1.0), (2.0, f64::NAN)]).is_none());
        // Zero work variance (identical points): slope 0, honest signal.
        let m = CostModel::fit(&[(5.0, 2.0), (5.0, 2.0)]).expect("identical points");
        assert_eq!(m.slope, 0.0);
        assert!((m.predict(5.0) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn work_proxy_matches_the_pipeline_shapes() {
        // 1M vectors, 2000 lists, np125/rr4000 (the auto-scaled 1M point):
        // 125 · 500 + 4000 = 66500 scored vectors.
        assert!((CostModel::work_of(125, 4000, 1_000_000, 2000) - 66500.0).abs() < 1e-9);
    }
}
