//! Stratified sampling — the adversarial-corpus defense of the sweep.
//!
//! A uniformly-random query sample of a skewed corpus (90% easy clustered
//! queries, 10% rare-region queries) mostly measures the easy 90% — the
//! rare region's recall silently vanishes from the statistics, and the
//! chosen operating point misses exactly where the customer looks.
//! Stratified sampling fixes the protocol: sort candidates by a difficulty
//! key, cut the difficulty spectrum into `n_target` contiguous strata, and
//! take one measurement from the MIDDLE of each stratum. Every difficulty
//! band contributes exactly one query — including the rare ones.

#![forbid(unsafe_code)]

/// Stratified sample of `indices` by `difficulties` (parallel arrays).
///
/// Deterministic: stable sort by difficulty (ties keep insertion order),
/// `n_target` contiguous strata over the sorted spectrum, one sample per
/// stratum at its midpoint. Returns the ORIGINAL indices, in ascending
/// stratum order (easy → hard).
///
/// Total: `n_target >= len` → every index (saturating the sample);
/// `n_target == 0` → empty; `len == 0` → empty. Never panics.
pub fn stratified_sample(difficulties: &[f64], n_target: usize) -> Vec<usize> {
    let len = difficulties.len();
    if n_target == 0 || len == 0 {
        return Vec::new();
    }
    if n_target >= len {
        return (0..len).collect();
    }
    // Stable sort of (difficulty, original position). NaN difficulties map
    // to +inf (the hardest bucket) so the comparison function stays a total
    // order (Rust's sort rejects partial orders).
    let key = |d: f64| if d.is_nan() { f64::INFINITY } else { d };
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&a, &b| {
        key(difficulties[a])
            .partial_cmp(&key(difficulties[b]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // One sample per stratum: stratum i covers [i·len/T, (i+1)·len/T); the
    // sample is its middle element. Guard the multiplication against
    // overflow (n_target ≤ len here, so i·len ≤ len² — for len near
    // usize::MAX use u128).
    let t = n_target as u128;
    let l = len as u128;
    let mut out = Vec::with_capacity(n_target);
    for i in 0..n_target as u128 {
        let start = i * l / t;
        let end = ((i + 1) * l / t).max(start + 1);
        let mid = start + (end - start) / 2;
        out.push(order[mid as usize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_the_whole_difficulty_spectrum() {
        // 100 queries, difficulty 0..100: a 10-sample must include the easy
        // AND the hard end (a uniform sample could miss either).
        let diffs: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let s = stratified_sample(&diffs, 10);
        assert_eq!(s.len(), 10);
        let mut vals: Vec<f64> = s.iter().map(|&i| diffs[i]).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            vals[0] <= 10.0,
            "easiest stratum must be represented: {vals:?}"
        );
        assert!(
            vals[9] >= 89.0,
            "hardest stratum must be represented: {vals:?}"
        );
        // Ascending difficulty order, distinct indices.
        for w in vals.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn the_90_10_skew_still_samples_the_rare_region() {
        // The P4 adversarial shape: 900 easy (difficulty ~0.1), 100 rare
        // (difficulty ~10). A 20-sample must contain rare-region queries —
        // a uniform protocol would take ~2 expected, a stratified protocol
        // takes exactly the strata spanning the rare band.
        let mut diffs = vec![0.1f64; 900];
        diffs.extend(vec![10.0f64; 100]);
        let s = stratified_sample(&diffs, 20);
        let rare = s.iter().filter(|&&i| diffs[i] > 1.0).count();
        assert!(rare >= 2, "rare region must be covered, got {rare}/20");
    }

    #[test]
    fn deterministic_and_total() {
        let diffs: Vec<f64> = (0..50).map(|i| ((i * 37) % 50) as f64 / 50.0).collect();
        let a = stratified_sample(&diffs, 7);
        let b = stratified_sample(&diffs, 7);
        assert_eq!(a, b, "same inputs, same sample");
        assert_eq!(stratified_sample(&diffs, 0), Vec::<usize>::new());
        assert_eq!(stratified_sample(&[], 5), Vec::<usize>::new());
        assert_eq!(stratified_sample(&diffs, 50).len(), 50);
        assert_eq!(stratified_sample(&diffs, 500).len(), 50, "saturates");
        // NaN difficulties must not panic (mapped to the hardest bucket).
        let mut with_nan = diffs.clone();
        with_nan[3] = f64::NAN;
        let s = stratified_sample(&with_nan, 5);
        assert_eq!(s.len(), 5);
        assert!(s.iter().all(|&i| i < with_nan.len()));
    }
}
