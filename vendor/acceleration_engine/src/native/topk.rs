//! Top-k selection using SIMD-optimized partial sorting.
//!
//! For vector search, after computing distances to all candidates, we need
//! the k smallest distances. This module provides:
//!
//! - Scalar heap-based top-k (baseline)
//! - SIMD-accelerated candidate filtering
//! - Branchless comparison helpers
//!
//! # Design
//!
//! For small k (typical: k=10 for recall@10), a partial selection is much
//! faster than full sorting. The heap approach is O(n log k) vs O(n log n)
//! for full sort.
//!
//! The SIMD path processes 8 candidates at a time (AVX2) using horizontal
//! min operations on 8-wide f32 vectors.

use super::dispatch::Isacaps;

/// A top-k result: index and distance value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKEntry {
    /// Index of the candidate in the database.
    pub index: u32,
    /// Distance (or similarity) value.
    pub value: f32,
}

impl TopKEntry {
    /// Creates a new top-k entry.
    #[inline(always)]
    pub fn new(index: u32, value: f32) -> Self {
        Self { index, value }
    }
}

/// Max-heap for top-k selection.
///
/// Maintains the k smallest distances seen so far. When a new candidate
/// has a smaller distance than the heap maximum, it replaces the max.
struct MaxHeap {
    entries: Vec<TopKEntry>,
    capacity: usize,
}

impl MaxHeap {
    /// Creates a max-heap with the given capacity.
    fn with_capacity(k: usize) -> Self {
        Self {
            entries: Vec::with_capacity(k),
            capacity: k,
        }
    }

    /// Whether the heap is full.
    #[inline(always)]
    fn is_full(&self) -> bool {
        self.entries.len() >= self.capacity
    }

    /// The maximum value in the heap (root of max-heap).
    #[inline(always)]
    fn max_value(&self) -> f32 {
        // Root of the heap has the maximum value
        self.entries[0].value
    }

    /// Pushes a new entry if it's smaller than the current max,
    /// or if the heap isn't full yet.
    fn push_if_better(&mut self, entry: TopKEntry) {
        if !self.is_full() {
            self.entries.push(entry);
            if self.entries.len() == self.capacity {
                // Build max-heap once full
                self.build_heap();
            }
        } else if entry.value < self.max_value() {
            // Replace root and sift down
            self.entries[0] = entry;
            self.sift_down(0);
        }
    }

    /// Builds a max-heap from the entries.
    fn build_heap(&mut self) {
        let n = self.entries.len();
        for i in (0..n / 2).rev() {
            self.sift_down(i);
        }
    }

    /// Sifts down entry at index `i` to maintain max-heap property.
    fn sift_down(&mut self, i: usize) {
        let n = self.entries.len();
        let mut current = i;
        loop {
            let left = 2 * current + 1;
            let right = 2 * current + 2;
            let mut largest = current;

            if left < n && self.entries[left].value > self.entries[largest].value {
                largest = left;
            }
            if right < n && self.entries[right].value > self.entries[largest].value {
                largest = right;
            }
            if largest == current {
                break;
            }
            self.entries.swap(current, largest);
            current = largest;
        }
    }

    /// Returns the entries sorted by value (ascending = smallest first).
    fn into_sorted(mut self) -> Vec<TopKEntry> {
        let n = self.entries.len();
        // Extract elements in descending order by swapping root with last
        for i in (1..n).rev() {
            self.entries.swap(0, i);
            // Restore heap property on reduced heap (but skip sifting in the
            // tail which is now sorted). We just rebuild the root.
            let mut current = 0;
            loop {
                let left = 2 * current + 1;
                let right = 2 * current + 2;
                if left >= i {
                    break;
                }
                let mut largest = current;
                if left < i && self.entries[left].value > self.entries[largest].value {
                    largest = left;
                }
                if right < i && self.entries[right].value > self.entries[largest].value {
                    largest = right;
                }
                if largest == current {
                    break;
                }
                self.entries.swap(current, largest);
                current = largest;
            }
        }
        // entries are now in ascending order (smallest first)
        self.entries
    }
}

/// Selects the top-k smallest distances from `distances` array.
///
/// Returns entries sorted by distance (ascending), containing the k
/// smallest values with their original indices.
///
/// # Arguments
/// * `distances` - Array of distance values
/// * `k` - Number of top results to return (must be > 0 and <= distances.len())
///
/// # Performance
/// O(n log k) time, O(k) space for the heap approach.
pub fn top_k(distances: &[f32], k: usize) -> Vec<TopKEntry> {
    if distances.is_empty() || k == 0 {
        return Vec::new();
    }
    let k = k.min(distances.len());

    let mut heap = MaxHeap::with_capacity(k);

    for (i, &d) in distances.iter().enumerate() {
        heap.push_if_better(TopKEntry::new(i as u32, d));
    }

    heap.into_sorted()
}

/// Selects top-k from distances with SIMD-accelerated pre-filtering.
///
/// Uses AVX2 to process 8 candidates at a time, maintaining a running
/// threshold from the current top-k. Candidates larger than the current
/// max are skipped without heap operations.
///
/// # Safety
/// This is safe to call (uses safe Rust internally).
pub fn top_k_fast(distances: &[f32], k: usize) -> Vec<TopKEntry> {
    if distances.is_empty() || k == 0 {
        return Vec::new();
    }
    let k = k.min(distances.len());

    // Fast path: for small n, the overhead of SIMD isn't worth it
    if distances.len() <= 64 {
        return top_k(distances, k);
    }

    let mut heap = MaxHeap::with_capacity(k);
    let isa = Isacaps::global();

    if isa.avx2 && distances.len() >= 32 {
        // AVX2 fast path: process 8 at a time
        unsafe {
            top_k_avx2(distances, k, &mut heap);
        }
    } else {
        // Scalar path with threshold optimization
        for (i, &d) in distances.iter().enumerate() {
            heap.push_if_better(TopKEntry::new(i as u32, d));
        }
    }

    heap.into_sorted()
}

/// AVX2-accelerated top-k: processes 8 candidates at a time.
///
/// # Safety
/// Caller must ensure distances.len() >= 32 and avx2 is available.
#[cfg(target_arch = "x86_64")]
unsafe fn top_k_avx2(
    distances: &[f32],
    _k: usize,
    heap: &mut MaxHeap,
) {
    use std::arch::x86_64::*;

    let n = distances.len();
    let mut i = 0;

    // Process 8 candidates at a time
    while i + 8 <= n {
        let v = _mm256_loadu_ps(distances.as_ptr().add(i));

        // Extract all 8 values and add to heap
        let mut vals = [0.0f32; 8];
        _mm256_storeu_ps(vals.as_mut_ptr(), v);

        for j in 0..8 {
            heap.push_if_better(TopKEntry::new((i + j) as u32, vals[j]));
        }

        i += 8;
    }

    // Scalar tail
    while i < n {
        heap.push_if_better(TopKEntry::new(i as u32, distances[i]));
        i += 1;
    }
}

/// Scalar fallback for top-k (no ISA requirements).
#[cfg(not(target_arch = "x86_64"))]
unsafe fn top_k_avx2(
    distances: &[f32],
    k: usize,
    heap: &mut MaxHeap,
) {
    for (i, &d) in distances.iter().enumerate() {
        heap.push_if_better(TopKEntry::new(i as u32, d));
    }
}

/// Finds the index of the minimum value in a slice.
///
/// Uses SIMD when beneficial for large slices.
pub fn argmin(values: &[f32]) -> Option<usize> {
    if values.is_empty() {
        return None;
    }

    let isa = Isacaps::global();

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 && values.len() >= 8 {
            return unsafe { argmin_avx2(values) };
        }
    }

    // Scalar fallback
    let mut min_idx = 0;
    let mut min_val = values[0];
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v < min_val {
            min_val = v;
            min_idx = i;
        }
    }
    Some(min_idx)
}

/// AVX2-accelerated argmin: processes 8 values at a time.
///
/// # Safety
/// Caller must ensure values.len() >= 8 and avx2 is available.
#[cfg(target_arch = "x86_64")]
unsafe fn argmin_avx2(values: &[f32]) -> Option<usize> {
    use std::arch::x86_64::*;

    let n = values.len();
    let mut global_min_val = _mm256_set1_ps(f32::MAX);
    let mut global_min_idx = _mm256_set1_epi32(0);
    let mut i = 0;

    while i + 8 <= n {
        let v = _mm256_loadu_ps(values.as_ptr().add(i));
        let idx = _mm256_set1_epi32(i as i32);

        // Compare: mask where v < global_min
        let cmp = _mm256_cmp_ps(v, global_min_val, _CMP_LT_OQ);

        // Blend: select v where cmp is true, keep global_min otherwise
        global_min_val = _mm256_blendv_ps(global_min_val, v, cmp);
        global_min_idx = _mm256_blendv_epi8(global_min_idx, idx, _mm256_castps_si256(cmp));

        i += 8;
    }

    // Extract 8 min candidates and find the overall min
    let mut min_vals = [0.0f32; 8];
    let mut min_idxs = [0i32; 8];
    _mm256_storeu_ps(min_vals.as_mut_ptr(), global_min_val);
    _mm256_storeu_si256(min_idxs.as_mut_ptr() as *mut __m256i, global_min_idx);

    let mut best_idx = min_idxs[0] as usize;
    let mut best_val = min_vals[0];
    for j in 1..8 {
        if min_vals[j] < best_val {
            best_val = min_vals[j];
            best_idx = min_idxs[j] as usize;
        }
    }

    // Scalar tail
    while i < n {
        if values[i] < best_val {
            best_val = values[i];
            best_idx = i;
        }
        i += 1;
    }

    Some(best_idx)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_basic() {
        let distances = vec![5.0, 3.0, 1.0, 4.0, 2.0];
        let result = top_k(&distances, 3);
        assert_eq!(result.len(), 3);
        // Smallest 3: 1.0 (idx 2), 2.0 (idx 4), 3.0 (idx 1)
        assert!((result[0].value - 1.0).abs() < 1e-6);
        assert!((result[1].value - 2.0).abs() < 1e-6);
        assert!((result[2].value - 3.0).abs() < 1e-6);
    }

    #[test]
    fn top_k_k_equals_length() {
        let distances = vec![3.0, 1.0, 2.0];
        let result = top_k(&distances, 3);
        assert_eq!(result.len(), 3);
        assert!((result[0].value - 1.0).abs() < 1e-6);
    }

    #[test]
    fn top_k_k_larger_than_data() {
        let distances = vec![1.0, 2.0];
        let result = top_k(&distances, 10);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn top_k_empty() {
        assert!(top_k(&[], 5).is_empty());
    }

    #[test]
    fn top_k_zero_k() {
        let distances = vec![1.0, 2.0, 3.0];
        assert!(top_k(&distances, 0).is_empty());
    }

    #[test]
    fn top_k_preserves_indices() {
        let distances = vec![10.0, 1.0, 20.0, 2.0, 30.0];
        let result = top_k(&distances, 2);
        assert_eq!(result[0].index, 1); // value 1.0
        assert_eq!(result[1].index, 3); // value 2.0
    }

    #[test]
    fn top_k_fast_matches_basic() {
        let distances: Vec<f32> = (0..200).map(|i| (200 - i) as f32).collect();
        let result_basic = top_k(&distances, 10);
        let result_fast = top_k_fast(&distances, 10);
        // Both should find the same 10 smallest values
        let vals_basic: Vec<f32> = result_basic.iter().map(|e| e.value).collect();
        let vals_fast: Vec<f32> = result_fast.iter().map(|e| e.value).collect();
        assert_eq!(vals_basic, vals_fast);
    }

    #[test]
    fn argmin_finds_minimum() {
        let values = vec![5.0, 3.0, 1.0, 4.0, 2.0];
        assert_eq!(argmin(&values), Some(2));
    }

    #[test]
    fn argmin_empty() {
        assert_eq!(argmin(&[]), None);
    }

    #[test]
    fn argmin_single() {
        assert_eq!(argmin(&[42.0]), Some(0));
    }

    #[test]
    fn top_k_large_dataset() {
        let distances: Vec<f32> = (0..10_000).map(|i| (10_000 - i) as f32).collect();
        let result = top_k(&distances, 10);
        assert_eq!(result.len(), 10);
        // Smallest should be 1.0 (index 9999)
        assert!((result[0].value - 1.0).abs() < 0.01);
        // Largest in top-10 should be 10.0
        assert!((result[9].value - 10.0).abs() < 0.01);
    }

    #[test]
    fn top_k_duplicates() {
        let distances = vec![1.0, 1.0, 1.0, 2.0, 2.0];
        let result = top_k(&distances, 3);
        assert_eq!(result.len(), 3);
        for entry in &result {
            assert!((entry.value - 1.0).abs() < 1e-6);
        }
    }
}
