//! Checklist item 298 — Fuzz Testing Query API (bounded).
//!
//! ADAPTATION: 5,000 DETERMINISTIC mutated queries inside the test (not
//! libFuzzer): random dims, NaN/Inf/huge/subnormal injections and k in
//! [0, 10_000] through `search` + `exact_search`. Every call must either
//! return a VALID result (hits <= k, sorted, unique ids, finite distances)
//! or a named error — never panic, never fabricate.

use crate::common::{assert_hits_sorted_unique, build_engine_locked};
use rand::Rng;
use rand::SeedableRng;

#[test]
fn item_298_fuzz_query_api_bounded() {
    let dim = 16;
    let e = build_engine_locked(800, dim, 298);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(298);

    let mut ok = 0usize;
    let mut refused = 0usize;
    for i in 0..5000 {
        // Query dim: mostly the real dim, sometimes garbage.
        let qdim = if rng.gen_bool(0.7) {
            dim
        } else {
            rng.gen_range(0..64)
        };
        let mut q: Vec<f32> = (0..qdim)
            .map(|_| rng.gen::<f32>() * 1000.0 - 500.0)
            .collect();
        // Poison: NaN / ±Inf / huge / subnormal injections.
        let poison = |q: &mut Vec<f32>, rng: &mut rand_chacha::ChaCha8Rng, value: f32| {
            if !q.is_empty() {
                let at = rng.gen_range(0..q.len());
                q[at] = value;
            }
        };
        match rng.gen_range(0..10) {
            0 => poison(&mut q, &mut rng, f32::NAN),
            1 => poison(&mut q, &mut rng, f32::INFINITY),
            2 => poison(&mut q, &mut rng, f32::NEG_INFINITY),
            3 => poison(&mut q, &mut rng, 1e38f32 * 10.0), // -> inf
            4 => poison(&mut q, &mut rng, 1e-42f32),       // subnormal
            _ => {}
        }
        let k = rng.gen_range(0..=10_000usize);

        let r = e.search(&q, k);
        match r {
            Ok(res) => {
                ok += 1;
                assert!(
                    res.hits.len() <= k,
                    "iter {i}: {} hits for k={k}",
                    res.hits.len()
                );
                assert_hits_sorted_unique(&res.hits);
                for h in &res.hits {
                    assert!(
                        h.distance.is_finite(),
                        "iter {i}: non-finite distance surfaced"
                    );
                    assert!(h.id < 800, "iter {i}: fabricated id {}", h.id);
                }
            }
            Err(msg) => {
                refused += 1;
                assert!(!msg.is_empty(), "iter {i}: empty refusal");
            }
        }

        // The exact lane under the same storm (subset to keep the budget).
        if i % 10 == 0 {
            let r = e.exact_search(&q, k);
            match r {
                Ok(res) => {
                    assert!(res.hits.len() <= k);
                    assert_hits_sorted_unique(&res.hits);
                }
                Err(msg) => assert!(!msg.is_empty(), "iter {i}: empty refusal"),
            }
        }
    }
    eprintln!("item 298 (measured): {ok} ok, {refused} refused over 5000 mutated queries");
    assert!(
        ok > 0 && refused > 0,
        "the storm must exercise both outcomes"
    );
}
