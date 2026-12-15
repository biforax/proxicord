//! Checklist item 289 — JSON / HTTP / gRPC Payload Fuzzing.
//!
//! ADAPTATION (bounded, no networked API): the engine's JSON surface is the
//! L2Config reader (serde_json) and the BMP string payloads (pinned under
//! 291/290). Pin: 2,000 deterministic mutated config JSONs — truncations,
//! token swaps, NaN/Infinity tokens, wrong types, u64-overflow numbers and
//! DEEP NESTING (past serde_json's 128-recursion guard) — must each parse
//! or refuse with a non-empty error, and NEVER panic or blow the stack.

use crate::common::small_config;
use proxicord::engines::config::L2Config;
use rand::Rng;
use rand::SeedableRng;

#[test]
fn item_289_json_config_fuzz_bounded() {
    let base = serde_json::to_string(&small_config(400, 16)).expect("serialize base config");
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(289);
    let bytes = base.as_bytes();

    let mut parsed = 0usize;
    let mut refused = 0usize;
    for i in 0..2000 {
        let mutant = match i % 5 {
            // Truncation at a random offset.
            0 => {
                let cut = rng.gen_range(1..bytes.len());
                base[..cut].to_string()
            }
            // Random byte corruption.
            1 => {
                let mut v = base.clone().into_bytes();
                let at = rng.gen_range(0..v.len());
                v[at] = rng.gen::<u8>();
                String::from_utf8_lossy(&v).to_string()
            }
            // Non-IEEE-754 tokens and overflow numbers.
            2 => {
                let token = [
                    "NaN",
                    "Infinity",
                    "-Infinity",
                    "1e400",
                    "18446744073709551616",
                    "\"hello\"",
                    "[]",
                    "{}",
                ][i % 8];
                base.replacen(':', &format!(":{token} "), 1)
            }
            // Deep nesting (past serde_json's recursion guard).
            3 => format!("{}{}", "[".repeat(200), "]".repeat(200)),
            // Garbage text.
            _ => {
                let mut s = base.clone();
                s.insert_str(rng.gen_range(0..s.len()), "uFFFD{{!");
                s
            }
        };

        let result: Result<L2Config, _> = serde_json::from_str(&mutant);
        match result {
            Ok(_) => parsed += 1,
            Err(e) => {
                refused += 1;
                assert!(
                    !e.to_string().is_empty(),
                    "iteration {i}: refusal must carry a message"
                );
            }
        }
        // No panic reached here — the loop itself is the no-crash pin.
    }
    assert!(
        refused > 1500,
        "most mutants must refuse (got {refused} refusals, {parsed} parses)"
    );

    // The honest config still parses after the storm.
    let cfg: L2Config =
        serde_json::from_str(&serde_json::to_string(&small_config(400, 16)).unwrap())
            .expect("parse");
    assert_eq!(cfg.index.nlist, small_config(400, 16).index.nlist);
}
