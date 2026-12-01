//! Helper-contract selfcheck — a DEDICATED integration target (own process,
//! matching the OnceLock-sensitive lane-file pattern).
//!
//! What this tests: `pin_lane_env` writes the table verbatim, pins the lane
//! env to it, and is idempotent per key.
//!
//! Why its own target (campaign finding F-PX-6, 2026-11-18): this test
//! deliberately re-pins `L2_ADAPTIVE_OP_TABLE` to a table that is invalid as
//! a POLICY (no bands) — valid for checking the file-write contract. While
//! it lived in tests/adaptive_wiring_env.rs (which
//! tests/adaptive_wiring_escalation.rs `#[path]`-includes), it ran inside
//! the escalation target's process and re-pinned the lane env WHILE the slow
//! fixture-building test constructed concurrently: the process-global
//! `adaptive_op::active_policy()` OnceLock resolved the invalid
//! `helper_selfcheck` table, failed open to the default lane, and the
//! escalation gate failed 6/6 under default parallel `cargo test` (it passed
//! only with `--test-threads=1`). A dedicated target gives the helper test
//! its own process — the same isolation discipline every other lane test
//! uses — and returns tests/adaptive_wiring_env.rs to a shared-module-only
//! role.

#[path = "adaptive_wiring_env.rs"]
mod env;

use env::pin_lane_env;

#[test]
fn pin_lane_env_writes_the_table_and_pins_the_lane_idempotently() {
    let table = r#"{"escalation": {"nprobe": 64, "rerank": 4000}}"#;
    let path = pin_lane_env("helper_selfcheck", table);

    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written, table, "the table must land verbatim on disk");
    assert_eq!(
        std::env::var("L2_ADAPTIVE_OP").unwrap(),
        "1",
        "the lane env must be pinned on"
    );
    assert_eq!(
        std::env::var("L2_ADAPTIVE_OP_TABLE").unwrap(),
        path,
        "the table env must point at the written file"
    );

    // Idempotent: re-pinning the same key is stable (the lane files rely on
    // this for their parallel-process setup).
    let again = pin_lane_env("helper_selfcheck", table);
    assert_eq!(again, path);
    let rewritten = std::fs::read_to_string(&again).unwrap();
    assert_eq!(rewritten, table);
}
