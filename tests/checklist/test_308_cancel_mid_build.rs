//! Checklist item 308 — Cancel/Abort Long Index Build.
//!
//! The cooperative cancellation path is REAL (`CancellationToken` +
//! `cancel_point()` at stage boundaries): a token requested BEFORE the build
//! must stop it at the first safe point with the NAMED `IndexError::
//! Cancelled` ("cancelled at a safe point"), leave no half-built index
//! published, and restoring the token must let a full build succeed
//! (clean resource release).
//!
//! The test holds `build_lock` across the whole token window: the token is
//! process-global, and no parallel test's build may observe the flag.

use crate::common::{build_lock, small_config, synthetic};
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::{IndexError, IvfIndex};
use proxicord::events::cancel::CancellationToken;
use proxicord::events::{check_cancel, set_cancellation_token};

#[test]
fn item_308_cancel_mid_build() {
    let _build = build_lock(); // exclusive window for the global token
    let dim = 16;
    let data = synthetic(2000, dim, 200, 308);
    let cfg = small_config(2000, dim);

    // Baseline sanity: the token is not set.
    assert!(!check_cancel());

    let cancelled = {
        let token = CancellationToken::new();
        token.request();
        let _guard = set_cancellation_token(token);
        assert!(check_cancel(), "the installed token must be visible");
        IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32)
    };

    match cancelled {
        Err(IndexError::Cancelled) => {
            let msg = IndexError::Cancelled.to_string();
            assert!(msg.contains("cancelled at a safe point"), "got: {msg}");
        }
        Err(other) => panic!("expected the named Cancelled error, got: {other}"),
        Ok(_) => panic!(
            "FINDING (item 308): a pre-requested cancellation token did NOT stop the \
             build — the cancellation safe points did not fire for this config"
        ),
    }

    // The guard restored the previous token: a full build now succeeds.
    assert!(
        !check_cancel(),
        "the cancellation must not leak past the guard"
    );
    let idx = IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32).expect("build after restore");
    assert_eq!(idx.n, 2000, "the post-cancel build must be complete");
}
