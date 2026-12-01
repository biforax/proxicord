//! Checklist item 225 — Low Memory / Cgroup Limit Stress.
//!
//! N/A (environment-controlled): a Docker/cgroup RAM cap is an OS-level
//! constraint this suite cannot create or tighten from inside a test on
//! this Windows host (no cgroup v1/v2 mounts exist), and crash-looping the
//! shared host's memory is out of bounds. Executable absence pin: the
//! engine names no cgroup/container limit surface; the honest memory
//! discipline (budget config + RSS gates) is pinned under items 220/219.

use crate::cx689::assert_config_free_of;

#[test]
fn item_225_cgroup_absent() {
    assert_config_free_of(225, &["cgroup", "container-limit", "memlock"]);
    // The host honestly lacks the control surface.
    #[cfg(target_os = "windows")]
    assert!(
        !std::path::Path::new("/sys/fs/cgroup").exists()
            && !std::path::Path::new("/proc/self/cgroup").exists(),
        "cgroup mounts appeared on this host — revisit this N/A"
    );
}
