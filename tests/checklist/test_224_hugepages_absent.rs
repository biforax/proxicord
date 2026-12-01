//! Checklist item 224 — HugePages (THP / 2MB Pages) Performance & Stability.
//!
//! N/A (environment-controlled): THP is an OS-level knob — on this Windows
//! host there is no THP sysfs control, no madvise(MADV_HUGEPAGE), and the
//! engine deliberately exposes no hugepage surface (the dependency-light,
//! CPU-first design). Executable absence pin: neither capabilities nor the
//! serialized config may name a hugepage/THP surface — if one appears this
//! N/A must be revisited.

use crate::cx689::assert_config_free_of;

#[test]
fn item_224_hugepages_absent() {
    assert_config_free_of(224, &["hugepage", "thp", "madvise"]);
    // The host honestly lacks the control (Windows carries no THP sysfs).
    #[cfg(target_os = "windows")]
    assert!(
        !std::path::Path::new("/sys/kernel/mm/transparent_hugepage").exists(),
        "THP sysfs appeared on this host — revisit this N/A"
    );
}
