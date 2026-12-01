//! Bake the build revision into the binary: `--version` / `--stats --json`
//! read `option_env!("PROXICORD_BUILD_REV")` (src/cli/mod.rs). This script
//! sets it to the git HEAD short SHA at build time; when git is unavailable
//! (an exported source tree, a tarball) nothing is emitted and the CLI keeps
//! its documented "unknown" fallback.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Watch the whole .git directory: a commit moves refs/heads/<branch>
    // (HEAD itself is unchanged), a checkout rewrites HEAD — any history
    // event must re-bake the revision. Cost: build.rs re-runs in
    // milliseconds; a same-rev re-run emits the same env and triggers
    // no dependent rebuild.
    println!("cargo:rerun-if-changed=.git");
    let rev = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if let Some(rev) = rev {
        println!("cargo:rustc-env=PROXICORD_BUILD_REV={rev}");
    }
}
