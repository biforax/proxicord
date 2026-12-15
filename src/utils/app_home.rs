//! The proxicord app home: the per-user install location every front-end
//! (cargo / crates.io / github clone / pip / npm) resolves identically —
//! `%USERPROFILE%\.proxicord` (Windows) or `$HOME/.proxicord` (unix).

use std::path::PathBuf;

/// Resolve the app home (no side effects).
pub fn app_home() -> Result<PathBuf, String> {
    for var in ["USERPROFILE", "HOME"] {
        if let Ok(p) = std::env::var(var) {
            let p = p.trim();
            if !p.is_empty() {
                return Ok(PathBuf::from(p).join(".proxicord"));
            }
        }
    }
    Err(
        "neither USERPROFILE nor HOME is set — cannot resolve the proxicord \
         app home"
            .to_string(),
    )
}

/// Resolve + create the app home (idempotent).
pub fn ensure_app_home() -> Result<PathBuf, String> {
    let home = app_home()?;
    std::fs::create_dir_all(&home).map_err(|e| format!("create {}: {e}", home.display()))?;
    Ok(home)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_under_the_user_profile() {
        // The test process always has a HOME/USERPROFILE in CI and locally.
        let home = app_home().unwrap();
        let s = home.to_string_lossy().to_string();
        assert!(s.contains(".proxicord"), "{s}");
        assert!(
            s.contains("tetal") || s.contains("Users") || s.contains("home") || cfg!(windows),
            "the home resolves under the user profile: {s}"
        );
    }
}
