# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added
- VERSIONS.md version and distribution compatibility matrix.
- ROADMAP.md public development roadmap.
- THIRD_PARTY_NOTICES.md dependency license inventory.
- GitHub issue templates (bug report, feature request, config) and PR template improvements.
- Repository metadata fields (repository, homepage, documentation) in Cargo.toml.

### Changed
- README positioning updated to identify Proxicord as a vector retrieval engine.
- Benchmark results labeled as maintainer-run single-host measurements.
- Outdated public-facing "Orbmem ecosystem" branding in docs/ARCHITECTURE.md changed to "Biforax".

### Security
- cargo audit findings recorded (bincode, chrono unmaintained; yanked serde).

## [0.2.0] - 2026-12-01

Source release commit: 971c8eb ("Release Proxicord v0.2.0").

### Notes
- Published packages on crates.io, PyPI, and npm are version 0.2.3. The git
  history does not contain a 0.2.3 tag or release commit; those published
  artifacts are not reproducible from this repository. See VERSIONS.md.

## Release History Availability

No Git tags exist in this repository. GitHub releases, if any, were not
verified during this phase. Historical release details beyond the 0.2.0
commit above are unavailable.
