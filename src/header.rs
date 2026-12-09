//! The CalibrationHeader (P3) — the tamper-evident record that travels with
//! a verified index.
//!
//! # What it seals
//!
//! A calibration's full evidence chain: WHICH artifact (SHA-256 of the index
//! bytes), WHICH geometry, WHICH operating point, WHAT recall evidence
//! (point estimate + Wilson lower bound, sample size, k, floor, confidence),
//! WHICH engine version produced it, and the header's own integrity hash.
//! Optionally an HMAC-SHA256 seal (env `PROXICORD_HMAC_KEY`) so a header
//! cannot be forged without the key.
//!
//! # Canonical form
//!
//! The header is serialized with bincode (canonical: fixed field order, no
//! optional padding) with `header_hash` and `hmac` zeroed; SHA-256 over those
//! bytes IS `header_hash`. Any field edit breaks the hash — check 4 of the
//! load path (src/load.rs).
//!
//! # The HMAC contract (the documented non-strict fallback)
//!
//! - SAVE with `PROXICORD_HMAC_KEY` set → the header carries
//!   `hmac = HMAC-SHA256(key, header_hash)`.
//! - VERIFY with the key set → the HMAC is REQUIRED and must match (strict).
//! - VERIFY without the key → an unsigned header is ACCEPTED (the non-strict
//!   fallback: integrity still holds via the SHA-256 chain — the key adds
//!   FORGERY protection, not integrity), and a header that CARRIES an HMAC is
//!   accepted only with a recorded warning (it cannot be checked without the
//!   key — the result names this).
//!
//! # Semver pin
//!
//! The header records the producing engine's semver. Verification REFUSES a
//! major.minor mismatch (the calibration contract may change semantics
//! between minor versions) and records a note on a patch-only difference.
//!
//! # Safety
//!
//! Pure serialization + hashing — `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::calibration::{CalibrationReport, GridPoint, GtMode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The calibration-header schema this engine writes and accepts.
pub const HEADER_SCHEMA: u32 = 2;

/// The 8-byte magic at the front of a calibration sidecar file.
pub const HEADER_MAGIC: [u8; 8] = *b"PRXCAL02";

/// The env var holding the HMAC-SHA256 key (UTF-8; any length >= 1).
pub const HMAC_KEY_ENV: &str = "PROXICORD_HMAC_KEY";

/// SHA-256 of `data`, lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// The geometry fingerprint a header pins (the built facts, not the
/// requested config — read back from the index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryFingerprint {
    pub nlist_built: usize,
    pub subdim: usize,
    pub spill: usize,
    pub residual: bool,
    pub opq_enabled: bool,
    pub rerank_precision: String,
}

/// The calibration header (schema 2). See the module docs for the canonical
/// form + the HMAC contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationHeader {
    pub schema: u32,
    /// Unix seconds at save time (informational; never compared — clocks lie).
    pub created_unix: u64,
    /// The producing engine's semver (`CARGO_PKG_VERSION`).
    pub engine_semver: String,
    /// The dataset/board label the calibration ran under (informational).
    pub dataset: String,
    pub corpus_n: usize,
    pub dim: usize,
    pub geometry: GeometryFingerprint,
    /// The certified operating point (the write-back `calibrate` chose).
    pub chosen: GridPoint,
    pub floor: f64,
    pub confidence: f64,
    pub budget_ms: f64,
    pub k: usize,
    pub recall_point: f64,
    /// The Wilson lower bound the calibration certified (>= floor).
    pub recall_lb: f64,
    /// The re-measured per-query latency at save time (informational — the
    /// load path re-measures on ITS machine).
    pub latency_ms: f64,
    pub queries: usize,
    pub trials: usize,
    pub gt_mode: GtMode,
    /// SHA-256 (hex) of the index artifact bytes this header seals.
    pub index_hash: String,
    /// SHA-256 (hex) of the canonical header bytes (self-excluded).
    pub header_hash: String,
    /// HMAC-SHA256(key, header_hash) hex, when sealed. See the module docs.
    pub hmac: Option<String>,
}

impl CalibrationHeader {
    /// Build the header for an index artifact from its calibration report.
    ///
    /// `index_bytes` are the EXACT bytes of the on-disk artifact (the load
    /// path re-hashes the file it loads — the chain is bytes → hash → header).
    pub fn build(
        dataset: &str,
        index_bytes: &[u8],
        geometry: GeometryFingerprint,
        report: &CalibrationReport,
        _config: &crate::engines::config::L2Config,
    ) -> CalibrationHeader {
        let header = CalibrationHeader {
            schema: HEADER_SCHEMA,
            created_unix: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            engine_semver: env!("CARGO_PKG_VERSION").to_string(),
            dataset: dataset.to_string(),
            corpus_n: report.corpus_n,
            dim: report.dim,
            geometry,
            chosen: report.chosen,
            floor: report.floor,
            confidence: report.confidence,
            budget_ms: report.budget_ms,
            k: report.k,
            recall_point: report.recall_point,
            recall_lb: report.recall_lb,
            latency_ms: report.latency_ms,
            queries: report.queries,
            trials: report.trials,
            gt_mode: report.gt_mode,
            index_hash: sha256_hex(index_bytes),
            header_hash: String::new(),
            hmac: None,
        };
        header.with_hash().with_hmac_from_env()
    }

    /// Recompute and set `header_hash` over the canonical form (hash and
    /// hmac fields zeroed).
    pub fn with_hash(mut self) -> Self {
        self.header_hash.clear();
        self.hmac = None;
        self.header_hash = sha256_hex(&self.canonical_bytes());
        self
    }

    /// The canonical bytes: bincode with `header_hash` + `hmac` zeroed AND
    /// the two machine-relative fields (`created_unix`, `latency_ms`)
    /// zeroed. Hashing the hash field would be circular; the clock and the
    /// save-time wall-clock latency are NOT evidence (the load path
    /// re-measures latency — check 12 — and a clock proves nothing), so
    /// excluding them makes the header hash REPRODUCIBLE: the same artifact
    /// with the same calibration decisions hashes identically on every
    /// machine and every run. That is the property the golden fixtures pin.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let zeroed = CalibrationHeader {
            header_hash: String::new(),
            hmac: None,
            created_unix: 0,
            latency_ms: 0.0,
            ..self.clone()
        };
        bincode::serialize(&zeroed).expect("bincode over an in-memory header cannot fail")
    }

    /// Seal from `PROXICORD_HMAC_KEY` when set (no-op when unset).
    pub fn with_hmac_from_env(mut self) -> Self {
        if let Ok(key) = std::env::var(HMAC_KEY_ENV) {
            if !key.is_empty() {
                self.hmac = Some(self.compute_hmac(key.as_bytes()));
            }
        }
        self
    }

    /// HMAC-SHA256 over the header_hash bytes (hex).
    pub fn compute_hmac(&self, key: &[u8]) -> String {
        use hmac::{Hmac, Mac};
        let mut mac =
            <Hmac<Sha256> as Mac>::new_from_slice(key).expect("HMAC accepts any key length");
        mac.update(self.header_hash.as_bytes());
        let out = mac.finalize().into_bytes();
        let mut s = String::with_capacity(64);
        for b in out {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    /// Serialize the framed sidecar: magic + length + canonical header
    /// (header_hash + hmac INSIDE this time).
    pub fn to_framed(&self) -> Vec<u8> {
        let body = bincode::serialize(self).expect("bincode over an in-memory header cannot fail");
        let mut out = Vec::with_capacity(8 + 4 + body.len());
        out.extend_from_slice(&HEADER_MAGIC);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Parse a framed sidecar; errors name the check that refuses.
    pub fn from_framed(bytes: &[u8]) -> Result<CalibrationHeader, String> {
        if bytes.len() < 12 || bytes[..8] != HEADER_MAGIC {
            return Err("magic: not a proxicord calibration sidecar (expected PRXCAL02)".into());
        }
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if bytes.len() < 12 + len {
            return Err("magic: truncated sidecar (header length overruns the file)".into());
        }
        bincode::deserialize::<CalibrationHeader>(&bytes[12..12 + len])
            .map_err(|e| format!("magic: sidecar body does not parse as a schema-2 header: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header() -> CalibrationHeader {
        let report = CalibrationReport {
            chosen: GridPoint {
                nprobe: 96,
                rerank: 2000,
            },
            recall_point: 0.995,
            recall_lb: 0.99,
            latency_ms: 0.8,
            trials: 3810,
            queries: 381,
            k: 10,
            floor: 0.99,
            confidence: 0.95,
            budget_ms: 0.0,
            grid_total: 42,
            measured_total: 40,
            pruned_by_cost_model: 2,
            gt_mode: GtMode::FullCorpus,
            corpus_n: 50_000,
            dim: 96,
            nlist_built: 448,
            cost_model: None,
        };
        let geometry = GeometryFingerprint {
            nlist_built: 448,
            subdim: 8,
            spill: 1,
            residual: false,
            opq_enabled: false,
            rerank_precision: "f16".into(),
        };
        let cfg = crate::engines::config::L2Config::from_shape(50_000, 96);
        CalibrationHeader::build(
            "synthetic-50k",
            b"fake index bytes",
            geometry,
            &report,
            &cfg,
        )
    }

    #[test]
    fn header_hash_is_deterministic_and_tamper_evident() {
        let h = sample_header();
        // Same header → same hash.
        let h2 = h.clone().with_hash();
        assert_eq!(h.header_hash, h2.header_hash);
        assert_eq!(h.header_hash.len(), 64);
        // Any field edit breaks the hash (tamper evidence).
        let mut tampered = h.clone();
        tampered.recall_lb = 0.99999; // the classic silent upgrade
        tampered = tampered.with_hash();
        assert_ne!(h.header_hash, tampered.header_hash);
        let mut tampered2 = h.clone();
        tampered2.chosen.rerank += 1;
        tampered2 = tampered2.with_hash();
        assert_ne!(h.header_hash, tampered2.header_hash);
    }

    #[test]
    fn framed_roundtrip_and_magic_refusals() {
        let h = sample_header();
        let framed = h.to_framed();
        let parsed = CalibrationHeader::from_framed(&framed).expect("roundtrip");
        assert_eq!(parsed, h);
        // Bad magic refuses (named check).
        let mut bad = framed.clone();
        bad[0] = b'X';
        assert!(CalibrationHeader::from_framed(&bad)
            .unwrap_err()
            .contains("magic"));
        // Truncation refuses.
        assert!(CalibrationHeader::from_framed(&framed[..20]).is_err());
        assert!(CalibrationHeader::from_framed(&[]).is_err());
    }

    #[test]
    fn hmac_seals_and_binds_the_header_hash() {
        let h = sample_header();
        assert!(h.hmac.is_none(), "no key in the test env");
        let sealed = {
            std::env::set_var(HMAC_KEY_ENV, "test-key-0123456789");
            let s = h.clone().with_hash().with_hmac_from_env();
            std::env::remove_var(HMAC_KEY_ENV);
            s
        };
        let mac = sealed.hmac.clone().expect("sealed with the env key set");
        assert_eq!(mac.len(), 64);
        // The MAC matches when re-computed with the same key.
        assert_eq!(sealed.compute_hmac(b"test-key-0123456789"), mac);
        // A different key yields a different MAC (key binding).
        assert_ne!(sealed.compute_hmac(b"other-key"), mac);
        // Editing the header changes header_hash → the old MAC no longer binds.
        let mut tampered = sealed.clone();
        tampered.recall_lb = 0.9999;
        tampered = tampered.with_hash();
        assert_ne!(tampered.compute_hmac(b"test-key-0123456789"), mac);
    }
}
