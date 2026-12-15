//! Canonical memory-unit conversion helpers.
//!
//! The benchmark artifacts historically carry legacy fields such as
//! `rss_peak_mb` and `rss_final_mb` whose values are binary MiB
//! (bytes / 1,048,576), not decimal MB. New artifacts add explicit
//! `*_mib` and `*_bytes` fields and keep the legacy keys unchanged so
//! existing consumers do not break. Every conversion lives here so the
//! writer and the tests use the same arithmetic.

/// Bytes in one binary mebibyte (MiB).
pub const BYTES_PER_MIB: u64 = 1_048_576;

/// Decimal MB per binary MiB (`1,048,576 / 1,000,000`).
pub const MB_PER_MIB: f64 = 1.048576;

/// Convert a MiB reading (as reported by the RSS sampler) to bytes.
pub fn mib_to_bytes(mib: f64) -> u64 {
    if !mib.is_finite() || mib <= 0.0 {
        return 0;
    }
    (mib * BYTES_PER_MIB as f64).round() as u64
}

/// Convert bytes to binary MiB.
pub fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / BYTES_PER_MIB as f64
}

/// Convert binary MiB to decimal MB (for display as "MB" only).
pub fn mib_to_mb_decimal(mib: f64) -> f64 {
    mib * MB_PER_MIB
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mib_bytes_roundtrip() {
        assert_eq!(BYTES_PER_MIB, 1_048_576);
        assert_eq!(mib_to_bytes(1.0), 1_048_576);
        assert_eq!(mib_to_bytes(203.59), 213_479_588);
        assert!((bytes_to_mib(213_479_588) - 203.59).abs() < 1e-6);
        assert!((mib_to_mb_decimal(1.0) - 1.048576).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_are_zero_not_garbage() {
        assert_eq!(mib_to_bytes(f64::NAN), 0);
        assert_eq!(mib_to_bytes(f64::INFINITY), 0);
        assert_eq!(mib_to_bytes(-1.0), 0);
        assert_eq!(mib_to_bytes(0.0), 0);
    }
}
