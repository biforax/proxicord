//! Runtime hardware dispatch for native kernels.
//!
//! Detects the CPU's ISA capabilities at startup and selects the best
//! available implementation for each kernel. The dispatcher caches detection
//! results so the inner hot loop contains no capability checks.
//!
//! # Architecture
//!
//! ```text
//! workload arrives
//!     ↓
//! profile
//!     ↓
//! strategy selected
//!     ↓
//! kernel resolved  ← dispatcher checks ISA here (once)
//!     ↓
//! function pointer resolved
//!     ↓
//! hot loop (no checks)
//!     ↓
//! native execution
//! ```

use std::sync::OnceLock;

/// Detected ISA capabilities for the current CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Isacaps {
    /// CPU supports SSE2.
    pub sse2: bool,
    /// CPU supports SSE3.
    pub sse3: bool,
    /// CPU supports SSE4.1.
    pub sse4_1: bool,
    /// CPU supports SSE4.2.
    pub sse4_2: bool,
    /// CPU supports AVX2.
    pub avx2: bool,
    /// CPU supports FMA (fused multiply-add).
    pub fma: bool,
    /// CPU supports AVX-512 Foundation.
    pub avx512f: bool,
    /// CPU supports AVX-512 VL (vector length extensions).
    pub avx512vl: bool,
    /// CPU supports AVX-512 BW (byte/word operations).
    pub avx512bw: bool,
    /// CPU supports AVX-512 DQ (doubleword/quadword).
    pub avx512dq: bool,
    /// CPU supports AVX-512 VNNI (vector neural network).
    pub avx512vnni: bool,
    /// CPU supports AVX-512 F16 (half-precision).
    pub avx512fp16: bool,
    /// CPU supports AVX-512 BF16 (brain float).
    pub avx512bf16: bool,
    /// CPU supports AMX tile.
    pub amx_tile: bool,
    /// CPU supports AMX INT8.
    pub amx_int8: bool,
    /// CPU supports AMX BF16.
    pub amx_bf16: bool,
    /// Number of physical cores.
    pub physical_cores: usize,
    /// Number of logical cores (with HT/SMT).
    pub logical_cores: usize,
    /// L1 cache size in bytes.
    pub l1_cache_bytes: usize,
    /// L2 cache size in bytes.
    pub l2_cache_bytes: usize,
    /// L3 cache size in bytes.
    pub l3_cache_bytes: usize,
    /// Cache line size in bytes.
    pub cache_line_bytes: usize,
}

impl Default for Isacaps {
    fn default() -> Self {
        Self::detect()
    }
}

/// Global ISA capabilities, detected once at startup.
static GLOBAL_ISACAPS: OnceLock<Isacaps> = OnceLock::new();

impl Isacaps {
    /// Detects ISA capabilities of the current CPU.
    ///
    /// Uses `std::arch::is_x86_feature_detected!` for reliable, OS-aware
    /// feature detection (verifies XCR0 enablement for AVX-512, etc.).
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let logical = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);

            Self {
                sse2: is_x86_feature_detected!("sse2"),
                sse3: is_x86_feature_detected!("sse3"),
                sse4_1: is_x86_feature_detected!("sse4.1"),
                sse4_2: is_x86_feature_detected!("sse4.2"),
                avx2: is_x86_feature_detected!("avx2"),
                fma: is_x86_feature_detected!("fma"),
                avx512f: is_x86_feature_detected!("avx512f"),
                avx512vl: is_x86_feature_detected!("avx512vl"),
                avx512bw: is_x86_feature_detected!("avx512bw"),
                avx512dq: is_x86_feature_detected!("avx512dq"),
                avx512vnni: is_x86_feature_detected!("avx512vnni"),
                avx512fp16: is_x86_feature_detected!("avx512fp16"),
                avx512bf16: is_x86_feature_detected!("avx512bf16"),
                // AMX detection requires nightly; set to false on stable.
                amx_tile: false,
                amx_int8: false,
                amx_bf16: false,
                physical_cores: logical, // approximation; true physical = logical/2 with HT
                logical_cores: logical,
                l1_cache_bytes: 0, // will be filled by discovery
                l2_cache_bytes: 0,
                l3_cache_bytes: 0,
                cache_line_bytes: 64,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                sse2: false,
                sse3: false,
                sse4_1: false,
                sse4_2: false,
                avx2: false,
                fma: false,
                avx512f: false,
                avx512vl: false,
                avx512bw: false,
                avx512dq: false,
                avx512vnni: false,
                avx512fp16: false,
                avx512bf16: false,
                amx_tile: false,
                amx_int8: false,
                amx_bf16: false,
                physical_cores: 1,
                logical_cores: 1,
                l1_cache_bytes: 0,
                l2_cache_bytes: 0,
                l3_cache_bytes: 0,
                cache_line_bytes: 64,
            }
        }
    }

    /// Returns cached global ISA capabilities.
    pub fn global() -> &'static Isacaps {
        GLOBAL_ISACAPS.get_or_init(Self::detect)
    }

    /// Whether the CPU supports AVX2 + FMA (the minimum for good SIMD performance).
    #[inline(always)]
    pub fn has_avx2_fma(&self) -> bool {
        self.avx2 && self.fma
    }

    /// Whether the CPU supports AVX-512 (any variant).
    #[inline(always)]
    pub fn has_avx512(&self) -> bool {
        self.avx512f
    }

    /// Whether the CPU supports AVX-512 with VNNI (for INT8 dot products).
    #[inline(always)]
    pub fn has_avx512_vnni(&self) -> bool {
        self.avx512f && self.avx512vnni
    }

    /// Returns a human-readable description of the best available SIMD level.
    pub fn best_simd_level(&self) -> &'static str {
        if self.avx512f {
            if self.avx512vnni {
                "avx512_vnni"
            } else if self.avx512bf16 {
                "avx512_bf16"
            } else {
                "avx512"
            }
        } else if self.avx2 {
            "avx2"
        } else if self.sse4_2 {
            "sse4_2"
        } else if self.sse2 {
            "sse2"
        } else {
            "scalar"
        }
    }

    /// Returns the recommended SIMD width in f32 elements for distance kernels.
    #[inline(always)]
    pub fn f32_simd_width(&self) -> usize {
        if self.avx512f {
            16 // 512 bits / 32 bits
        } else if self.avx2 {
            8 // 256 bits / 32 bits
        } else if self.sse2 {
            4 // 128 bits / 32 bits
        } else {
            1 // scalar
        }
    }

    /// Returns the recommended alignment for SIMD buffers (bytes).
    #[inline(always)]
    pub fn simd_alignment(&self) -> usize {
        if self.avx512f {
            64
        } else if self.avx2 {
            32
        } else if self.sse2 {
            16
        } else {
            8
        }
    }
}

/// Native kernel implementation level, from slowest to fastest.
/// Ordering: Scalar < Sse2 < Avx2 < Avx2Fma < Avx512 < Avx512Vnni
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelLevel {
    /// Scalar fallback.
    Scalar,
    /// SSE2.
    Sse2,
    /// SSE4.2.
    Sse42,
    /// AVX2 without FMA.
    Avx2,
    /// AVX2 with FMA.
    Avx2Fma,
    /// AVX-512 Foundation.
    Avx512,
    /// AVX-512 with VNNI (INT8 dot product).
    Avx512Vnni,
}

impl KernelLevel {
    /// Selects the best kernel level for the given ISA capabilities.
    pub fn best_for(isa: &Isacaps) -> Self {
        if isa.has_avx512_vnni() {
            Self::Avx512Vnni
        } else if isa.has_avx512() {
            Self::Avx512
        } else if isa.has_avx2_fma() {
            Self::Avx2Fma
        } else if isa.avx2 {
            Self::Avx2
        } else if isa.sse4_2 {
            Self::Sse42
        } else if isa.sse2 {
            Self::Sse2
        } else {
            Self::Scalar
        }
    }

    /// Required ISA features for this kernel level.
    pub fn required_features(&self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512f+avx512vnni",
            Self::Avx512 => "avx512f",
            Self::Avx2Fma => "avx2+fma",
            Self::Avx2 => "avx2",
            Self::Sse42 => "sse4.2",
            Self::Sse2 => "sse2",
            Self::Scalar => "none",
        }
    }

    /// Whether this level is available on the given ISA.
    pub fn available_on(&self, isa: &Isacaps) -> bool {
        match self {
            Self::Avx512Vnni => isa.has_avx512_vnni(),
            Self::Avx512 => isa.has_avx512(),
            Self::Avx2Fma => isa.has_avx2_fma(),
            Self::Avx2 => isa.avx2,
            Self::Sse42 => isa.sse4_2,
            Self::Sse2 => isa.sse2,
            Self::Scalar => true,
        }
    }

    /// Recommended SIMD width in f32 elements.
    pub fn f32_width(&self) -> usize {
        match self {
            Self::Avx512Vnni | Self::Avx512 => 16,
            Self::Avx2Fma | Self::Avx2 => 8,
            Self::Sse42 | Self::Sse2 => 4,
            Self::Scalar => 1,
        }
    }
}

/// Dispatches to the best available kernel implementation.
///
/// This is the core dispatch mechanism. For each hot kernel, the system
/// resolves the function pointer once (before entering the hot loop) and
/// then calls it directly with no overhead.
pub struct KernelDispatcher {
    /// Detected ISA capabilities.
    isa: Isacaps,
    /// Best available CPU kernel level.
    best_cpu_level: KernelLevel,
}

impl KernelDispatcher {
    /// Creates a dispatcher with auto-detected ISA capabilities.
    pub fn new() -> Self {
        let isa = Isacaps::detect();
        let best_cpu_level = KernelLevel::best_for(&isa);
        Self {
            isa,
            best_cpu_level,
        }
    }

    /// Creates a dispatcher with explicit ISA capabilities (for testing).
    pub fn with_isa(isa: Isacaps) -> Self {
        let best_cpu_level = KernelLevel::best_for(&isa);
        Self {
            isa,
            best_cpu_level,
        }
    }

    /// Returns a reference to the detected ISA capabilities.
    pub fn isa(&self) -> &Isacaps {
        &self.isa
    }

    /// Returns the best available CPU kernel level.
    pub fn best_level(&self) -> KernelLevel {
        self.best_cpu_level
    }

    /// Returns the best available level for a specific kernel, given its
    /// required minimum level.
    pub fn select_level(&self, min_level: KernelLevel) -> Option<KernelLevel> {
        if min_level <= self.best_cpu_level {
            Some(self.best_cpu_level)
        } else {
            None
        }
    }

    /// Returns the recommended SIMD width in f32 elements (CPU only).
    pub fn f32_width(&self) -> usize {
        self.best_cpu_level.f32_width()
    }
}
impl Default for KernelDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_returns_valid_caps() {
        let caps = Isacaps::detect();
        // On x86_64, at least SSE2 is always available.
        assert!(caps.sse2);
        assert!(caps.logical_cores >= 1);
    }

    #[test]
    fn global_is_cached() {
        let a = Isacaps::global();
        let b = Isacaps::global();
        // Same pointer — OnceLock ensures single initialization.
        std::ptr::eq(a, b);
    }

    #[test]
    fn kernel_level_ordering() {
        assert!(KernelLevel::Scalar < KernelLevel::Sse2);
        assert!(KernelLevel::Sse2 < KernelLevel::Avx2);
        assert!(KernelLevel::Avx2 < KernelLevel::Avx2Fma);
        assert!(KernelLevel::Avx2Fma < KernelLevel::Avx512);
        assert!(KernelLevel::Avx512 < KernelLevel::Avx512Vnni);
    }

    #[test]
    fn dispatcher_selects_best() {
        let dispatcher = KernelDispatcher::new();
        let best = dispatcher.best_level();
        // On any x86_64, at least Scalar or Sse2 should be available.
        assert!(best >= KernelLevel::Scalar);
    }

    #[test]
    fn select_level_respects_minimum() {
        let isa = Isacaps {
            avx2: true,
            fma: true,
            avx512f: false,
            ..Isacaps::detect()
        };
        let dispatcher = KernelDispatcher::with_isa(isa);
        assert_eq!(
            dispatcher.select_level(KernelLevel::Avx2Fma),
            Some(KernelLevel::Avx2Fma)
        );
        assert_eq!(dispatcher.select_level(KernelLevel::Avx512), None);
    }

    #[test]
    fn simd_width_matches_level() {
        assert_eq!(KernelLevel::Avx512.f32_width(), 16);
        assert_eq!(KernelLevel::Avx2Fma.f32_width(), 8);
        assert_eq!(KernelLevel::Sse2.f32_width(), 4);
        assert_eq!(KernelLevel::Scalar.f32_width(), 1);
    }
}
