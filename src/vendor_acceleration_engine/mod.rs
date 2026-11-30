//! rho Acceleration Engine — the CPU-native kernel core.
//!
//! Single authority for hardware detection (ISA capabilities), SIMD kernel
//! selection, and the certified hot-path kernels: distance (L2/dot/cosine),
//! top-k, quantized ops, and memory ops. Hand-tuned AVX2/FMA/AVX-512
//! implementations with zero-overhead dispatch (function pointers resolved
//! once, before the hot loop).
//!
//! The GPU/NPU orchestration half of this crate (CUDA/ROCm probes, D3D12,
//! DirectML, OpenVINO, driver/discovery/orchestrator subsystems) was removed:
//! proxicord's certified compute path is 100% CPU SIMD, and the accelerator
//! code was compiled in but unreachable (zero callers). The CPU kernel API
//! is unchanged — `native::Isacaps`, `native::distance::*`, `native::topk::*`,
//! `native::quantized::*`, `native::memory::*`.

// Safety principle: unsafe code is denied crate-wide and only allowed inside
// the audited native kernel module (std::arch intrinsics + OS feature
// detection), never in business logic.
#![deny(unsafe_code)]

pub mod native;
