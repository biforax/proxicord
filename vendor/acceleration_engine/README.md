# rho-acceleration-engine (vendored, CPU core)

The CPU-native SIMD kernel core proxicord's certified compute path runs on:

- `native::Isacaps` — ISA detection (SSE2 → AVX-512 VNNI, core/cache topology)
- `native::dispatch` — zero-overhead kernel dispatch (function pointer resolved once)
- `native::distance` — L2 / dot / cosine (AVX2/FMA/AVX-512, f32 + f64)
- `native::topk` — SIMD partial-sort top-k
- `native::quantized` — INT8/INT4 dequantize + fused distance
- `native::memory` — aligned copy, transpose, zero

The GPU/NPU orchestration half this crate once carried (CUDA/ROCm probes,
D3D12/DirectML/OpenVINO backends, driver/discovery/orchestrator subsystems,
~15k lines) was removed 2026-11-29: it was compiled in but unreachable —
proxicord never called it, the certified boards are 100% CPU SIMD, and the
export dylibs carry no driver dependencies.

Verbatim-copy note: only the internal `path =` edges were rewritten when
vendored; this crate keeps its original module paths so proxicord's imports
(`rho_acceleration_engine::native::...`) are unchanged.
