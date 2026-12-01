//! GPU acceleration layer (Proxicord Universal Compute Runtime — real
//! acceleration campaign).
//!
//! ```text
//! runtime::gpu
//!   ├─ opencl        real OpenCL FFI: loader, device enumeration, context/
//!   │                queue, JIT PQ-scan kernel, real execution + timing
//!   └─ opencl_backend  ComputeBackend implementation: end-to-end GPU search
//! ```
//!
//! The algorithm layer (IVF/PQ/OPQ/predictive/rerank) stays in `engines/`;
//! this module owns *where and how* the scan executes. CUDA / Level Zero /
//! ROCm kernels are intentionally not shipped: no NVIDIA GPU or ROCm device
//! exists on the reference machine and no CUDA/ROCm toolchain is installed,
//! so unverifiable code would violate the project's "no fake acceleration"
//! rule. The runtime interface they would implement (`ComputeBackend` +
//! `accelerated_search`) is complete and tested; a future backend is one
//! implementation of that trait.

pub mod opencl;
pub mod opencl_backend;
