//! Minimal C ABI surface (multi-platform embed lane, P5).
//!
//! Seven functions, no dependencies beyond the crate itself:
//!
//! ```c
//! void *proxicord_open(const char *path);          // load an index file (legacy lane)
//! int   proxicord_search(void *handle,             // one concurrent-safe query
//!              const float *query, int dim, int k,
//!              uint32_t *out_ids, float *out_dists);
//! void  proxicord_close(void *handle);             // free
//! void *proxicord_open_verified(const char *path); // 12-check verified load (P3)
//! int   proxicord_search_verified(void *handle, const float *query, int dim, int k,
//!                                 uint32_t *out_ids, float *out_dists);
//! void  proxicord_close_verified(void *handle);    // free
//! int   proxicord_cli_run(int argc,                // the whole CLI, in-process
//!              const uint8_t *const *argv);
//! ```
//!
//! Contract:
//! - `proxicord_open` returns NULL on any failure (missing file, corrupt
//!   payload, unsupported format version). The error detail is intentionally
//!   not carried across the ABI; build with the Rust API for diagnostics.
//!   LEGACY lane: it serves whatever parses, at the shipped default
//!   operating point, with NO calibration evidence checked. Embedders with a
//!   provably-safe requirement use `proxicord_open_verified`, which runs the
//!   full 12-check load path (hash chain, geometry pin, Wilson sample gate,
//!   on-this-machine re-measure) and refuses with NULL on any failure.
//! - `proxicord_search` writes the ranked results (ids + squared-L2
//!   distances, ascending by distance) into caller-owned buffers of at least
//!   `k` elements and returns the number of results written (>= 1 on
//!   success; k when the index holds at least k vectors, n for a short
//!   index). Negative returns are errors:
//!   -1 null argument, -2 query dim != index dim, -3 search failed, -4 k <= 0.
//!   A short result set (k > index n) writes n results and returns n.
//! - One handle is safe to share across threads: every search takes an
//!   immutable borrow and the engine is stateless per query.
//! - The search runs the shipped balanced operating point (the calibrated
//!   default of [`crate::engines::config::L2Config`]) through the same
//!   retrieval pipeline the certification harness measures.
//!
//! Build: `cargo build --release` produces `proxicord.dll` (+ import lib
//! `proxicord.lib`) on Windows, `libproxicord.so` on Linux, and
//! `libproxicord.dylib` on macOS. Header: `include/proxicord.h`.

use std::ffi::{c_char, CStr};

use crate::core::types::ExecutionPath;
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::RetrievalEngine;
use crate::engines::storage::StorageEngine;

/// Opaque handle: one loaded index plus the search stack it runs on.
pub struct ProxicordHandle {
    index: IvfIndex,
    engine: RetrievalEngine,
    budget: crate::core::types::PathBudget,
}

/// Load an index file written by the engine (`proxicord save`, the benchmark
/// harness, or the CLI `build` command). Returns NULL on failure.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string pointer, or NULL.
#[no_mangle]
pub unsafe extern "C" fn proxicord_open(path: *const c_char) -> *mut ProxicordHandle {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    // Phase 07: a panic must never unwind across the C ABI. The loader is
    // defensive, but this boundary is the last line of defence for a future
    // parser bug on a malformed file.
    let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // The header contract documents the path as UTF-8; a non-UTF-8 path
        // fails the open cleanly (NULL), never a panic.
        let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        let storage = StorageEngine::new(Default::default());
        match storage.load_index(&path) {
            Ok(index) => {
                let cfg = L2Config::default();
                let budget = cfg.path_budget(ExecutionPath::Balanced);
                let engine = RetrievalEngine::new(cfg.pipeline.clone());
                Box::into_raw(Box::new(ProxicordHandle {
                    index,
                    engine,
                    budget,
                }))
            }
            Err(_) => std::ptr::null_mut(),
        }
    }));
    opened.unwrap_or(std::ptr::null_mut())
}

/// One query through the shipped balanced operating point. Returns the
/// number of results written (>= 1 on success; negative = error, see module
/// docs). Results are ascending by squared-L2 distance; `out_ids` and
/// `out_dists` need `>= k` capacity.
///
/// # Safety
/// `query` must point at `dim` readable f32s; `out_ids`/`out_dists` at `k`
/// writable slots. `handle` must come from `proxicord_open` and not be closed
/// during the call (concurrent searches on one handle are fine).
#[no_mangle]
pub unsafe extern "C" fn proxicord_search(
    handle: *mut ProxicordHandle,
    query: *const f32,
    dim: i32,
    k: i32,
    out_ids: *mut u32,
    out_dists: *mut f32,
) -> i32 {
    if handle.is_null() || query.is_null() || out_ids.is_null() || out_dists.is_null() {
        return -1;
    }
    if k <= 0 {
        return -4;
    }
    // Phase 07: contain any engine panic at the ABI boundary (return -3).
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let k = k as usize;
        let handle = &*handle;
        let dim = dim.max(0) as usize;
        if dim != handle.index.dim {
            return -2;
        }
        let q = std::slice::from_raw_parts(query, dim);
        match handle
            .engine
            .search(&handle.index, q, k, &handle.budget, ExecutionPath::Balanced)
        {
            Ok((hits, _stats)) => {
                let m = hits.len().min(k);
                for (i, h) in hits.iter().take(m).enumerate() {
                    *out_ids.add(i) = h.0;
                    *out_dists.add(i) = h.1;
                }
                m as i32
            }
            Err(_) => -3,
        }
    }))
    .unwrap_or(-3)
}

/// Free a handle from `proxicord_open`. NULL is a no-op. A handle must be
/// closed at most once and no search may be in flight on it.
///
/// # Safety
/// `handle` must be a pointer returned by `proxicord_open`, not yet closed.
#[no_mangle]
pub unsafe extern "C" fn proxicord_close(handle: *mut ProxicordHandle) {
    if !handle.is_null() {
        // Phase 07: a destructor panic must not unwind into C.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

// ---------------------------------------------------------------------------
// The verified ABI (P3): the C-embedding lane of the provably-safe contract.
//
// `proxicord_open` above is the LEGACY lane: it loads any parseable artifact
// and serves it at the shipped default operating point — unverified. The
// entries below run the artifact through the full 12-check load path
// (src/load.rs: hashes, geometry, Wilson gate, on-this-machine re-measure)
// and REFUSE — NULL — the moment any check fails. A customer who opens an
// index through this ABI cannot be served by an artifact that has not
// re-proven its calibration on the loading machine.
// ---------------------------------------------------------------------------

/// Opaque VERIFIED handle: an index that passed the 12-check load path and
/// serves queries ONLY at the verified operating point (through the
/// type-state's sole query route).
pub struct ProxicordVerifiedHandle {
    verified: crate::index_state::Index<crate::index_state::Verified>,
}

/// Open an index through the verified load path. Returns NULL on ANY refusal
/// (missing sidecar, tampered header, wrong artifact, failed re-measure, …);
/// the Rust API (`proxicord::load::load_verified`) names the failing check.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string pointer, or NULL.
#[no_mangle]
pub unsafe extern "C" fn proxicord_open_verified(
    path: *const c_char,
) -> *mut ProxicordVerifiedHandle {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    // Phase 07: contain a verifier panic at the C boundary.
    let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        let pool_cap = crate::calibration::CalibrationSpec::default().pool_cap;
        match crate::load::load_verified(std::path::Path::new(path.as_ref()), 0.0, pool_cap) {
            Ok((verified, _header, _outcome)) => {
                Box::into_raw(Box::new(ProxicordVerifiedHandle { verified }))
            }
            Err(_) => std::ptr::null_mut(),
        }
    }));
    opened.unwrap_or(std::ptr::null_mut())
}

/// One query through the VERIFIED operating point. Contract mirrors
/// `proxicord_search` (same codes, same result layout); the pipeline runs at
/// the frozen calibrated point the 12 checks re-proved at open.
///
/// # Safety
/// `query` must point at `dim` readable f32s; `out_ids`/`out_dists` at `k`
/// writable slots. `handle` must come from `proxicord_open_verified`, not
/// yet closed (concurrent searches on one handle are fine).
#[no_mangle]
pub unsafe extern "C" fn proxicord_search_verified(
    handle: *mut ProxicordVerifiedHandle,
    query: *const f32,
    dim: i32,
    k: i32,
    out_ids: *mut u32,
    out_dists: *mut f32,
) -> i32 {
    if handle.is_null() || query.is_null() || out_ids.is_null() || out_dists.is_null() {
        return -1;
    }
    if k <= 0 {
        return -4;
    }
    // Phase 07: contain any verified-query panic at the ABI boundary.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let k = k as usize;
        let handle = &*handle;
        let dim = dim.max(0) as usize;
        if dim != handle.verified.dim() {
            return -2;
        }
        let q = std::slice::from_raw_parts(query, dim);
        match handle.verified.query(q, k) {
            Ok(answer) => {
                // QueryAnswer: ranked (id, squared-L2 distance) pairs, ascending.
                let m = answer.len().min(k);
                for (i, &(id, d)) in answer.iter().enumerate().take(m) {
                    *out_ids.add(i) = id;
                    *out_dists.add(i) = d;
                }
                m as i32
            }
            Err(_) => -3,
        }
    }))
    .unwrap_or(-3)
}

/// Free a handle from `proxicord_open_verified`. NULL is a no-op.
///
/// # Safety
/// `handle` must be a pointer returned by `proxicord_open_verified`, not
/// yet closed, with no search in flight.
#[no_mangle]
pub unsafe extern "C" fn proxicord_close_verified(handle: *mut ProxicordVerifiedHandle) {
    if !handle.is_null() {
        // Phase 07: a destructor panic must not unwind into C.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

// ---------------------------------------------------------------------------
// The embedded CLI (the distribution artifact's command surface).
//
// The export libraries (scripts/build_exports.ps1) are "engine + its CLI as
// shared libraries": proxicord_cli_run runs the SAME frozen CLI surface the
// `proxicord` binary exposes (src/cli), in-process, and returns the exit
// code instead of terminating the host process.
// ---------------------------------------------------------------------------

/// CLI exit codes, as returned by [`proxicord_cli_run`]. The positive values
/// are exactly the codes the `proxicord` executable exits with (0 success,
/// 1 usage/command error, 130 cancelled — see the function doc); this module
/// names the codes the FFI entry itself produces.
mod cli_exit {
    /// A panic crossed the CLI path; it was caught at the ABI boundary so
    /// the host survives (Rust's own process code for a panic is 101).
    pub const PANIC_CONTAINED: i32 = 101;
    /// Contract misuse: negative argc, or NULL argv with argc > 0, or a NULL
    /// entry inside argv.
    #[allow(dead_code)]
    pub const BAD_CALL: i32 = -1;
    /// An argv entry is not valid UTF-8 (the CLI contract is UTF-8 args).
    #[allow(dead_code)]
    pub const BAD_UTF8: i32 = -2;
}

/// Run the proxicord CLI inside the loaded library.
///
/// Contract (documented in include/proxicord.h and the exports setup guide):
/// - `argc` — number of argument strings; `0` is valid (prints help).
/// - `argv` — pointer to `argc` entries, each a NUL-terminated UTF-8 string.
///   The strings are the command-line arguments EXACTLY as the `proxicord`
///   executable receives them after the executable name: e.g. `{"--stats",
///   "--json"}` mirrors `proxicord --stats --json`. A host that has a real
///   C `argv` (with argv[0] = program name) passes `argc - 1, argv + 1`.
///   `argv` may be NULL when `argc == 0`.
/// - Returns: 0 success; 1 usage/command error (including the export
///   builds' named `--benchmark` refusal); 130 cancelled (Ctrl+C);
///   101 an internal panic was contained at this boundary; -1 / -2 contract
///   misuse of THIS entry (see [`cli_exit`]).
///
/// Behavior notes:
/// - Identical observable behavior to running the binary: help/version/
///   stats/search output goes to stdout, errors to stderr (or the --json
///   error object), cooperative Ctrl+C cancellation installed for the call.
/// - Re-entrant and repeatable: no process-global state is left behind that
///   prevents a later `proxicord_open`/`proxicord_search` on the same handle
///   set (the CLI itself drives those same code paths).
/// - Panics are caught at the ABI boundary (never unwound into C) and
///   mapped to 101; the panic message goes to the host's stderr hook.
///
/// # Safety
/// `argv` must point at `argc` readable entries, each a valid NUL-terminated
/// UTF-8 C string, and every entry must stay valid for the duration of the
/// call. The strings are read-only; they are never freed or retained.
#[no_mangle]
pub unsafe extern "C" fn proxicord_cli_run(argc: i32, argv: *const *const u8) -> i32 {
    if argc < 0 || (argc > 0 && argv.is_null()) {
        return cli_exit::BAD_CALL;
    }
    let mut args: Vec<String> = Vec::with_capacity(argc as usize);
    for i in 0..argc as usize {
        let entry = unsafe { *argv.add(i) };
        if entry.is_null() {
            return cli_exit::BAD_CALL;
        }
        // u8 (not c_char) in the signature keeps ONE contract across all
        // export targets: c_char is signed on x86_64-pc-windows-msvc but
        // unsigned on aarch64-pc-windows-msvc, and `*const u8` is stable to
        // declare from every host language. The bytes are read as-is.
        let bytes = unsafe { CStr::from_ptr(entry.cast::<c_char>()) };
        match bytes.to_str() {
            Ok(s) => args.push(s.to_string()),
            Err(_) => return cli_exit::BAD_UTF8,
        }
    }
    // Never unwind across the C boundary: contain even a bug as exit code
    // 101 (AssertUnwindSafe: the CLI owns no cross-catch invariants).
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::cli::run_captured(args)
    }))
    .unwrap_or(cli_exit::PANIC_CONTAINED)
}
