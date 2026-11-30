/*
 * proxicord.h — minimal C ABI for the Proxicord vector-search engine.
 *
 * Seven functions: the legacy lane (open/search/close, whatever parses), the
 * verified lane (open_verified/search_verified/close_verified, the P3
 * provably-safe load path — 12 checks, refuses NULL on any failure), and the
 * embedded CLI entry (proxicord_cli_run — the whole proxicord command
 * surface, in-process, returning an exit code).
 * Everything else (build, benchmark, configuration) stays in the Rust API /
 * CLI / harness.
 *
 * Build outputs (cargo build --release):
 *   Windows: proxicord.dll + import library proxicord.lib
 *   Linux:   libproxicord.so
 *   macOS:   libproxicord.dylib
 * The exported distribution artifacts (scripts/build_exports.ps1, --release
 * --no-default-features) carry the same surface: product_x86_64.dll,
 * product_arm64.dll, product_x86_64.so, product_aarch64.so, product.dylib.
 *
 * Thread safety: one handle may be shared across threads — every search is a
 * read-only operation and the engine is stateless per query. Close a handle
 * at most once, with no search in flight.
 *
 * Error reporting: the ABI returns NULL / negative codes only. Build with the
 * Rust API for detailed diagnostics (the verified lane names its failing
 * check through proxicord::load::load_verified).
 */
#ifndef PROXICORD_H
#define PROXICORD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Load an index file (as written by `proxicord save`, the CLI `build`
 * command, or the benchmark harness).
 *
 * LEGACY lane: serves whatever parses, at the shipped default operating
 * point, with no calibration evidence checked. Embedders with a provably-
 * safe requirement use proxicord_open_verified.
 *
 * path  — UTF-8 file path of the index file.
 * return — opaque handle, or NULL on any failure (missing file, corrupt
 *          payload, unsupported format version, non-UTF-8 path).
 */
void *proxicord_open(const char *path);

/*
 * Run one query on the engine's shipped balanced operating point.
 *
 * handle     — pointer from proxicord_open (NULL -> -1).
 * query      — `dim` readable float32s.
 * dim        — must equal the index's dimension (mismatch -> -2).
 * k          — number of neighbors requested (<= 0 -> -4).
 * out_ids    — caller-owned buffer of at least `k` uint32_t row ids.
 * out_dists  — caller-owned buffer of at least `k` float32 squared-L2
 *              distances, ascending together with out_ids.
 * return     — the number of results written (>= 1 on success; exactly `k`
 *              when the index holds at least k vectors, n for a short
 *              index). Negative values are errors: -1 null argument, -2
 *              dimension mismatch, -3 search failed, -4 k <= 0.
 */
int proxicord_search(void *handle, const float *query, int dim, int k,
                     uint32_t *out_ids, float *out_dists);

/*
 * Free a handle. NULL is a no-op.
 */
void proxicord_close(void *handle);

/*
 * Open an index through the VERIFIED load path (the provably-safe lane):
 * the artifact's calibration sidecar is checked through 12 named checks —
 * sidecar framing/magic, schema, engine semver pin, canonical header hash,
 * optional HMAC seal, index-bytes hash, shape, built geometry, recorded
 * floor, Wilson sample gate, and an ON-THIS-MACHINE re-measure of the
 * certified operating point against exact ground truth (plus its latency
 * budget when one was set).
 *
 * path   — UTF-8 file path of the index file (its .calib sidecar must sit
 *          next to it).
 * return — opaque handle, or NULL on ANY refusal (missing sidecar, tampered
 *          header, wrong artifact, geometry drift, failed re-measure, …).
 *          The Rust API (proxicord::load::load_verified) names the check.
 */
void *proxicord_open_verified(const char *path);

/*
 * Run one query at the VERIFIED operating point (the calibrated point the
 * 12 checks re-proved at open). Same contract as proxicord_search.
 *
 * handle — pointer from proxicord_open_verified (NULL -> -1).
 */
int proxicord_search_verified(void *handle, const float *query, int dim, int k,
                              uint32_t *out_ids, float *out_dists);

/*
 * Free a verified handle. NULL is a no-op.
 */
void proxicord_close_verified(void *handle);

/*
 * Run the proxicord CLI inside the loaded library — the SAME frozen command
 * surface the `proxicord` executable exposes (help, --version, --stats,
 * --search, --search-vector, and --benchmark in default builds), in-process.
 *
 * argc   — number of argument strings (0 is valid: prints help).
 * argv   — pointer to argc entries, each a NUL-terminated UTF-8 string. The
 *          strings are the arguments EXACTLY as the executable receives them
 *          after the program name: {"--stats", "--json"} mirrors
 *          `proxicord --stats --json`. A host with a real C argv (argv[0] =
 *          program name) passes argc - 1, argv + 1. argv may be NULL when
 *          argc == 0. Entries are read-only and never freed or retained.
 * return — the CLI exit code:
 *            0   success
 *            1   usage / command error (in an exported --no-default-features
 *                library, --benchmark refuses with this code and the named
 *                error "the benchmark pipeline is not included in this
 *                library build" on stderr)
 *            130 cancelled (Ctrl+C)
 *            101 an internal panic was contained at this boundary (never
 *                unwound into the host)
 *           -1   contract misuse of this entry: argc < 0, argv NULL with
 *                argc > 0, or a NULL entry inside argv
 *           -2   an argv entry is not valid UTF-8
 *
 * Behavior: identical observable behavior to running the binary (stdout /
 * stderr routing, --json error objects, cooperative Ctrl+C cancellation
 * installed for the call). Re-entrant and repeatable; leaves no process-
 * global state that blocks later proxicord_open/proxicord_search use.
 */
int proxicord_cli_run(int argc, const uint8_t *const *argv);

#ifdef __cplusplus
}
#endif

#endif /* PROXICORD_H */
