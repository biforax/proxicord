# Proxicord — Architecture

**Proxicord** is a CPU-first semantic retrieval engine designed for high recall, low latency, and memory-efficient vector search. It is the semantic retrieval layer of the **Biforax ecosystem**: it locates relevant memories, concepts, documents, and contextual information from large vector collections. Identity continuity, timeline reconstruction, memory organization, and structural reasoning are handled by **Nemotryx** (the sibling structural-memory layer — external to this crate).

*Status: **production-oriented, actively developed.** Benchmark methodology and certified results are in `docs/BENCHMARKS.md`; every number in this document comes from a real run.*

---

## Architectural Objectives

1. **High Recall** — retrieval quality under compressed indexing at scale.
2. **Low Latency** — sub-millisecond retrieval for interactive AI systems.
3. **Hardware Efficiency** — commodity CPUs; AVX2 baseline, AVX-512 dispatched at runtime; no accelerators required.
4. **Memory Efficiency** — compressed representations, compact indexing, disclosed memory walls.
5. **Production Reliability** — stable behavior under adversarial and unstable query conditions; every failure mode measured and disclosed.

## The Governing Law (measured)

**Silicon speed = recall budget; data geometry = the frontier.**
Clustered vision data (DEEP1M, SIFT1M, DEEP1B-family) fits IVF-PQ8 near-perfectly (recall@100 0.983-0.995). Angular embedding data (glove-class) hits a measured structural ceiling (0.9670) — the engine detects the regime and reports the honest ceiling instead of hiding it.

---

## Retrieval Pipeline

```text
Query
  | Predictive Fast-Path Guard      (difficulty estimate, calibrated probe bands)
  | Vector Routing                  (hierarchical 2-level IVF routing, centroid navigation)
  | IVF-PQ Search                   (ADC scan over probed lists; SIMD consume kernels)
  | Compressed Candidate Generation (bounded superset buffer, per-list budgeting)
  | Candidate Cascades              (OPTIONAL staged refinement, L2_CASCADE=1 — measured, OFF by default)
  | Difficulty Analysis             (escalation signals: list-spread, centroid margin)
  | Optional Safety Fallback        (escalation to wider probe/rerank budgets)
  | Exact Reranking                 (F16 exact over the candidate pool, rescore-v2 prefetch)
  | Top-K Selection
  | Metrics + Reporting             (work accounting, machine identity, phase traces)
      ^ consults the reliability triad:
        Lane Guard (execution protection — every lane decision)
        Runtime Policies (governance — every lane decision)
        Oracle Gap Diagnostics (recall-loss attribution — OFFLINE oracle
        analysis over run artifacts + ground truth; never a search-path
        consumer, never a decision input)
```

Candidate generation is deliberately separated from final ranking: compressed scoring buys throughput, exact reranking restores precision. The cascade stage sits between the two — see its measured verdict below.

---

## Core Components

| Component | Implementation | Notes |
|---|---|---|
| Predictive Fast-Path Guard | `engines/routing.rs` | difficulty from centroid-distance margins; calibrated bands (`PREDICTIVE_BANDS`); ~57 us |
| Vector Routing / Centroid Routing | `engines/routing.rs` (`probe_order`), `engines/index.rs` (`coarse_distances`, `hier_probe_order`) | one shared selection pass feeds routing + retrieval |
| Hierarchical IVF Routing | `engines/config.rs` (`hierarchical`), `engines/execution.rs` | two-level centroid navigation; measured opt-in (`L2_ROUTING_HIER`) |
| IVF-PQ Search | `engines/index.rs`, `engines/retrieval.rs`, `engines/quantization.rs` | OPQ-rotated PQ8, ADC over probed lists |
| OPQ rotation | `engines/opq.rs` | parametric eigen-allocation; ON by default |
| Residual Search | `engines/quantization.rs`, `pipeline/stages.rs` | residual PQ lane (`L2_RESIDUAL`) + f64 codebook refine stage; the calibrated DEFAULT lane for glove-1m |
| Multi-stage Retrieval | `pipeline/stages.rs`, `pipeline/orchestrator.rs` | concrete stage ladder: binary filter -> PQ refine -> [cascade] -> exact rerank, early exit |
| List Spilling | `L2_SPILL` (calibrated default per dataset) | build-time top-2 centroid assignment — falsified the recorded SIFT1M recall@1 wall; now the calibrated DEFAULT build for sift1m (per-dataset calibrated defaults below), `L2_SPILL=1` restores top-1 |
| Per-Dataset Calibrated Defaults | `engines/benchmark.rs` (`calibrated_defaults`, `apply_calibrated_defaults`, `calibrated_index_candidates`) | the certified 8/9 boards ARE the engine's default configuration, per dataset — see the section below |
| Candidate Cascades | `pipeline/cascade.rs` | staged candidate refinement (`CascadeStage` pattern); env-gated (`L2_CASCADE`), measured — see verdict |
| Exact Reranking | `pipeline/stages.rs` (`ExactRerankStage`), `engines/index.rs` | F16 exact, rescore-v2 prefetch, dedup-aware |
| Safety Fallback | `engines/execution.rs`, `engines/retrieval.rs` (M4.5 escalation) | wider probe/rerank budgets on low confidence; incremental marginal-gain escalation |
| Lane Guard | `pipeline/lane_guard.rs` | one guard API over all risk signals; consulted by the execution path |
| Runtime Policies | `pipeline/policies.rs` | governance snapshot + the three retrieval modes |
| Oracle Gap Diagnostics | `pipeline/gap_diagnostics.rs`, `engines/validation.rs` | recall-loss location breakdown + per-query gap attribution (offline oracle analysis — not a search-path consumer) |
| Kernel stack | `engines/retrieval.rs`, `engines/index.rs`, `utils/simd.rs` | consume SIMD, rescore v2, bounded buffer, AVX-512 dispatch — default ON, bit-identical |

## The Reliability Triad

The audited reliability contract is three named components wrapping the signals that always existed in the execution path:

### Lane Guard — execution protection (`pipeline/lane_guard.rs`)
One guard API the execution path consults for every lane decision:
`classify` (invalid dimension / unsafe query) -> `analyze_order` (difficulty + risk from the shared probe order) -> `decide_pre_scan` (path decision matrix + breaker enforcement + degenerate-tie fail-open) -> `decide_post_scan` (escalation: list-spread, marginal-gain margin, fast guardrail) -> `record_outcome` (circuit breaker).
A REFACTOR, not new logic: every decision delegates to the existing `RoutingEngine` machinery with identical thresholds and check order, pinned by parity tests over randomized inputs (`lane_guard::tests::pre_scan_matches_the_inline_decision_matrix`, `post_scan_matches_the_inline_escalation_signals`) and by the pre-existing execution tests. The batch lane keeps its historical semantics through dedicated variants (`decide_pre_scan_batch`, `decide_post_scan_batch`).

### Runtime Policies — retrieval governance (`pipeline/policies.rs`)
The one governance point that resolves the scattered config/env knobs into a named, serializable snapshot (`RuntimePolicies::resolve`): probe policy, rerank policy, escalation policy, budget policy (including the resolved `L2_QUERY_TIME_CAP_US`), diagnostics policy, cascade policy — quoted verbatim in run artifacts via `describe()`. It also defines the **retrieval modes** (below). Modes are floor-raising presets applied engine-wide (`ProxicordEngine::new` applies the process mode to every engine's config); `Production` touches nothing, so the default behavior is byte-identical. Mode validation happens at process start (CLI dispatch / profiler config resolution — an unknown `L2_MODE` aborts BEFORE any index build or load, never at the first search); library consumers resolve leniently at engine construction (warning + Production, documented judgment). First-setter-wins mode claiming is a compare-exchange retry loop in BOTH directions (a lazy env resolve adopts a racing `init_mode` claim; it can never overwrite one — 400/400 adversarial re-runs, both directions, zero violations).

### Oracle Gap Diagnostics — recall-loss attribution (`pipeline/gap_diagnostics.rs`)
The formalized oracle machinery (the gate harness's brute-force oracle + `ValidationEngine::oracle_gap_report`) under one API, extended with the audited breakdown: every missed true neighbor is attributed to a pipeline location —
`Routing` (list never probed) / `Scan` (dropped by the bounded-heap PQ cut) / `Cascade` (dropped by a cascade keep-cut) / `PreSelect` (in the pool but dropped by the exact stage's PQ pre-select — never exact-scored) / `Rerank` (exact-scored yet missed — expected ~0; nonzero = tie/dedup artifact) / `Unknown` (inputs unavailable). Per-query attribution comes from the ordinary artifacts (`SearchStats` + hits + the re-derived probe order); the search path only gained additive accounting fields (`pool_cut_pq_dist`, `cascade_kept`, `cascade_cut_dist`, `cascade_ran`, `exact_scored`) — stat writes, never decision inputs.

**Scope (honest contract):** the gap analysis is the OFFLINE measurement arm of the triad — it consumes run artifacts plus ground truth (an oracle input the search path does not have) through the validation/oracle paths and the library API. It is not consulted on any lane decision and never feeds back into search behavior. Two lanes carry documented caveats for `Routing`/`Scan` attribution: hierarchical routing (`L2_ROUTING_HIER=1`, the derived probe order is flat) and legacy artifacts without `exact_scored`/`cascade_ran` — the caveat table in `pipeline/gap_diagnostics.rs` is the authority.

---

## Retrieval Modes

Named mode presets over Runtime Policies (`L2_MODE=...` / CLI; default Production):

| Mode | Semantics | Budgets |
|---|---|---|
| **Production** | latency/throughput/recall@10 focus; the certified operating points | unchanged config — bit-identical default |
| **High-Recall Validation** | larger budgets, deeper validation | floor-raised to the measured np256+/rr4000-class points (search-profile `recall`/`recall_max` rows); the global exact-rerank cap rises with the budgets |
| **Diagnostic** | oracle analysis, candidate tracing, explainability | Production budgets (gap diagnostics must measure the production lane); phase trace + gap attribution ON |

**Application is engine-wide:** the process mode is applied to the engine config at construction (`ProxicordEngine::new` — every CLI/engine driver path builds through it), so an engine built under `L2_MODE=high_recall` runs with the floor-raised budgets live (balanced 256/4000 verified), not just the profiler's snapshot. The mode is the preset BASE; explicit per-knob env overrides still win, and the hardware auto-tune runs on top of the preset. Validation timing: an unknown `L2_MODE` is rejected at process start (CLI dispatch / profiler config) — before index I/O; a library consumer whose host set a bad env var logs a warning and continues with Production (engine construction is lenient by documented judgment).

---

## Per-Dataset Calibrated Defaults — the certified boards ARE the default (2026-11-11)

The certified per-dataset operating points are the **engine's default configuration, per dataset**. The single source of truth is `benchmark::calibrated_defaults(name)` (`src/engines/benchmark.rs`) — the benchmark pipeline's plans derive from it, pinned by a bijection test, so the surfaces cannot drift.

| Dataset | nprobe | rerank | subdim | spill | residual | Certified board |
|---|---|---|---|---|---|---|
| deep1m | 192 | 4000 | 8 | 1 | false | 8/9 — 0.997 / 0.9957 / 0.99173 (re-anchored 2026-11-14), ~11.4k QPS quiet-window |
| sift1m | 96 | 2000 | 8 | **2** | false | 8/9 — 0.99 / 0.9983 / 0.99213; historical snapshot ~12.6–13.6k QPS; current 5-rep median 10,010 QPS (2026-12-14) |
| dbpedia-openai (DBpedia-114k, 114,386 base) | 256 | 4000 | 24 | 1 | false | recall triple reached (1536-d physics walls disclosed) |
| gist1m | 192 | 3000 | 16 | 1 | false | recall triple reached (960-d physics walls disclosed) |
| glove-norm | 128 | 2000 | 8 | 1 | false | measured calibrated point |
| deep1b | 128 | 2000 | 8 | 1 | false | measured calibrated point |
| glove-1m | 128 | 2000 | 8 | 1 | **true** | residual lane |

**Resolution ladder** (each layer wins over the one below it):

1. Global engine defaults (`L2Config::default()` — 144/1200-class, dataset-blind fallback of last resort).
2. **Auto-scaled default (unknown datasets)** — `benchmark::auto_scale_params(n, d, ram)`, a pure function: m = largest divisor of D ≤ min(64, D/8) (MAX_M-safe for every dimensionality), nlist = clamp(round(2·√N), 1, 65536), nprobe = max(1, nlist/16), rerank = clamp(N/250, 200, 8000), f16_prewarm = true. `benchmark::resolve_operating_point` performs the calibrated→auto tier selection; an unreadable base fvecs is the only way to fall through to (1).
3. **Dataset-calibrated default** — applied wherever the dataset is known and no explicit override exists (`apply_calibrated_defaults` in the harness's `effective_config` + index resolution; the CLI bench board). The certified boards keep their measured points verbatim — the auto-scaler never touches a known dataset.
4. Named presets — `L2_MODE` (floor-raising), `L2_SEARCH_PROFILE`.
5. Per-knob env / CLI — `L2_BALANCED_NPROBE`, `L2_BALANCED_RERANK`, `L2_NLIST`, `L2_SUBDIM`, `L2_SPILL`, `L2_RESIDUAL`, `--np/--rr`.

An unknown dataset name gets no calibrated point (`calibrated_defaults` returns `None`) and resolves to the auto-scaled tier instead of the global defaults — the certified table still never guesses, and the auto tier is never presented as a certified number (the CLI board prints MEASURED verdicts, not PASS/MISS, for non-certified datasets).

**The subdivisibility guarantee (MAX_M safety):** the auto geometry
(m = largest divisor of D ≤ min(64, D/8)) is unit-tested over
D ∈ {384, 768, 1024, 1536, 3072, 96, 100, 128, 960, 200, 50, 7, 13, 1} —
m ≤ 64, m divides D, subdim = D/m ≥ 1, no panic, plus a real end-to-end
build+search at 384-d × 5k (`auto_scaled_unknown_dataset_builds_and_searches_at_384d`). The old hardcoded subdim=8 default would have built m = D/8 subquantizers and PANICKED the plane scan on any D > 512 (e.g. m = 192 at 1536-d).

**The dynamic resident budget (0.5×-raw rule):** the index-resident budget
scales with the dataset — `resident_budget_mb(n, d) = 0.5 × N × D × 4 / 1e6`
(the compression-ratio-≥-2× rule) — replacing the retired hardcoded 100 MB.
Measured verdicts on the certified boards: DEEP1M 206.2 MB vs 192.0 (1.07×,
EXCEEDED — the F16 rerank store alone is exactly 0.5× raw), SIFT1M 165.5 vs
256.0 (0.65×, met — U8 store), gist1m 1915.6 vs 1920.0 (0.998×, met),
dbpedia 377.7 vs 351.4 (1.07×, EXCEEDED). Every surface reports it: the
engine's scaling.json `memory` block (`raw_f32_mb / resident_budget_mb /
meets_resident_budget`), the pitch harness findings (EXCEEDED only when
genuinely over the scaled budget), and the CLI board's resident row. The
auto path's RAM over-run is warn-only (a P4 rerank suggestion — precision is
never auto-switched in v1).

**Build-phase breakdown (additive):** `IvfIndex::build` and
`build_streaming_chunked` carry `BuildPhases` — six contiguous Instant-timed
segments (kmeans / assign / opq / pq_train / encode / store) summing to
`build_ms`, asserted by test. Runtime metadata only (not serialized — the
wire format stays byte-identical; deserialized indexes report zeros). Fresh
pitch builds publish it as `build.phases_ms`; the cold-start diligence
question ("where do the build seconds go?") now has a measured answer.

**Index artifact identity (F11 as default behavior):** default-env index resolution prefers the calibrated certified artifact for the resolved build intent — sift1m resolves to the certified spill-2 artifact, glove-1m to the certified residual build, deep1m to the certified OPQ build (the certified artifacts live in the machine's artifact cache; the calibration engine resolves them by build intent) — and a loaded candidate must match the resolved intent (nlist / subdim / spill / residual / OPQ) or it is rejected with an explicit mismatch warning. A spilled intent can therefore never silently measure the plain top-1 build under the certified name, and an explicit `L2_SPILL=1` / `L2_SUBDIM=...` override re-targets resolution away from the certified artifact by construction. When nothing resolves, the build goes to the caller's own cache-consistent artifact path — certified artifacts are never overwritten.

**Verification receipts (default env — NO configuration env vars):**
- `proxicord bench --dataset deep1m` (`env -i`, no env at all): recall@1 0.9960 / @10 0.9963 / @100 0.9932 identical across all 5 reps — the certified triple bit-identically — QPS median 11,664 on the quiesced box, loading the certified deep1m artifact (209.9 MB).
- `proxicord bench --dataset sift1m` (`env -i`, no env at all): recall@1 0.9900 / @10 0.9983 / @100 0.9921 identical across all 5 reps — the certified triple bit-identically — QPS median 13,164, loading the certified sift1m artifact (170.5 MB, spill=2).
- `perf_profiler scaling` (harness lane, same default-env resolution): the same deterministic recall values at every worker count; explicit `L2_BALANCED_NPROBE=256 L2_BALANCED_RERANK=2000` provably overrides (config fingerprint 256/2000, recall@100 0.98852 — not the calibrated 0.99323), and `L2_SPILL=1` provably re-targets sift1m to the plain build.
- QPS is machine-state (the harness prints non-quiesced warnings under host load); the recall triples are deterministic and are the certification criterion.

---

## Candidate Cascades — the measured verdict

`pipeline/cascade.rs` implements the audited `CascadeStage` pattern: staged candidate refinement between the ADC scan output and the exact rerank. The shipped stage is a partial-F16 re-rank (`RerankStore::dist_partial_batch`, spread-sampled coordinates) with a deterministic keep-cut (the bounded-heap total order), per-step accounting (`cascade:<step>` in the stage records + `SearchStats::cascade_kept` / `cascade_cut_dist`), fully env-gated:

| Env | Meaning | Default |
|---|---|---|
| `L2_CASCADE` | 1/true/on enables the cascade | **off** |
| `L2_CASCADE_KEEP` | keep-cut (candidates surviving to exact rerank) | 1200 |
| `L2_CASCADE_DIMS` | F16 coordinates sampled (0 = dim/2) | 0 |

**Measured on DEEP1M np128/rr2000, 14 workers, 1000 queries, reused index.** Every cell below is the QPS MEDIAN of the run's engine reps, quoted from single-binary run boards; the baseline anchor is the 2026-11-10 22:49 quiesced-host run:

| Arm | Run (binary fp) | recall@100 | QPS median (reps) | p50 |
|---|---|---|---|---|
| baseline (no cascade) | `deep1m_20261110_224927` (`6f4efa74`) | 0.9831 | 16,263 (16234/16293) | 0.76 ms |
| cascade keep=1200 dims=24 | `deep1m_20261110_224544` (`6f4efa74`) | 0.9810 (-0.21 pp) | 7,564 (7564/6617/9203) | 1.49 ms |
| cascade keep=1200 dims=48 | `deep1m_20261110_224332` (`4e8add5c`) | 0.9810 (-0.21 pp) | 8,331 (7629/8331/9252) | 1.47 ms |

Comparability notes (quoted honestly): the baseline anchor and the dims=24 arm share binary `6f4efa74` — that pair is the single-binary A/B (16,263 -> 7,564 median QPS, -53%). The dims=48 arm ran on an intermediate binary (`4e8add5c`), so its row is indicative only, not a same-binary comparison (its earlier quoted 9,252 was also the max rep, not the median). The previous table's fourth row (1-worker keep=800 cost model) is dropped: no reusable artifact backs those numbers. A 1-worker cost-model confirmation exists separately in the breakroom probe artifacts (`breakroom/deep_base2|base3.json` baseline vs `deep_cas|cas2.json` cascade, same binary, same protocol: 1,585 -> 667 QPS median, exact stage 141.6 -> 37.1 us/query, cascade stage +965 us/query).

**Verdict: REJECTED for default promotion.** The mechanism is understood, not mysterious: the exact F16 rerank kernel costs ~38 ns/row (96 dims, SIMD consume + rescore-v2 prefetch), while the sampled-F16 partial rescore costs ~125 ns/row (scalar strided per-coordinate F16 conversion, branchy mapped-store checks). The "cheap" pre-filter is ~3.3x more expensive per row than the exact pass it shortens — a net loss at every keep-cut measured, amplified ~2x under 14-way concurrency. The cascade ships as a first-class, tested, env-gated component with its accounting wired; it stays OFF by default per the audit's own rule (a cascade that costs more than it gains is reported, not shipped). The documented path to a winning variant: a SIMD prefix-partial kernel (vectorized F16 prefix dot, same kernel family as rescore v2) or a 4-bit PQ filter tier (requires a 4-bit index build; the PqCoarseStage machinery already supports those indexes).

---

## Kernel Stack (default ON, runtime-guarded, bit-identical)

| Kernel | Mechanism | Measured |
|---|---|---|
| SIMD Consume Loop | 8-wide masked accept checks + superset buffer | the true dominant cost, -38% query time |
| Rescore v2 | full-row prefetch 10 ahead + 2-row interleave | bit-identical distances (pinned by test) |
| Bounded Buffer | compact-at-2x-heap-cap, set-identical drain | RSS 365 -> 276 MB on the cert point |
| AVX-512 Dispatch | runtime-detected, compiles into every stock build | speed unmeasured on this AVX2 box (disclosed) |

## Adaptive Layer

| Piece | Role |
|---|---|
| HardwareProfile | SIMD level, core topology (P/E map), memory — embedded in every report |
| `machine-profile` mode | measures the per-dataset recall/cost frontier and recommends the operating point that MAXIMIZES recall within the gates |
| Runtime feature guards | pre-AVX2 machines no-op the SIMD knobs safely |
| Non-Windows arms | Linux affinity + sysfs topology (compile-checked), macOS no-ops |

---

## Algorithm Inventory

| Component | Status |
|---|---|
| IVF-PQ (ADC over probed lists) | implemented, certified |
| OPQ rotation | implemented (parametric eigen-allocation) |
| Residual Search (residual PQ lane + f64 refine) | implemented, env-gated (`L2_RESIDUAL`) |
| Multi-stage Retrieval | implemented (`pipeline/stages.rs` + `orchestrator.rs`: binary filter -> PQ refine -> [cascade] -> exact rerank) |
| Centroid Routing | implemented (`probe_order` shared selection; flat default, hierarchical opt-in) |
| Hierarchical IVF routing | implemented, config-gated (`L2_ROUTING_HIER`) |
| Candidate Cascades | implemented, env-gated (`L2_CASCADE`); partial-F16 stage measured and REJECTED for default promotion (verdict above) |
| Predictive escalation | implemented, knob-tunable, default ON |
| List spilling | implemented, env-gated (`L2_SPILL`) |
| Exact reranking (F16) | implemented, certified |
| Cosine-native quantization | future work (angular-data wall measured: ceiling 0.9670 on glove-class data) |

## Audit Conformance Map

| Audit component | Code location | State |
|---|---|---|
| Predictive Fast-Path Guard | `engines/routing.rs` (difficulty, `PREDICTIVE_BANDS`, `predictive_nprobe`) | existed; named here |
| Vector Routing | `engines/routing.rs` (`probe_order*`), `engines/index.rs` (`coarse_distances`, `hier_probe_order`) | existed |
| IVF-PQ Retrieval Layer | `engines/index.rs`, `engines/retrieval.rs`, `engines/quantization.rs` | existed |
| Compressed Candidate Generation Engine | bounded-heap/superset-buffer machinery in `engines/retrieval.rs` + `pipeline/orchestrator.rs` | existed |
| Candidate Cascades | `pipeline/cascade.rs` + `PipelineStage::Cascade` + `pipeline/orchestrator.rs` | **built (this cycle)** |
| Difficulty Analysis Layer | `engines/routing.rs` (`analyze_from_order`, `difficulty_from_sorted`), M4.5 signals in `engines/retrieval.rs` | existed; consulted via Lane Guard |
| Safety Fallback Layer | `engines/execution.rs` (exact fallback), `engines/retrieval.rs` (`search_with_order_adaptive` M4.5) | existed; consulted via Lane Guard |
| Exact Reranking Engine | `pipeline/stages.rs` (`ExactRerankStage`), `engines/index.rs` (`RerankStore`) | existed |
| Lane Guard | `pipeline/lane_guard.rs` | **built (this cycle; refactor of existing signals)** |
| Runtime Policies | `pipeline/policies.rs` | **built (this cycle)** |
| Retrieval Modes (3) | `pipeline/policies.rs` (`RetrievalMode`, `apply_mode`) | **built (this cycle)** |
| Oracle Gap Diagnostics | `pipeline/gap_diagnostics.rs` + `engines/validation.rs` (oracle report) | **built (this cycle; formalizes existing oracle machinery)** |
| Reliability triad wiring | `engines/execution.rs` consults `LaneGuard`; policies/modes env/CLI-selectable | **built (this cycle)** |

---

## Memory Model

Compressed codes (PQ8: 12-64 B/vec) + F16 exact-rerank store (2 B/dim) + mmap'd sidecars. Current SIFT-1M five-run median final RSS is 203.59 MiB (peak 779.73 MiB); historical memory-board snapshot: DEEP1M 201 MB resident / 276 RSS · SIFT1M 163 / 206 (with spilling) — HISTORICAL UNVERIFIED. Disclosed physics walls: 1536-d DBpedia-114k (351 MB F16 store alone) and 960-d gist (1.84 GB) exceed any 300 MB budget — measured, documented, not hidden.

---

## Certified Boards (16 W, Intel Ultra 7 255H, 14 workers — historical snapshot where marked)

| Dataset | dim | Point | Board | recall@1/@10/@100 | QPS | Walls |
|---|---|---|---|---|---|---|
| DEEP1M | 96 | np192/rr4000 | **8/9** | 0.997/0.9957/0.99173 (re-anchored) | ~11.4k (quiet 16 W) | max tail (scheduling class) |
| SIFT1M | 128 | np96/rr2000 spill2 | **8/9** | 0.99/0.9983/0.9921 | 13,599 (historical); 10,010 (5-rep median, 2026-12-14) | max tail (same class) |
| DBPEDIA-114k (openai) | 1536 | np320/rr5000 s24 | 3/9 + physics | 0.995/0.9957/0.9920 | 2,359 (historical) | F16 store 351 MB; QPS frontier 2.1-2.4k |
| GIST1M | 960 | np192/rr3000 s16 | 3/9 + physics | 0.994/0.9936/0.9911 | 1,375 | F16 store 1.84 GB; scan 5-8x |
| GLOVE-NORM | 100 | np128/rr2000 | 6/9 | 0.94/0.924/0.864 | 14,216 | angular ceiling 0.9670 (20-pt grid) |

The recall triple (all three >= 0.99) passes on 4 of 6 datasets. Every miss carries a receipt (measured frontier or arithmetic), never an excuse.

**Re-verification after the reliability-triad + cascade cycle (2026-11-10):** both boards re-run 5 reps, reused indexes, cert env (`L2_CONSUME_SIMD=1 L2_CONSUME_BUFFER=0 L2_RESCORE_V2=1`). Each board produced ONE identical recall triple across all reps — DEEP1M `0.996/0.9963/0.99323`, SIFT1M `0.99/0.9983/0.99213` (reported 0.9921) — byte-for-byte the certified values; the refactor and the additive stats changed no result. QPS on this session's power state (no 16 W ThrottleStop protocol live): DEEP1M 8,956 · SIFT1M 10,742 — a documented machine-state delta, not an engine delta (recall, the deterministic certified quantity, is exact).

**DEEP1M anchor re-anchored (2026-11-14):** the certified-era triple `0.996/0.9963/0.99323` was measured by a mid-session binary whose source is not recoverable from git; every preserved source state (`919d933`, `da5d945`, `2bd1cc6`, current) measures **`0.997/0.9957/0.99173`** bit-identically on the intact certified artifact (training deterministic — a rebuild reproduced the index byte-for-byte). The board tables above carry the re-anchored triple; the historical entries in this file keep their as-measured values. The adaptive lane's absolute gate is re-derived from the reproducible fixed arm (measured adaptive 0.9924 @100, +58% QPS, p99 4.5 vs 14.0 ms — dominates every axis).

---

## Role Within Biforax

```text
User Query
     |
  Proxicord (semantic retrieval: dense + adaptive kernels)
     |
  Relevant Memories
     |
  Nemotryx (structural memory)
     |
  Context Assembly
     |
  AI
```

Proxicord is responsible exclusively for semantic retrieval.

---

## Architectural Philosophy

High-quality retrieval should not require excessive hardware — and should not hide its limits.

Compressed indexing, adaptive execution, guarded retrieval paths, runtime hardware dispatch, and efficient CPU execution deliver strong retrieval on commodity systems. What cannot be achieved on a given machine or dataset is **measured, root-caused, and disclosed with receipts** — the walls are part of the product.
