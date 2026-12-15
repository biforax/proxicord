# Proxicord ANN-Benchmarks integration (candidate)

Status: **ADAPTER CREATED** — not submitted upstream. Local smoke test is run
separately and its result is recorded in the Phase 06 closure report.

## What this is

A genuine ANN-Benchmarks adapter for Proxicord:

- `ann_benchmarks/algorithms/proxicord/module.py` — `BaseANN` subclass
  (`Proxicord`). `fit(X)` writes the framework-provided training vectors to a
  temporary `.fvecs`, builds a fresh Proxicord index through the Rust helper
  (`src/bin/proxicord_ann_helper.rs`: real `IvfIndex::build` +
  `StorageEngine`), and starts a persistent search helper. `query(v, n)` sends
  the query to the real Proxicord `ExecutionEngine` and returns.
  `set_query_arguments(nprobe, rerank)` applies per-query search budgets.
  `done()` terminates the helper and removes the temporary index.
- `ann_benchmarks/algorithms/proxicord/config.yml` — parameter space
  (`nlist`/`spill`/`subdim` build args; `nprobe` × `rerank` query args).
- `install/Dockerfile.proxicord` — multi-stage image that builds the helper
  from the Proxicord source and copies it into the `ann-benchmarks` image.
- `smoke_test.py` — local integration smoke test.

No prebuilt dataset-specific index is used. No other search engine is
substituted. Metric support: `euclidean` (squared L2) and `angular` (both base
and queries are L2-normalized; squared-L2 order equals cosine order on
normalized vectors). Proxicord has no native cosine metric.

## Install into an upstream checkout

```bash
git clone --depth 1 https://github.com/erikbern/ann-benchmarks /tmp/ann-benchmarks
cp -r integrations/ann-benchmarks/ann_benchmarks/algorithms/proxicord \
      /tmp/ann-benchmarks/ann_benchmarks/algorithms/
cp integrations/ann-benchmarks/smoke_test.py /tmp/ann-benchmarks/
cargo build --release --bin proxicord_ann_helper   # in the Proxicord repo
```

Add the entry from `algos_entry.yaml` to the upstream `algos.yaml` (or rely on
the algorithm `config.yml` if the upstream version discovers it). For Docker,
stage the Proxicord checkout at `install/proxicord-src` in the upstream repo
and build `install/Dockerfile.proxicord`.

## Local smoke test

```bash
cd /tmp/ann-benchmarks
python smoke_test.py
```

The test builds a 2,000 × 32 index, queries in euclidean and angular modes at
two query-argument settings, checks IDs and recall against exact numpy ground
truth, and checks `done()` cleanup.

## PR description draft

See `PR_DESCRIPTION.md`.
