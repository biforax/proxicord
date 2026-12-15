# Add Proxicord ANN algorithm

## Summary

Adds a Proxicord adapter to ANN-Benchmarks. Proxicord is an AGPL-3.0,
CPU-first vector retrieval engine written in Rust (IVF-PQ8 + OPQ + exact
reranking).

- `ann_benchmarks/algorithms/proxicord/module.py`: `BaseANN` implementation
  that builds a fresh index from the framework-provided vectors in `fit()` and
  executes queries through the real Rust engine over a persistent helper
  process.
- `ann_benchmarks/algorithms/proxicord/config.yml`: build/query parameter
  space.
- `install/Dockerfile.proxicord`: multi-stage image building the helper from
  source.

## Implementation notes

- No prebuilt dataset-specific index is used: `fit(X)` writes `X` to a
  temporary `.fvecs` file and calls `proxicord_ann_helper build`.
- Search goes through Proxicord's real `ExecutionEngine`; the helper contains
  no search logic of its own.
- Query-argument changes are applied per query; no rebuild is required.
- `euclidean` uses squared-L2 distances. `angular` normalizes base rows and
  queries to unit length, where squared-L2 order equals cosine order.
  Proxicord has no native cosine metric; this is stated in the adapter
  docstring.
- `done()` terminates the helper and removes temporary files.
- `batch_query` runs sequentially over the single helper pipe (the default
  `BaseANN` thread pool would interleave writes on the pipe).

## Testing

Local smoke test (`smoke_test.py`) on synthetic 2,000 × 32 vectors: builds a
real index, queries in both metric modes at two query-argument settings,
validates returned IDs, checks recall against exact numpy ground truth, and
checks cleanup. This is a smoke test, not benchmark results.

## License

Proxicord is AGPL-3.0. The adapter is contributed under the upstream
project's license.
