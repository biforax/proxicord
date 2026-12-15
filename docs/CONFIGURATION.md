# Proxicord — Configuration Reference

Full parameter reference lives in `docs/TUNING.md` and in the source:
`src/engines/config.rs`.

## Top-level structure (L2Config)

- `index` — build-time: nlist, train_sample, kmeans_iters, pq_iters, seed,
  index_memory_budget_mb, shadow_merge_threshold, spill.
- `quant` — quantization: plan (pq8/pq4/dpq), subdim, store_binary,
  rerank_precision, pq_residual, two_tier*, two_tier_pool_target, etc.
- `opq` — OPQ rotation: enabled, seed, iterations, kmeans_iters,
  train_sample, subdim, train_residual.
- `paths` — search budgets: fast/balanced/safety nprobe and rerank.
- `routing` — difficulty thresholds, hierarchical routing.
- `predictive` — calibrated predictive nprobe controller.
- `pipeline` — stage capacities, exact_rerank_top.
- `runtime` — workers, queue_capacity.
- `storage` — index_path, shadow_path, checksum.
- `bench` — benchmark harness settings.

## Environment variables

See `README.md` Environment Variables table. Key ones:

- `L2_EMBED_MODEL`, `L2_EMBED_ENDPOINT`, `OPENAI_API_KEY` — embeddings.
- `L2_SEARCH_INDEX` — default index for `--search`.
- `L2_BALANCED_NPROBE`, `L2_BALANCED_RERANK` — search budgets.
- `L2_SUBDIM`, `L2_SPILL`, `L2_RESIDUAL` — build knobs.
- `PROXICORD_HMAC_KEY` — HMAC seal for verified loading.
- `L2_PREDICTIVE=0` — disable predictive controller.

## Precedence

Explicit API config > CLI args > environment variables > defaults.
Env vars override defaults only; an explicit `L2Config` value is not
overridden by env.

## Which require rebuild

Build-time fields (nlist, subdim, spill, opq, rerank_precision, quant plan)
require rebuilding the index. Search-time fields (nprobe, rerank, workers)
apply at query time without rebuild.
