# Proxicord — Distance Metrics

## Supported metric

Proxicord supports **squared L2 (squared Euclidean) distance only**.

There is no native cosine, inner-product, or Euclidean (non-squared) metric.

## Definition

For vectors `a` and `b` of dimension `d`:

    squared_L2(a, b) = sum over i of (a[i] - b[i])^2

A distance of `0.0` means the vectors are identical.

## Ranking

Results are sorted ascending by squared L2 distance (smallest first).

## Cosine similarity via normalization

If you need cosine similarity, L2-normalize your vectors before building and
before searching. Then:

    squared_L2(a, b) = 2 - 2 * cosine_similarity(a, b)

This is a mathematical equivalence of the inputs, not a native cosine
implementation. Proxicord still computes squared L2.

## Numerical precision

- Stored vectors are quantized (PQ8 by default) for the ANN scan, then
  exact-reranked using the stored rerank representation (F16/U8/P4K/etc.).
- Returned distances are `f32`.
- For the sample fixture, row 7 returns distance `0.0` exactly because the
  query is a copy of row 7.

## Configuration

No metric selector exists. The metric is fixed at build time and cannot be
changed per query.
