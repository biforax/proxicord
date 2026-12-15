# Proxicord — Single-Vector Search

## Method

Rust: `engine.search(vector, k) -> SearchResult`
Python: `index.search(query, k=10) -> [(id, distance), ...]`
Node.js: `index.search(query, k) -> [{id, distance}, ...]`
C ABI: `proxicord_search(handle, query, dim, k, out_ids, out_dists)`

## Parameters

- `vector` / `query`: sequence of `f32` of length `dim` (the index dimension).
- `k`: number of neighbors (>= 1). `k <= 0` is an error (-4).
- `dim`: must equal the index dimension. Mismatch returns -2.

## Return

- List of `(id, squared_l2_distance)` pairs, ascending by distance.
- Length is `min(k, n)` where `n` is the number of live (non-deleted) vectors.
- For `k = 0` (Rust API only), returns an empty result.

## Error handling

- Dimension mismatch -> error / -2.
- Non-finite query values (NaN/Inf) -> error (Rust/Python/Node).
- Null handle -> -1.
- Internal failure -> -3.

## Resource ownership

- Caller owns the query buffer. Proxicord does not retain it.
- C ABI: caller owns `out_ids` and `out_dists` (capacity >= k).

## Example (Python)

```python
with proxicord.open("sample.index") as index:
    hits = index.search([0.1, 0.2, ...], k=5)
    for row_id, distance in hits:
        print(row_id, distance)
```

## Mapping IDs to documents

Proxicord stores row IDs only. Keep your own `row_id -> document` map in
your application. Proxicord does not store documents or metadata.
