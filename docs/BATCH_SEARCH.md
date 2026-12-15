# Proxicord — Batch Search

## Supported interfaces

- Python: `index.search_batch(queries, k=10)` -> list of result lists.
- Node.js: `index.searchBatch(queries, k)` -> array of result arrays.
- WASM: `searchBatch`.
- Rust / C ABI: not exposed. Call `search` in a loop.

## Implementation

Batch search is a **binding-level sequential loop** over single-vector
search. It is not a native batched retrieval. Results are numerically
identical to calling `search` per query.

## Parameters

- `queries`: list of query vectors, each of length `dim`.
- `k`: neighbors per query (>= 1).

## Return

- One result list per input query, in the same order.
- Empty batch returns an empty list.

## Error handling

- If any query has the wrong dimension, that query raises; earlier queries
  already returned.
- Empty query vector in a batch raises dimension mismatch for that query.

## Performance

- Throughput scales with worker count for concurrent callers, but a single
  `search_batch` call runs sequentially in the binding.
- For high throughput, issue searches from multiple threads (Rust/C) or
  multiple processes.

## Example (Python)

```python
queries = [[0.1, 0.2, ...], [0.4, 0.5, ...]]
with proxicord.open("sample.index") as index:
    batch = index.search_batch(queries, k=10)
    for i, hits in enumerate(batch):
        print(i, hits[0])
```
