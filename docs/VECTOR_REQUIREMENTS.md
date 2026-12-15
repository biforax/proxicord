# Proxicord — Vector Input Requirements

## Supported scalar type

- `f32` (32-bit float) only. No FP16/INT8 input at the API boundary.

## Dimension

- Must be a positive integer.
- Must be divisible by the subquantizer width (default 8). So practical
  dimensions are multiples of 8 (8, 16, 32, 64, 128, ...).
- Minimum tested: 8. Maximum tested: 1536 (DBpedia-114k). The
  implementation does not impose a hard maximum beyond memory.

## Dataset shape

- Row-major `Vec<f32>` of length `n * dim`.
- `n` must be >= `nlist` and >= `train_sample` (or lower those settings).

## Query vector

- Same dimension as the index.
- Must contain finite values only. NaN or Inf returns an error
  ("query contains non-finite values (NaN/Inf)").

## Batch input

- Python `search_batch` / Node `searchBatch`: a list of query vectors.
  Each must have the index dimension. Sequential execution.

## Empty / invalid inputs

- Empty query vector with dim != index dim -> dimension mismatch error (-2).
- `k <= 0` -> error (-4).
- `k = 0` in the Rust API returns an empty result (not an error).
- Empty batch returns an empty list.

## Zero vectors

- Allowed. Distance is computed normally.

## Extremely large values

- Allowed but may affect quantization quality. No automatic clipping.

## Contiguous memory

- Rust: `&[f32]`. Python: sequence of floats (copied into a C array).
- Node: `Float32Array` or array-like (converted).

## ID handling

- IDs are `u32`. Range: 0 to 2^32-1.
- `build` assigns sequential IDs 0..n.
- `build_with_ids` uses caller-supplied IDs; count must equal vector count.
- Duplicate IDs are not validated; avoid them.
