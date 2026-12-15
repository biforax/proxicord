# Precision Semantics

This document states exactly what Proxicord's reranking computes. It corrects
the earlier wording that described reduced-precision reranking as exact
original-vector FP32 search.

## What the engine stores

- The compressed IVF-PQ index uses 8-bit (or sub-byte) codes for the fast
  scan.
- The rerank store holds a reduced-precision copy of the original vectors.
  Precision is selected by `quant.rerank_precision`:
  - `Auto` (default): `U8` when every value is an integer in `[0, 255]`
    (e.g. SIFT descriptors, lossless), otherwise `F16`.
  - `F16`: IEEE-754 half precision.
  - `F32`: full precision (larger index).
  - `U8`, `P4`/`P6`/`P4K`/`P6K`/`P8K`/`P10K`: sub-byte or byte grids.

## What reranking computes

The exact rerank stage scores the candidate pool using the stored rerank
representation. With `F16` this is exact squared L2 over the stored FP16
vectors with FP32 accumulation. It is NOT exact squared L2 over the original
FP32 vectors, because the stored values were rounded to FP16 at build time.

Consequences:

1. Exact search over original FP32 vectors: not what Proxicord does. The
   original vectors are not retained for reranking in the default
   configuration.
2. Exact distance evaluation over stored FP16 representations: what the
   `F16` rerank lane does.
3. Candidate-set reranking: yes - only candidates from the IVF-PQ scan are
   rescored.
4. Approximate distance evaluation over compressed representations: what
   the IVF-PQ scan does before reranking.

These four are not equivalent. Headline recall numbers are measured against
exact FP32 ground truth, so the FP16 rounding error is included in the
reported recall.

## Measured error (SIFT-1M, F16 path)

On SIFT-1M the rerank store resolves to `U8` (byte-exact, lossless) because
SIFT values are integers in `[0, 255]`, so no FP16 rounding occurs there.
On non-byte data (e.g. DEEP-1M, DBpedia) the store is `F16`; the observed
top-k agreement versus an independent exact FP32 reference has not been
quantified per-dataset in this phase. That measurement is a follow-up.

## Disclosure rule

Documentation, marketing and benchmark reports must not describe FP16 reranking
as "exact original-vector FP32 search". The accurate phrase is "exact rerank
over the stored (F16) representation".
