# Pilot Acceptance Criteria Framework

Rule: complete every field before benchmarking. Never redefine criteria
after seeing results. Illustrative targets below are discussion starting
points, not Proxicord guarantees.

## A. Engineering deliverable acceptance (service outcome)

The deliverable is accepted when all are true:
- The agreed benchmark configuration ran and is reproducible.
- The findings report follows PILOT_PERFORMANCE_REPORT_TEMPLATE.md.
- Every agreed measurement is reported, including unfavourable results.
- Raw artifacts or their hashes are referenced in the report.
- One results review discussion happened (or was offered and declined).

A completed, accurate report satisfies the service deliverable even if
Proxicord misses the performance targets in Part B, subject to the contract.

## B. Technical performance success (measured outcome)

Set per pilot, before benchmarking:
- Recall@10 at least: [proposed discussion value 0.99]
- Recall vs customer baseline within tolerance: [± percentage points]
- Resident memory at least X% lower than baseline: [proposed discussion value 30%]
- Throughput at least: [customer-agreed QPS at agreed config]
- p95 latency at most: [customer-agreed]
- p99 latency at most: [customer-agreed]
- Unexpected query errors during test: 0
- Agreed index loads successfully: yes/no
- Correct result identifiers (spot-check against ground truth): yes/no
- Benchmark repeats within acceptable variance: [± %]

## Fixed pilot parameters (fill before work)

- Exact dataset and query set: [name, count, dimensions, source, fingerprint]
- Ground truth: [file/method, k]
- Exact hardware: [CPU, cores used, RAM, OS build]
- Engine versions: [baseline name/version; Proxicord exact build/package]
- Distance metric: [squared L2 / cosine via normalization / other]
- Measurement boundaries: [what is timed; warm-up excluded or included]
- Search configuration: [nprobe, rerank, spill, workers, k]
- Evaluation duration per configuration:
- Repetitions per configuration:
- Memory methodology: [RSS sampler, sampling interval, peak vs final]
- Acceptable variance and outlier rule:

## Result record

| Criterion | Target | Measured | Source artifact | Meets target? |
|---|---|---|---|---|
| Recall@10 | | | | |
| Memory vs baseline | | | | |
| Throughput | | | | |
| p50 / p95 / p99 / max | | | | |
| Errors | 0 | | | |
| Index load | | | | |
| ID correctness | | | | |
| Repeatability | | | | |

State MEASURED, ESTIMATED, or NOT MEASURED for each row.
