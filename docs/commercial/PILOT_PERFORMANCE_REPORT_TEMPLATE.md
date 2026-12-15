# Pilot Performance Report Template

Customer: [NAME]   Pilot ref: [REF]   Date: [DATE]
Every number is labelled MEASURED, CUSTOMER-REPORTED, or NOT MEASURED.
Unfavourable results stay in the report. Customer results are private
and are never published without explicit written customer authorization.

## Executive summary
[Questions asked, headline measured outcome, recommendation.]

## Customer workload
[Vectors, dimensions, metric, query source, read/write pattern.]

## Evaluation environment
[CPU, cores used, RAM, OS, storage. Engine builds and bindings.]

## Engine versions
[Baseline name/version/config. Proxicord exact build/commit/package.
Note: published packages without Phase 07 repairs must be labelled.]

## Methodology
[Ground truth method and k. Warm-up rule. Repetitions. Timing boundaries.
Memory sampler and interval. Variance/outlier rule.]

## Baseline configuration
[Exact configuration and settings.]

## Proxicord configuration
[Exact configuration: nprobe, rerank, spill, workers, k.]

## Results
| Metric | Baseline | Proxicord | Label |
|---|---|---|---|
| Recall@10 (and @k) | | | MEASURED/NOT MEASURED |
| Throughput QPS | | | |
| p50 / p95 / p99 latency | | | |
| Maximum latency | | | |
| Final RSS | | | |
| Peak RSS | | | |
| Index size | | | |
| Build duration | | | |
| Failed queries | | | |

## Compatibility assessment
[Index load, ID correctness, binding behaviour, failures encountered.]

## Security and operational limitations
[Verified limits for this exact build: e.g. Rust-only index build in
Python/Node, in-memory mutations, no crash recovery, open test failures.]

## Reproduction commands
[Exact commands and inputs a verifier needs.]

## Raw artifact references
[File names and SHA-256 hashes.]

## Recommended next steps
[Evidence-based only: adopt / tune further / do not adopt / retest with
changed workload. State what a paid integration would and would not include.]
