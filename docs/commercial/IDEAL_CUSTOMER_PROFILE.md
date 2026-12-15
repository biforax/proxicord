# Ideal Customer Profile — Proxicord (Initial)

Status: hypothesis for discovery. Not validated market demand.
Date: 2026-12-15

## Primary target

Small AI infrastructure teams and early-stage AI startups that run
CPU-based vector retrieval for RAG, semantic search, or embedded retrieval.

## Fit characteristics

- About 100,000 to 1,000,000 vectors. Confirm by workload test. Do not assume.
- Memory-sensitive deployment. RAM cost is a real pain point.
- Already uses a retrieval engine: FAISS, hnswlib, USearch, embedded search, or similar.
- Read-heavy workload. Writes are infrequent or batch-based.
- Can run a local benchmark. Can share aggregate numbers, not raw private data.
- A technical decision-maker can join a 30-minute discovery call.
- Willing to evaluate AGPL-3.0 open-source software.
- Does not need distributed database features now.
- Does not need a strict latency SLA during evaluation.

## Decision-makers

Technical founder, CTO, AI engineer, ML infrastructure engineer,
RAG developer, search infrastructure engineer.

## Pain points to confirm in discovery

- Resident memory is too high.
- CPU infrastructure is too expensive.
- Retrieval must run on commodity or edge hardware.
- Application-local search needs a compact index.
- High recall is needed with a small index.

Do not state these as facts about a prospect. Ask and record the answer.

## Qualification criteria — proceed to free evaluation

- Workload is read-only or read-heavy.
- Dataset shape is known: count, dimensions, metric.
- Customer can produce vectors and queries locally, or use a public dataset.
- Customer can state target recall, memory, throughput, and latency.
- Customer accepts AGPL-3.0 or separate-process use after licence review.
- Environment is a supported target (verified build, Windows x64 first).

## Disqualification criteria — do not offer a pilot

- Needs guaranteed strict latency SLA, uptime SLA, or 24-hour support.
- Needs distributed database, replication, or multi-node serving now.
- Needs unsupported metadata filtering as a hard requirement.
- Mission-critical write-heavy operations with no recovery tolerance.
- Needs security or compliance certification Proxicord does not hold.
- Needs an index format or binding feature that is not implemented.
- Cannot benchmark locally and cannot share even aggregate results.
- Wants production deployment delivered inside the free evaluation.
- Timeline or budget cannot support even a scoped paid pilot after discovery.

## Evidence boundary

Engine evidence comes from Phase 06 and Phase 07 reports only:
maintainer-run SIFT-1M results, no independent validation.
