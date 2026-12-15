# Customer Requirements Questionnaire

## Part A — Public form (initial contact only)

Already collected by the Biforax contact form (`/api/contact`):
name, business email, company, role/job title, company website (optional),
inquiry category, short problem description (message, 20–5000 chars).
Do not add fields that block anonymous submission. Do not ask for data here.

Never request through the public form: production credentials, API keys,
access tokens, raw confidential documents, database dumps, private datasets.

## Part B — Technical discovery (after initial contact, by email/call)

Current retrieval:
- Engine and version:
- Index type and serialized index size:
- Embedding model and dimensions:
- Distance metric:
- Number of vectors:
- Metadata stored per vector? Filtering needed?

Current performance (state measurement source and date):
- Process memory (RSS) and how measured:
- Throughput (QPS) and query mix:
- p50 / p95 / p99 latency:
- Current recall and at what k, against what ground truth:

Targets:
- Target recall at k:
- Required throughput:
- Latency requirements (p50/p95/p99, max):
- Memory budget:
- Acceptable variance between runs:

Environment:
- CPU model and cores:
- Available RAM:
- Operating system and version:
- Deployment shape (embedded library, service, batch):
- Programming language and binding (Rust / Python / Node / C):

Workload:
- Read-to-write ratio:
- Insertion/deletion needed? How often?
- Index build frequency:
- Expected growth over 12 months:

Constraints:
- Licence requirements (AGPL acceptance, proprietary boundary):
- Security restrictions (data residency, secrets handling):
- Evaluation timeline:
- Budget range for a paid pilot:
- Success criteria in the customer's words:

## Handling rules

- Collect on paper/email by the founder. Store in the private lead record
  notes only as summaries. Do not store raw datasets or secrets.
- Mark each answer: MEASURED, CUSTOMER-REPORTED, or UNKNOWN.
- If a field is unknown, write UNKNOWN. Do not estimate silently.
