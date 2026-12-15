# Technical Pilot Proposal Template

**DRAFT — SUBJECT TO TECHNICAL, COMMERCIAL AND LEGAL REVIEW.**
Do not send as a binding offer until the authorized contracting party,
price, tax treatment, and governing terms are confirmed.
This template creates no automatic acceptance and binds no party by itself.

Proposal reference: [REF]   Date: [DATE]   Version: [N]

1. Customer identity: [Legal name, contact, email, country]
2. Customer problem: [Problem in customer's words]
3. Current retrieval architecture: [Engine, version, index, deployment]
4. Evaluation objectives: [Questions this pilot must answer]
5. Proposed Proxicord build and version: [Exact build/commit/package;
   published packages without Phase 07 repairs must be labelled as such]
6. Supported environment: [OS, CPU, RAM, binding]
7. Workload description: [Vector count, dimensions, metric, query set source]
8. Dataset handling restrictions: [Customer runs data locally where possible.
   No raw confidential dataset transfer unless separately agreed in writing.]
9. Evaluation methodology: [Stages, repetitions, measurement boundaries]
10. Baseline engine: [Name, version, configuration]
11. Target operating points: [Configs to compare, incl. recall targets]
12. Scope of work: [In-scope list from SERVICE_OFFERS.md pilot section]
13. Deliverables: [Findings report, configuration, reproduction commands,
    raw artifact references]
14. Acceptance criteria: [Reference PILOT_ACCEPTANCE_CRITERIA.md as
    completed for this pilot before benchmarking]
15. Proposed schedule: [Start trigger, milestones, delivery date]
16. Pricing: USD [AMOUNT, from 250 for the standard pilot scope].
    Tax treatment: [TO BE CONFIRMED — do not state until verified]
17. Payment milestones: [e.g. 100% before work, or 50/50 — only lawful
    amounts after authorization. State refund rule for undelivered work.]
18. Customer responsibilities: [Provide baseline config, run data locally,
    name a technical reviewer, respond within agreed windows]
19. Assumptions: [Hardware available, dataset shape stable, ground truth exists]
20. Exclusions: [Production deployment, distributed infra, new features,
    unlimited support, guarantees, unapproved cloud spend]
21. Known limitations: [Python/Node cannot build indexes (Rust only);
    writes are in-memory with no crash recovery; five pre-existing Rust
    test failures remain open; no independent benchmark validation.
    Update this list for the exact build used.]
22. Licensing considerations: [Proxicord is AGPL-3.0. Customer receives
    licence obligations summary. No dual/commercial licence is offered
    unless rights are verified in writing.]
23. Confidentiality: [Each party keeps the other's non-public information
    confidential. Customer owns its data and results. Publication of
    customer results requires explicit written customer authorization.]
24. Cancellation and scope change: [Either party may cancel in writing.
    Fees for completed work remain payable. Scope changes need a written
    change note with any price effect before work continues.]
25. Authorized contracting-party approval:
    Supplier authorized party: [NAME / ROLE — PENDING AUTHORIZATION]
    Customer authorized party: [NAME / ROLE]
    Signatures only after legal review of the final agreement.

## Notes for the sender

- Keep the honest-outcome clause: the fee buys the evaluation and report,
  not a favourable result.
- Do not redefine acceptance criteria after seeing results.
- Attach the completed questionnaire summary (Part B) and acceptance sheet.
