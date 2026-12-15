# Phase 08 — Commercial Readiness Report

Date: 2026-12-15
Status: **COMPLETED WITH OPEN ITEMS.** No commit, push, deploy, publish,
payment activation, or account creation was performed.

## 1. Engine evidence verified (no over-claim)

Read `PHASE_06_FINAL_CLOSURE.md`, `PHASE_07_PRODUCTION_RELIABILITY_REPORT.md`,
and `phase07-results.json`. Phase 08 claims only:

- 30-min sustained SIFT-1M: 1800.1 s, 9,245,293 queries, 0 errors,
  5136 QPS, recall@10 0.9987993, p99 12.078 ms, max 1.064 s, peak RSS 258.76 MiB.
- Suitable for controlled evaluation / limited read-only pilots on the
  tested Windows x64 host. Not universally production-ready.
- Open limits carried into all commercial copy: 5 pre-existing Rust test
  failures, fmt/clippy failing, dynamic memory verification incomplete,
  published packages lack Phase 07 repairs, no independent validation,
  Python/Node index construction is Rust-only, writes have no crash recovery.

## 2. Website discovery (verified, not assumed)

- Proxicord site repo: `C:/frontend-2` (proxicord.biforax.com).
- Biforax site repo with the live contact system: `C:/frontend`
  (biforax.com). `C:/biforax` holds an older checkout whose form is a stub
  with no endpoint configured; it was not used. This matches the live site:
  `https://biforax.com/?category=commercial-pilot` returns HTTP 200 and the
  page contains the contact form.
- Real route/parameter: `https://biforax.com/?category=commercial-pilot#contact`.
  The Biforax contact component reads `?category=` and preselects only if it
  matches `INQUIRY_CATEGORIES` in `C:/frontend/src/lib/contact-schema.ts`.
  Existing values include `commercial-pilot` and `enterprise-integration`.
  No route was assumed.
- Backend (existing, reused): POST `/api/contact` — size limit, origin check,
  schema validation, Cloudflare Turnstile, durable rate limits, idempotent
  Firestore create (`inquiries`, server-only Admin SDK), Brevo founder
  notification + customer acknowledgment. Firestore rules deny all client
  access. No duplicate backend was created.

## 3. Deliverables created (docs/commercial/)

IDEAL_CUSTOMER_PROFILE, SERVICE_OFFERS (free evaluation + USD 250 pilot +
USD 500+ integration drafts; prices hidden publicly), 
CUSTOMER_REQUIREMENTS_QUESTIONNAIRE, PILOT_PROPOSAL_TEMPLATE (labelled
DRAFT), PILOT_ACCEPTANCE_CRITERIA (deliverable vs performance acceptance
separated), LICENSING_REVIEW (preliminary, not legal advice),
CONTRACTING_READINESS (PENDING AUTHORIZATION), INVOICING_AND_PAYMENTS,
INVOICE_TEMPLATE (placeholders only), CUSTOMER_OPERATIONS_PLAYBOOK
(11 response templates), PILOT_PERFORMANCE_REPORT_TEMPLATE, LEAD_TRACKING.

## 4. Website implementation

- `C:/frontend-2` home section 06 now leads with the free evaluation:
  "Request Free Evaluation" → `?category=commercial-pilot#contact`,
  "Discuss Integration" → `?category=enterprise-integration#contact`,
  honest no-guarantee copy, Rust-only index-build boundary stated.
  No price is displayed. Design classes/branding unchanged.
- `C:/frontend` lead tracking (minimal, server-only, extends the existing
  inquiry record — no new CRM):
  - `src/lib/lead-schema.ts`: stages, statuses, safe defaults
    (stage NEW, payment unpaid), allow-list validator.
  - `src/lib/inquiry-store.ts`: lead defaults written at create by the
    server; `listInquiries`, `updateLeadFields` (server timestamps).
  - `src/app/api/leads/route.ts`: founder-session-only GET/PATCH
    (401 anonymous, 403 non-founder), `Cache-Control: no-store`.
    Client-supplied role/payment facts are ignored by the validator.

## 5. Tests executed (real results)

| Check | Result |
|---|---|
| Lead validator unit (9 checks, synthetic, no Firestore) | PASS (exit 0) |
| Frontend ESLint (changed files) | PASS (exit 0) |
| Frontend `tsc --noEmit` | PASS (exit 0) |
| Frontend production build | PASS (exit 0); `/api/leads` in route output |
| Frontend-2 `tsc --noEmit` + ESLint (home page) | PASS (exit 0) |
| Frontend-2 production build | PASS (exit 0) |
| Live `GET https://biforax.com/api/leads` (anon) | 404 — route not deployed (expected; nothing deployed) |
| Live contact page | HTTP 200 |
| Live form submit / email send | NOT RUN — would write production data and send mail |
| Mobile / accessibility browser pass | NOT RUN |
| Payment safety | No checkout, no account, no invented tax IDs (by inspection + design) |

Logs: `artifacts/commercial-readiness/test-results/`.

## 6. Licensing summary (preliminary, not legal advice)

AGPL-3.0 at root, in pip metadata, and in npm metadata. Vendored
rho-acceleration-engine and bmp-common are MIT OR Apache-2.0;
biforax-failsafe-engine declares no licence metadata (flagged risk).
Charging for services is generally compatible with AGPL; conveying
modified code and AGPL section 13 network-use duties apply.
Separate-process use does not automatically remove copyleft duties.
No dual/commercial licence is claimed: contributor/rights-holder
verification is still required. Details: `docs/commercial/LICENSING_REVIEW.md`.

## 7. Contracting and payments

Status: **PENDING AUTHORIZATION.** The founder is under 18. No lawful
structure, contracting party, tax treatment, or payment account has been
confirmed by a lawyer/CA, so no price is public and no payment is active.
No Razorpay usage was found in the inspected site code. See
CONTRACTING_READINESS.md for the review checklist and activation gate.

## 8. Manual activation checklist (founder)

1. Review and approve the exact public copy in frontend-2 section 06.
2. Confirm lawyer + CA review; record the authorized contracting party.
3. Complete invoice identity/tax fields from verified records only.
4. Deploy `C:/frontend` (leads API) and `C:/frontend-2` (copy) — separate,
   explicit approval. Then verify anon `/api/leads` returns 401, not 404,
   and submit one real free-evaluation inquiry end-to-end.
5. Publish only then any price. Keep checkout off until step 2–3 are done.
6. Release patched packages so pilots never run on pre-repair builds
   without explicit labelling; run the §21 pilot safety gate per customer.

## 9. Final acceptance matrix

| ID | Requirement | Status | Evidence |
|---|---|---|---|
| P08-01 | Target customer profile defined | PASS | IDEAL_CUSTOMER_PROFILE.md (hypothesis, not validated demand) |
| P08-02 | Free evaluation offer + inquiry flow | PASS (local) | SERVICE_OFFERS.md; CTA uses verified `?category=commercial-pilot`; builds pass. Live submit NOT RUN |
| P08-03 | USD 250 pilot defined, approval-controlled | PREPARED FOR APPROVAL | SERVICE_OFFERS.md + proposal/acceptance docs; price hidden; no checkout |
| P08-04 | USD 500+ integration offer prepared | PREPARED FOR APPROVAL | SERVICE_OFFERS.md; verified interfaces only (Rust-only build stated) |
| P08-05 | Requirements questionnaire | PASS | CUSTOMER_REQUIREMENTS_QUESTIONNAIRE.md (Part A = existing form; no secrets requested) |
| P08-06 | Pilot proposal template | PASS | PILOT_PROPOSAL_TEMPLATE.md, labelled DRAFT |
| P08-07 | AGPL implications reviewed | PASS (preliminary) | LICENSING_REVIEW.md; legal questions listed; no dual licence claimed |
| P08-08 | Guardian-supported contracting confirmed | PENDING LEGAL AUTHORIZATION | CONTRACTING_READINESS.md; no structure confirmed yet |
| P08-09 | Invoicing/payment arranged + approved | PENDING LEGAL AUTHORIZATION | INVOICING_AND_PAYMENTS.md + INVOICE_TEMPLATE.md; placeholders only; nothing activated |
| P08-10 | Private lead tracking implemented + verified | PASS (local) | lead-schema + founder-only /api/leads; unit/lint/tsc/build PASS; live deploy NOT RUN |
| P08-11 | Measurable acceptance criteria defined | PASS | PILOT_ACCEPTANCE_CRITERIA.md |

No customers, revenue, testimonials, guarantees, SLAs, or independent
validation were fabricated. Nothing was committed, pushed, deployed,
or published.
