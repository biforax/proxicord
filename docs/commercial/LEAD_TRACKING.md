# Lead Tracking — Design and Implementation

## Existing system (verified 2026-12-15, C:/frontend)

- Public form: `src/components/biforax/contact.tsx` → POST `/api/contact`.
- Server: Turnstile, durable rate limits, idempotency, Firestore create,
  Brevo founder notification + customer acknowledgment.
- Store: `src/lib/inquiry-store.ts`, collection `inquiries`.
  Firestore rules deny all client read/write (`allow read, write: if false`
  in C:/frontend/firestore.rules). Server uses Firebase Admin SDK only.
- Existing lead-ish statuses: new, reviewed, contacted, qualified,
  resolved, archived. Server-generated timestamps. Hashed IP/UA/email scope.
- Founder role exists in server session (`role: "founder"`), used by blog API.

## Phase 08 addition (minimal, server-only)

Extended in place, no new CRM:
- `src/lib/inquiry-store.ts`: lead stage fields on the SAME inquiry record
  (`leadStage`, `qualificationStatus`, `lossReason`, `nextAction`,
  `followUpAt`, `estimatedOpportunityValue`, `proposalValue`,
  `authorizedContractStatus`, `invoiceStatus`, `verifiedPaymentStatus`,
  `internalNotes`, `updatedAt`). Server-side validator only.
  Client-supplied role/payment/contract fields are never accepted.
- `POST /api/contact` unchanged in behaviour; it creates the inquiry with
  default lead fields (stage NEW, values null).
- New founder-only API `src/app/api/leads/route.ts`:
  - GET list/detail and PATCH stage/notes: requires founder session,
    else 403. No public access. Cache-Control: no-store.
  - PATCH accepts only allow-listed fields with strict length/type checks.
  - Revenue fields are enums/numbers server-validated; `verifiedPaymentStatus`
    can only be set with a server-side value in {unpaid, verified} and is
    never read from the public form.

Stages: NEW, CONTACTED, QUALIFIED, DISCOVERY_SCHEDULED,
DISCOVERY_COMPLETED, EVALUATION_IN_PROGRESS, PROPOSAL_SENT,
CONTRACT_PENDING, APPROVED_PILOT, PILOT_IN_PROGRESS, PILOT_COMPLETED,
INTEGRATION_OPPORTUNITY, WON, LOST, NOT_QUALIFIED, ARCHIVED.

Revenue states stay separate: estimated → quoted (proposalValue) →
contracted → invoiced (invoiceStatus) → collected (verifiedPaymentStatus).
An inquiry is never a "paying customer". An unsigned proposal is never
contracted revenue. An unpaid invoice is never collected revenue.

## Security and privacy

- Firestore rules unchanged: client access stays denied.
- No lead data in analytics, public pages, or client bundles.
- Ordinary registered users cannot read other inquiries: no route serves
  them without a founder session.
- Internal notes capped (2000 chars), loss reason capped (300 chars).
- No promotional mailing-list enrollment. Deletion on request per playbook.

## Verification

Unit-test the pure validator (`validateLeadPatch`) and the category/lead
defaults without Firestore, and run lint + build. Live Firestore writes
were NOT executed in this phase (no production data changes).
