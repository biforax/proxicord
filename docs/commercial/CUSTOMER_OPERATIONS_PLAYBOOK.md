# Customer Operations Playbook

## Inquiry workflow

1. New inquiry lands in Firestore `inquiries` (server-only), status `new`.
   Founder gets a Brevo notification; customer gets an acknowledgment.
2. Review the problem. Check workload fit (IDEAL_CUSTOMER_PROFILE.md).
3. Identify missing technical information (questionnaire Part B).
4. Respond and, if relevant, schedule discovery (up to 30 minutes).
5. Complete qualification. Record stage in the lead record.
6. Recommend: free evaluation follow-up, paid pilot, integration support,
   self-serve only, or no engagement.
7. For paid work: send proposal, obtain legal/commercial approvals,
   then invoice per INVOICING_AND_PAYMENTS.md.
8. Do the scoped work. Deliver the report.
9. Record outcome: quoted/contracted/invoiced/collected, win or loss reason.

## Response templates

Rules for every template: no fabricated availability, customers,
testimonials, guarantees, or SLAs. No request for secrets or raw datasets.

### Initial acknowledgment (system email already exists via Brevo flow)
"Thank you for contacting Biforax. Your inquiry [REF] has been received.
We review technical inquiries personally and reply to the email you
provided. Please do not send credentials, private datasets, or confidential
documents through this form."

### Technical discovery invitation
"Thanks for describing [PROBLEM]. A 30-minute discovery call would let us
check fit before anyone promises anything. Questions we will cover:
current engine and version, vector count and dimensions, recall and memory
today, target thresholds, hardware, and growth. Aggregate numbers are
enough; please do not bring raw private data or credentials."

### Request for missing workload information
"To assess fit we still need: [LIST from questionnaire Part B].
Ranges are acceptable. Mark anything unknown as unknown."

### Evaluation instructions (self-serve)
"Use the documented benchmark path on your own hardware: [links].
Record engine build, config, dataset shape, recall method, and memory
measurement method. Share aggregate results only. We can review them on a call."

### Pilot proposal delivery
"Attached is a scoped proposal for one workload: [SUMMARY].
The fee covers the evaluation and report. It does not guarantee a
performance result. Acceptance criteria are fixed in the proposal before
benchmarking. No payment is due until the agreement steps complete."

### Proposal follow-up (one polite nudge, then archive)
"Checking whether the pilot proposal still fits your timeline.
If not, a short reply helps us close the loop."

### Pilot completion
"Your findings report is attached: [REF]. Headline measured results:
[NUMBERS WITH METHOD]. Follow-up options, only if the data supports them:
[none / integration scoping]."

### Integration offer
"Based on the evaluation, integration work could cover: [VERIFIED ITEMS
from SERVICE_OFFERS.md]. Rust-only index construction is a known boundary.
A written statement of work would confirm scope and price before we start."

### Unsupported workload
"Based on [REQUIREMENT], Proxicord is not a fit today because
[verified limitation]. We would rather say this now than after a pilot.
Public dataset results and docs: [LINKS]."

### Unsuccessful benchmark outcome
"The measured result at the agreed operating point was [RESULT vs TARGET].
By the pre-agreed criteria, this pilot did not meet the performance target.
The full report shows the method and raw references so you can verify.
No follow-on engagement is proposed on this evidence."

### Polite rejection
"Thank you for considering Biforax. We cannot take this on because
[SCOPE/REQUIREMENT] is outside what we can deliver safely.
We are not able to offer [ITEM]. The open-source engine and docs remain
available at [LINKS]."

## Privacy

- Minimize stored data. Never store secrets or raw customer datasets.
- No promotional mailing-list enrollment from inquiries.
- Deletion requests: reply by email, delete the inquiry and lead records,
  confirm in writing. Retention target: delete closed/lost lead detail
  after 24 months unless a contract or law requires retention.
- Logs must not contain inquiry message bodies or email addresses beyond
  hashed identifiers already used by the contact store.
