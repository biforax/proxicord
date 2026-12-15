# Invoicing and Payment Collection — Process Design

Status: **PENDING AUTHORIZATION**. No live payment is activated.
No GSTIN, PAN, registration, or bank details exist in this document.
Placeholders only. Complete from verified records after legal/CA review
(see CONTRACTING_READINESS.md).

## Existing infrastructure inspection

- Searched C:/frontend and C:/biforax source for Razorpay: no references
  found at inspection time (2026-12-15). No payment route is active.
- Conclude: no reusable payment infrastructure. Do not invent one
  in this phase. Re-inspect before any future payment work.

## Lawful payment flow (design only)

1. Customer approves written scope (proposal).
2. Authorized contracting party executes the agreement.
3. Authorized invoice is issued from the template.
4. Customer pays by an approved method to the contracting party's account.
5. Payment is independently verified (bank/provider confirmation,
   never the customer's claim alone).
6. Work begins per agreed terms.
7. Deliverables are recorded against the invoice.
8. Any balance is invoiced and reconciled the same way.

## Rules

- Never trust client-supplied payment status, roles, or approvals.
- Never mark an invoice paid from a form field or screenshot alone.
- Do not charge GST or claim exemption until applicability is verified.
- International receipts: confirm provider support, foreign-exchange
  requirements, and export documentation with the CA before accepting.
- Keep invoice numbers sequential and unique per authorized series.
- Record refunds as credit notes, not edits to a issued invoice.

## Revenue classification (for lead tracking)

Estimated opportunity value → quoted → contracted → invoiced → collected.
Only verified received funds count as collected revenue.
