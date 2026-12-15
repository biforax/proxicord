# AGPL Commercial Licensing Review — Preliminary

**Preliminary technical review only. Not a legal opinion.**
Qualified legal review is required before any customer commitment.

Sources: root `LICENSE` (AGPL-3.0), `Cargo.toml` (`license = "AGPL-3.0"`,
`publish = false`), `THIRD_PARTY_NOTICES.md`, GNU AGPLv3 text and GPL FAQ
(gnu.org/licenses/agpl-3.0, gnu.org/licenses/gpl-faq).

## Verified facts

- Root licence: GNU Affero General Public License v3.
- Python package metadata: `AGPL-3.0`. npm package metadata: `AGPL-3.0`.
- Vendored crates: rho-acceleration-engine and bmp-common are
  MIT OR Apache-2.0. biforax-failsafe-engine declares no licence metadata
  in THIRD_PARTY_NOTICES.md. Verify before redistribution.
- Dependencies are mostly MIT/Apache-2.0, with Unicode-3.0, CDLA-Permissive,
  ISC, BSD, Unlicense, 0BSD, and an LGPL-2.1-or-later option (r-efi).
  See THIRD_PARTY_NOTICES.md for the full list.
- Contributor ownership and copyright assignments were not audited here.
  Do not claim a separate commercial/dual licence exists until the rights
  holder situation is verified.

## What AGPL-3.0 generally permits

- Use, including commercial use, internally.
- Charging for engineering services (integration, support, evaluation).
- Charging for distribution (copies/support), within licence terms.
- Internal use does not by itself trigger source publication duties.

## What AGPL-3.0 generally requires

- If you convey (distribute) the program or a modified version, provide
  Corresponding Source under the licence terms (sections 4–6).
- Section 13: if you modify Proxicord and users interact with your modified
  version remotely through a network, you must prominently offer those
  users the Corresponding Source of your modified version at no charge.
- Keep notices and licence text with distributed copies.

## Proprietary integration — careful points

- Separate process: pipes, sockets, and command-line arguments are normally
  used between two separate programs (GNU GPL FAQ). Linking into one
  shared-address-space program usually means one combined work.
- Separate process does NOT automatically eliminate copyleft duties.
  The line depends on the mechanism and semantics of communication,
  and is ultimately a legal question.
- Aggregation (separate independent works on one medium) does not extend
  AGPL to the other works by itself (GPL FAQ / GPLv3 definition).
- Do not tell a customer "run it as a separate process and AGPL never
  applies". Present the facts above and refer them to their own counsel.

## Service model implication

- Selling evaluation and integration labour is compatible with AGPL in
  general terms. The software itself remains AGPL-3.0 for every recipient.
- Biforax must not promise customers rights Biforax cannot grant
  (e.g. proprietary relicensing) until rights are verified.

## Questions for qualified legal review

1. Who holds copyright in each component, including vendored crates?
2. Is biforax-failsafe-engine's missing licence a redistribution risk?
3. Can Biforax offer a separate commercial licence at all? To whom?
4. What must a hosted pilot deployment disclose under section 13?
5. Any contributor, employer, or university claims on the code?
6. Notices needed in Python/npm distributions for Unicode-3.0 etc.?

No relicensing was done in this phase. Licence duties stay in all docs.
