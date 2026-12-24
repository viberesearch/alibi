# Fact Status, Duplicates and Ambiguous Dates

How a fact gets `confirmed`, `partial` or `needs_review`, how duplicate receipts are found and merged, and how a printed `05/02/2026` is read. Code: `alibi/clouds/collapse.py`, `alibi/clouds/review.py`, `alibi/clouds/dedup.py`, `alibi/normalizers/dates.py`.

## Status is derived, not remembered

Every path that builds a fact from a cloud (ingest of a new document, `recollapse_cloud`, `move_bundle`, reconcile, re-extract, API and CLI recollapse) goes through `alibi.clouds.review.collapse_cloud`. It collapses the cloud, applies the vendor identity's canonical `vendor_key`, and sets the status from what is stored. The result no longer depends on which document was ingested last.

| Status | Meaning |
|--------|---------|
| `confirmed` | The documents corroborate each other (multi-bundle confidence >= 0.8) or the cloud holds one document with nothing flagged. |
| `partial` | A multi-bundle cloud with confidence 0.5 to 0.8: amounts agree but the vendor or the time is not corroborated. |
| `needs_review` | Items do not match the printed total, the date is missing, unreadable or implausible, or the owner marked the item names unreliable. |

### Corroboration (`confirmed` versus `partial`)

Confidence of a multi-bundle cloud (threshold 0.5 to collapse, 0.8 to confirm):

- 0.3 vendor corroborated: names agree, or the bundles share a registry identity (`vendor_corroborated`, from `exact_vendor_identity_id`: a registration number, or a label the owner linked with `link_vendor_label`), or the slip pays the receipt plus a tip, or a card slip naming only the acquirer pays exactly the receipt's total within 20 minutes of it on the same day.
- 0.4 all totals agree. A tip item closing the gap between receipt and slip counts the same.
- +0.2 when two bundles of one type print the same total, date and minute, with the vendor corroborated: a second photo of one receipt is corroboration. Two unrelated shops printing one total in one minute stay uncollapsed.
- 0.2 for more than one bundle type (receipt and slip).

### Review reasons (`needs_review`)

`cloud_review_reasons` looks at the stored extraction of every document in the cloud (`documents.raw_extraction`) and the fact's own items:

- **Items far from the total, flagged or not.** A fact with priced items whose sum misses every sum its documents' printed figures allow (`expected_item_sums`: the total; the total less the printed tax; plus a printed bill-level discount; both) by more than 10 percent (`ITEMS_MISMATCH_PCT`) gets "items do not match the printed total". The flag is not needed: a re-ingest from YAML rebuilds `raw_extraction` without it, and a join of documents never wrote it. Tip, service and fee items count as items. A fact without priced items is not affected by this rule. Printed figures of any one document of the cloud may reconcile the items. Three more figures count when the extraction left its `tax` or `discount` field empty: a tax or service charge that the OCR text prints on its own line (TPS, TVQ, HST, GST, VAT, service, tip) and that equals the gap, alone or as a sum of up to three (Quebec TPS plus TVQ, 12.5 percent service on top of the items); a discount or coupon line of the document's own line items that collapse left out of the fact's items; and, for a refund, the amounts judged without their signs. A price on a line that names no tax does not close a gap.
- A document flagged at ingest (`_cv_needs_review`) keeps the flag only when the fact's items fail `cross_validate_receipt` (sum more than 50 percent off the total, or far fewer items than the OCR has amount lines and a sum that does not match the total) or the sum is more than 10 percent off (judged the same way, with the printed tax and discount of the cloud's documents). A flag on a receipt whose items add up to its total is dropped.
- Ingest writes that flag for every document whose own items fall short of its printed total, not only for the worst mismatches: the item sum more than 10 percent off every sum the document's own printed figures allow (the total; the total less the printed tax for net-priced items; plus a printed bill-level discount; `expected_item_sums`), or fewer items than the receipt declares with a sum that does not agree (`CrossValidationResult.items_incomplete`). Without it a fact built from such a document (the kept photo of a pair, or items that lost lines) carried no persisted evidence, and the derivation could never flag it. A fact whose items reconcile with the total drops the flag again, so the flag only decides when the fact's items still fall short. Documents ingested before this rule have no flag: re-ingest them (or re-run `lt reingest`) to write it.
- The amount-line count (VAT tables, weights, `qty x price` rows and RU/KZ fiscal fields all look like money lines) is only a reason when the sum also disagrees: `cross_validate_receipt` takes the sum as the stronger evidence (within the larger of 0.05 or 1 percent of the total).
- A flagged document with no items at all stays flagged. A missing, unparseable or implausible date (`_date_missing`, `_date_unparseable`, `_date_out_of_range`) flags the fact when the fact has no date, or the implausible one.
- Another photo of the same receipt that is clean clears a flagged photo: the fact's items come from the kept photo.

- **Unreliable item names.** A document whose YAML carries `items_unreliable: true` (and optionally `items_unreliable_reason: "..."`) holds the fact at `needs_review` with that reason (default "item names are unreliable"). See below.

Items are judged as stored on the fact, not as rebuilt from atoms: a repaired fact's items may no longer match its atoms.

### Unreliable item names (`items_unreliable`)

Some OCR readings hallucinate the item names and cannot be repaired (the photo is gone), while the amounts may be right. The owner (or a repair) writes `items_unreliable: true` and `items_unreliable_reason` as top-level keys of the document's `.alibi.yaml` and re-ingests it. The YAML stays the source of truth: every re-collapse reads the keys from `documents.raw_extraction` and sets `facts.items_unreliable` (migration 048), so a re-ingest keeps the mark and removing the keys restores the fact. Any marked document of the cloud marks the fact.

The fact keeps its items and amounts and is held at `needs_review`. Its items stay out of everything item-level:

- `item_stars` (the analytics mirror: dashboard, Datasette canned queries, item analytics) leaves the fact out when it is built or refreshed.
- The view `reliable_fact_items` is `fact_items` without those facts. Enrichment candidate queries (categorize, comparable names, units, brand and barcode passes, product resolution and the product cache), the learning aggregation, history lookups (canonical unit and comparable name, vendor name lists), cross-fact item lists and CSV and anonymized exports, spend and price analytics, predictions, budgets, search, MCP tools and the monthly report select from it.
- The analytics-stack export sends the fact without its items.

Item-name search (`search_facts`), `list_fact_items` without a `fact_id`, the search facets, the correction analytics and the owner-correction propagation to same-name items select from the view too.

Still reading `fact_items` on purpose: the fact's own detail and item list, `list_fact_items` with a `fact_id`, a document's own line items (`get_document_line_items`), the Obsidian note, the raw `fact_items` table in Datasette, and the correction and reconcile tools, so the owner sees and can edit what was read.

`lt facts recompute-status [--apply]` re-derives every fact's status (in-memory re-collapse for corroboration, stored items for review) and writes only `facts.status`. `alibi.services.facts.review_reasons(db, fact_id)` returns the reasons of one fact.

A plain re-collapse also carries the previous fact's `eur_rate` when currency and date are unchanged, and otherwise resolves it from the rate cache (no network).

## Duplicate receipts

`lt facts dedup` groups facts by exact date, total and currency with a compatible vendor, then decides each pair (`decide_duplicate`):

- MERGE needs a signal that the two are one purchase: a zero-item twin that is not a card slip, or price overlap >= 0.5 on at least two distinct prices. Both need event times within 5 minutes when both are known. A one-item receipt's overlap equals its bucket key, so it never merges (two 550 coffees on one day, 8 hours apart, are two purchases).
- A perceptual-hash match is not a signal: dHash collides for different receipts photographed on white paper (on prod, 2,387 of 2,402 pairs within distance 6 were different receipts). It only adds a note to a REVIEW reason.
- A zero-item twin that is a card slip is REVIEW: join it to its receipt's cloud (`correction.move_bundle`) rather than delete it.

Applying a MERGE (`--apply`) attaches the redundant twin's documents to the keeper's cloud and drops only the redundant fact row: both photos stay on one fact, the keeper's items are untouched and annotations move to the kept fact. `--delete-redundant` removes the redundant document chain instead; it refuses when the redundant twin holds a card slip the keeper lacks. `dedup_after_batch` (off by default) uses the attach mode.

`lt facts duplicate-photos` lists pairs, not groups. A pair is reported when the files are identical, or the photo hashes are within the distance and the stored OCR readings agree (`same_document.compare` both ways: total, date and time anchors, no foreign dates, 60 percent shared facts). Pairs are never chained.

## Ambiguous dates

`disambiguate_date` resolves `05/02/2026` in this order: rule 0 a template hint; rule 1 a reading in the future is dropped when the other is not; then the printed convention of the document's country: day first everywhere except `US` (month first); `CA` prints three orders and has its own rule ([US_RECEIPTS.md](US_RECEIPTS.md#canada-round-9)); an unknown country keeps the proximity rules, except that a dot-separated date (`03.01.2026`) is always day first. The photo's file date only breaks ties when no convention applies, so one receipt scanned twice gets one date. A country that comes only from the inbox folder default (`country_basis: folder`) is a guess and does not count. Already-ISO and month-name dates are never touched.

## Re-ingest guard

`lt reingest` after the source file changed compares the new reading with the stored one (see [INTERFACES.md](INTERFACES.md)). A PDF is read through its text layer (no text layer: refused as unreadable). When no document sits at the path but another path's document has the same bytes, the other file must be gone (a move); if it still exists this file is a duplicate and the re-ingest is refused so the other document is not rebuilt away. If it is gone the document's path is updated in place and nothing is rebuilt (unless the YAML was edited too).
