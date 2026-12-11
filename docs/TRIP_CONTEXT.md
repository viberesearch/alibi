# Trip Context and Legacy Jurisdiction

> Passes that settle a document's country after ingestion. Inference itself is
> in [MULTI_COUNTRY_RECEIPTS.md](MULTI_COUNTRY_RECEIPTS.md).

## Trip context after a batch

At ingestion only the facts stored so far can serve as neighbours, so the
first documents of a trip got no country (one Cyprus receipt ended with
country `None` and currency `''`). `reapply_trip_context()` in the same module
runs once new documents are stored:

- `lt process` calls it at the end of a run that stored at least one new
  document and prints how many documents were updated or skipped.
  `lt maintain trip-context` runs it on demand and lists them; `-n` previews
  the changes without writing.
- The upload paths run it after each stored document: the API (`/process`,
  `/process/group`; once per request for `/process/batch`), so the Telegram
  bot too, the watcher daemon and MCP. The entry point is
  `alibi.services.ingestion.refresh_trip_context`; one pass runs at a time in
  a process. It is advisory: a failure is logged and the upload still
  succeeds. A pass over 652 documents takes about 1.3 s.
- It looks only at weak documents that have a date: `country_basis` `script`
  or `folder`, or no basis and no country. A document with a country but no
  basis was ingested before `country_basis` existed (2026-11-10) and got its
  country from VAT or address evidence, so it is left alone. `fiscal_qr`,
  `document`, `manual` and `trip` documents are never touched. The basis,
  country and currency are read from the `.alibi.yaml`.
- A document whose `.alibi.yaml` changed since it was last ingested (its hash
  differs from `documents.yaml_hash`) is skipped: the owner's edit is waiting
  for `lt reingest --scan`, and the pass must not overwrite it. A document
  with no YAML file is also skipped, so a later re-ingest cannot revert a
  DB-only change. A skip is reported only when the pass would otherwise have
  changed the document's country or currency, so documents with no trip
  evidence or anchored by a strong document do not add noise.
- Evidence is facts that do not rest only on weak documents, so two script
  guesses cannot vouch for each other and the result does not depend on the
  order of the documents. Thresholds are the ones above.
- Documents and facts linked through a purchase (a cloud) change together,
  and only when every document is weak and all get the same trip country. A
  fact that also rests on a strong document keeps its country and currency,
  and its weak documents and their atoms are left as they are.
- Each fact's currency is decided once: it follows the documents that carried
  the fact's current currency. A currency printed on a document (a card slip
  in EUR on a KZ trip) is never overwritten. If a document's currency would
  follow the trip country while its fact keeps a printed currency (a
  Cyrillic receipt next to an EUR slip on an EUR fact), the purchase is left
  unchanged and reported: a KZ document priced in RUB, or a KZT receipt on an
  EUR fact, would be wrong, and `trip` would make the pairing permanent.
- A changed document gets `country_basis: trip`. Only the `country`,
  `country_basis` and `currency` lines of the `.alibi.yaml` are rewritten
  (comments and other lines are kept) and the file is tracked for YAML git
  versioning. Then one transaction updates `documents.raw_extraction` and the
  stored hash (so the next run does not read it as a manual correction), the
  document's atoms and its facts (country, currency, `eur_rate`);
  `item_stars` are refreshed after. A failed YAML or DB write restores the
  group's YAML files and the pass goes on with the next purchase.
- A document counts as updated only when its country or currency changed. A
  script guess that the trip confirms gets basis `trip` and is reported as
  confirmed, not updated.
- The service entry point is `alibi.services.maintenance.reapply_trip_context`.
  The watcher and the API do not run the pass; use the command after a bulk
  upload.
- The notice "country X not applied to IMG_nnnn.jpeg, it prints GBP" names
  the document and is logged once per process (later passes log it at debug
  level). A currency symbol counts as printed only when it occurs twice or
  more, once on a line with a total word (TOTAL, ΣΥΝΟΛΟ, ИТОГ, AMOUNT), or
  once as the symbol of the price that ends a line (`Латте 3.50 €`);
  a single `-£0.80` in an item name is an OCR misread, not a currency. Two
  such misreads still look like a printed currency; fix the YAML.

## Legacy documents: `lt maintain jurisdiction`

Documents ingested before 2026-11-10 have no `country_basis`. Nobody re-read
their country, so a country set by an old rule stays: the product word
"TURKEY" made Cyprus receipts Turkish (TRY), a Greek-letter shop Russian, and
"Polska" on a milk label Polish. `rederive_legacy_jurisdiction()`
(`alibi/processing/legacy_jurisdiction.py`) runs today's rules over every
document whose YAML has no basis:

- A `document` or `fiscal_qr` result is written with its basis. A country that
  changed takes the currency of the new country (a Limassol receipt stored as
  TR/TRY becomes CY/EUR, and its fact's `eur_rate` is re-stamped); an
  unchanged country keeps its currency and only gains the basis.
- A script-only result is written only over an empty country, or over a stored
  TR with no Turkish cue.
- No result at all clears a stored TR (the old rule matched the product word
  only). Any other stored country stays: its evidence (a province code, a VAT
  number, a folder) may be invisible to the rules. A cleared document is weak,
  so `reapply_trip_context` can give it the country of its days.
- Documents of one purchase change together, and only when they agree on the
  country; a strong document of another country, a pending YAML edit or a
  missing YAML skips the purchase (reported, nothing written). Writes use the
  trip pass's all-or-nothing writer. Running it twice changes nothing.
- It is not run automatically. Rehearse on a copy of the database and YAML
  store, read the `-n` listing, then run it once; run `lt maintain
  trip-context` after it. The service entry point is
  `alibi.services.maintenance.rederive_legacy_jurisdiction`.
