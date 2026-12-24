# Extraction, YAML Intermediaries and Stage 3

How alibi treats documents: any type is accepted, every extraction writes an editable `.alibi.yaml`, and Stage 3 of the extraction pipeline runs locally or in the cloud. Moved from the repository README; see [ARCHITECTURE.md](ARCHITECTURE.md) for the full pipeline.

## Document-agnostic by design

Alibi works with whatever you have. A single POS slip records the amount and vendor. A receipt adds item-level detail. A bank statement confirms the transaction from the bank's side. When multiple documents describe the same purchase, they validate each other and collapse into a single fact with richer data -- each document type is another dimension, not a duplicate. The system never requires a specific document type; one is enough, several are better.

## Human-editable YAML intermediaries

Every processed document produces a `.alibi.yaml` file in the YAML store, at `<yaml_store>/<user_id>/<document_type>/<file stem>.alibi.yaml`; the document's DB record keeps that path. Its `_meta` records the source path and file hash, which tie the YAML to its document. When another document with the same file name already holds that path, the YAML is written as `<file stem>.<first 8 hex of the file hash>.alibi.yaml`. This YAML file is the single source of truth between the document and the database:

```yaml
document_type: receipt
vendor: Alphamega
vendor_vat: "10XXXXXXY"
date: "2026-03-01"
currency: EUR
total: 45.67
subtotal: 43.25
tax_total: 2.42
payment_method: card
line_items:
  - name: Organic Milk 1L
    quantity: 2
    unit: l                  # measurement dimension (l for liquids, kg for weight, pcs for counted)
    unit_quantity: 1.0       # package size in unit dimension (1.0L) — enables EUR/L comparison
    unit_price: 2.35
    total_price: 4.70
    tax_rate: 5.0
    brand: ""                # filled by enrichment cascade
    category: ""             # filled by enrichment cascade
    product_variant: ""      # subcategory: "3%" for milk fat, "L" for egg size
    barcode: ""              # detected from receipt or photo
```

If the extraction got something wrong, you edit the YAML (it is designed to be human-readable) and re-run `lt process` — the updated values replace the previous database records. The `unit` + `unit_quantity` pair is key to comparison: `unit` is the measurement dimension (`l` for liquids, `kg` for weight, `pcs` for counted items) and `unit_quantity` is the package size in that dimension. This enables `comparable_unit_price` (e.g., EUR/L across different milk brands and package sizes). This gives you full control over your data without needing to understand the database schema.

### Confirmed values on a line item

A re-ingest rebuilds the items from the YAML, so a value that lives only in the DB would be lost. When a person confirms an item (the review confirm in the API, CLI and bot, `lt enrich apply-coherence-fixes` including the same-name rows it propagates to, or a TablePlus edit picked up by the snapshot), alibi writes the values into that item's line:

```yaml
  - name: Organic Milk 1L
    brand: Farm Fresh
    category_path: food > dairy > milk
    comparable_name: milk
    confirmed: [category_path, comparable_name, brand]
```

- `confirmed` names the fields a person decided, from `category_path`, `comparable_name`, `brand`, `category`. On ingest those values are used and the item is stamped `user_confirmed`, so enrichment passes leave it alone. Other names are ignored with a warning.
- `category_path` and `comparable_name` are read only when listed in `confirmed`. A `category_path` outside the current taxonomy, or a blank `comparable_name`, is dropped from `confirmed` with a warning. A listed `brand` or `category` may be blank ("this line has no brand").
- A hand edit counts as confirmed only when the field is added to `confirmed`.
- Only a person or `confirmed_fields.py` can add `confirmed`: when an extraction writes a new YAML, a `confirmed` or `reconciled_from` key in the model's output is dropped with a warning.
- Reconcile's repaired line totals are written the same way: the line gets the new `total_price` and `unit_price`, and `reconciled_from: {total_price: ..., unit_price: ...}` keeps the numbers it replaced.

The line is edited as text, so comments and formatting stay; the DB's YAML hash is updated with the file, so the watcher and `lt reingest --scan` do not treat the write as an edit. Nothing is written while the YAML has edits not yet ingested, or when the item's line cannot be identified; those items are logged (and listed by `apply-coherence-fixes`). Code: `alibi/services/confirmed_fields.py`.

### Historical checks at ingest

When a document is ingested, `apply_historical_corrections` compares it with earlier data (details and rules in [VENDOR_IDENTITY.md](VENDOR_IDENTITY.md)). It does not rewrite the YAML, and it keeps what history supplies apart from what the document prints:

- A phone, website or VAT known for the vendor from earlier documents goes to `_enriched` (diagnostics), not into `vendor_phone`, `vendor_website` or `vendor_vat`; the atom and identity details hold printed values only.
- A line item is respelt only as a one-word OCR typo (look-alike letters, same length; not a plural or another product) of a name the same vendor's facts already carry on two or more rows; short words (CASH, HAZE) and lines with `confirmed` are left as printed.
- The header parser reads a Cypriot phone alone on its line below the address (`Limassol` / `96746414`, eight digits starting 2 or 9, within the first ten header lines, before any registration line, not after a No/ID/Terminal label). An email line in the header is neither address nor website.
Finding the line. A newer atom carries `line_index`. For an older one the writer tries, in order: the atom's name (then the name the fact item has now, since a person may have renamed it), a close name with the same total and quantity (ingest may respell a name from history), the atom's barcode, unit quantity, unit, unit price and tax rate when several lines fit, and, for atoms that cannot be told apart and get the same values, the lines in order. A line that only modifies the one before it ("no sour cream"), an atom without a price, and two atoms that fit one line are never written; the item is reported with the reason.

Two photos of one receipt: when the photos are equally faithful to the printed total, collapse keeps the one with confirmed lines; when a better transcription wins, it carries each confirmation of the dropped photo to its line with the same name and total (nothing is invented when no line matches).

### Removed lines and fixed facts in the YAML

A fact and its items are rebuilt from the atoms, and the atoms from the YAML, so a change that lives only in the DB comes back with the next re-collapse or re-ingest. Two more kinds of change are written back:

- **A removed line** gets `excluded: true` (and `excluded_reason`). The atom stays, so the other lines keep their `line_index`, but collapse and reconcile leave it out of the fact. Deleting an item (`delete_fact_item`, `lt db cleanup-duplicates`, the garbage cleanup) flags the line of its atom and of the same line on the other photos of the receipt (same total and the same name, or, without one, the only line of that photo with the same total and a close name, unless the deleting photo has that line too), and logs a `deleted` correction event. `cleanup-duplicates` flags nothing for a cross-document duplicate: collapse drops that copy itself, and a flag would also hit the copy that stays. A line whose name collapse already skips as no product (`is_non_product_name`: tax, payment, value and total lines, `PURCHASE`, `SALE`, discounts without a price) needs no flag. `Qty:0,375 @ 2,30 each` and tax lines are skipped only without an amount, because the OCR prints a weighed item whose name it lost that way, with its total. If the YAML cannot take the flag (no YAML, edits not yet ingested, an ambiguous line) the atom is still flagged, the item is reported, and a re-ingest of that document would restore the line.
- **Unreliable item names** are marked with the top-level keys `items_unreliable: true` and `items_unreliable_reason` (an owner or repair edit, then `lt reingest`). The fact keeps its items and amounts at `needs_review`, but its items leave item-level analytics and enrichment; see [FACT_STATUS_AND_DEDUP.md](FACT_STATUS_AND_DEDUP.md).
- **A fixed vendor, date, time or country** (`update_fact`, `correct_vendor`) is written to the document's top-level key and to its atom. The document is the first whose patched atoms make a simulated collapse show the value; when one photo renamed alone would leave the cloud without a shared vendor, the photos that agreed are patched together. A fixed amount is not written back.

- **Only edits can write these keys.** `write_yaml_cache` (and re-extraction, for the lines) drops `confirmed`, `reconciled_from`, `excluded`, `excluded_reason` (lines) and `items_unreliable`, `items_unreliable_reason` (document) from an extraction, so a model or text on the photo cannot set them.

### Re-extraction

`lt enrich reextract` replaces a document's line items with a new reading of its cached OCR text. The confirmed and removed lines of the old atoms move to the new line with the same name and total (else the only line with the same total and a close name); the report lists any that found no line. The new list is written to the YAML as text (other keys and comments stay), the hash, the item atoms and `raw_extraction` change in one transaction, and a document whose YAML has edits not yet ingested is left as it was and reported. `--no-yaml-sync` is refused for a document with confirmed or removed lines; without them it runs and the report lists the documents whose YAML now differs from the DB.

## Stage 3: Local vs Cloud

The extraction pipeline's Stage 3 (LLM correction) supports two backends:

| | Local (Ollama) | Cloud (Gemini) |
|---|---|---|
| Model | qwen4:35b-a3b (gemma4:12b-mlx before 2026-12-05) | Gemini 3.5 Flash |
| Cost | Free | ~$0.001/doc |
| Speed | 2-5s | 0.5-1s |
| RAM | ~25-28GB (gemma4:12b-mlx ~8GB) | None |
| Privacy | Full | Product names only (no PII) |
| Config | Default | `ALIBI_GEMINI_EXTRACTION_ENABLED=true` |

Most documents (64%) are handled by the heuristic parser alone, making Stage 3 a fallback for complex/unusual documents.

## Items that must add up to the total

The printed total is the check on the item list at four points:

- **Parser confidence.** `line_items` confidence is `min(1, n/3)`, lowered to 0.5 when the parsed items add up to more than the total (beyond a printed discount). A receipt whose 27 spurious items scored 1.0 skipped the LLM; now the LLM sees the items, the total and the sum. Items adding up to less than the total keep the old score (an unitemised service charge or tip explains it).
- **RU/KZ fiscal layouts** (`fiscal_receipt.py`). Per-item 54-FZ attribute lines (`ОПЛАТА КРЕДИТА`, `ПЛАТЕЖ`, `НАС не облагается`) do not end the item list; `qty x price` with the total alone on the next row (`=690,00`, or a bare amount equal to qty x price) is one item. Two or more fiscal items replace the generic ones only when they add up at least as close to the total.
- **Micro-prompt merge** (`micro_prompts._reconcile_line_items`). The LLM used to overwrite parser quantity and prices, and the longer list won. With a printed total, when the merged items do not add up and exactly one other candidate does, that one is used: the parser items (numbers kept, LLM names and categories added), or the LLM items. With no total, or when the merge adds up, nothing changes. Replies are logged at DEBUG (`LLM reply model=...`).
- **Card slips.** A document reclassified to (or typed) `payment_confirmation` whose items are all junk (`Комиссия за операцию`, `Сумма (Руб)`, bank text, `T.GIDA`) gets `line_items: []`; `select_item_atoms` also skips such items on `payment_record` bundles, so a slip never competes with the basket. Real items, tips and one-item purchases are kept.

`item_verifier.verify_items` returns `flags` and `corrections` indexed into the list it leaves (garbage rows removed); `removed_indices` stays in original coordinates. NaN and infinity in item numbers count as missing.

Parser rules (amounts, times, dates, slips, service charge): [PARSER_RULES.md](PARSER_RULES.md).

## Rows that print their own check

Without a known table layout, rows printing quantity x price = total (`Cola 2 x 1.50 3.00`) are read as the item list when every such row multiplies out and together they sum to the printed total, and no other priced line stands above them or before the total (`_extract_checked_rows`). A discount on the whole order (`Take away 20% -20% -3.00`) becomes a negative item, category `adjustment > discount`, unless the receipt has a labelled discount, which stays in the `discount` field (`_record_order_discount`).
