# Features

Feature inventory by area: extraction, data model, enrichment, analytics, privacy and adaptive learning. Moved from the repository README. For the system design see [ARCHITECTURE.md](ARCHITECTURE.md); for the enrichment cascade see [ENRICHMENT.md](ENRICHMENT.md).

## Extraction
- Human-editable YAML intermediaries (`.alibi.yaml`) -- edit and re-ingest to correct data
- 3-stage hybrid pipeline: OCR -> heuristic parser -> conditional LLM
- Per-item extraction: quantity, unit, price, brand, category, tax, barcode
- Product variant extraction: fat %, egg size (L/M/S), organic, light, strained, unsalted
- Cash flow tracking: amount tendered and change due (when payment_method=cash)
- Folder-based document routing with country/vendor/type inference from directory structure
- Multi-language OCR with fallback models for non-Latin scripts (Greek, Russian, CJK)
- POS system signature detection (16 systems) to bootstrap vendor templates
- Image optimization on ingest (EXIF stripping, resize, compression)
- Duplicate detection: file hash + perceptual hash (candidate only; agreeing OCR readings decide) + price-overlap fact dedup that attaches both photos to one fact
- Barcode detection from receipt photos (EAN/UPC/QR via pyzbar)
- CSV and OFX import for bank statements and transaction data

## Data Model
- Atom-Cloud-Fact pipeline: observations -> probabilistic clusters -> confirmed events
- Cross-document matching (receipt + payment confirmation + bank statement = one fact)
- Split payment detection: multiple payment methods summing to one transaction
- Vendor identity resolution (VAT number, tax ID, fuzzy name matching)
- Vendor template learning with reliability tracking (6 learned fields per vendor)
- Annotations: open-ended key-value metadata on any entity (tags, notes, product attributes)
- Budget system: scenarios with parent/child categories, variance tracking, period-based alerts

## Enrichment
- 8-tier cascade: historical -> Open Food Facts -> UPCitemdb -> GS1 prefix -> fuzzy name -> local LLM -> Gemini -> Anthropic
- Combined local pass (`lt enrich all`): fills unit, comparable_name, category and attributes in one LLM call per vendor batch (~4x fewer round-trips), with single-field fallbacks
- Cross-language product comparison via `comparable_name` (e.g., "ΓΑΛΑ ΠΛΗΡΕΣ" -> "whole milk")
- **Comparable-name canonicalization**: `tidy-comparable-names` strips leftover size/pack tokens deterministically; `propose-name-merges` / `apply-name-merges` cluster semantic duplicates (synonyms, singular/plural, OCR garble) by embedding similarity within each unit, human-review-gated (never auto-merges)
- **Product state facet**: a controlled vocabulary (fresh / frozen / canned / dried / cured / pickled / roasted / cooked) written into each item's `attributes`, distinguishing forms of the same food the unit alone can't — fresh vs canned artichokes, raw vs roasted cashews, fresh vs smoked salmon (`lt enrich states`)
- Flexible per-item `attributes` JSON (size, fat %, organic, free-range, lactose-free, state, ...) filterable/groupable independently
- **Jev category review** (opt-in, `lt enrich review-jev`): Typesafe's hosted Jev decision model re-reads assigned categories, 32 products per call, and writes conflicting or more specific answers to a review file; nothing changes until you approve entries (`apply-coherence-fixes`). Sends only the item line, comparable name, brand and store
- Enrichment provenance tracking with user feedback loop (confirm/reject via Web UI or Telegram)
- Cross-vendor barcode matching (shared EAN/UPC propagation)
- Nutritional tracking: joins purchased items with OFF product data for per-item nutritional estimates
- Open Food Facts contribution: optionally submit enriched products back to OFF
- Scheduled enrichment daemon: automatic background processing on staggered intervals

## Analytics & Comparison
- **Item-as-star analytics** (`item_stars` mirror + `lt items`): a denormalized per-FactItem view for fast aggregations — average comparable price by product/vendor/category (`avg-price`), price trends over time (`trend`), basket composition (`basket`); always grouped by `comparable_unit` so EUR/L is never blended with EUR/piece; rebuilt on collapse and after bulk enrichment (`rebuild`)
- **Cross-vendor price comparison**: `comparable_unit_price` normalizes to EUR/kg, EUR/L, EUR/pcs across vendors and package sizes
- **Price factor analysis**: discovers price drivers from data (brand premiums, organic markups, vendor pricing strategies)
- **Product variant comparison**: compare 3% milk vs 1.5% milk, L eggs vs M eggs across vendors
- Subscription detection (k-means on recurring amounts with period classification)
- Anomaly detection (statistical outlier detection with baseline drift and severity scoring)
- Correction confusion matrix: self-diagnostics showing which extraction fields need improvement
- Location analytics (spending heatmap, branch comparison, nearby vendors)
- Period comparison (month-over-month, year-over-year, category trend analysis)
- MindsDB predictors (spending forecast, category classification)
- All data accessible via MCP for LLM-powered natural language analytics

## Privacy & Data Control
- **5-tier data masking** (T0-T4): amounts hidden/rounded/exact, vendor=category/name, dates=month/exact, line items included/excluded, provenance included/excluded
  - CLI: `lt export masked output.json --tier 2`, API: `GET /api/v1/export/masked/transactions?tier=2`
- **3-level anonymization export**: categories_only (safe for any external use), pseudonymized (consistent fake names, shifted amounts, preserves patterns), statistical (aggregates only)
  - CLI: `lt export anonymized data.json --level pseudonymized --key-file key.json`, API: `POST /api/v1/export/anonymized?level=statistical`
- **Cloud AI masking**: automatically masks sensitive entities before sending to cloud APIs, with reversible masking maps
- **Snapshot & diff**: detect out-of-band edits (e.g., direct SQL changes in TablePlus) and track them as correction events
- Backup and restore: compressed archives with manifest and checksum verification (`lt db backup/restore`)

## Adaptive Learning
- Template reliability tracking per vendor (6 fields: date format, total marker, header/footer ratio, language, layout type)
- Correction feedback loops with sibling propagation (correct one item, similar items update)
- Cloud formation weight learning from merge/split history
- OCR spell correction using the vendor's own item names as dictionary (one-word typos only; see [VENDOR_IDENTITY.md](VENDOR_IDENTITY.md))
- Barcode position learning per POS/vendor
- Extraction quality self-assessment: correction confusion matrix highlights weak fields
