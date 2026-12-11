# Architecture

## Why Alibi Exists

Most expense trackers stop at "you spent X EUR at Store Y on Date Z." That's the equivalent of knowing your fuel bill without knowing your car's mileage.

Alibi goes deeper: it captures **item-level data** with units, quantities, brands, categories, and barcodes -- enabling questions no other open-source tool can answer:

- "How much do I pay per liter of milk across different stores?"
- "Which store gives the best price per kilogram for chicken?"
- "Am I spending more on dairy than last quarter?"
- "What's my average basket size at each vendor?"
- "How much do I pay per egg at Store A vs Store B?" (6-pack vs 12-pack, normalized to price per piece)

Because items are identified down to barcode and brand level, the structured data becomes a foundation for **further enrichment on demand**: an LLM with access to alibi records can calculate nutritional intake "by fridge" -- not the traditional "by dish" calorie tracking, but a practical shortcut: scan your supermarket receipts, and the system knows you bought 2L of 3% milk (120 kcal/L) and 500g of chicken breast (165 kcal/100g). Not as precise as dish-level tracking, but far easier -- a "reverse calculator" for users who want nutritional insights without logging every meal.

**The schema creates the capability.** Fields like `unit`, `unit_quantity`, `comparable_unit_price`, `comparable_name`, and `product_variant` make cross-vendor, cross-language, and cross-currency comparison possible. Every algorithm and enrichment pipeline exists to fill these fields as completely as possible -- because an empty field is a missed insight.

## Design Principles

1. **Local-first with cloud escalation.** All extraction starts with local LLMs (no API keys required). When local models can't handle a document, the system escalates to cloud APIs -- and learns from each interaction to reduce future cloud dependency.

2. **Cross-document validation.** A single receipt is self-reported data. When a receipt, a payment confirmation, and a bank statement all agree on the same transaction, that's a verified fact. The Atom-Cloud-Fact model makes this verification automatic.

3. **Progressive enrichment.** Items start with just a name from the receipt. Over time, they accumulate brand, category, barcode, and unit data -- from multiple sources, each with tracked provenance and confidence. This structured foundation enables on-demand enrichment with nutritional data, allergen info, or any other product attribute available through external APIs or LLM inference.

4. **Human-editable pipeline.** Every extraction produces a `.alibi.yaml` file that users can inspect and correct. Corrections feed back into the system, improving future extractions for the same vendor.

---

## System Overview

```
                Interfaces                    Service Layer           Core
                ---------                     -------------           ----
            +-- CLI (Click)    --+
            +-- FastAPI (:3100)  -+
            +-- MCP Tools        -+--->  Service Layer  --->  Pipeline Stages
            +-- File Watcher   --+        (async boundary)    (sync internals)
                  ^                            |
                  | host.docker.internal       v
            +-- Telegram Bot (thin HTTP client, container)
                                         Event Bus
                                              |
                               +--------------+--------------+
                               v              v              v
                         Obsidian Notes   Webhooks      Analytics Export

            [ Datasette explorer ] --read-only snapshot--> alibi.db   (separate, :8001)
```

The CLI, MCP, and File Watcher call the service layer in-process; all business
logic lives in `alibi/services/`. The **Telegram bot is a thin HTTP client** —
it runs in its own container and forwards every request to the FastAPI service
(`:3100`) over `host.docker.internal`, so it owns no DB/Ollama/pipeline. The
**Datasette explorer** is a separate read-only interface serving a periodic
WAL-safe snapshot of the database (it does not go through the service layer).

## Document-Agnostic Approach

Alibi works regardless of what documents you provide. Each document type adds a different dimension of data:

| What You Provide | What Alibi Records |
|-----------------|-------------------|
| **POS/card slip only** (no item list) | Vendor, amount, date, payment method |
| **Receipt with items** | All above + individual items with quantities, prices, barcodes |
| **Bank statement line** | Vendor, amount, date (from bank's perspective) |
| **Invoice** | Vendor, line items, tax breakdown, payment terms |
| **Payment confirmation** | Amount, date, payment method confirmation |

When multiple documents describe the same purchase, they don't just duplicate -- they **validate each other** and form a richer picture. A receipt provides item details the bank statement doesn't have. A payment confirmation proves the transaction actually went through. Each document type is another dimension of the same event, and Alibi collapses them into a single verified fact.

The system never requires a specific document type. One receipt is enough. Five documents for the same purchase are better -- not for trust (this is a personal tool), but for completeness of data and analysis depth.

---

## Document Processing Pipeline

```mermaid
flowchart TD
    A[Document Dropped in Inbox] --> B[Image Optimization]
    B --> C[Hash + Dedup Check]
    C --> D{Duplicate?}
    D -->|Yes| E[Skip]
    D -->|No| F[Stage 1: OCR]

    F --> G[glm-ocr 1.1B Local]
    G --> H{Good Quality?}
    H -->|Yes| I[Stage 2: Text Parser]
    H -->|No| J[Enhanced OCR / Rotation Detection]
    J --> I

    I --> K[Heuristic Extraction ~2ms]
    K --> L{Confidence >= 0.8?}
    L -->|Yes| M[.alibi.yaml]
    L -->|No| N[Stage 3: LLM Structuring]

    N --> O{Local Model OK?}
    O -->|Yes| P[Local LLM]
    O -->|No| Q[Cloud Escalation]
    Q --> P
    P --> M

    M --> R[Atomize]
    R --> S[Bundle Formation]
    S --> T[Cloud Matching]
    T --> U[Collapse to Fact]
    U --> V[Enrichment Cascade]
```

### Stage 1: OCR
Local vision model (glm-ocr, 1.1B parameters) extracts raw text from images. Layout-aware, runs in 1.5-6 seconds. Four-tier fallback: normal -> enhanced -> rotation detection -> fallback model. A primary read that errors (glm-ocr aborts with "token repeat limit reached" on dense Cyrillic) or returns a repetition loop goes to the fallback model (qwen3-vl:30b recommended) on the paper region cropped from the photo at 1600px. Fiscal QR codes (RU, KZ, AT) are decoded alongside OCR and supply authoritative totals and dates. See [MULTI_COUNTRY_RECEIPTS.md](MULTI_COUNTRY_RECEIPTS.md). On a macOS host Apple Vision reads the photo first (~0.2 s); the better of the two readings becomes the main text and the other cross-checks the total, and the fallback model runs only when both are bad. See [APPLE_VISION_OCR.md](APPLE_VISION_OCR.md).

### Stage 2: Text Parser
Heuristic parser extracts structured data from OCR text in ~2ms. Handles vendor names, amounts, dates, item lines (multiple columnar formats), payment methods, VAT, barcodes. Returns a confidence score and per-field confidence map.

### Stage 3: LLM Structuring (conditional)
Only invoked when the text parser's confidence is below threshold. Two modes:
- **Correction prompt** (confidence >= 0.3): Sends only uncertain text regions with confidence hints. ~60% token reduction.
- **Full prompt** (confidence < 0.3): Sends complete OCR text for full extraction.

Local-first (qwen4:35b-a3b via Ollama since 2026-12-05, the default structuring model; gemma4:12b-mlx before), with cloud fallback (Gemini Flash) when the local model can't handle the document. Decoding is constrained to a JSON schema (Ollama `format`) so the model emits valid, conforming output. Each cloud call is tracked -- the system learns vendor templates to avoid future escalation.

### YAML Intermediary
Processing is split into two phases:
- **Phase A** (extraction -> YAML): produces `.alibi.yaml` as the authoritative intermediate
- **Phase B** (YAML -> DB): reads the YAML and persists atoms/bundles/clouds/facts

This enables a correction workflow: edit the YAML, re-process to update the database. The file watcher auto-detects YAML modifications.

### Stage 4: Finalization
Once a fact is persisted, `alibi.services.ingestion._finalize_ingestion` runs synchronously in the ingesting process (every interface routes through the ingestion service, so this needs no subscriber wiring -- important because the API server, the only long-running process in the default deployment, listens to no events). Per new fact it is best-effort and idempotent:
1. **Reconcile** item totals to the printed total (the weighed-line double-multiply guard); runs first because a successful reconcile re-collapses the cloud.
2. **Stamp `eur_rate`** at creation (EUR -> 1.0 with no network; foreign -> historical rate) so the fact is EUR-comparable immediately, with no silent-NULL window before a `lt fx backfill` sweep.
3. **Categorize** the document's items against the local taxonomy (document-scoped, so an upload never processes the global backlog).
4. **Duplicate check** (detection only): logs if the upload duplicates an existing receipt; never auto-merges, so a legitimate re-visit is not silently collapsed.
5. **Refresh `item_stars`** so the `*_eur` / category columns reflect the above.

A re-ingest from an edited `.alibi.yaml` (`services.ingestion.reingest_from_yaml`) creates a new fact too, so it runs the same steps except the reconcile: the YAML is the source of truth there, and its line totals stay as written.

A date failing the plausibility guard (older than 2 years, or in the future beyond a small clock-skew) is corrected from the raw OCR text when possible, otherwise the document is flagged `needs_review` rather than writing a corrupt `event_date`. An ambiguous `05/02/2026` is read by the document's country convention (day first outside the US), not by the photo's file date.

A fact's status and canonical `vendor_key` are derived from the whole cloud on every (re-)collapse, so ingest order does not matter; details in [FACT_STATUS_AND_DEDUP.md](FACT_STATUS_AND_DEDUP.md).

---

## Atom-Cloud-Fact Data Model

```mermaid
flowchart LR
    subgraph "Receipt"
        A1[Vendor] --> B1[Basket Bundle]
        A2[Total EUR 45.67] --> B1
        A3[Items: milk, bread...] --> B1
    end

    subgraph "Payment Confirmation"
        A4[Vendor] --> B2[Payment Bundle]
        A5[EUR 45.67] --> B2
    end

    subgraph "Bank Statement"
        A6[EUR 45.67] --> B3[Statement Bundle]
        A7[2026-03-01] --> B3
    end

    B1 --> C[Cloud]
    B2 --> C
    B3 --> C

    C --> F["Fact: Purchase at Store X"]
    F --> FI["Items: Milk 2x 1.50, Bread 1x 2.50..."]
```

| Concept | What It Is | Example |
|---------|-----------|---------|
| **Atom** | A single observation from a document | "vendor: Alphamega", "total: EUR 45.67" |
| **Bundle** | Atoms grouped into a structural unit | All atoms from one receipt |
| **Cloud** | Probabilistic cluster of related bundles | Receipt + payment + statement for same transaction |
| **Fact** | Confirmed real-world event | "Spent EUR 45.67 at Alphamega on 2026-03-01" |

**Cloud formation rules:**
- Vendor gate: bundles must match on vendor identity
- Date tolerance: receipt<->payment = 1 day, invoice<->payment = 60 days
- Amount matching with tolerance
- Tips (`tip_between` in `alibi/clouds/formation.py`, owner decisions 2026-11-14): a card slip that pays a receipt's total plus a tip joins that receipt's purchase even when the slip prints the legal name and the receipt the trade name. With a printed tip ("(104.50 + 10.45 Tip)", "TIP EUR6.55") the slip amount minus the tip must equal the receipt total; without one, the slip may exceed the receipt by up to 30%, both must print a time, and the receipt must not print a card payment line of its own total ("VISA : $34.31"; a card method alone, as from a "We accept VISA" footer, does not count): that charge is done, and a larger slip is another purchase. The slip must be printed from 2 minutes before to 4 hours after the receipt on the same day, only one receipt may qualify, and neither side may already have its partner. Two different VAT numbers still never merge. When some receipt has the slip's exact amount in that window, no tip is guessed (that pair follows the usual rules); a printed zero tip or a refund slip never gets a tip; a purchase joined through a tip takes no further receipt except a duplicate photo. A second photo of the slip joins as a copy when it prints the same approval code (an `APPROVED 583375` line counts when the structuring step left the code empty); two slips of one amount, minute and place with different codes, or no code, stay two purchases. A slip whose amount rows ("Amount", "Tip Amount") were read as products is still typed as a card slip, not a receipt. The tip becomes a "Tip" item (`adjustment > tip`), so the items add up to what was paid; reconcile leaves it out. After every placement the cloud is checked for it (`cloud_tip`), so a re-ingested slip does not lose it. A bill and its tipped slip left in two clouds (each half joined a photo of itself first, as on a re-ingest) are joined again when exactly one such pair exists (`find_split_tip_partner`); a second photo of a bill joins its purchase even when the slip is already there (the copy check covers receipts as well as slips). A bill paid partly in cash and partly by card (`CASH $21.00 / CHARGE1 $102.18` under the total, change taken off the cash) gets a `payments` list with both parts (one payment atom each); its card slip, printing only the card part, joins it as an exact amount match, and the fact keeps the bill's total (owner, 2026-12-11).
- Date tolerance is a veto for a receipt with its slip (1 day) or bank line (5 days); a day OCR misread by one pairs only with printed proof, and a receipt and slip under two names pair only when the amount is equal and both times match within 90 seconds. Printed evidence (card last4, auth code, terminal id, pins) separates look-alike pairs: see [VENDOR_IDENTITY.md](VENDOR_IDENTITY.md#receipt-and-slip-pairing-evidence); collapse also corroborates the vendor by one printed registration or one registry identity, and dates the fact by the day most bundles print; the fact's time is the merchant receipt's (then an invoice's, the slip's, a bank line's), whatever the bundle order, and a morning clock 12 hours before another document's is a missing PM (`_fact_time`, owner 2026-12-11)
- Learning: weights adjust from correction history

---

## Enrichment Cascade

After a fact is created, each item passes an eight-tier enrichment cascade (barcode lookups, fuzzy name matching, local and cloud LLMs), a background scheduler, and local field-filling passes. A two-tier variant/attribute model feeds factor-agnostic price analysis. See [ENRICHMENT.md](ENRICHMENT.md#enrichment-cascade).

---

## Unit Normalization and Comparison

`unit`, `unit_quantity` and `comparable_unit_price` make the same product comparable across vendors and languages, with `comparable_name` giving a common English name. See [ENRICHMENT.md](ENRICHMENT.md#unit-normalization-and-comparison).

---

## Adaptive Learning

The system learns from every correction to reduce future manual intervention:

- **Vendor templates**: After processing documents from a vendor, the system builds extraction templates (expected fields, formats, OCR tier needed). Future documents from the same vendor use the template, reducing LLM calls.
- **Cloud formation weights**: When a user corrects a false cloud match, the system records the feature vector. Future matching uses adjusted thresholds.
- **Product knowledge**: Each confirmed enrichment becomes a reference for fuzzy matching. The product database grows with every processed document.

---

## Integration Points

| Interface | Use Case |
|-----------|----------|
| **CLI** (`lt`) | Local operation, scripting, cron jobs |
| **REST API** | Web dashboards, mobile apps, automation |
| **MCP Server** | AI assistant integration (Claude, etc.) |
| **Telegram Bot** | Mobile document capture, quick queries (thin API client, containerised) |
| **File Watcher** | Drop-folder automation (inbox monitoring) |
| **Datasette Explorer** | Read-only record listing/analysis over a DB snapshot (:8001) |

OpenClaw as a capture and query frontend: [INTERFACES.md](INTERFACES.md#openclaw-integration).

---

## Document Type Routing

Four-layer detection with early exit:

1. **Folder routing**: typed subfolder (receipts/, invoices/) skips all detection
2. **Post-OCR text classification**: keyword-based after Stage 1
3. **LLM extraction**: document_type field from Stage 3
4. **Heuristic reclassification**: pattern matching on extracted fields

| Interface | How Type Is Specified |
|-----------|---------------------|
| Filesystem | Place file in `receipts/`, `invoices/`, etc. |
| API | `POST /api/v1/process?type=receipt` |
| MCP | `ingest_document(path, doc_type="receipt")` |
| Telegram | `/receipt` command |
| CLI | `lt process -p file.jpg --type receipt` |

---

## Vendor Identity System

Vendors are matched through a multi-signal identity system:

1. **VAT number** (strongest): exact match = 1.0, fuzzy >= 0.85 = 0.9
2. **Tax ID**: secondary identifier
3. **Name matching**: fuzzy matching with normalization as fallback
4. **Identity merging**: `merge_vendors()` atomically transfers all members

Country code normalization strips prefixes for cross-format matching.

---

## Database

SQLite with WAL mode for concurrent reads. Schema documented in [SCHEMA.md](SCHEMA.md). Key table groups:

- **Pipeline**: documents -> atoms -> bundles -> clouds -> facts -> fact_items
- **Identity**: identities + identity_members (vendor entity resolution)
- **Enrichment**: product_cache (barcode lookups), product_name_fts (fuzzy search)
- **Learning**: correction_events, cloud_correction_history
- **Supporting**: users, api_keys, annotations, budgets, budget_entries, items
- **Privacy**: masking_snapshots (tier-based disclosure tracking)

## Privacy, Budgets, Vector Search and Predictions

Optional layers on top of the core pipeline: tiered masking, anonymization export and cloud AI masking; scenario-based budgets; LanceDB semantic search; and MindsDB spending forecasts and category classification. See [OPTIONAL_SUBSYSTEMS.md](OPTIONAL_SUBSYSTEMS.md).

## Authentication

- **API keys**: BIP39 mnemonic phrases (6 words), hashed with PBKDF2 + per-key salt
- **User model**: users with contacts (email, telegram_user_id), document provenance tracking
- **Rate limiting**: per-IP in-memory rate limiter on API endpoints
- **Security headers**: CSP, X-Frame-Options, X-Content-Type-Options, Referrer-Policy

## Event Bus

Synchronous in-process event system:

- `DOCUMENT_INGESTED` -> Obsidian note generation
- `FACT_CREATED` / `FACT_UPDATED` -> analytics export, enrichment trigger
- `FACT_DELETED` -> cleanup
- `CORRECTION_APPLIED` -> learning propagation

Subscribers: Obsidian notes, webhook dispatcher, analytics export, auto-enrichment.
