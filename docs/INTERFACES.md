# Interfaces

Alibi is **API-first** — the REST API is the primary interface. All other interfaces (CLI, Telegram, MCP) call the same service layer. The Telegram bot is a *thin HTTP client* of the API, and the read-only [Datasette explorer](DATASETTE_EXPLORER.md) sits beside it for browsing and analysing records.

The Telegram bot is documented in [TELEGRAM_BOT.md](TELEGRAM_BOT.md). Predictions, analytics export, vector search and budgets are in [OPTIONAL_SUBSYSTEMS.md](OPTIONAL_SUBSYSTEMS.md). The services and URLs table is in the [README](../README.md#services--urls).

## REST API

Start the server:
```bash
uv run lt serve
```

- **Interactive API docs**: `http://localhost:3100/docs` (Swagger UI)
- **Web UI**: `http://localhost:3100/web` (user management and enrichment dashboard)

Key endpoints:

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/process` | Process a document |
| GET | `/api/v1/facts` | List facts (paginated) |
| GET | `/api/v1/facts/{id}` | Fact detail with items |
| POST | `/api/v1/search` | Search by vendor/items |
| GET | `/api/v1/analytics/*` | Spending, subscriptions, anomalies |
| GET | `/api/v1/identities` | Vendor identities |
| PATCH | `/api/v1/line-items/{id}` | Update item enrichment |
| POST | `/api/v1/enrichment/run/*` | Trigger enrichment (cloud/llm/gemini) |
| GET | `/api/v1/corrections` | Correction event log |
| GET | `/api/v1/nutrition/summary` | Nutritional tracking |
| GET | `/health` | Health check with DB stats |

See the interactive docs for the full 97-endpoint reference.

Authentication: single-user mode by default (no API key needed). Set `ALIBI_API_KEY` to require a key, or use the mnemonic API key system for multi-user setups (`uv run lt user api-key create`).

## Web UI

The web UI is a single-page application served by the API server at `/web`:

- **Dashboard**: system stats, user list, quick actions
- **Facts browser**: paginated fact list with drill-down to items, bundles, and clouds
- **Document upload**: drag-and-drop with type selection, real-time processing feedback
- **Analytics**: spending by month/vendor/category, subscription detection, bar charts
- **Search**: cross-entity search (documents, facts, items) with type filtering
- **Enrichment review**: confidence-based queue, confirm/reject with inline editing, coverage analytics
- **User management**: create users, manage contacts (Telegram/email), generate and revoke API keys

No separate build step required -- the UI is a self-contained HTML file. Start the API server and navigate to `http://localhost:3100/web`.

## CLI (`lt`)

```bash
uv run lt process -p <file>          # Process a document
uv run lt process -p <folder>        # Process folder as multi-page document
uv run lt process                    # Process the inbox; exits 1 if any document failed
uv run lt facts list                 # List all facts
uv run lt facts show <id>            # Inspect a fact with items
uv run lt facts audit-pairs          # Receipt/slip pairs a day apart that may be one payment; duplicated annotations
uv run lt facts dedup [--apply]      # Duplicate facts; --apply attaches the twin's photos, deletes nothing
uv run lt facts duplicate-photos     # Pairs of photos of one receipt (hash + agreeing readings)
uv run lt facts recompute-status [--apply]  # Re-derive confirmed/partial/needs_review (status column only)
uv run lt enrich cascade [-l 100]    # Multi-source barcode enrichment
uv run lt enrich all [-l 200]        # Combined local enrichment (unit+name+category+attributes)
uv run lt enrich states              # Product state facet (fresh/canned/cured/roasted/...)
uv run lt enrich propose-name-merges # Embedding-based comparable_name merge proposals (review-gated)
uv run lt enrich gemini [-l 500]     # Gemini mega-batch enrichment
bws run -- uv run lt enrich review-jev  # Jev review of assigned categories (opt-in, review-gated)
uv run lt items avg-price --group-by comparable_name,comparable_unit  # Item price analytics
uv run lt items trend "milk"         # Price trend for a product over time across vendors
uv run lt items rebuild              # Resync the item_stars analytics mirror
uv run lt analytics corrections      # Correction confusion matrix
uv run lt export masked out.json -t 2   # Tier-masked export
uv run lt export anonymized data.json   # Privacy-preserving export
uv run lt budget list                # List budget scenarios
uv run lt budget actual 2026-03      # Actual spending for a period
uv run lt vectordb search "groceries"   # Semantic search
uv run lt maintain run               # Full maintenance cycle
uv run lt db info                    # Schema version and row counts
```

The `lt` command stands for "Life Tracker" (alibi's original working name).

## MCP Server

```bash
uv run python -m alibi.mcp           # Start MCP server (25 tools)
```

Alibi is MCP-native -- AI assistants can process documents, query facts, update enrichment, and run analytics through the MCP protocol. Tools include document processing, fact/item queries, vendor identity management, line item updates (barcode, brand, category, unit), analytics summaries, and search.

## Datasette Explorer (read-only)

A web UI for **listing and analysing records** without writing code, served by
[Datasette](https://datasette.io/) over a periodic, WAL-safe snapshot of the
database. It runs as a launchd service on the host, bound to `127.0.0.1:8001` (no
auth, so not exposed on the LAN — tunnel or use Tailscale for remote access).

```bash
./scripts/run-datasette.sh             # foreground (uv tool run; first run downloads it)
./scripts/datasette_refresh.sh         # re-snapshot + reload the service
```

Browse any table (start with `item_stars`), run ad-hoc read-only SQL, export
CSV/JSON, or use the built-in canned queries (spend by vendor/month/category,
cross-vendor comparable-unit-price comparison, cheapest vendor per product). See
[DATASETTE_EXPLORER.md](DATASETTE_EXPLORER.md).

## File Watcher

```bash
uv run lt daemon start                # Watch inbox for new documents
uv run lt daemon start --foreground   # Run in foreground (see logs)
uv run lt daemon status               # Check if watcher is running
uv run lt daemon stop                 # Stop the watcher
```

Auto-processes documents dropped into the configured inbox folder. Supports typed subfolders (`receipts/`, `invoices/`, etc.) for automatic document type routing.

The watcher also follows the YAML store. An edited `.alibi.yaml` is re-ingested. A deleted `.alibi.yaml` removes the DB records (facts, annotations) of the document that records that file as its `yaml_path`. Each deletion is acted on 10 seconds after it happened; a YAML written back in that time (an editor save) is kept. While more than 5 YAMLs have been deleted within 5 minutes (a folder removed, a store restore, a slow sync sweep), deletions remove nothing and the daemon logs an error naming the YAMLs.

`lt yaml set-field <source> <field> <value>` and `lt review --edit` open the document's own YAML: the one recorded on the document, else one in the store that records the file's hash or path. If a source file is saved over after extraction, `lt reingest` rebuilds the document at that path and writes the new hash into the YAML's `_meta.file_hash`. It refuses, changing nothing, when the file has the same content as another document or shows a different document. To tell, the new picture is read with the pipeline OCR (about 20-60 s) and compared with the reading stored in the YAML: the YAML's total, date and time must appear in it (each one the stored reading shows; a stored reading with none of them is refused), it may show no date the original does not, and 60% of the amounts, dates, times and long numbers of the two readings must match (`alibi/matching/same_document.py`; image hashes cannot separate receipts). A file that cannot be read, or a YAML without enough stored text, is refused too. The YAML's edits are then not applied: put the original file back, or process the file as a new document. Cleanup and rebuild run in one transaction: a re-ingest that fails or is interrupted leaves the old document, its facts and annotations as they were. When two documents share a file hash, the document at the path is the one rebuilt. A PDF is compared through its text layer the same way (no text layer: refused as unreadable). A file with no document of its own whose bytes belong to another path's document is refused while that other file still exists (a duplicate, not a move). When that other file is gone it is a move: with an unedited YAML the document is updated in place (`documents.file_path`, `yaml_path`, `yaml_hash` and the YAML's `_meta.source` / `_meta.source_path`), so facts, annotations and confirmed rows are untouched and the result reports `relocated`; a YAML edited in the same go is rebuilt at the new path as above. See [FACT_STATUS_AND_DEDUP.md](FACT_STATUS_AND_DEDUP.md).

## OpenClaw Integration

[OpenClaw](https://github.com/openclaw/openclaw) can serve as a document capture and query frontend for Alibi through its native MCP support:

- **Document capture**: Send receipt photos to OpenClaw, which forwards them to Alibi's MCP server or REST API for processing
- **Natural language queries**: "How much did I spend on groceries last month?" routes through OpenClaw to Alibi's analytics
- **Enrichment triggers**: Conversational commands to trigger barcode lookups or corrections
- **Custom workflows**: Chain Alibi's API with other services (accounting, budgeting, nutrition tracking)

This extends Alibi's reach without requiring changes to the core system.
