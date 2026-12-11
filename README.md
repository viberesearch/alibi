# alibi

Local-first financial document intelligence. Extracts structured data from photos of receipts, invoices, and financial documents using local OCR. Matches documents across sources. Learns from corrections. Privacy-first: 64% of documents processed entirely locally with zero cloud API cost.

**API-first architecture**: every feature is available through the REST API. The CLI, Telegram bot, MCP server, and web UI are all thin clients over the same service layer.

## Services & URLs

Once running, alibi exposes these interfaces (all thin clients over the same REST API). Defaults assume a local host:

| Interface | URL / address | Start | Notes |
|-----------|---------------|-------|-------|
| **Web UI** | <http://localhost:3100/web> | `uv run lt serve` | User management + enrichment dashboard (self-contained single-page app) |
| **REST API** | <http://localhost:3100> | `uv run lt serve` | API-first; every feature. Swagger below |
| **API docs (Swagger)** | <http://localhost:3100/docs> | `uv run lt serve` | Interactive OpenAPI explorer |
| **Health check** | <http://localhost:3100/health> | `uv run lt serve` | Liveness probe (returns 200) |
| **Telegram bot** | your bot in Telegram | `./docker/run-telegram-bot.sh up` | Thin HTTP client of the API; runs as an OrbStack container |
| **Datasette explorer** | <http://127.0.0.1:8001> | `./scripts/run-datasette.sh` | Read-only record browser over a WAL-safe DB snapshot. See [docs/DATASETTE_EXPLORER.md](docs/DATASETTE_EXPLORER.md) |

Host/port are configurable via `ALIBI_API_HOST` (default `127.0.0.1`) and `ALIBI_API_PORT` (default `3100`) — see [.env.example](.env.example). The Telegram container reaches the host API at `host.docker.internal:3100` (`ALIBI_API_URL`).

> For a persistent deployment, run the API and Datasette as launchd agents (macOS) or systemd units (Linux) and the bot as its container, so they survive logout and restart on boot.

## Why alibi?

Receipt scanners extract vendor + total. Expense trackers require manual data entry. Cloud APIs charge per scan and see all your data.

Alibi does more:
- **Line-item extraction**: individual products with quantity, unit, price, brand, category, tax, barcode -- not just totals
- **Cross-document matching**: a receipt + a bank statement + a payment confirmation = one confirmed financial fact, with split payment detection
- **Cross-vendor price comparison**: `comparable_unit_price` normalizes EUR/kg, EUR/L, EUR/pcs across vendors. `comparable_name` translates product names across languages. Answer "where is milk cheapest?" across stores and countries
- **Product variants**: tracks that 3% milk differs from 1.5%, L eggs from M eggs, organic from conventional -- at the schema level, not as free text
- **Price factor analysis**: discovers *why* prices differ (brand premium, organic markup, vendor pricing) from your data
- **Vendor intelligence**: VAT-based identity resolution, POS system signature detection (16 systems), template learning per vendor
- **Privacy controls**: 5-tier data masking (T0-T4, fully masked to full detail) and 3-level anonymization export (categories-only, pseudonymized, statistical)
- **Product enrichment**: 8-tier cascade from Open Food Facts to Gemini, with provenance tracking and optional contribution back to OFF
- **Adaptive learning**: gets smarter with every correction -- templates, categories, vendor defaults, extraction quality self-diagnostics
- **Local-first**: Ollama (glm-ocr 1.1B) for OCR, heuristic parser handles 64% of documents without any LLM

The core data model -- **Atoms** (raw observations) -> **Clouds** (probabilistic clusters) -> **Facts** (confirmed events) -- is a general epistemological pattern for turning uncertain observations into confirmed knowledge.

How documents are treated (any type, editable `.alibi.yaml` intermediaries) is described in [docs/EXTRACTION_AND_YAML.md](docs/EXTRACTION_AND_YAML.md); the full feature list is in [docs/FEATURES.md](docs/FEATURES.md).

## Quick Start

### Prerequisites

- Python 3.14
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- [Ollama](https://ollama.ai/) with the `glm-ocr` model

Optional system dependencies:
- `poppler` — for PDF processing (`brew install poppler` / `apt install poppler-utils`)
- `zbar` — for barcode scanning (`brew install zbar` / `apt install libzbar0`)

### Install

```bash
git clone https://github.com/viberesearch/alibi.git
cd alibi

# Core install (CLI + API + OCR processing)
uv sync

# Full install (all optional features)
uv sync --extra all

# Pull the OCR model
ollama pull glm-ocr

# Optional: pull the local LLM for Stage 3 structuring, local enrichment and fallback OCR
# (needs Ollama >= 0.40.21 and ~25-28 GB; on a smaller machine use gemma4:12b-mlx)
ollama pull qwen4:35b-a3b
```

### Configure

```bash
cp .env.example .env
# Edit .env — only ALIBI_OLLAMA_URL is truly required
# See .env.example for the full list of options

cp data/vendor_aliases.example.yaml data/vendor_aliases.yaml
cp data/unit_aliases.example.yaml data/unit_aliases.yaml
```

### Run

```bash
# Initialize the database
uv run lt init

# Process a receipt photo
uv run lt process -p ~/path/to/receipt.jpg

# View extracted facts
uv run lt facts list

# Start the API server (interactive docs at http://localhost:3100/docs)
uv run lt serve
```

## Architecture

```
Client (CLI / REST API / Telegram / MCP / Web UI)
  |
  v
Service Layer (alibi/services/ — 13 facades, ~88 functions)
  |
  +---> Extraction Pipeline (3-stage hybrid)
  |       Stage 1: OCR (glm-ocr, local, 1.5-6s)
  |       Stage 2: Heuristic parser (~2ms, handles 64% of docs)
  |       Stage 3: LLM structuring (local qwen4:35b-a3b OR cloud Gemini 3.5 Flash)
  |
  +---> Atom-Cloud-Fact Pipeline
  |       atoms/parser -> clouds/formation -> clouds/collapse
  |
  +---> SQLite (schema v44, 23+ tables + FTS5 index)
  |
  +---> Event Bus -> Obsidian notes, webhooks, analytics export
```

**Stack**: Python 3.14, FastAPI, SQLite, Ollama, pydantic-settings, httpx, Pillow.
Optional: Google Gemini, Anthropic Claude, aiogram (Telegram), pyzbar (barcodes), lancedb (vectors).

Stage 3 runs locally (Ollama) or in the cloud (Gemini); the trade-offs are in [docs/EXTRACTION_AND_YAML.md](docs/EXTRACTION_AND_YAML.md#stage-3-local-vs-cloud). Most documents (64%) are handled by the heuristic parser alone.

## Interfaces and Optional Subsystems

Alibi is API-first: the REST API is the primary interface, and the CLI (`lt`), Telegram bot, MCP server, web UI and read-only Datasette explorer are clients of the same service layer. The services and URLs table above lists the addresses.

- REST API, web UI, CLI commands, MCP server, Datasette explorer, file watcher: [docs/INTERFACES.md](docs/INTERFACES.md)
- Telegram bot (container setup, `/link` auth, offline spool, commands, access control): [docs/TELEGRAM_BOT.md](docs/TELEGRAM_BOT.md)
- Predictions (MindsDB), analytics export, vector search (LanceDB), budgets, privacy and masking: [docs/OPTIONAL_SUBSYSTEMS.md](docs/OPTIONAL_SUBSYSTEMS.md)
- Configuration profiles (minimal, cloud Stage 3, full): [docs/CONFIGURATION.md](docs/CONFIGURATION.md); every variable is in [.env.example](.env.example)
- Repository layout: [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)

## Tested On

Alibi has been developed and tested primarily on **Cyprus receipts and invoices** (Greek + English, EUR). The extraction pipeline handles:
- Supermarket receipts (Alphamega, Papas, and others)
- Fuel station receipts (EKO, Petrolina)
- Restaurant and retail receipts
- Bank statements and payment confirmations
- Card terminal slips (JCC, viva.com, Worldline)

The heuristic parser and LLM correction are language-agnostic. Non-Latin scripts (Greek, Russian, CJK) are supported via the OCR fallback model (`ALIBI_OLLAMA_OCR_FALLBACK_MODEL`, `qwen4:35b-a3b` recommended).

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/ARCHITECTURE.md) | System design, data model, service layer, extraction pipeline |
| [Features](docs/FEATURES.md) | Feature inventory: extraction, data model, enrichment, analytics, privacy, adaptive learning |
| [Extraction and YAML](docs/EXTRACTION_AND_YAML.md) | Document-agnostic design, `.alibi.yaml` intermediaries, Stage 3 local vs cloud |
| [Interfaces](docs/INTERFACES.md) | REST API, web UI, CLI, MCP server, Datasette explorer, file watcher |
| [Telegram Bot](docs/TELEGRAM_BOT.md) | Thin-client bot: container, auth, offline spool, commands |
| [Configuration](docs/CONFIGURATION.md) | Settings profiles: minimal, cloud Stage 3, full |
| [Project Structure](docs/PROJECT_STRUCTURE.md) | Repository and package layout |
| [Enrichment](docs/ENRICHMENT.md) | Enrichment cascade, field-filling passes, price factor analysis, unit normalization |
| [Optional Subsystems](docs/OPTIONAL_SUBSYSTEMS.md) | Privacy and masking, budgets, vector search, MindsDB predictions, analytics export |
| [Multi-Country Receipts](docs/MULTI_COUNTRY_RECEIPTS.md) | Country inference, fiscal QR codes, OCR fallback routing, RU/KZ receipt layouts |
| [Enrichment Pipeline ADR](docs/adr/enrichment-pipeline.md) | 8-tier product enrichment cascade design decision |
| [Bulk Corrections Guide](docs/guides/bulk-corrections.md) | Edit data in SQLite GUI, sync back to correction system |
| [iOS Capture Guide](docs/guides/ios-capture.md) | iOS Shortcuts for receipt photo capture |
| [Obsidian Note Example](docs/examples/obsidian-note.md) | Sample generated Obsidian note from a receipt |

## Development

```bash
uv run pytest -x                             # Run tests (~4950 passing)
uv run black . && uv run flake8 && uv run mypy   # Lint + type check
```

## Contributing

Contributions are welcome. Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Write tests for new functionality
4. Run `uv run pytest -x` and `uv run black . && uv run flake8` before submitting
5. Open a pull request

## License

[MIT](LICENSE)
