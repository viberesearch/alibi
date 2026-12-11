# Optional Subsystems

Privacy and data control, budgets, vector search, MindsDB predictions and analytics export: the optional layers built on top of the core pipeline. Part of the architecture documentation; see [ARCHITECTURE.md](ARCHITECTURE.md) for the overall system. Setup commands are in "Setup and Usage" at the end.

## Privacy & Data Control

Three independent systems for privacy-preserving data handling:

1. **Tiered masking** (`alibi/masking/`): 5-tier disclosure (T0=hidden through T4=exact). Each tier controls amount precision, vendor visibility, date granularity, line item inclusion, and provenance access. API: `GET /api/v1/export/masked/transactions?tier=N`, CLI: `lt export masked`.

2. **Anonymization export** (`alibi/anonymization/`): Three levels -- categories_only (lossy, safe for external use), pseudonymized (consistent fake names, shifted amounts/dates, reversible with local key), statistical (aggregates only). API: `POST /api/v1/export/anonymized?level=X`, CLI: `lt export anonymized`.

3. **Cloud AI masking** (`alibi/masking/service.py:mask_for_cloud_ai`): Replaces sensitive entities (vendors, names, card numbers) with placeholders and rounds amounts to ranges before sending to cloud APIs. Reversible via stored masking map.

## Budget System

Scenario-based budgeting with actual-vs-target variance tracking (`alibi/budgets/`):

- **Scenarios**: actual, projected, target data types with parent branching
- **Entries**: category + amount + period (YYYY-MM) per scenario
- **Actual spending**: auto-populated from fact_items grouped by category
- **Comparison**: per-category variance between any two scenarios
- Accessible via CLI (`lt budget`), API (`/api/v1/budgets/`), Telegram (`/budget`), and MCP

## Vector Search

Optional LanceDB-powered semantic search (`alibi/vectordb/`):

- **Embeddings**: Ollama `qwen3-embedding:0.6b` (1024 dimensions, 32k-token context)
- **Index types**: transactions, artifacts, items
- **Search modes**: SQL LIKE, vector similarity, unified (combined with deduplication)
- CLI: `lt vectordb init/status/search`, API: `GET /api/v1/search?semantic=true`
- Config: `ALIBI_LANCE_PATH` sets storage directory

## MindsDB Predictions

Optional ML layer powered by a self-hosted [MindsDB](https://mindsdb.com/) instance. No cloud dependency -- MindsDB runs locally alongside Ollama.

### Models

**Spending Forecast** (`alibi_spending_forecast`): time-series predictor trained on monthly spending aggregated by category. Uses Lightwood's time-series engine with configurable lookback window (default: 6 months) and forecast horizon (default: 3 months). Training data is built from fact items grouped by `(year_month, category)` with zero-fill for months without purchases in a given category.

**Category Classifier** (`alibi_category_classifier`): supervised classifier that predicts item categories from `(vendor_name, item_name, amount)` input features. Learns from your existing categorized items. Categories with fewer than 5 training examples are excluded, and a minimum of 50 total items is required to train.

### Architecture

```
alibi/predictions/
  client.py    -- MindsDB HTTP REST client (no SDK dependency)
  spending.py  -- Forecast predictor (data prep, train, query)
  category.py  -- Category predictor (data prep, train, classify)

alibi/services/predictions.py  -- Service facade (8 functions)
alibi/api/routers/predictions.py  -- 8 REST endpoints
alibi/commands/analytics.py  -- CLI: `lt predictions` command group
```

The MindsDB client communicates via the REST API (port 47334) using plain HTTP -- no MindsDB Python SDK is required. Training data is uploaded as DataFrames to MindsDB's `files` database, and predictions use SQL JOINs against the trained models.

### Data Flow

1. **Train**: service queries alibi SQLite -> aggregates data -> uploads CSV to MindsDB -> creates model -> polls until training completes (5s intervals, 600s timeout)
2. **Predict**: service sends SQL query to MindsDB -> model returns predictions with confidence scores
3. **Apply**: for category predictions, `--apply` flag writes results back to alibi's `fact_items` table via the correction service

### Configuration

```bash
ALIBI_MINDSDB_ENABLED=true                    # Enable predictions
ALIBI_MINDSDB_URL=http://127.0.0.1:47334      # MindsDB REST API
```

Requires MindsDB with the Lightwood ML engine: `docker run -p 47334:47334 mindsdb/mindsdb:lightwood`

## Setup and Usage

Commands for the subsystems above, moved from the repository README.

### Predictions (MindsDB)

**Setup:**

```bash
# 1. Run MindsDB (self-hosted, no cloud dependency)
docker run -p 47334:47334 mindsdb/mindsdb:lightwood

# 2. Enable in .env
ALIBI_MINDSDB_ENABLED=true
ALIBI_MINDSDB_URL=http://127.0.0.1:47334

# 3. Train models (requires existing data in alibi)
uv run lt predictions train-forecast     # ~1-5 min depending on data volume
uv run lt predictions train-category     # needs 50+ categorized items
```

**CLI usage:**

```bash
uv run lt predictions status                           # Model status
uv run lt predictions forecast                         # 3-month spending forecast
uv run lt predictions forecast -m 6 -c Groceries      # 6-month, one category
uv run lt predictions classify "Alphamega" "Milk" 2.50 # Single item
uv run lt predictions classify-pending                 # Preview uncategorized
uv run lt predictions classify-pending --apply         # Apply to database
```

**API endpoints** (all under `/api/v1/predictions`):

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/train/forecast` | Train spending forecast (window, horizon params) |
| POST | `/train/category` | Train category classifier |
| GET | `/forecast` | Get spending predictions (months, category filter) |
| POST | `/classify` | Classify a single item (vendor, name, amount) |
| GET | `/classify/uncategorized` | Batch classify uncategorized items |
| GET | `/models` | List all models and their training status |
| GET | `/models/{name}/status` | Check specific model status |
| DELETE | `/models/{name}` | Delete a model |

Retrain models periodically as you accumulate more data for improved accuracy.

### Vector Search (LanceDB)

```bash
# Install vector dependencies
uv sync --extra vector

# Set storage path in .env
ALIBI_LANCE_PATH=data/lancedb

# Build the index from existing data
uv run lt vectordb init --rebuild

# Search
uv run lt vectordb search "grocery shopping"
```

API: `GET /api/v1/search?q=milk&semantic=true` uses vector similarity when LanceDB is configured, with automatic SQL fallback.

### Budgets

```bash
uv run lt budget create "March 2026" --type target
uv run lt budget add-entry <id> groceries 500 2026-03
uv run lt budget actual 2026-03
uv run lt budget compare <base-id> <compare-id>
```

API: full CRUD at `/api/v1/budgets/` (scenarios, entries, comparison). Also available via Telegram (`/budget`) and MCP.

## Analytics Export

Alibi can push its structured data to an external analytics service for dashboarding, BI, or LLM-powered analysis. When enabled, every fact creation/update triggers an HTTP POST with the full dataset:

```bash
ALIBI_ANALYTICS_EXPORT_ENABLED=true
ALIBI_ANALYTICS_STACK_URL=http://localhost:8070
```

The payload is a JSON snapshot posted to `{url}/v1/ingest/alibi`:

```json
{
  "facts": [{"id": "...", "vendor": "...", "total_amount": 42.50, ...}],
  "fact_items": [{"id": "...", "name": "Milk", "brand": "...", "category": "dairy", ...}],
  "annotations": [{"key": "project", "value": "kitchen", ...}],
  "documents": [{"id": "...", "source": "telegram", "user_id": "...", ...}]
}
```

Build your own receiver with any framework (FastAPI, Express, etc.) and store in any database (PostgreSQL, ClickHouse, DuckDB). The export is full-replace (not incremental), so your receiver can simply truncate and reload. See [`.env.example`](../.env.example) for the full payload schema.
