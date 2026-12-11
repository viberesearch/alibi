# Configuration

All settings use `ALIBI_` prefix. See [`.env.example`](../.env.example) for the full reference.

**Minimal setup** (local-only processing):
```bash
ALIBI_OLLAMA_URL=http://127.0.0.1:11434
ALIBI_DEFAULT_CURRENCY=EUR
```

**With cloud Stage 3** (faster, higher accuracy on complex receipts):
```bash
ALIBI_GEMINI_API_KEY=your-key-here
ALIBI_GEMINI_EXTRACTION_ENABLED=true
```

**Full setup** (all features):
```bash
ALIBI_GEMINI_API_KEY=...                    # Gemini extraction + enrichment
ALIBI_GEMINI_ENRICHMENT_ENABLED=true
ALIBI_CLOUD_ENRICHMENT_ENABLED=true         # Anthropic enrichment
ALIBI_ANTHROPIC_API_KEY=sk-ant-...
TELEGRAM_BOT_TOKEN=...                      # Telegram bot
ALIBI_MINDSDB_ENABLED=true                  # MindsDB predictions
ALIBI_ENRICHMENT_SCHEDULE_ENABLED=true      # Background enrichment daemon
```

Every variable is documented with its purpose and default value in [`.env.example`](../.env.example).
