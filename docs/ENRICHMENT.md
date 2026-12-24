# Enrichment and Unit Normalization

How alibi fills item-level fields (brand, category, unit, comparable price) after a fact is created, and how those fields make cross-vendor price comparison possible. Part of the architecture documentation; see [ARCHITECTURE.md](ARCHITECTURE.md) for the overall system.

## Enrichment Cascade

```mermaid
flowchart TD
    A[New Fact Item] --> B{Has Barcode?}

    B -->|Yes| C[Open Food Facts]
    C --> D{Found?}
    D -->|Yes| E[Apply: brand, category, unit, nutrition]
    D -->|No| F[UPCitemdb]
    F --> G{Found?}
    G -->|Yes| E
    G -->|No| H[GS1 Prefix Lookup]
    H --> I{Brand?}
    I -->|Yes| J[Apply brand]
    I -->|No| K[Fuzzy Name Match]

    B -->|No| K
    K --> L{Match >= 80%?}
    L -->|Yes| M[Propagate from matched item]
    L -->|No| N[Local LLM]
    N --> O{Confident?}
    O -->|Yes| P[Apply]
    O -->|No| Q[Cloud LLM Batch]
    Q --> R[Apply]

    E --> S[Compute comparable_unit_price]
    J --> S
    M --> S
    P --> S
    R --> S
```

| Tier | Source | Confidence | Data Provided |
|------|--------|-----------|---------------|
| 1 | Historical lookup | 0.95 | unit_quantity from same vendor+product |
| 2 | Open Food Facts | 0.95 | brand, category, nutrition via barcode |
| 3 | UPCitemdb | 0.90 | brand, category via barcode |
| 4 | GS1 prefix | 0.80 | brand from barcode company prefix |
| 5 | Fuzzy name match | varies | brand, category from product index |
| 6 | Local LLM | 0.70 | brand, category inference |
| 7 | Gemini mega-batch | 0.85 | brand, category, unit_quantity |
| 8 | Anthropic cloud | 0.85 | brand, category refinement |

**Jev review (opt-in, not a tier).** `alibi/enrichment/jev_review.py` re-reads categories already assigned, grouped by product and sent 32 to a call to Typesafe's `/v1/systemone` (pinned `jev-1.14.0`; branch, then leaf, because `choice` allows at most 26 options). A conflicting answer at confidence >= 0.8, or a more specific one at >= 0.9 while `ALIBI_JEV_AUTO_APPLY` is off, goes to a timestamped review file under `jev_review/` next to the DB; with auto-apply on, more specific answers are written directly (`enrichment_source='jev_refine'`). Rows are stamped `category_reviewed_by` (migration 046) so later runs send only new products. With `ALIBI_JEV_REVIEW_SCHEDULED=true` it runs as the scheduler's last phase.

Each source records its provenance (`enrichment_source`) and confidence (`enrichment_confidence`). Higher-confidence sources override lower ones. Rows stamped `user_confirmed` are never picked by any enrichment pass (barcode, name, categorize, comparable names, combined, cloud, Gemini, LLM), and `update_fact_item` refuses an update that carries another `enrichment_source` for such a row, so a confirmed row keeps its values and stamp (77 rows lost them to the categorize pass on 2026-06-08). Human edits carry no source and still apply. Confirmed values and the stamp are also written into the document's `.alibi.yaml` (`confirmed` on the line item, see `EXTRACTION_AND_YAML.md`), so a re-ingest keeps them.

**Name resolver, steady state.** `enrich_pending_by_name` selects a row without a barcode when its category is blank (these first), or when its brand is blank and no pass has stamped it yet. The resolver never matches a row to itself, fills only what the row lacks, and prefers a branded candidate over an unbranded copy of the same name. A repeat run writes nothing: no stamp flip, no event. Machine passes do not copy brand or category to sibling rows (same `name_normalized`); only a human edit does, and it skips siblings stamped `user_confirmed`, `jev_refine`, `openfoodfacts`, `gs1`, `upcitemdb`, `barcode_cross_vendor` or `keyword_category`, and siblings that already hold the value. Before this, 67 rows rewrote one another every 6-hour cycle (268 logged events a day).

**Audit trail.** Every fact-item write that changes a value logs one `correction_events` row per field through `services.correction.record_item_changes`: `update_fact_item`, sibling propagation and `apply_name_merges` (which skips confirmed rows) all use it. A change of `enrichment_confidence` alone is not logged. Item deletions log a `deleted` event. History is not pruned.

### Background Scheduler

The barcode/name/Gemini cascade, plus periodic FX-rate and category backstops (re-sweeping anything the per-upload ingest finalizer left unresolved), run on a timer via `EnrichmentScheduler`. It is **DB-polling** (it queries for un-enriched items), so it covers facts from *every* ingest path — API, Telegram, CLI — not just the file watcher, and its cursor state is persisted to disk so it is restart-safe. It starts inside whichever long-running process is up (the API server via its FastAPI `lifespan`, or the watcher daemon); a machine-wide `flock` guarantees only one instance runs at a time. Enable with `ALIBI_ENRICHMENT_SCHEDULE_ENABLED=true`. This is the durable counterpart to Stage 4: the finalizer makes each fact analytics-ready *synchronously* at ingest, and the scheduler *eventually* fills the network/LLM-dependent product fields and repairs any gaps.

### Local Field-Filling Passes

Separate from the barcode/brand cascade above, a family of decoupled, local-first LLM passes fill the analytical fields that make items comparable. Each batches pending `fact_items` by vendor, prompts the local structuring model under a JSON-schema constraint, and is idempotent (a per-field sentinel column marks processed rows — including those the model answered with "no value" — so unsolvable rows are not re-sent every run):

| Pass (`lt enrich …`) | Fills | Notes |
|---|---|---|
| `all` | unit, comparable_name, category, attributes | one call per vendor batch (~4x fewer round-trips), with single-field fallbacks |
| `comparable-names` | `comparable_name` | brand/size-stripped English product type |
| `units` | `unit`, `unit_quantity` | reads package size from the item name; recomputes `comparable_unit_price` |
| `categorize` | `category_path` | controlled taxonomy; versioned sentinel re-selects on a taxonomy bump. `category` is the leaf of the path: setting or confirming a path sets it too, unless `category` is confirmed itself |
| `attributes` | `attributes` JSON facets | size / fat_pct / organic / free_range / … (+ counted-pack → per-piece) |
| `states` | `attributes.state` | closed vocabulary (fresh / frozen / canned / dried / cured / pickled / roasted / cooked) — the within-form discriminator the unit can't express (fresh vs canned, raw vs roasted) |

**comparable_name canonicalization** has two further passes: `tidy-comparable-names` deterministically strips leftover size/pack tokens, and `propose-name-merges` → `apply-name-merges` cluster semantic duplicates (synonyms, singular/plural, OCR garble) by embedding similarity **within each `comparable_unit`** and rewrite them onto a canonical — human-review-gated (it writes a proposal file; nothing merges until a human approves).

These passes write straight to `fact_items`; the `item_stars` analytics mirror is refreshed for the affected facts (or fully rebuilt via `lt items rebuild`).

### Product Variant vs. Product Attributes

Item differentiation uses a **two-tier model**:

**Primary variant** (`product_variant` column on `fact_items`): A single value that most affects price comparison. This is the distinguishing factor you'd use when comparing "is Store A or Store B cheaper for milk?"

| Category | Example Variants | What it means |
|----------|-----------------|---------------|
| Dairy | `3%`, `5%`, `15%`, `light`, `strained`, `unsalted` | Fat content or preparation |
| Eggs | `L`, `M`, `S`, `XL` | Size grade |
| Fruit/Snacks | `20/30`, `30/40` | Dried fruit caliber |
| Canned Food | `light` | Low-sodium/sugar version |

**Secondary attributes** (annotations with `annotation_type="product_attribute"`): Labels that affect purchasing decisions but don't directly determine unit price:

| Attribute | Meaning |
|-----------|---------|
| `organic` | Certified organic/bio |
| `free-range` | Free-range farming |
| `lactose-free` | Lactose-free variant |
| `wholegrain` | Wholegrain product |
| `gluten-free` | Gluten-free certified |
| `sugar-free` | No added sugar |

**Extraction sources**: Primary variants come from item names (heuristic) or OFF fat data. Secondary attributes come from OFF labels and item name keywords. Both are extracted during the enrichment cascade.

**Filtering**: `WHERE product_variant = '3%'` for price comparison. `JOIN annotations ON ... WHERE key = 'organic'` for attribute filtering.

**Note on OFF coverage**: Open Food Facts has limited coverage for Cyprus local products (barcodes starting with `529x`). Most enrichment for local items relies on name-based heuristics rather than OFF data.

### Price Factor Analysis

The two-tier variant/attribute model enables **factor-agnostic price analysis**. Rather than hardcoding which attributes affect price, the system discovers this from data:

```python
from alibi.services.analytics import analyze_price_factors

# Which attributes affect milk prices?
profiles = analyze_price_factors(db, comparable_name="Milk")
# -> PriceFactor(attribute="variant:5%", avg_premium=+0.35, pct_premium=+23%, confidence=0.85)
# -> PriceFactor(attribute="organic", avg_premium=+0.80, pct_premium=+53%, confidence=0.72)

# Category-wide analysis
factors = get_category_price_factors(db, category="Dairy")
# -> {"variant:light": PriceFactor(...), "organic": PriceFactor(...), ...}

# High-level summary across all categories
summary = price_factor_summary(db)
# -> {"Dairy": [...], "Eggs": [...], ...}
```

**How it works:**
1. Groups `fact_items` by `comparable_name` (normalized English name)
2. Collects attributes from three sources: `product_variant`, `brand`, and annotations (`product_attribute` type)
3. For each attribute, computes the **marginal price impact**: average `comparable_unit_price` with that attribute minus the baseline (items without it)
4. Confidence scales with observation count: `min(observations / 10, 1.0)`

This means all attributes -- variant, brand, organic, free-range -- compete equally. The system discovers that "free-range" eggs cost 30% more, or that brand X milk is cheaper than brand Y, without any hardcoded assumptions about which factors matter.

**Key types:**
- `PriceFactor`: attribute name, absolute premium, percentage premium, observation counts, confidence
- `ProductPriceProfile`: per-product summary with baseline price, discovered factors, price range, vendor list

**Service layer functions** (in `alibi.services.analytics`):
- `analyze_price_factors(db, comparable_name?, category?, min_observations=3)` -- per-product profiles
- `get_category_price_factors(db, category, min_observations=3)` -- aggregated factors for a category
- `price_factor_summary(db, min_observations=3)` -- all categories at a glance

---

## Unit Normalization and Comparison

The key to cross-vendor comparison. When receipts across stores list the same product differently:

```
Store A: "MILK 1L"    -> unit=l, unit_quantity=1.0, price=1.50
  comparable_unit_price = 1.50 EUR/L

Store B: "FRESH MILK"  -> unit=l, unit_quantity=1.5, price=2.10  (volume from barcode lookup)
  comparable_unit_price = 1.40 EUR/L

Store C: "GALAKTOS 1L" -> comparable_name="Milk", unit=l, unit_quantity=1.0, price=1.35
  comparable_unit_price = 1.35 EUR/L  (Greek receipt, English comparable_name)
```

**Result**: Store C is cheapest at EUR 1.35/L. Cross-language comparison works because `comparable_name` translates all item names to English.

**Unit/unit_quantity sources** (priority order):
1. **Receipt text**: Parser extracts from item name ("500g", "1L", "0.339kg")
2. **Barcode lookup**: Open Food Facts product "quantity" field
3. **Historical data**: Previous purchases of the same product at the same vendor
4. **Name match propagation**: From similar enriched items

**Package size is not a quantity.** A packaged item keeps `quantity` = packs and
`unit_quantity` = the size ("Nut 120GR": quantity 1, unit_quantity 120 g). When the
LLM step copies the size into the quantity (quantity 120 = unit_quantity 120, in g,
ml or cl), item verification (`_fix_sizes_as_quantity` in
`alibi/extraction/item_verifier.py`) sets the quantity back to 1 before the YAML is
written. If the prices disagree by the size factor (402.00 or 0.03 for a 3.35 pack),
the pack price is the one combination that makes the items add up to the receipt total.
