-- Migration 048: facts whose item names are not trustworthy
--
-- A document's YAML can carry `items_unreliable: true` (with an
-- `items_unreliable_reason`): the OCR read the item names as hallucinations
-- that cannot be repaired (the photo is gone) while the amounts may be right.
-- The fact keeps its items and amounts and is held at needs_review, but its
-- items must not feed item-level analytics, price comparison, enrichment or
-- what the system learns from names.
--
--   facts.items_unreliable
--       -- 1 when any document of the fact's cloud is marked so; set by the
--          collapse (alibi.clouds.review.collapse_cloud) from the stored
--          extraction, so the YAML stays the source of truth.
--   reliable_fact_items
--       -- fact_items without the items of such facts: the one predicate the
--          item-level readers (enrichment candidates, learning, analytics,
--          exports) select from instead of fact_items.
--
-- item_stars (the analytics mirror) leaves those facts out when it is rebuilt.

-- UP
ALTER TABLE facts ADD COLUMN items_unreliable INTEGER NOT NULL DEFAULT 0;

CREATE VIEW IF NOT EXISTS reliable_fact_items AS
SELECT fi.* FROM fact_items fi
WHERE fi.fact_id NOT IN (SELECT id FROM facts WHERE items_unreliable = 1);

INSERT OR IGNORE INTO schema_version (version) VALUES (48);
