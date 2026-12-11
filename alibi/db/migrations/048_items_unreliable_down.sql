-- Migration 048 DOWN: remove the unreliable-items marker and its view

DROP VIEW IF EXISTS reliable_fact_items;
ALTER TABLE facts DROP COLUMN items_unreliable;

DELETE FROM schema_version WHERE version = 48;
