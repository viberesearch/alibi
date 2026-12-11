-- Migration 047: 'legal_name' identity member type.
--
-- A vendor's legal entity ("ООО ...", "ИП ...") was stored as a plain 'name'
-- member, so the exact-name lookups linked any document headed by that legal
-- name, even with another tax id. A separate type lets identity matching treat
-- the legal name as a weaker signal that needs corroboration.
-- SQLite requires table recreation to change a CHECK constraint.

-- UP
CREATE TABLE identity_members_new (
    id TEXT PRIMARY KEY,
    identity_id TEXT NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
    member_type TEXT NOT NULL CHECK(member_type IN (
        'name',
        'normalized_name',
        'legal_name',
        'vat_number',
        'tax_id',
        'vendor_key',
        'barcode'
    )),
    value TEXT NOT NULL,
    source TEXT DEFAULT 'user',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(identity_id, member_type, value)
);

INSERT INTO identity_members_new SELECT * FROM identity_members;
DROP TABLE identity_members;
ALTER TABLE identity_members_new RENAME TO identity_members;

CREATE INDEX IF NOT EXISTS idx_identity_members_identity ON identity_members(identity_id);
CREATE INDEX IF NOT EXISTS idx_identity_members_value ON identity_members(value);
CREATE INDEX IF NOT EXISTS idx_identity_members_type_value ON identity_members(member_type, value);

INSERT OR IGNORE INTO schema_version (version) VALUES (47);
