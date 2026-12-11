-- Migration 047 DOWN: drop the 'legal_name' identity member type.
-- Legal-name members are deleted (they cannot be stored as another type
-- without reintroducing the unchecked name link).

DELETE FROM identity_members WHERE member_type = 'legal_name';

CREATE TABLE identity_members_old (
    id TEXT PRIMARY KEY,
    identity_id TEXT NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
    member_type TEXT NOT NULL CHECK(member_type IN (
        'name',
        'normalized_name',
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

INSERT INTO identity_members_old SELECT * FROM identity_members;
DROP TABLE identity_members;
ALTER TABLE identity_members_old RENAME TO identity_members;

CREATE INDEX IF NOT EXISTS idx_identity_members_identity ON identity_members(identity_id);
CREATE INDEX IF NOT EXISTS idx_identity_members_value ON identity_members(value);
CREATE INDEX IF NOT EXISTS idx_identity_members_type_value ON identity_members(member_type, value);

DELETE FROM schema_version WHERE version = 47;
