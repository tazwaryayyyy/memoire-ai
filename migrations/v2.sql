-- v2: trust-variance columns and prototype checkpoints.
--
-- `Store::init_schema` runs this inside its startup `BEGIN IMMEDIATE` transaction, and
-- only when the four columns below are missing (`ALTER TABLE ADD COLUMN` is not
-- idempotent). `ensure_quality_columns` normally adds them first, so this file is a
-- fallback. The version marker is last so that a partial run is never recorded as done.

ALTER TABLE memories ADD COLUMN trust_variance          REAL    NOT NULL DEFAULT 0.0;
ALTER TABLE memories ADD COLUMN trust_samples           INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memories ADD COLUMN trust_last_session_id   TEXT;
ALTER TABLE memories ADD COLUMN ingestion_driver        TEXT;

CREATE TABLE IF NOT EXISTS prototype_checkpoints (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace                TEXT    NOT NULL DEFAULT 'default',
    created_at               INTEGER NOT NULL DEFAULT (strftime('%s','now')),
    reinforcements_at_update INTEGER NOT NULL,
    actionability_centroid   BLOB    NOT NULL,
    consequence_centroid     BLOB    NOT NULL,
    reusability_centroid     BLOB    NOT NULL
);

PRAGMA user_version = 2;
