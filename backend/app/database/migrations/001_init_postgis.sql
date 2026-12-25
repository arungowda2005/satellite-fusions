-- PostgreSQL + PostGIS Schema Migration 001
-- Run against a PostGIS-enabled PostgreSQL database when DATABASE_URL=postgresql+psycopg2://...

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS datasets (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) UNIQUE NOT NULL,
    source VARCHAR(255) NOT NULL,
    description TEXT DEFAULT '',
    license VARCHAR(120) DEFAULT 'CC-BY-4.0 / Research',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
    version_tag VARCHAR(80) UNIQUE NOT NULL,
    split_file VARCHAR(255) NOT NULL,
    cache_path VARCHAR(500),
    sha256 VARCHAR(64),
    n_samples INTEGER DEFAULT 0,
    n_classes INTEGER DEFAULT 10,
    is_frozen BOOLEAN DEFAULT FALSE,
    stats_json JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS geographic_regions (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    lon DOUBLE PRECISION NOT NULL,
    geom geometry(Point, 4326),
    footprint geometry(Polygon, 4326),
    bbox_json JSONB DEFAULT '[]'::jsonb,
    polygon_geojson JSONB,
    area_ha DOUBLE PRECISION,
    source VARCHAR(60) DEFAULT 'manual',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_geo_regions_geom ON geographic_regions USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_geo_regions_footprint ON geographic_regions USING GIST (footprint);

CREATE TABLE IF NOT EXISTS satellite_acquisitions (
    id SERIAL PRIMARY KEY,
    region_id INTEGER REFERENCES geographic_regions(id) ON DELETE SET NULL,
    provider VARCHAR(80) NOT NULL,
    collection VARCHAR(120) NOT NULL,
    item_id VARCHAR(255) NOT NULL,
    sensor VARCHAR(16) NOT NULL,
    acquired_at VARCHAR(64) NOT NULL,
    processed_at VARCHAR(64),
    cloud_cover_pct DOUBLE PRECISION,
    bbox_json JSONB DEFAULT '[]'::jsonb,
    geom geometry(Polygon, 4326),
    bands_json JSONB DEFAULT '[]'::jsonb,
    metadata_json JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sat_acq_sensor ON satellite_acquisitions(sensor);
CREATE INDEX IF NOT EXISTS idx_sat_acq_item ON satellite_acquisitions(item_id);

CREATE TABLE IF NOT EXISTS processing_jobs (
    id VARCHAR(80) PRIMARY KEY,
    job_type VARCHAR(50) NOT NULL,
    status VARCHAR(32) DEFAULT 'queued',
    progress_pct DOUBLE PRECISION DEFAULT 0.0,
    message TEXT DEFAULT '',
    payload_json JSONB DEFAULT '{}'::jsonb,
    result_json JSONB,
    error_text TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_architectures (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    role VARCHAR(100) NOT NULL,
    uses_s1 BOOLEAN DEFAULT TRUE,
    uses_s2 BOOLEAN DEFAULT TRUE,
    uses_mask BOOLEAN DEFAULT FALSE,
    default_d INTEGER DEFAULT 64,
    description TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    id VARCHAR(120) PRIMARY KEY,
    architecture_id VARCHAR(64) REFERENCES model_architectures(id),
    file_path VARCHAR(500) NOT NULL,
    meta_path VARCHAR(500),
    sha256 VARCHAR(64),
    hidden_dim INTEGER DEFAULT 64,
    params_count INTEGER DEFAULT 0,
    seed INTEGER DEFAULT 42,
    is_frozen BOOLEAN DEFAULT FALSE,
    best_epoch INTEGER,
    best_val_macro_f1 DOUBLE PRECISION,
    val_metrics_json JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS training_experiments (
    id VARCHAR(120) PRIMARY KEY,
    mlflow_run_id VARCHAR(120),
    architecture_id VARCHAR(64) NOT NULL,
    dataset_version VARCHAR(120) DEFAULT 'cache_seed42_cell1',
    seed INTEGER DEFAULT 42,
    status VARCHAR(32) DEFAULT 'queued',
    device VARCHAR(32) DEFAULT 'cpu',
    config_json JSONB DEFAULT '{}'::jsonb,
    history_json JSONB DEFAULT '[]'::jsonb,
    val_metrics_json JSONB DEFAULT '{}'::jsonb,
    best_epoch INTEGER,
    best_val_macro_f1 DOUBLE PRECISION,
    duration_s DOUBLE PRECISION,
    checkpoint_path VARCHAR(500),
    is_frozen BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id VARCHAR(120) PRIMARY KEY,
    split_name VARCHAR(32) NOT NULL,
    mask_seed INTEGER DEFAULT 1234,
    n_samples INTEGER DEFAULT 0,
    is_frozen_reference BOOLEAN DEFAULT FALSE,
    results_json JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS classification_predictions (
    id SERIAL PRIMARY KEY,
    source_type VARCHAR(40) NOT NULL,
    model_id VARCHAR(120) NOT NULL,
    predicted_class VARCHAR(80) NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    uncertainty_entropy DOUBLE PRECISION NOT NULL,
    true_class VARCHAR(80),
    s1_available_pct DOUBLE PRECISION DEFAULT 100.0,
    s2_available_pct DOUBLE PRECISION DEFAULT 100.0,
    probabilities_json JSONB DEFAULT '{}'::jsonb,
    metadata_json JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
