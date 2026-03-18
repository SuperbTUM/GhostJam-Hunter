-- SQL Schema for Traffic Audit Results
CREATE TABLE IF NOT EXISTS traffic_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- Geolocation
    my_lat REAL,
    my_lon REAL,
    dest_lat REAL,
    dest_lon REAL,
    
    -- Data Points
    google_rating REAL,         -- The "Before" (Maps)
    sensor_congestion REAL,     -- TomTom speed-based %
    is_holiday BOOLEAN,         -- Flag for US public holidays
    camera_description TEXT,    -- LLM vision summary
    
    -- LLM Judge Results
    is_accurate BOOLEAN,
    corrected_rating REAL,      -- The "After" (Ground Truth)
    status TEXT,                -- ACCURATE, GHOST_JAM, BLIND_SPOT
    reasoning TEXT
);

-- Index for Heatmap generation
CREATE INDEX idx_geolocation ON traffic_audits (my_lat, my_lon);
CREATE INDEX idx_timestamp ON traffic_audits (timestamp);
