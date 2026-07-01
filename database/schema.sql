-- ════════════════════════════════════════════════════════════
-- schema.sql — Reference Schema (Documentation Only)
-- ════════════════════════════════════════════════════════════
-- This file documents the exact table structure that
-- database/init_db.py creates automatically via SQLAlchemy.
--
-- You do NOT need to run this file manually — db.create_all()
-- in init_db.py generates these tables for you. This file exists
-- so you (or anyone reviewing the project) can see the schema
-- without reading Python ORM code, and as a reference if you
-- ever need to recreate the MySQL table by hand.
--
-- ── Prediction table (MySQL: human_recognition_db) ────────────

CREATE TABLE IF NOT EXISTS prediction (
    id                  INT AUTO_INCREMENT PRIMARY KEY,
    filename            VARCHAR(255) NOT NULL,
    predicted_activity  VARCHAR(100) NOT NULL,
    confidence          FLOAT NOT NULL DEFAULT 0.0,
    prediction_date     DATE,
    prediction_time     TIME,
    source_type         VARCHAR(20) DEFAULT 'activity'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── User table (SQLite: instance/surveillance.db) ─────────────
-- Shown here for completeness — this table actually lives in
-- SQLite, not MySQL, per the project's hybrid database design.
--
-- CREATE TABLE user (
--     id        INTEGER PRIMARY KEY AUTOINCREMENT,
--     username  VARCHAR(50) UNIQUE NOT NULL,
--     password  VARCHAR(200) NOT NULL,
--     created   DATETIME
-- );
