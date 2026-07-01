"""
database/init_db.py
─────────────────────
One-time setup script that creates every table in both databases:
  - User table        → SQLite  (instance/surveillance.db)
  - Prediction table  → MySQL   (human_recognition_db)

Run this once after cloning the project or after deleting a database
file, before starting app.py for the first time:

    python -m database.init_db

Why a separate script instead of just calling db.create_all() inside
app.py on every startup: db.create_all() is safe to call repeatedly
(it skips tables that already exist), and app.py DOES still call it
on startup as a safety net — but having this standalone script makes
the first-time setup explicit and lets you verify each database
connection independently, with clear error messages if MySQL isn't
reachable, before ever touching the Flask app.
"""

import sys
import os

# Allow running this script directly (python database/init_db.py)
# by ensuring the project root is on the import path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask
from config import Config
from models import db, User, Prediction


def create_app_for_init():
    """
    Builds a minimal Flask app instance just for running database
    setup — no routes, no Flask-Login, nothing beyond what
    SQLAlchemy needs to connect and issue CREATE TABLE statements.
    """
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    return app


def init_databases():
    """
    Creates all tables across both bound databases.

    db.create_all() inspects every registered model's __bind_key__
    and routes each CREATE TABLE statement to the correct connection
    automatically — User goes to SQLite, Prediction goes to MySQL,
    all from this single call.
    """
    app = create_app_for_init()

    with app.app_context():
        # Ensure the SQLite 'instance' folder exists before SQLite
        # tries to create the .db file inside it.
        instance_dir = os.path.join(os.path.dirname(__file__), '..', 'instance')
        os.makedirs(instance_dir, exist_ok=True)

        print("[INFO] Connecting to databases and creating tables...")

        try:
            db.create_all()
            print("[SUCCESS] All tables created successfully.")
            print("          - User table        → SQLite  (instance/surveillance.db)")
            print("          - Prediction table   → MySQL   (human_recognition_db)")
        except Exception as e:
            print(f"[ERROR] Failed to create tables: {e}")
            print("[HINT]  Check that MySQL is running and your .env credentials are correct.")
            sys.exit(1)


if __name__ == '__main__':
    init_databases()
