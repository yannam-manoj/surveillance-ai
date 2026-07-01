"""
models/user_model.py
─────────────────────
Defines the User table — stored in SQLite (the default/primary bind),
exactly as in the original SurveillanceAI app. No __bind_key__ is set,
so SQLAlchemy automatically routes this model to SQLALCHEMY_DATABASE_URI.
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
import datetime

# Single shared SQLAlchemy instance — imported by app.py and every
# model file. This avoids circular-import problems that happen if
# each model creates its own SQLAlchemy() instance.
db = SQLAlchemy()


class User(UserMixin, db.Model):
    """
    Represents a registered application user.

    Storage: SQLite (instance/surveillance.db) — unchanged from before.
    UserMixin (from flask_login) supplies the methods Flask-Login needs
    (is_authenticated, is_active, get_id, etc.) for free.
    """

    # No __bind_key__ → lives in the default SQLALCHEMY_DATABASE_URI (SQLite)

    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)  # stores a hashed password, never plaintext
    created  = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def __repr__(self):
        # Helpful for debugging in shells/logs — shows username, not password
        return f"<User id={self.id} username={self.username!r}>"
