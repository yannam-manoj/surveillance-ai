"""
app.py
───────
PHASE 3 — Flask Application Entry Point (MVC Assembly)

This file's only job is to:
  1. Create the Flask app
  2. Load configuration from config.py
  3. Initialize the database (both SQLite and MySQL binds)
  4. Set up Flask-Login
  5. Register the controllers blueprint (all actual routes live there)
  6. Run the development server

No route definitions live here anymore — see controllers/main_controller.py
for every @app.route equivalent. This keeps app.py readable as a single
"what does this app consist of" overview, while controllers/ holds the
"how does each page actually behave" logic.
"""

import os
from flask import Flask
from flask_login import LoginManager

from config import Config
from models import db, User
from controllers.main_controller import main_bp


def create_app():
    """
    Application factory — builds and configures the Flask app instance.

    Using a factory function (rather than module-level `app = Flask(...)`)
    is a Flask best practice: it makes the app easy to create multiple
    times with different configs (e.g. for automated testing later)
    without import-order side effects.
    """
    app = Flask(__name__)
    app.config.from_object(Config)

    # ── Database ────────────────────────────────────────────────
    # db.init_app() wires up BOTH the primary SQLite connection and
    # the 'mysql' bind declared in Config.SQLALCHEMY_BINDS. Every
    # model automatically uses the correct one based on its
    # __bind_key__ attribute (or lack thereof).
    db.init_app(app)

    # ── Flask-Login ─────────────────────────────────────────────
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = 'main.login'  # blueprint-qualified endpoint name

    @login_manager.user_loader
    def load_user(user_id):
        """
        Tells Flask-Login how to turn a stored user ID back into a
        User object on each request. Uses db.session.get() (the
        SQLAlchemy 2.x-correct method) rather than the deprecated
        Query.get().
        """
        return db.session.get(User, int(user_id))

    # ── Controllers (routes) ────────────────────────────────────
    # Every route defined in main_controller.py becomes active here.
    app.register_blueprint(main_bp)

    return app


# Module-level app instance — needed so `flask run` and WSGI servers
# (gunicorn, etc.) can find `app` by import, in addition to running
# this file directly with `python app.py`.
app = create_app()


if __name__ == '__main__':
    with app.app_context():
        # Safety net: ensures tables exist even if database/init_db.py
        # was never run manually. Safe to call repeatedly — skips
        # tables that already exist in either database.
        db.create_all()

        # Ensure runtime folders exist (these aren't committed to git —
        # see .gitignore — so they need to be created on first run).
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs(app.config['TRAINED_MODELS_DIR'], exist_ok=True)

    app.run(debug=True)
