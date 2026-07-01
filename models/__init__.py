"""
models/__init__.py
────────────────────
Makes the models package's public API explicit. Other files import
like this:

    from models import db, User, Prediction

instead of having to know the internal file layout
(models.user_model, models.prediction_model). This is the standard
pattern for keeping internal reorganization from breaking imports
elsewhere in the app.
"""

from models.user_model import db, User
from models.prediction_model import Prediction

__all__ = ['db', 'User', 'Prediction']
