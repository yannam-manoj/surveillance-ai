"""
models/prediction_model.py
────────────────────────────
Defines the Prediction table — stored in MySQL (the 'mysql' bind
declared in config.py's SQLALCHEMY_BINDS). Every activity/deepfake
detection result gets logged here for the Dashboard to display.
"""

from models.user_model import db
import datetime


class Prediction(db.Model):
    """
    Represents a single AI prediction result — either a live activity
    detection or an uploaded-video analysis.

    Storage: MySQL (human_recognition_db.prediction table).
    __bind_key__ = 'mysql' tells SQLAlchemy to route every query and
    write for this model to the MySQL connection instead of the
    default SQLite one.
    """

    __bind_key__ = 'mysql'

    id                 = db.Column(db.Integer, primary_key=True)

    # Filename of the source: webcam session label, or the uploaded
    # video's saved filename. Nullable not allowed — every prediction
    # must be traceable to a source.
    filename           = db.Column(db.String(255), nullable=False)

    # The predicted activity label, e.g. "Walking", "Running", "FAKE".
    predicted_activity = db.Column(db.String(100), nullable=False)

    # Model confidence as a float between 0.0 and 1.0 (e.g. 0.873 = 87.3%).
    confidence         = db.Column(db.Float, nullable=False, default=0.0)

    # Split into separate date and time columns (per spec) rather than
    # a single DateTime, so the Dashboard can filter/group by date
    # without needing to format a combined timestamp every time.
    prediction_date    = db.Column(db.Date, default=datetime.date.today)
    prediction_time    = db.Column(db.Time, default=lambda: datetime.datetime.now().time())

    # Which pipeline produced this row — useful once Module 2
    # (DeepFake Detection) starts writing to the same table.
    source_type        = db.Column(db.String(20), default='activity')  # 'activity' or 'deepfake'

    def __repr__(self):
        return (f"<Prediction id={self.id} activity={self.predicted_activity!r} "
                f"confidence={self.confidence:.2f}>")

    def to_dict(self):
        """
        Serializes this row to a plain dict — used by the Dashboard's
        JSON API endpoint and by Jinja templates that prefer dict access.
        """
        return {
            'id':                 self.id,
            'filename':           self.filename,
            'predicted_activity': self.predicted_activity,
            'confidence':         round(self.confidence * 100, 1),  # as a percentage
            'prediction_date':    self.prediction_date.strftime('%Y-%m-%d') if self.prediction_date else None,
            'prediction_time':    self.prediction_time.strftime('%H:%M:%S') if self.prediction_time else None,
            'source_type':        self.source_type,
        }
