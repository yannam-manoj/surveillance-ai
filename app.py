"""
DeepFake Detection System - Main Flask Application
=====================================================
Features:
    - User registration & login (Flask-Login + hashed passwords)
    - Dashboard with per-user stats and history
    - DeepFake detection on uploaded images/videos
    - Live webcam detection via MJPEG streaming
    - SQLite database (Users, ActivityLog, DetectionRecord)
    - Centralized activity logging

NOTE ON THE DETECTION MODEL
----------------------------
`analyze_frame()` below is a PLACEHOLDER heuristic (face detection +
a synthetic scoring function). It is wired up so the entire app —
routes, streaming, DB, dashboard — works end-to-end out of the box.

To make this a real deepfake detector, replace the body of
`analyze_frame()` with inference from a trained model, e.g.:
    - A CNN classifier (XceptionNet / EfficientNet) fine-tuned on
      FaceForensics++ / DFDC, loaded once at startup with
      `model = load_model("deepfake_model.h5")` or a PyTorch equivalent.
    - Feed it the cropped face region and read out a real/fake probability.
That single function is the only place model logic needs to live;
every other part of the app already knows how to consume its output.
"""

import os
import cv2
import uuid
import numpy as np
from datetime import datetime, timezone
from functools import wraps

from flask import (
    Flask, render_template, redirect, url_for, flash,
    request, Response, jsonify, session, send_from_directory
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user, login_required,
    logout_user, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from activity_tracker import ActivityTracker

# --------------------------------------------------------------------------
# App configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "instance", "app.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB upload cap

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv", "webm"}
ALLOWED_EXT = ALLOWED_IMAGE_EXT | ALLOWED_VIDEO_EXT

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)

db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "warning"

# --------------------------------------------------------------------------
# Database Models
# --------------------------------------------------------------------------
class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    is_active_account = db.Column(db.Boolean, default=True)

    logs = db.relationship("ActivityLog", backref="user", lazy="dynamic",
                            cascade="all, delete-orphan")
    detections = db.relationship("DetectionRecord", backref="user", lazy="dynamic",
                                  cascade="all, delete-orphan")

    def set_password(self, raw_password):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password):
        return check_password_hash(self.password_hash, raw_password)

    def __repr__(self):
        return f"<User {self.username}>"


class ActivityLog(db.Model):
    __tablename__ = "activity_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(120), nullable=False)
    details = db.Column(db.String(500))
    ip_address = db.Column(db.String(45))
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    def __repr__(self):
        return f"<ActivityLog {self.action} @ {self.timestamp}>"


class DetectionRecord(db.Model):
    __tablename__ = "detection_records"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    source_type = db.Column(db.String(20))       # "image", "video", "live"
    filename = db.Column(db.String(255))
    result_label = db.Column(db.String(20))      # "REAL" or "FAKE" (face authenticity)
    confidence = db.Column(db.Float)              # 0.0 - 100.0
    activity_label = db.Column(db.String(20))     # WALKING / JUMPING / WAVING / SITTING / STANDING
    activity_confidence = db.Column(db.Float)
    talking_label = db.Column(db.String(20))      # TALKING / SILENT
    talking_confidence = db.Column(db.Float)
    frames_analyzed = db.Column(db.Integer, default=1)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    def __repr__(self):
        return f"<DetectionRecord {self.filename} -> {self.result_label}>"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# --------------------------------------------------------------------------
# Activity logging helper
# --------------------------------------------------------------------------
def log_activity(action, details="", user_id=None):
    """Persist a row to ActivityLog. Never lets logging errors break a request."""
    try:
        entry = ActivityLog(
            user_id=user_id if user_id is not None else (current_user.id if current_user.is_authenticated else None),
            action=action,
            details=details,
            ip_address=request.remote_addr,
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as exc:  # pragma: no cover - defensive
        db.session.rollback()
        app.logger.error(f"Failed to log activity '{action}': {exc}")


def roles_or_self_required(f):
    """Placeholder for future role-based access control."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)
    return wrapper


def allowed_file(filename, allowed_set=ALLOWED_EXT):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


# --------------------------------------------------------------------------
# Detection logic (placeholder — see module docstring)
# --------------------------------------------------------------------------
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def analyze_frame(frame):
    """
    Run detection on a single BGR frame (numpy array).

    Returns:
        annotated_frame (np.ndarray), label (str: 'REAL'/'FAKE'/'NO FACE'),
        confidence (float 0-100)

    PLACEHOLDER LOGIC: detects faces with a Haar cascade, then derives a
    pseudo-confidence from local pixel-variance (a very rough proxy some
    naive deepfakes' compression artifacts). Replace the block marked
    below with a real model's forward pass for production use.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return frame, "NO FACE", 0.0

    label, confidence = "REAL", 50.0
    for (x, y, w, h) in faces:
        face_roi = gray[y:y + h, x:x + w]

        # ---- REPLACE THIS BLOCK WITH REAL MODEL INFERENCE ----
        variance = float(np.var(face_roi))
        pseudo_score = min(100.0, max(0.0, (variance / 45.0)))
        label = "FAKE" if pseudo_score < 35 else "REAL"
        confidence = round(100 - pseudo_score, 2) if label == "FAKE" else round(pseudo_score, 2)
        # -------------------------------------------------------

        color = (0, 0, 255) if label == "FAKE" else (0, 200, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label} {confidence:.1f}%", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return frame, label, confidence


def analyze_media_file(filepath, source_type):
    """
    Run detection over a saved image or video file.
    For video, samples up to MAX_SAMPLE_FRAMES evenly spaced frames
    and averages the resulting confidences.
    """
    MAX_SAMPLE_FRAMES = 15
    labels, confidences, frames_checked = [], [], 0

    if source_type == "image":
        frame = cv2.imread(filepath)
        if frame is None:
            return "UNKNOWN", 0.0, 0
        _, label, conf = analyze_frame(frame)
        if label != "NO FACE":
            labels.append(label)
            confidences.append(conf)
        frames_checked = 1

    else:  # video
        cap = cv2.VideoCapture(filepath)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, total_frames // MAX_SAMPLE_FRAMES)

        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                _, label, conf = analyze_frame(frame)
                if label != "NO FACE":
                    labels.append(label)
                    confidences.append(conf)
                frames_checked += 1
            idx += 1
            if frames_checked >= MAX_SAMPLE_FRAMES:
                break
        cap.release()

    if not labels:
        return "UNKNOWN", 0.0, frames_checked

    fake_ratio = labels.count("FAKE") / len(labels)
    final_label = "FAKE" if fake_ratio >= 0.5 else "REAL"
    final_confidence = round(float(np.mean(confidences)), 2)
    return final_label, final_confidence, frames_checked


# --------------------------------------------------------------------------
# Live streaming (webcam) generator
# --------------------------------------------------------------------------
def gen_live_frames():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        return

    tracker = ActivityTracker()
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            # 1) Body activity + talking + hand-gesture detection (draws skeletons + banner)
            annotated, body_label, body_conf, face_act_label, face_act_conf, hands_info = tracker.process(frame)

            # 2) Face authenticity (deepfake) detection (draws box around face)
            annotated, fake_label, fake_conf = analyze_frame(annotated)

            ok, buffer = cv2.imencode(".jpg", annotated)
            if not ok:
                continue

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        camera.release()
        tracker.close()


# --------------------------------------------------------------------------
# Routes: Auth
# --------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        errors = []
        if not username or not email or not password:
            errors.append("All fields are required.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters.")
        if User.query.filter_by(username=username).first():
            errors.append("Username already taken.")
        if User.query.filter_by(email=email).first():
            errors.append("Email already registered.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("register.html", username=username, email=email)

        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        log_activity("register", f"New account created: {username}", user_id=user.id)
        flash("Account created successfully. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        identifier = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        user = User.query.filter(
            (User.username == identifier) | (User.email == identifier.lower())
        ).first()

        if user and user.check_password(password):
            login_user(user, remember=remember)
            log_activity("login", f"User {user.username} logged in", user_id=user.id)
            next_page = request.args.get("next")
            flash(f"Welcome back, {user.username}!", "success")
            return redirect(next_page or url_for("dashboard"))

        log_activity("login_failed", f"Failed login attempt for '{identifier}'")
        flash("Invalid username/email or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    log_activity("logout", f"User {current_user.username} logged out", user_id=current_user.id)
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# --------------------------------------------------------------------------
# Routes: Dashboard
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return redirect(url_for("dashboard") if current_user.is_authenticated else url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    recent_detections = (
        DetectionRecord.query.filter_by(user_id=current_user.id)
        .order_by(DetectionRecord.timestamp.desc())
        .limit(10)
        .all()
    )
    recent_activity = (
        ActivityLog.query.filter_by(user_id=current_user.id)
        .order_by(ActivityLog.timestamp.desc())
        .limit(15)
        .all()
    )

    total = DetectionRecord.query.filter_by(user_id=current_user.id).count()
    fake_count = DetectionRecord.query.filter_by(user_id=current_user.id, result_label="FAKE").count()
    real_count = DetectionRecord.query.filter_by(user_id=current_user.id, result_label="REAL").count()

    stats = {
        "total": total,
        "fake_count": fake_count,
        "real_count": real_count,
        "fake_pct": round((fake_count / total) * 100, 1) if total else 0,
    }

    return render_template(
        "dashboard.html",
        recent_detections=recent_detections,
        recent_activity=recent_activity,
        stats=stats,
        active_page="dashboard",
    )


# --------------------------------------------------------------------------
# Routes: Upload & analyze image/video
# --------------------------------------------------------------------------
@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        file = request.files.get("media_file")

        if not file or file.filename == "":
            flash("No file selected.", "danger")
            return redirect(url_for("upload"))

        if not allowed_file(file.filename):
            flash("Unsupported file type.", "danger")
            return redirect(url_for("upload"))

        ext = file.filename.rsplit(".", 1)[1].lower()
        source_type = "image" if ext in ALLOWED_IMAGE_EXT else "video"

        unique_name = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(filepath)

        label, confidence, frames_checked = analyze_media_file(filepath, source_type)

        record = DetectionRecord(
            user_id=current_user.id,
            source_type=source_type,
            filename=unique_name,
            result_label=label,
            confidence=confidence,
            frames_analyzed=frames_checked,
        )
        db.session.add(record)
        db.session.commit()

        log_activity(
            "upload_detection",
            f"Analyzed {source_type} '{file.filename}' -> {label} ({confidence}%)",
            user_id=current_user.id,
        )

        flash(f"Analysis complete: {label} ({confidence}% confidence)", "info")
        return render_template(
            "upload.html",
            result_label=label,
            confidence=confidence,
            source_type=source_type,
            media_url=url_for("static", filename=f"uploads/{unique_name}"),
            active_page="upload",
        )

    return render_template("upload.html", active_page="upload")


# --------------------------------------------------------------------------
# Routes: Live detection (webcam streaming)
# --------------------------------------------------------------------------
@app.route("/live")
@login_required
def live():
    log_activity("live_session_start", "User opened live detection page", user_id=current_user.id)
    return render_template("live.html", active_page="live")


@app.route("/video_feed")
@login_required
def video_feed():
    return Response(gen_live_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/live/snapshot_result", methods=["POST"])
@login_required
def live_snapshot_result():
    """
    Optional endpoint: the front-end can POST a periodic snapshot summary
    (e.g. current label/confidence) here to persist a DetectionRecord
    for the live session without saving every frame to disk.
    """
    data = request.get_json(silent=True) or {}
    label = data.get("label", "UNKNOWN")
    confidence = float(data.get("confidence", 0.0))
    activity_label = data.get("activity_label")
    activity_confidence = float(data.get("activity_confidence", 0.0)) if data.get("activity_confidence") is not None else None
    talking_label = data.get("talking_label")
    talking_confidence = float(data.get("talking_confidence", 0.0)) if data.get("talking_confidence") is not None else None

    record = DetectionRecord(
        user_id=current_user.id,
        source_type="live",
        filename=None,
        result_label=label,
        confidence=confidence,
        activity_label=activity_label,
        activity_confidence=activity_confidence,
        talking_label=talking_label,
        talking_confidence=talking_confidence,
        frames_analyzed=1,
    )
    db.session.add(record)
    db.session.commit()

    return jsonify({"status": "ok"})


# --------------------------------------------------------------------------
# Error handlers
# --------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(413)
def file_too_large(e):
    flash("File too large. Max upload size is 100 MB.", "danger")
    return redirect(url_for("upload"))


@app.errorhandler(500)
def server_error(e):
    db.session.rollback()
    return render_template("500.html"), 500


# --------------------------------------------------------------------------
# CLI helper: initialize DB
# --------------------------------------------------------------------------
@app.cli.command("init-db")
def init_db():
    """Run with: flask --app app.py init-db"""
    db.create_all()
    print("Database initialized.")


with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
