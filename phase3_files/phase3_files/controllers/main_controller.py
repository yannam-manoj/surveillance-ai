"""
controllers/main_controller.py
─────────────────────────────────
PHASE 3 — All application routes, organized as a single Flask Blueprint.

Why a Blueprint instead of routes directly on `app`:
    A Blueprint lets app.py stay a thin "assembly" file (create the app,
    register the blueprint, run it) while every actual route lives here.
    This is the Controller layer in MVC — it receives HTTP requests,
    talks to Models (User, Prediction) and Utils (pose_engine,
    deepfake_engine), and returns a View (render_template / jsonify).

Per project decision: kept as ONE file for simplicity. Routes are
grouped with comment headers below so navigating this file is still
easy even though everything lives in one place.

Per project decision: the existing detection routes (start_stream,
stop_stream, upload_detect, current_activity, log_activity) are kept
exactly as they were in the old app.py — calling the existing
pose_engine.py / deepfake_engine.py unchanged. These will be rewired
to the new MVC utils/ structure in later phases (6-10), not here.
"""

import os
import json
from flask import (
    Blueprint, render_template, redirect, url_for,
    request, Response, jsonify, current_app
)
from flask_login import (
    login_user, login_required, logout_user, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from models import db, User, Prediction
from config import allowed_video_file

# Existing detection engines — UNCHANGED, imported as-is per project
# decision to keep these working without modification in Phase 3.
from pose_engine import gen_frames, get_current_activity
from deepfake_engine import analyze_video_file

# ── Blueprint registration ──────────────────────────────────────
# 'main' is this blueprint's namespace — url_for('main.detect') etc.
# Registered onto the Flask app inside app.py via app.register_blueprint().
main_bp = Blueprint('main', __name__)

# Module-level streaming flag — shared across requests, exactly as
# the original app.py had it. (A future phase may move this into a
# proper session-scoped or per-user state; left as-is here per scope.)
streaming = False


# ════════════════════════════════════════════════════════════════
# PUBLIC ROUTES — Home / About
# ════════════════════════════════════════════════════════════════

@main_bp.route('/')
def home():
    """Landing page — publicly accessible, no login required."""
    return render_template('home.html')


@main_bp.route('/about')
def about():
    """About page explaining the system pipeline — publicly accessible."""
    return render_template('about.html')


# ════════════════════════════════════════════════════════════════
# AUTHENTICATION ROUTES — Register / Login / Logout
# ════════════════════════════════════════════════════════════════

@main_bp.route('/register', methods=['GET', 'POST'])
def register():
    """
    New user registration.
    Users are stored in SQLite via the User model (models/user_model.py).
    Auto-logs the user in immediately after successful registration.
    """
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            error = 'Both username and password are required.'
        elif len(username) < 3:
            error = 'Username must be at least 3 characters.'
        elif len(password) < 4:
            error = 'Password must be at least 4 characters.'
        elif User.query.filter_by(username=username).first():
            error = f'Username "{username}" already exists. Please choose another.'
        else:
            try:
                hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
                new_user  = User(username=username, password=hashed_pw)
                db.session.add(new_user)
                db.session.commit()
                login_user(new_user)
                return redirect(url_for('main.detect'))
            except Exception as e:
                db.session.rollback()
                error = f'Registration failed: {str(e)}'

    return render_template('register.html', error=error)


@main_bp.route('/login', methods=['GET', 'POST'])
def login():
    """
    User login. Validates against the SQLite User table and shows
    a specific error message for each failure case rather than
    silently reloading the page.
    """
    if current_user.is_authenticated:
        return redirect(url_for('main.detect'))

    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username and not password:
            error = 'Please enter your username and password.'
        elif not username:
            error = 'Please enter your username.'
        elif not password:
            error = 'Please enter your password.'
        else:
            user = User.query.filter_by(username=username).first()
            if user is None:
                error = f'No account found for "{username}". Please register first.'
            elif not check_password_hash(user.password, password):
                error = 'Incorrect password. Please try again.'
            else:
                login_user(user, remember=True)
                return redirect(url_for('main.detect'))

    return render_template('login.html', error=error)


@main_bp.route('/logout')
@login_required
def logout():
    """Ends the current user's session and returns to the home page."""
    logout_user()
    return redirect(url_for('main.home'))


# ════════════════════════════════════════════════════════════════
# DETECTION ROUTES — Live stream, upload, start/stop
# (Kept exactly as the original app.py — unchanged engines, per
#  project decision to defer rewiring until later phases)
# ════════════════════════════════════════════════════════════════

@main_bp.route('/detect')
@login_required
def detect():
    """
    Detection Lab page. Pulls the current user's recent prediction
    history from MySQL (via the Prediction model) to populate the
    activity log shown on the page.
    """
    logs = (
        Prediction.query
        .order_by(Prediction.prediction_date.desc(), Prediction.prediction_time.desc())
        .limit(20)
        .all()
    )
    return render_template('detect.html', logs=logs)


@main_bp.route('/start_stream')
@login_required
def start_stream():
    """Starts the MJPEG webcam stream via the existing pose_engine."""
    global streaming
    streaming = True
    return Response(
        gen_frames(streaming_flag=lambda: streaming),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@main_bp.route('/stop_stream')
@login_required
def stop_stream():
    """Stops the active webcam stream."""
    global streaming
    streaming = False
    return jsonify({'status': 'stopped'})


@main_bp.route('/log_activity', methods=['POST'])
@login_required
def log_activity():
    """
    Logs one detected activity to the MySQL Prediction table.

    NOTE: this now writes to Prediction (MySQL) instead of the old
    SQLite ActivityLog model, per the Phase 2 database migration.
    The JSON payload shape from the frontend is unchanged.
    """
    data = request.get_json()

    prediction = Prediction(
        filename=f"live_session_user_{current_user.id}",
        predicted_activity=data.get('activity', 'Unknown'),
        confidence=data.get('confidence', 0.0),
        source_type=data.get('source', 'live'),
    )
    db.session.add(prediction)
    db.session.commit()
    return jsonify({'status': 'logged'})


@main_bp.route('/current_activity')
@login_required
def current_activity():
    """Polled by the frontend every ~1.2s to update the live HUD."""
    return jsonify(get_current_activity())


@main_bp.route('/upload_detect', methods=['POST'])
@login_required
def upload_detect():
    """
    Handles uploaded video files for deepfake analysis. Saves the
    result as a Prediction row in MySQL (source_type='upload').
    """
    if 'video' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['video']
    if file.filename == '' or not allowed_video_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use MP4, AVI, MOV or MKV.'}), 400

    upload_folder = current_app.config['UPLOAD_FOLDER']
    os.makedirs(upload_folder, exist_ok=True)

    filename = secure_filename(file.filename)
    filepath = os.path.join(upload_folder, filename)
    file.save(filepath)

    result = analyze_video_file(filepath)

    prediction = Prediction(
        filename=filename,
        predicted_activity=f"DeepFake: {result['verdict']}",
        confidence=result['confidence'] / 100.0,
        source_type='deepfake',
    )
    db.session.add(prediction)
    db.session.commit()

    return jsonify(result)


# ════════════════════════════════════════════════════════════════
# DASHBOARD ROUTES — Prediction history and analytics
# ════════════════════════════════════════════════════════════════

@main_bp.route('/dashboard')
@login_required
def dashboard():
    """
    Displays prediction history pulled from MySQL, with an activity
    distribution summary for the Chart.js visualizations.
    """
    logs = Prediction.query.order_by(Prediction.id.desc()).all()

    activity_counts = {}
    for log in logs:
        activity_counts[log.predicted_activity] = (
            activity_counts.get(log.predicted_activity, 0) + 1
        )

    return render_template(
        'dashboard.html',
        logs=logs,
        activity_counts=json.dumps(activity_counts),
    )


@main_bp.route('/api/logs')
@login_required
def api_logs():
    """
    JSON API for the 50 most recent predictions — used by any
    frontend JS that wants to poll/refresh the dashboard without a
    full page reload. Uses Prediction.to_dict() for serialization.
    """
    logs = (
        Prediction.query
        .order_by(Prediction.id.desc())
        .limit(50)
        .all()
    )
    return jsonify([log.to_dict() for log in logs])
