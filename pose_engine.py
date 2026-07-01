import os
import secrets
from flask import Flask, render_template, request, Response, jsonify, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# Import your custom engines
try:
    from pose_engine import gen_frames, get_latest_activity
except ImportError:
    # Fallback if pose_engine isn't complete yet
    def gen_frames(): return []
    def get_latest_activity(): return {"activity": "None", "confidence": 0.0}

try:
    from deepfake_engine import analyze_video
except ImportError:
    # Fallback if deepfake_engine isn't complete yet
    def analyze_video(p): return {"verdict": "UNKNOWN", "score": 0.0, "logs": []}

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(16)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///surveillance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models_store', exist_ok=True)
os.makedirs('templates', exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- DATABASE MODELS ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

class ActivityLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    activity = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    source = db.Column(db.String(50), nullable=False) # 'Live' or 'Upload'
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- ROUTES ---
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('detect'))
        flash('Invalid username or password', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return render_template('register.html')
            
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/detect')
@login_required
def detect():
    return render_template('detect.html')

@app.route('/start_stream')
@login_required
def start_stream():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/current_activity')
@login_required
def current_activity():
    data = get_latest_activity()
    return jsonify(data)

@app.route('/log_activity', methods=['POST'])
@login_required
def log_activity():
    data = request.json
    new_log = ActivityLog(
        user_id=current_user.id,
        activity=data.get('activity'),
        confidence=float(data.get('confidence', 0)),
        source=data.get('source', 'Live')
    )
    db.session.add(new_log)
    db.session.commit()
    return jsonify({"status": "success"})

@app.route('/upload_detect', methods=['POST'])
@login_required
def upload_detect():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "Empty file name"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Run DeepFake detection pipeline
    result = analyze_video(filepath)
    
    # Log the result to analytics database
    new_log = ActivityLog(
        user_id=current_user.id,
        activity=f"DeepFake Scan: {result['verdict']}",
        confidence=result['score'],
        source='Upload'
    )
    db.session.add(new_log)
    db.session.commit()

    return jsonify(result)

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/api/logs')
@login_required
def api_logs():
    logs = ActivityLog.query.filter_by(user_id=current_user.id).order_by(ActivityLog.timestamp.desc()).all()
    return jsonify([{
        'id': l.id,
        'activity': l.activity,
        'confidence': l.confidence,
        'source': l.source,
        'timestamp': l.timestamp.strftime('%Y-%m-%d %H:%M:%S')
    } for l in logs])

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)