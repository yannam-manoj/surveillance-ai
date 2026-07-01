"""
config.py
─────────
Centralized configuration for the HumanRecognition application.

Dual Database Setup: Users stay in SQLite, Predictions move to MySQL.

IMPORTANT FIX: MySQL passwords containing special characters (@, :, /, etc.)
must be URL-encoded before being inserted into the connection string, since
those characters have reserved meaning in URLs (e.g. @ separates
credentials from host). urllib.parse.quote_plus() handles this safely.
"""

import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024

    SQLALCHEMY_DATABASE_URI = 'sqlite:///' + os.path.join(BASE_DIR, 'instance', 'surveillance.db')

    MYSQL_USER     = os.environ.get('MYSQL_USER', 'root')
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '')
    MYSQL_HOST     = os.environ.get('MYSQL_HOST', 'localhost')
    MYSQL_PORT     = os.environ.get('MYSQL_PORT', '3306')
    MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'human_recognition_db')

    _MYSQL_PASSWORD_ENCODED = quote_plus(MYSQL_PASSWORD)

    SQLALCHEMY_BINDS = {
        'mysql': (
            f"mysql+pymysql://{MYSQL_USER}:{_MYSQL_PASSWORD_ENCODED}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
        )
    }

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_FOLDER        = os.path.join(BASE_DIR, 'uploads')
    DATASET_TRAIN_DIR    = os.path.join(BASE_DIR, 'dataset', 'train')
    DATASET_TEST_DIR     = os.path.join(BASE_DIR, 'dataset', 'test')
    TRAINED_MODELS_DIR   = os.path.join(BASE_DIR, 'trained_models')

    ACTIVITY_MODEL_H5    = os.path.join(TRAINED_MODELS_DIR, 'activity_model.h5')
    ACTIVITY_MODEL_JSON  = os.path.join(TRAINED_MODELS_DIR, 'activity_model.json')
    DEEPFAKE_MODEL_H5    = os.path.join(TRAINED_MODELS_DIR, 'deepfake_model.h5')
    DEEPFAKE_MODEL_JSON  = os.path.join(TRAINED_MODELS_DIR, 'deepfake_model.json')

    ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

    ACTIVITY_CLASSES = [
        'Walking', 'Running', 'Jumping', 'Standing',
        'Sitting', 'Talking', 'Bending', 'Kneeling',
    ]


def allowed_video_file(filename: str) -> bool:
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_VIDEO_EXTENSIONS
    )