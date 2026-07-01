"""
deepfake_engine.py — A19 DeepFake Detection
Pipeline:
  1. Pre-process  : sample up to 30 frames from uploaded video
  2. Face detect  : Haar Cascade (OpenCV built-in)
  3. Feature ext  : FFT frequency artifact score + ELA score
  4. Model infer  : DL model if available, else heuristic
  5. Output       : verdict (REAL / FAKE), confidence %, thumbnail
"""

import cv2
import numpy as np
import os, json, base64

# ── Optional DL model ──────────────────────────────────────────
MODELS_DIR    = 'models_store'
DEEPFAKE_H5   = os.path.join(MODELS_DIR, 'deepfake_model.h5')
DEEPFAKE_PT   = os.path.join(MODELS_DIR, 'deepfake_model.pt')

df_model = None

def load_deepfake_model():
    global df_model
    if os.path.exists(DEEPFAKE_H5):
        try:
            from tensorflow.keras.models import load_model
            df_model = load_model(DEEPFAKE_H5)
            print("[INFO] DeepFake Keras model loaded.")
            return
        except Exception as e:
            print(f"[WARN] Keras deepfake model error: {e}")
    if os.path.exists(DEEPFAKE_PT):
        try:
            import torch
            df_model = torch.load(DEEPFAKE_PT, map_location='cpu')
            df_model.eval()
            print("[INFO] DeepFake PyTorch model loaded.")
            return
        except Exception as e:
            print(f"[WARN] PyTorch deepfake model error: {e}")
    print("[INFO] No deepfake model found — using heuristic analysis.")

load_deepfake_model()

# ── Face region extractor ──────────────────────────────────────
def extract_face_region(frame):
    """Return cropped face ROI or None using Haar cascade."""
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    return frame[y:y + h, x:x + w]

# ── Heuristic feature functions ────────────────────────────────
def compute_frequency_score(face_roi):
    """
    High-frequency energy ratio via FFT.
    DeepFakes often carry unusual high-frequency artifacts.
    """
    gray  = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    fft   = np.fft.fft2(gray.astype(np.float32))
    shift = np.fft.fftshift(fft)
    mag   = np.abs(shift)
    h, w  = mag.shape
    mask  = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), min(h, w) // 6, 1, -1)
    low  = np.sum(mag * mask)
    high = np.sum(mag) - low
    return float(high / (low + 1e-6))

def compute_ela_score(face_roi):
    """
    Error Level Analysis — measures JPEG re-compression inconsistency.
    Manipulated regions tend to have higher ELA residuals.
    """
    tmp = '/tmp/_ela_tmp.jpg'
    cv2.imwrite(tmp, face_roi, [cv2.IMWRITE_JPEG_QUALITY, 75])
    reloaded = cv2.imread(tmp)
    if reloaded is None or reloaded.shape != face_roi.shape:
        return 0.0
    diff = cv2.absdiff(face_roi, reloaded).astype(np.float32)
    return float(np.mean(diff))

def heuristic_score(frames_sample):
    """Aggregate heuristic fake-probability score across sampled frames."""
    freq_scores, ela_scores = [], []
    for frame in frames_sample:
        face = extract_face_region(frame)
        if face is None or face.size == 0:
            continue
        face_r = cv2.resize(face, (128, 128))
        freq_scores.append(compute_frequency_score(face_r))
        ela_scores.append(compute_ela_score(face_r))

    if not freq_scores:
        return 0.5   # no face detected — uncertain

    avg_freq = np.mean(freq_scores)
    avg_ela  = np.mean(ela_scores)

    freq_weight = np.clip((avg_freq - 0.5) / 2.0,  0, 1)
    ela_weight  = np.clip((avg_ela  - 5.0) / 15.0, 0, 1)
    score = 0.5 * freq_weight + 0.5 * ela_weight
    return float(np.clip(score, 0, 1))

def dl_score(frames_sample):
    """Use DL model if available; returns None if unavailable."""
    if df_model is None:
        return None
    try:
        batch = []
        for frame in frames_sample:
            face = extract_face_region(frame)
            if face is None:
                continue
            face_r = cv2.resize(face, (128, 128)).astype(np.float32) / 255.0
            batch.append(face_r)
        if not batch:
            return None
        x     = np.array(batch)
        preds = df_model.predict(x, verbose=0)
        # Assumes output: [real_prob, fake_prob] or single fake_prob
        return float(
            np.mean(preds[:, 1]) if preds.shape[1] > 1 else np.mean(preds)
        )
    except Exception:
        return None

# ── Main public function ───────────────────────────────────────
def analyze_video_file(filepath, max_frames=30):
    """
    Sample up to max_frames from the video, run detection, return result dict.
    Result keys:
      verdict, confidence, fake_prob, method,
      frames_analyzed, duration_sec, thumbnail (base64 JPEG)
    """
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return {'verdict': 'ERROR', 'confidence': 0.0,
                'message': 'Cannot open video file.'}

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    step  = max(1, total // max_frames)

    frames_sample = []
    thumb_b64     = None

    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (320, 240))
        frames_sample.append(frame)
        if thumb_b64 is None:
            _, buf  = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            thumb_b64 = base64.b64encode(buf.tobytes()).decode()
        if len(frames_sample) >= max_frames:
            break

    cap.release()

    if not frames_sample:
        return {'verdict': 'ERROR', 'confidence': 0.0,
                'message': 'No frames could be read from the video.'}

    # Try DL model first, fall back to heuristic
    score  = dl_score(frames_sample)
    method = 'DL Model'
    if score is None:
        score  = heuristic_score(frames_sample)
        method = 'Heuristic (FFT + ELA)'

    verdict    = 'FAKE' if score > 0.5 else 'REAL'
    confidence = round((score if verdict == 'FAKE' else 1 - score) * 100, 1)

    return {
        'verdict':         verdict,
        'confidence':      confidence,
        'fake_prob':       round(score * 100, 1),
        'method':          method,
        'frames_analyzed': len(frames_sample),
        'duration_sec':    round(total / fps, 1),
        'thumbnail':       thumb_b64,
    }
