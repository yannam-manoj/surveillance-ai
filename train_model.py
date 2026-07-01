"""
train_model.py — B14 Activity Recognition Training Script
──────────────────────────────────────────────────────────
Data Layout:
  dataset/
    train/
      walking/   *.jpg / *.png
      running/   ...
      jumping/   ...
      ...
    test/
      walking/   ...
      ...

Steps:
  1. Load images from dataset/
  2. Extract 15 MediaPipe joint-angle features per image
  3. Train a 3-layer dense network
  4. Save model.h5 + model.json (label map + scaler params)

Usage:
  python train_model.py
"""

import os, json
import numpy as np

DATASET_DIR     = 'dataset'
MODELS_DIR      = 'models_store'
MODEL_H5_PATH   = os.path.join(MODELS_DIR, 'activity_model.h5')
MODEL_JSON_PATH = os.path.join(MODELS_DIR, 'activity_model.json')

os.makedirs(MODELS_DIR, exist_ok=True)

# ── Feature extraction ─────────────────────────────────────────
def extract_features_from_image(img_path):
    """Run MediaPipe Pose on a single image; return 15-D feature vector or None."""
    import cv2
    from mediapipe.python.solutions import pose as mp_pose

    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (640, 480))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(rgb)

    if not results.pose_landmarks:
        return None

    L = results.pose_landmarks.landmark

    def pt(i):
        return [L[i].x, L[i].y]

    def angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        r   = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        ang = abs(np.degrees(r))
        return 360 - ang if ang > 180 else ang

    l_sh, l_el, l_wr = pt(11), pt(13), pt(15)
    r_sh, r_el, r_wr = pt(12), pt(14), pt(16)
    l_hp, l_kn, l_an = pt(23), pt(25), pt(27)
    r_hp, r_kn, r_an = pt(24), pt(26), pt(28)

    return [
        angle(l_hp, l_kn, l_an),  angle(r_hp, r_kn, r_an),   # knee angles
        angle(l_sh, l_hp, l_kn),  angle(r_sh, r_hp, r_kn),   # hip angles
        angle(l_sh, l_el, l_wr),  angle(r_sh, r_el, r_wr),   # elbow angles
        l_wr[1], r_wr[1],                                      # wrist Y
        l_sh[1], r_sh[1],                                      # shoulder Y
        l_hp[1], r_hp[1],                                      # hip Y
        l_kn[1], r_kn[1],                                      # knee Y
        L[0].y,                                                 # nose Y
    ]

# ── Dataset loader ─────────────────────────────────────────────
def load_dataset():
    X, y, labels = [], [], []
    for split in ['train', 'test']:
        split_dir = os.path.join(DATASET_DIR, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            if cls not in labels:
                labels.append(cls)
            idx = labels.index(cls)
            for fname in os.listdir(cls_dir):
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                feats = extract_features_from_image(os.path.join(cls_dir, fname))
                if feats:
                    X.append(feats)
                    y.append(idx)
    return np.array(X), np.array(y), labels

# ── Training ───────────────────────────────────────────────────
def train():
    print("[INFO] Loading dataset...")
    X, y, labels = load_dataset()

    if len(X) == 0:
        print("[ERROR] No training data found.")
        print("        Place images under:  dataset/train/<class_name>/")
        return

    print(f"[INFO] {len(X)} samples | {len(labels)} classes: {labels}")

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelBinarizer
    from tensorflow import keras

    # Normalise features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # One-hot encode labels
    lb = LabelBinarizer()
    Y  = lb.fit_transform(y)

    X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=42)

    # Build model
    model = keras.Sequential([
        keras.layers.Input(shape=(15,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(len(labels), activation='softmax'),
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    # Train
    model.fit(X_tr, Y_tr,
              epochs=50,
              batch_size=32,
              validation_data=(X_te, Y_te),
              verbose=1)

    _, acc = model.evaluate(X_te, Y_te, verbose=0)
    print(f"\n[RESULT] Test accuracy: {acc * 100:.1f}%")

    # Save
    model.save(MODEL_H5_PATH)
    with open(MODEL_JSON_PATH, 'w') as f:
        json.dump({
            'labels':       labels,
            'scaler_mean':  scaler.mean_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
        }, f, indent=2)

    print(f"[SAVED]  {MODEL_H5_PATH}")
    print(f"[SAVED]  {MODEL_JSON_PATH}")

if __name__ == '__main__':
    train()