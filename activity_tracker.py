"""
activity_tracker.py
=====================
Human activity recognition from body-pose keypoints, layered on top of the
existing face-based deepfake detection so both run in the same live feed.

APPROACH
--------
Body pose (33 keypoints) comes from MediaPipe Pose; mouth movement comes
from MediaPipe Face Mesh. Both are geometric/rule-based classifiers driven
by short rolling-window buffers of keypoint positions — no training data
required, which is why this can run out of the box. This is a legitimate,
widely-used technique for coarse activity recognition (it's how many
early HAR systems worked before deep video models), but it is less
accurate than a trained temporal model.

To upgrade this later: feed the same keypoint sequences into a small
LSTM/GRU or an ST-GCN trained on labeled walking/jumping/waving/sitting
clips, and swap out `ActivityState.classify_body()` for the model's
prediction. The keypoint extraction and buffering below would stay the
same — only the classification step would change.

WHAT IT DETECTS
----------------
Body activity (mutually exclusive, priority order): JUMPING > WAVING >
WALKING > SITTING > STANDING.
Face activity (independent of body, can co-occur): TALKING / SILENT.
"""

import math
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# MediaPipe Pose landmark indices we care about
LM = mp_pose.PoseLandmark

# MediaPipe Hands landmark indices (21 points per hand)
HL = mp_hands.HandLandmark

# MediaPipe Face Mesh landmark indices for a simple mouth-aspect-ratio (MAR)
MOUTH_TOP = 13       # inner upper lip
MOUTH_BOTTOM = 14    # inner lower lip
MOUTH_LEFT = 61      # left mouth corner
MOUTH_RIGHT = 291    # right mouth corner

WINDOW = 20  # ~0.6-1s of frames at typical webcam frame rates
MIN_VISIBILITY = 0.55  # below this, MediaPipe is guessing/extrapolating a
                        # landmark it can't actually see — don't trust it


def _angle_deg(a, b, c):
    """Angle at point b (in degrees) formed by rays b->a and b->c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) or 1e-6
    cosine = np.dot(ba, bc) / denom
    cosine = np.clip(cosine, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _count_sign_changes(values):
    """Count how many times a de-meaned signal crosses zero (proxy for
    periodic/oscillating motion, e.g. alternating legs or a waving hand)."""
    if len(values) < 3:
        return 0
    arr = np.array(values) - np.mean(values)
    signs = np.sign(arr)
    signs[signs == 0] = 1
    return int(np.sum(signs[:-1] != signs[1:]))


def _is_finger_extended(landmarks, tip_id, pip_id, wrist_id):
    """Distance-based check: a finger is 'extended' if its tip sits
    farther from the wrist than its pip joint does. Using distance
    (rather than comparing y-coordinates) keeps this working even when
    the hand is tilted or rotated, not just held perfectly upright."""
    wrist = landmarks[wrist_id]
    tip = landmarks[tip_id]
    pip = landmarks[pip_id]
    d_tip = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
    d_pip = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
    return d_tip > d_pip * 1.1


def classify_hand_gesture(landmarks):
    """landmarks: list of 21 MediaPipe Hands landmarks for one hand.
    Returns a short gesture label. Rule-based (finger-count + shape),
    not a trained gesture classifier."""
    wrist = HL.WRIST

    index_ext = _is_finger_extended(landmarks, HL.INDEX_FINGER_TIP, HL.INDEX_FINGER_PIP, wrist)
    middle_ext = _is_finger_extended(landmarks, HL.MIDDLE_FINGER_TIP, HL.MIDDLE_FINGER_PIP, wrist)
    ring_ext = _is_finger_extended(landmarks, HL.RING_FINGER_TIP, HL.RING_FINGER_PIP, wrist)
    pinky_ext = _is_finger_extended(landmarks, HL.PINKY_TIP, HL.PINKY_PIP, wrist)

    # Thumb moves sideways rather than up/down, so it needs its own check:
    # extended if its tip has swung away from the palm (toward the pinky
    # side) further than its own inner joint has.
    pinky_mcp = landmarks[HL.PINKY_MCP]
    thumb_tip, thumb_ip = landmarks[HL.THUMB_TIP], landmarks[HL.THUMB_IP]
    d_tip = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
    d_ip = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
    thumb_ext = d_tip > d_ip

    fingers = [thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext]
    count = sum(fingers)

    if count == 0:
        return "FIST"
    if count == 5:
        return "OPEN PALM"
    if index_ext and not (middle_ext or ring_ext or pinky_ext or thumb_ext):
        return "POINTING"
    if index_ext and middle_ext and not (ring_ext or pinky_ext):
        return "PEACE SIGN"
    if thumb_ext and not (index_ext or middle_ext or ring_ext or pinky_ext):
        wrist_pt, tip_pt = landmarks[wrist], thumb_tip
        return "THUMBS UP" if tip_pt.y < wrist_pt.y else "THUMBS DOWN"

    return f"{count} FINGERS"


class ActivityState:
    """Rolling buffers + classifier for one tracked person/session."""

    def __init__(self, window=WINDOW):
        self.window = window
        self.hip_y = deque(maxlen=window)
        self.l_ankle_x = deque(maxlen=window)
        self.r_ankle_x = deque(maxlen=window)
        self.l_knee_angle = deque(maxlen=window)
        self.r_knee_angle = deque(maxlen=window)
        self.l_wrist_y = deque(maxlen=window)
        self.r_wrist_y = deque(maxlen=window)
        self.l_wrist_x = deque(maxlen=window)
        self.r_wrist_x = deque(maxlen=window)
        self.shoulder_y = deque(maxlen=window)
        self.mar = deque(maxlen=window)
        self.leg_visibility = deque(maxlen=window)
        self.arm_visibility = deque(maxlen=window)

    # ---- update from a fresh set of landmarks -------------------------
    def update_pose(self, lm):
        """lm: mediapipe pose landmark list (normalized 0-1 coords)."""
        def pt(i):
            return (lm[i].x, lm[i].y)

        def vis(i):
            return getattr(lm[i], "visibility", 1.0)

        l_hip, r_hip = pt(LM.LEFT_HIP), pt(LM.RIGHT_HIP)
        l_knee, r_knee = pt(LM.LEFT_KNEE), pt(LM.RIGHT_KNEE)
        l_ankle, r_ankle = pt(LM.LEFT_ANKLE), pt(LM.RIGHT_ANKLE)
        l_shoulder, r_shoulder = pt(LM.LEFT_SHOULDER), pt(LM.RIGHT_SHOULDER)
        l_wrist, r_wrist = pt(LM.LEFT_WRIST), pt(LM.RIGHT_WRIST)

        hip_center_y = (l_hip[1] + r_hip[1]) / 2.0
        shoulder_center_y = (l_shoulder[1] + r_shoulder[1]) / 2.0

        self.hip_y.append(hip_center_y)
        self.shoulder_y.append(shoulder_center_y)
        self.l_ankle_x.append(l_ankle[0])
        self.r_ankle_x.append(r_ankle[0])
        self.l_knee_angle.append(_angle_deg(l_hip, l_knee, l_ankle))
        self.r_knee_angle.append(_angle_deg(r_hip, r_knee, r_ankle))
        self.l_wrist_y.append(l_wrist[1])
        self.r_wrist_y.append(r_wrist[1])
        self.l_wrist_x.append(l_wrist[0])
        self.r_wrist_x.append(r_wrist[0])

        leg_landmarks = [LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE,
                          LM.LEFT_ANKLE, LM.RIGHT_ANKLE]
        arm_landmarks = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_WRIST, LM.RIGHT_WRIST]
        self.leg_visibility.append(float(np.mean([vis(i) for i in leg_landmarks])))
        self.arm_visibility.append(float(np.mean([vis(i) for i in arm_landmarks])))

    def update_face(self, face_lm):
        """face_lm: mediapipe face-mesh landmark list."""
        def pt(i):
            return (face_lm[i].x, face_lm[i].y)

        vertical = _dist(pt(MOUTH_TOP), pt(MOUTH_BOTTOM))
        horizontal = _dist(pt(MOUTH_LEFT), pt(MOUTH_RIGHT)) or 1e-6
        self.mar.append(vertical / horizontal)

    # ---- classification -------------------------------------------------
    def ready(self):
        return len(self.hip_y) >= max(6, self.window // 2)

    def classify_body(self):
        if not self.ready():
            return "ANALYZING", 0.0

        avg_leg_vis = float(np.mean(self.leg_visibility))
        avg_arm_vis = float(np.mean(self.arm_visibility))
        legs_visible = avg_leg_vis >= MIN_VISIBILITY
        arms_visible = avg_arm_vis >= MIN_VISIBILITY

        hip_range = max(self.hip_y) - min(self.hip_y)
        hip_min_idx = int(np.argmin(self.hip_y))
        n = len(self.hip_y)
        is_interior_trough = 1 <= hip_min_idx <= n - 2  # rise-then-fall, not edge drift

        avg_knee_angle = float(np.mean(list(self.l_knee_angle) + list(self.r_knee_angle)))

        l_wrist_raised = np.mean(self.l_wrist_y) < np.mean(self.shoulder_y) - 0.03
        r_wrist_raised = np.mean(self.r_wrist_y) < np.mean(self.shoulder_y) - 0.03
        wave_osc = max(_count_sign_changes(self.l_wrist_x), _count_sign_changes(self.r_wrist_x))

        ankle_diff = np.array(self.l_ankle_x) - np.array(self.r_ankle_x)
        leg_osc = _count_sign_changes(ankle_diff)

        # --- Priority 1: Jumping — needs a trustworthy hip reading ---
        if legs_visible and hip_range > 0.06 and is_interior_trough:
            confidence = min(95.0, 55 + hip_range * 400)
            return "JUMPING", round(confidence, 1)

        # --- Priority 2: Waving — hand raised above shoulder, oscillating
        if arms_visible and (l_wrist_raised or r_wrist_raised) and wave_osc >= 3:
            confidence = min(95.0, 55 + wave_osc * 6)
            return "WAVING", round(confidence, 1)

        # --- Priority 3: Walking — alternating leg motion, legs must be visible
        if legs_visible and leg_osc >= 3 and hip_range < 0.06:
            confidence = min(95.0, 55 + leg_osc * 5)
            return "WALKING", round(confidence, 1)

        # --- Priority 4: Sitting vs Standing — needs legs in frame to judge
        # knee bend at all; without that we'd otherwise default to a guess.
        if legs_visible:
            if avg_knee_angle < 120:
                confidence = min(95.0, 100 - avg_knee_angle * 0.4)
                return "SITTING", round(confidence, 1)
            confidence = min(95.0, avg_knee_angle * 0.5)
            return "STANDING", round(confidence, 1)

        # Legs aren't reliably visible — say so instead of guessing.
        return "LEGS NOT VISIBLE", round(avg_leg_vis * 100, 1)

    def classify_face(self):
        if len(self.mar) < max(6, self.window // 2):
            return "NO FACE", 0.0

        mar_variance = float(np.var(self.mar))
        cycles = _count_sign_changes(self.mar)

        # Talking looks like repeated, moderate mouth-open/close cycles —
        # distinct from a single big jaw drop (yawn) or total stillness.
        if mar_variance > 0.0006 and cycles >= 3:
            confidence = min(95.0, 50 + cycles * 6)
            return "TALKING", round(confidence, 1)

        return "SILENT", round(max(5.0, 50 - mar_variance * 10000), 1)


class ActivityTracker:
    """Wraps MediaPipe Pose + Face Mesh and produces an annotated frame."""

    def __init__(self):
        self.pose = mp_pose.Pose(
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.state = ActivityState()

    def process(self, frame_bgr):
        """Returns (annotated_frame, body_label, body_conf, face_label, face_conf, hands_info).
        hands_info is a list of (handedness_label, gesture_label) tuples,
        one per detected hand (0, 1, or 2 entries)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        pose_result = self.pose.process(rgb)
        face_result = self.face_mesh.process(rgb)
        hands_result = self.hands.process(rgb)

        rgb.flags.writeable = True
        annotated = frame_bgr

        if pose_result.pose_landmarks:
            self.state.update_pose(pose_result.pose_landmarks.landmark)
            mp_drawing.draw_landmarks(
                annotated,
                pose_result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        if face_result.multi_face_landmarks:
            self.state.update_face(face_result.multi_face_landmarks[0].landmark)

        hands_info = []
        if hands_result.multi_hand_landmarks:
            handedness_list = hands_result.multi_handedness or []
            for i, hand_landmarks in enumerate(hands_result.multi_hand_landmarks):
                mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                gesture = classify_hand_gesture(hand_landmarks.landmark)
                # Note: MediaPipe reports handedness as seen by the camera,
                # which is mirrored versus the person's own left/right if
                # you're looking at a "selfie view" webcam feed.
                label = handedness_list[i].classification[0].label if i < len(handedness_list) else "Hand"
                hands_info.append((label, gesture))

        body_label, body_conf = self.state.classify_body()
        face_label, face_conf = self.state.classify_face()

        h, w = annotated.shape[:2]
        body_color = {
            "JUMPING": (0, 165, 255), "WAVING": (255, 191, 0),
            "WALKING": (0, 200, 0), "SITTING": (180, 105, 255),
            "STANDING": (200, 200, 200), "ANALYZING": (120, 120, 120),
            "LEGS NOT VISIBLE": (0, 0, 255),
        }.get(body_label, (200, 200, 200))
        face_color = (0, 200, 255) if face_label == "TALKING" else (150, 150, 150)

        banner_lines = 2 + len(hands_info)
        banner_h = 26 * banner_lines + 12
        cv2.rectangle(annotated, (0, 0), (w, banner_h), (20, 20, 20), -1)
        cv2.putText(annotated, f"BODY: {body_label} ({body_conf:.0f}%)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, body_color, 2)
        cv2.putText(annotated, f"FACE: {face_label} ({face_conf:.0f}%)", (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, face_color, 2)
        for i, (hand_side, gesture) in enumerate(hands_info):
            cv2.putText(annotated, f"HAND ({hand_side}): {gesture}", (12, 52 + 26 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 0), 2)

        if body_label == "LEGS NOT VISIBLE":
            cv2.putText(annotated, "Step back so your full body is in frame",
                        (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        if not pose_result.pose_landmarks:
            cv2.putText(annotated, "No body detected", (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        return annotated, body_label, body_conf, face_label, face_conf, hands_info

    def close(self):
        self.pose.close()
        self.face_mesh.close()
        self.hands.close()
