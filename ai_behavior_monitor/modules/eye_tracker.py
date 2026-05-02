"""
modules/eye_tracker.py
─────────────────────────────────────────────────────────────────────────────
Eye Aspect Ratio (EAR) – explained
─────────────────────────────────────────────────────────────────────────────

The EAR formula was introduced by Soukupová & Čech (2016).

For each eye MediaPipe gives us 6 landmark points arranged like this:

           P2 ─── P3
          /           \\
    P1 ──              ── P4
          \\           /
           P6 ─── P5

  • P1, P4 are the two horizontal (corner) points.
  • P2, P3, P5, P6 are the four vertical points.

EAR = (‖P2−P6‖ + ‖P3−P5‖) / (2 × ‖P1−P4‖)

In plain English:
  - Numerator   → sum of the TWO vertical distances across the eye.
  - Denominator → TWICE the horizontal distance (normalises for face size).

When the eye is open  → EAR ≈ 0.25–0.32  (vertical distances are large)
When the eye blinks   → EAR ≈ 0.15       (vertical distances collapse)
When the eye is shut  → EAR ≈ 0.00–0.10  (vertical distances ≈ 0)

Two thresholds are used:
  EAR_BLINK_THRESH  – if EAR drops below this for 1-2 frames → blink
  EAR_DROWSY_THRESH – if EAR stays below this for N frames     → drowsiness
─────────────────────────────────────────────────────────────────────────────
"""

import math
import time
from dataclasses import dataclass, field
from typing import Optional

# ── MediaPipe landmark indices for the 6 key eye points ───────────────────
# Source: https://github.com/google/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
LEFT_EYE  = [362, 385, 387, 263, 373, 380]   # P1..P6
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ── Tunable constants ──────────────────────────────────────────────────────
EAR_BLINK_THRESH  = 0.20   # single-frame blink threshold
EAR_DROWSY_THRESH = 0.22   # eyes "too closed" threshold
DROWSY_FRAME_LIMIT = 20    # consecutive frames below threshold = drowsy


@dataclass
class EyeData:
    left_ear:  float = 0.0
    right_ear: float = 0.0
    avg_ear:   float = 0.0
    blink_detected: bool = False
    drowsy: bool = False
    blink_count: int = 0
    consecutive_closed_frames: int = 0
    timestamp: float = field(default_factory=time.time)


def _euclidean(p1, p2) -> float:
    """Euclidean distance between two (x, y) tuples."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _ear_from_points(pts) -> float:
    """
    pts: list of 6 (x, y) tuples in order [P1, P2, P3, P4, P5, P6]
    Returns the Eye Aspect Ratio.
    """
    # Vertical distances
    A = _euclidean(pts[1], pts[5])   # P2 ↔ P6
    B = _euclidean(pts[2], pts[4])   # P3 ↔ P5
    # Horizontal distance
    C = _euclidean(pts[0], pts[3])   # P1 ↔ P4
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


def _get_landmark_xy(landmark, idx: int, w: int, h: int):
    """Convert normalised landmark to pixel (x, y)."""
    lm = landmark.landmark[idx]
    return int(lm.x * w), int(lm.y * h)


class EyeTracker:
    def __init__(self):
        self._blink_in_progress = False
        self._consecutive_frames = 0
        self._blink_count = 0

    def analyze(self, face_results) -> EyeData:
        data = EyeData()

        if not face_results.multi_face_landmarks:
            return data

        face = face_results.multi_face_landmarks[0]
        # Use placeholder dimensions (normalised coords, so 1×1 works fine)
        w, h = 1, 1

        def pts(indices):
            return [(_get_landmark_xy(face, i, w, h)) for i in indices]

        # Normalised-space EAR (no pixel conversion needed for the ratio)
        def ear_norm(indices) -> float:
            lms = [face.landmark[i] for i in indices]
            pts_n = [(lm.x, lm.y) for lm in lms]
            A = _euclidean(pts_n[1], pts_n[5])
            B = _euclidean(pts_n[2], pts_n[4])
            C = _euclidean(pts_n[0], pts_n[3])
            return (A + B) / (2.0 * C) if C else 0.0

        left_ear  = ear_norm(LEFT_EYE)
        right_ear = ear_norm(RIGHT_EYE)
        avg_ear   = (left_ear + right_ear) / 2.0

        # ── Blink detection ───────────────────────────────────────────────
        if avg_ear < EAR_BLINK_THRESH:
            self._consecutive_frames += 1
            if not self._blink_in_progress:
                self._blink_in_progress = True
        else:
            if self._blink_in_progress and self._consecutive_frames >= 1:
                self._blink_count += 1
                data.blink_detected = True
            self._blink_in_progress = False
            self._consecutive_frames = 0

        # ── Drowsiness detection ──────────────────────────────────────────
        if avg_ear < EAR_DROWSY_THRESH:
            data.drowsy = self._consecutive_frames >= DROWSY_FRAME_LIMIT

        data.left_ear  = round(left_ear,  3)
        data.right_ear = round(right_ear, 3)
        data.avg_ear   = round(avg_ear,   3)
        data.blink_count = self._blink_count
        data.consecutive_closed_frames = self._consecutive_frames
        data.timestamp = time.time()
        return data
