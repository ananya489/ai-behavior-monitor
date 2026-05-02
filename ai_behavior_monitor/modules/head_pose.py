"""
modules/head_pose.py
─────────────────────────────────────────────────────────────────────────────
Head Pose Estimation — logic explained
─────────────────────────────────────────────────────────────────────────────

STEP 1 — Pick 6 stable landmarks
  We use the nose tip, eye corners, mouth corners, and chin.
  These points are spread across the face, giving solvePnP enough
  geometry to compute a reliable 3-D rotation.

STEP 2 — solvePnP
  OpenCV's solvePnP matches the 2-D pixel positions of those 6 points
  to a known 3-D face model (a set of reference coordinates in mm).
  It outputs a rotation vector (rvec) and translation vector (tvec)
  that describe where and how the face is oriented in camera space.

STEP 3 — Rotation vector → Euler angles
  cv2.Rodrigues converts rvec → 3×3 rotation matrix.
  cv2.RQDecomp3x3 decomposes that into Euler angles:
    • pitch  = nodding up / down   (positive = chin down)
    • yaw    = turning left / right (positive = face turns right)
    • roll   = tilting sideways

STEP 4 — Direction classification
  Thresholds on yaw and pitch give us human-readable directions:
    yaw < -YAW_THRESH  → "Left"
    yaw >  YAW_THRESH  → "Right"
    pitch < -PITCH_THRESH → "Up"
    pitch >  PITCH_THRESH → "Down"
    otherwise          → "Forward"

STEP 5 — Focused vs Distracted
  "Focused"    = direction is "Forward"
  "Distracted" = any other direction
─────────────────────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ── 6 stable MediaPipe landmark indices ───────────────────────────────────
POSE_LANDMARKS = [1, 33, 263, 61, 291, 199]

# Generic 3-D face model (mm, face-centred origin at nose tip)
MODEL_POINTS_3D = np.array([
    [  0.0,    0.0,   0.0   ],   # nose tip
    [-225.0,  170.0, -135.0 ],   # left eye outer corner
    [ 225.0,  170.0, -135.0 ],   # right eye outer corner
    [-150.0, -150.0, -125.0 ],   # left mouth corner
    [ 150.0, -150.0, -125.0 ],   # right mouth corner
    [  0.0,  -330.0, -65.0  ],   # chin
], dtype=np.float64)

# ── Angle thresholds (degrees) ─────────────────────────────────────────────
YAW_THRESH   = 20   # left / right
PITCH_THRESH = 15   # up / down

# Human-readable directions
DIRECTIONS = ("Forward", "Left", "Right", "Up", "Down")


def _classify_direction(yaw: float, pitch: float) -> str:
    """
    Map raw Euler angles to a human-readable gaze direction.

    Priority: yaw is checked before pitch because turning the head
    side-to-side is a stronger distraction signal than looking up/down.
    """
    if yaw < -YAW_THRESH:
        return "Left"
    if yaw > YAW_THRESH:
        return "Right"
    if pitch < -PITCH_THRESH:
        return "Up"
    if pitch > PITCH_THRESH:
        return "Down"
    return "Forward"


@dataclass
class HeadData:
    pitch:     float = 0.0
    yaw:       float = 0.0
    roll:      float = 0.0
    direction: str   = "Forward"   # "Forward" | "Left" | "Right" | "Up" | "Down"
    focused:   bool  = True        # True when direction == "Forward"
    looking_away: bool = False     # alias for alert engine compat


def _build_camera_matrix(frame_shape):
    h, w = frame_shape[:2]
    focal = w
    return np.array([
        [focal, 0,  w / 2.0],
        [0, focal,  h / 2.0],
        [0,     0,  1      ],
    ], dtype=np.float64)


class HeadPoseEstimator:
    def analyze(self, face_results, frame_shape) -> HeadData:
        data = HeadData()
        if not face_results.multi_face_landmarks:
            return data

        face = face_results.multi_face_landmarks[0]
        h, w = frame_shape[:2]

        image_points = np.array([
            (face.landmark[i].x * w, face.landmark[i].y * h)
            for i in POSE_LANDMARKS
        ], dtype=np.float64)

        cam_matrix  = _build_camera_matrix(frame_shape)
        dist_coeffs = np.zeros((4, 1))

        ok, rvec, _ = cv2.solvePnP(
            MODEL_POINTS_3D, image_points,
            cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return data

        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
        pitch, yaw, roll = angles

        direction = _classify_direction(yaw, pitch)

        data.pitch        = round(pitch, 1)
        data.yaw          = round(yaw,   1)
        data.roll         = round(roll,  1)
        data.direction    = direction
        data.focused      = direction == "Forward"
        data.looking_away = not data.focused   # alert engine compat
        return data
