"""
utils/overlay.py
Rich real-time HUD drawn on every BGR frame.

Layout
──────
  Top-left    : face mesh + hand skeleton
  Top-right   : status badge  (FOCUSED / DISTRACTED / SLEEPING)
                direction label  (Forward / Left / Right / Up / Down)
                violation counter
  Bottom-left : EAR values, blink count, pitch / yaw
  Bottom-full : alert banner when a new event fires
  Frame border: green (focused) | orange (distracted) | red (sleeping)
"""

"""
utils/overlay.py
Rich real-time HUD drawn on every BGR frame.
"""

import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

MESH_STYLE = mp_drawing.DrawingSpec(color=(0, 180, 100), thickness=1, circle_radius=1)
CONN_STYLE = mp_drawing.DrawingSpec(color=(30, 100, 220), thickness=1)

# Status → (BGR border colour, BGR badge colour, label)
STATUS_STYLE = {
    "FOCUSED":    ((0, 200, 80),  (0, 160, 60),   "FOCUSED"),
    "DISTRACTED": ((0, 140, 255), (0, 110, 200),  "DISTRACTED"),
    "SLEEPING":   ((0, 0, 200),   (0, 0, 160),    "SLEEPING"),
}

# Direction → arrow glyph shown next to label
DIRECTION_ARROW = {
    "Forward": "^  ",
    "Left":    "<- ",
    "Right":   "-> ",
    "Up":      "/\\",
    "Down":    "\\/",
}


def _put(frame, text, x, y, scale=0.55, color=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _badge(frame, text, x, y, bg_color, text_color=(255, 255, 255)):
    """Filled rounded rectangle badge."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    pad = 8
    cv2.rectangle(frame, (x - pad, y - th - pad), (x + tw + pad, y + pad), bg_color, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, text_color, 2, cv2.LINE_AA)


class OverlayRenderer:
    def draw(self, frame, face_results, hand_results,
             eye_data, head_data, alert_state):

        h, w = frame.shape[:2]

        status = getattr(alert_state, "status", "FOCUSED")
        border_col, badge_col, status_label = STATUS_STYLE[status]

        # ── 1. Face mesh ──────────────────────────────────────────────────
        if face_results and face_results.multi_face_landmarks:
            for face_lm in face_results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    frame, face_lm,
                    mp_face.FACEMESH_TESSELATION,
                    MESH_STYLE, CONN_STYLE,
                )

        # ── 2. Hand landmarks ─────────────────────────────────────────────
        if hand_results and hand_results.multi_hand_landmarks:
            for hand_lm in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                )

        # ── 3. Coloured frame border ──────────────────────────────────────
        thickness = 5 if status == "SLEEPING" else 3
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_col, thickness)

        # ── 4. Status badge (top-right) ───────────────────────────────────
        _badge(frame, status_label, w - 175, 38, badge_col)

        # Direction sub-label
        direction = getattr(head_data, "direction", "Forward")
        arrow = DIRECTION_ARROW.get(direction, "")
        dir_text = f"{arrow} {direction}"
        _put(frame, dir_text, w - 160, 68, scale=0.55, color=(220, 220, 220))

        # Violation counter
        violations = getattr(alert_state, "violation_count", 0)
        viol_text = f"Violations: {violations}"
        _put(frame, viol_text, w - 160, 92, scale=0.50, color=(200, 200, 80))

        # ── 5. Stats panel (bottom-left) ──────────────────────────────────
        left_ear  = getattr(eye_data, "left_ear", 0.0)
        right_ear = getattr(eye_data, "right_ear", 0.0)
        avg_ear   = getattr(eye_data, "avg_ear", 0.0)
        blink_cnt = getattr(eye_data, "blink_count", 0)

        pitch = getattr(head_data, "pitch", 0.0)
        yaw   = getattr(head_data, "yaw", 0.0)

        stats = [
            f"EAR  L:{left_ear:.2f}  R:{right_ear:.2f}  avg:{avg_ear:.2f}",
            f"Blinks: {blink_cnt}   Pitch: {pitch:.1f}   Yaw: {yaw:.1f}",
        ]

        for i, line in enumerate(stats):
            y = h - 30 + i * 22 - len(stats) * 22
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame, (5, y - 14), (tw + 10, y + 4), (0, 0, 0), -1)
            _put(frame, line, 8, y, scale=0.48)

        # ── 6. Alert banners (bottom strip) ──────────────────────────────
        events = getattr(alert_state, "events", [])
        for i, evt in enumerate(events):
            col = (0, 0, 180) if getattr(evt, "severity", "") == "DANGER" else (0, 100, 220)
            y0  = h - 50 - i * 38
            cv2.rectangle(frame, (0, y0 - 28), (w, y0 + 8), col, -1)
            _put(frame, f"  {getattr(evt, 'message', '')}", 4, y0,
                 scale=0.70, color=(255, 255, 255), thickness=2)

        return frame