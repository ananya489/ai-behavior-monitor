"""
AI Behavior Monitoring System
Entry point – ties all modules together.
"""

import cv2
from core.camera import Camera
from core.mediapipe_engine import MediaPipeEngine
from modules.eye_tracker import EyeTracker
from modules.head_pose import HeadPoseEstimator
from modules.hand_tracker import HandTracker
from alerts.alert_engine import AlertEngine
from utils.overlay import OverlayRenderer
from utils.logger import SessionLogger


def run():
    cam     = Camera(source=0)
    engine  = MediaPipeEngine()
    eye     = EyeTracker()
    head    = HeadPoseEstimator()
    hand    = HandTracker()
    alert   = AlertEngine()
    overlay = OverlayRenderer()
    logger  = SessionLogger()

    print("[INFO] Starting AI Behavior Monitor. Press ESC to quit.")

    while True:
        frame = cam.read()
        if frame is None:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results, hand_results = engine.process(rgb)

        # ── Analysis ─────────────────────────────────────────────────────
        eye_data  = eye.analyze(face_results)
        head_data = head.analyze(face_results, frame.shape)
        hand_data = hand.analyze(hand_results)

        # ── Alerting ──────────────────────────────────────────────────────
        alert_state = alert.evaluate(eye_data, head_data)

        # ── Logging ───────────────────────────────────────────────────────
        logger.log(eye_data, head_data, alert_state)

        # ── Drawing ───────────────────────────────────────────────────────
        frame = overlay.draw(frame, face_results, hand_results,
                             eye_data, head_data, alert_state)

        cv2.imshow("AI Behavior Monitor", frame)
        if cv2.waitKey(1) & 0xFF == 27:   # ESC
            break

    cam.release()
    logger.close()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    run()

