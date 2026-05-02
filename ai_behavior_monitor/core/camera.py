"""
core/camera.py
Thin wrapper around OpenCV video capture.
"""

import cv2


class Camera:
    def __init__(self, source: int = 0):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise IOError(f"[Camera] Cannot open source {source}")
        print(f"[Camera] Opened source {source}")

    def read(self):
        """Read one frame. Returns BGR ndarray or None on failure."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()
        print("[Camera] Released.")
