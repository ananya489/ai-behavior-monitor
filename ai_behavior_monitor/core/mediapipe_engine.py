"""
core/mediapipe_engine.py
Holds both MediaPipe solutions and exposes a single process() call.
"""


import mediapipe as mp
from mediapipe.python.solutions import face_mesh as mp_face
from mediapipe.python.solutions import hands as mp_hand

class MediaPipeEngine:
    def __init__(self):
        mp_face = mp.solutions.face_mesh
        mp_hand = mp.solutions.hands

        self.face_mesh = mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp_hand.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        print("[Engine] MediaPipe FaceMesh + Hands ready.")

    def process(self, rgb_frame):
        """
        Parameters
        ----------
        rgb_frame : np.ndarray  (H, W, 3) in RGB colour space

        Returns
        -------
        face_results, hand_results – raw MediaPipe result objects
        """
        face_results = self.face_mesh.process(rgb_frame)
        hand_results = self.hands.process(rgb_frame)
        return face_results, hand_results
