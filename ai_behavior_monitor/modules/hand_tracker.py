"""
modules/hand_tracker.py
Detects hands in frame and extracts landmark data.
Gesture detection (thumbs up, open palm) can be added here.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class HandData:
    num_hands: int = 0
    handedness: List[str] = field(default_factory=list)   # ["Left", "Right"]
    landmarks: list = field(default_factory=list)          # raw landmark lists


class HandTracker:
    def analyze(self, hand_results) -> HandData:
        data = HandData()
        if not hand_results.multi_hand_landmarks:
            return data

        data.num_hands = len(hand_results.multi_hand_landmarks)
        data.landmarks = hand_results.multi_hand_landmarks

        if hand_results.multi_handedness:
            data.handedness = [
                h.classification[0].label
                for h in hand_results.multi_handedness
            ]
        return data
