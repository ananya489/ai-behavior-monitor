"""
alerts/alert_engine.py
─────────────────────────────────────────────────────────────────────────────
Alert system — three states
─────────────────────────────────────────────────────────────────────────────

  SLEEPING    ← EAR below drowsy threshold for DROWSY_FRAME_LIMIT frames
  DISTRACTED  ← head not facing forward (or single-eye blink prolonged)
  FOCUSED     ← neither of the above

Each alert type has a cooldown to prevent the same alert from flooding
the log every frame. A violation counter increments once per cooldown
window so the number reflects genuine events, not frame count.
─────────────────────────────────────────────────────────────────────────────
"""

import time
from dataclasses import dataclass, field
from typing import List, Literal

from modules.eye_tracker import EyeData
from modules.head_pose   import HeadData

COOLDOWN = 3.0   # seconds between repeat alerts of the same type

Status = Literal["FOCUSED", "DISTRACTED", "SLEEPING"]


@dataclass
class AlertEvent:
    name:      str
    message:   str
    severity:  str   # "INFO" | "WARNING" | "DANGER"
    status:    Status
    timestamp: float = field(default_factory=time.time)


@dataclass
class AlertState:
    status:          Status = "FOCUSED"
    events:          List[AlertEvent] = field(default_factory=list)
    violation_count: int = 0


class AlertEngine:
    def __init__(self):
        self._last_fired:    dict  = {}
        self._violation_count: int = 0

    def _can_fire(self, name: str) -> bool:
        now = time.time()
        if now - self._last_fired.get(name, 0) >= COOLDOWN:
            self._last_fired[name] = now
            return True
        return False

    def evaluate(self, eye: EyeData, head: HeadData) -> AlertState:
        events: List[AlertEvent] = []
        status: Status = "FOCUSED"

        # ── Sleeping ──────────────────────────────────────────────────────
        if eye.drowsy:
            status = "SLEEPING"
            if self._can_fire("DROWSINESS"):
                self._violation_count += 1
                events.append(AlertEvent(
                    name="DROWSINESS",
                    message="SLEEPING — eyes closed too long!",
                    severity="DANGER",
                    status="SLEEPING",
                ))

        # ── Distracted (head pose) ────────────────────────────────────────
        elif head.looking_away:
            status = "DISTRACTED"
            direction = head.direction   # "Left" | "Right" | "Up" | "Down"
            key = f"LOOKING_{direction.upper()}"
            if self._can_fire(key):
                self._violation_count += 1
                events.append(AlertEvent(
                    name=key,
                    message=f"DISTRACTED — looking {direction}",
                    severity="WARNING",
                    status="DISTRACTED",
                ))

        return AlertState(
            status=status,
            events=events,
            violation_count=self._violation_count,
        )

