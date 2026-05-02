"""
utils/logger.py
─────────────────────────────────────────────────────────────────────────────
Session logger — real-time CSV
─────────────────────────────────────────────────────────────────────────────
Every call to log() writes a row AND flushes the file buffer immediately.
This means another process (e.g., a Streamlit dashboard) can tail the CSV
and see new rows without waiting for the Python process to close.

Row is only written when an actual alert event fires — not every frame —
so the CSV stays readable and compact.
─────────────────────────────────────────────────────────────────────────────
"""

import csv
import os
import time
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent / "logs"

COLUMNS = [
    "timestamp", "datetime",
    "status",
    "direction", "yaw", "pitch",
    "avg_ear", "blink_count",
    "event_name", "severity",
    "violation_count",
]


class SessionLogger:
    def __init__(self):
        LOG_DIR.mkdir(exist_ok=True)
        ts   = time.strftime("%Y%m%d_%H%M%S")
        path = LOG_DIR / f"session_{ts}.csv"
        self._file   = open(path, "w", newline="", buffering=1)   # line-buffered
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self._writer.writeheader()
        self._file.flush()
        self.path = path
        print(f"[Logger] Writing to {path}")

    def log(self, eye_data, head_data, alert_state):
        """
        Write one row per alert event.
        If no events fired this frame, nothing is written (keeps CSV clean).
        Always flushes after writing so readers see data immediately.
        """
        if not alert_state.events:
            return

        now = time.time()
        dt  = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))

        for evt in alert_state.events:
            self._writer.writerow({
                "timestamp":       round(now, 3),
                "datetime":        dt,
                "status":          alert_state.status,
                "direction":       head_data.direction,
                "yaw":             head_data.yaw,
                "pitch":           head_data.pitch,
                "avg_ear":         eye_data.avg_ear,
                "blink_count":     eye_data.blink_count,
                "event_name":      evt.name,
                "severity":        evt.severity,
                "violation_count": alert_state.violation_count,
            })

        self._file.flush()   # ← real-time write; readers see rows immediately

    def close(self):
        self._file.close()
        print(f"[Logger] Session file closed: {self.path}")

