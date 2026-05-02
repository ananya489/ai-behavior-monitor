"""
streamlit_app.py
─────────────────────────────────────────────────────────────────────────────
AI Behavior Monitor — Streamlit browser UI
─────────────────────────────────────────────────────────────────────────────

Run with:
    streamlit run streamlit_app.py

Layout
──────
  Left column  : live webcam feed (annotated)
  Right column : status card, metrics (EAR / pitch / yaw),
                 violation counter, recent event log table
  Sidebar      : session controls + CSV download
─────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))   # allow relative imports

import time
import csv
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import streamlit as st

from core.mediapipe_engine  import MediaPipeEngine
from modules.eye_tracker    import EyeTracker
from modules.head_pose      import HeadPoseEstimator
from modules.hand_tracker   import HandTracker
from alerts.alert_engine    import AlertEngine
from utils.overlay          import OverlayRenderer
from utils.logger           import SessionLogger

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Behavior Monitor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Dark base */
html, body, [data-testid="stAppViewContainer"] {
    background: #0f1117;
    color: #e8e8e8;
}
[data-testid="stSidebar"] { background: #161b27; }

/* Status badge */
.status-badge {
    display: inline-block;
    padding: 10px 28px;
    border-radius: 50px;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-align: center;
    width: 100%;
    margin-bottom: 8px;
}
.status-FOCUSED    { background: #0d3320; color: #2ecc71; border: 2px solid #2ecc71; }
.status-DISTRACTED { background: #2d1e00; color: #f39c12; border: 2px solid #f39c12; }
.status-SLEEPING   { background: #2d0000; color: #e74c3c; border: 2px solid #e74c3c; }

/* Metric card */
.metric-card {
    background: #1a1f2e;
    border: 1px solid #2a2f3e;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.metric-label { font-size: 0.72rem; color: #8a8fa0; text-transform: uppercase; letter-spacing: 0.1em; }
.metric-value { font-size: 1.6rem; font-weight: 600; color: #e8e8e8; line-height: 1.2; }
.metric-sub   { font-size: 0.78rem; color: #6a7080; margin-top: 2px; }

/* Event table */
.event-row-DANGER  { background: #2d0000; border-left: 3px solid #e74c3c; }
.event-row-WARNING { background: #2d1e00; border-left: 3px solid #f39c12; }

/* Direction pill */
.dir-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.9rem;
    font-weight: 600;
}
.dir-Forward    { background: #0d3320; color: #2ecc71; }
.dir-Left,
.dir-Right,
.dir-Up,
.dir-Down       { background: #2d1e00; color: #f39c12; }

/* Violation counter big number */
.violation-num {
    font-size: 3rem;
    font-weight: 800;
    color: #e74c3c;
    line-height: 1;
}

/* Streamlit overrides */
div[data-testid="stImage"] img { border-radius: 12px; }
div[data-testid="stMetric"] { background: #1a1f2e; border-radius: 10px; padding: 10px; }
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ─────────────────────────────────────────────
def _init_state():
    defaults = dict(
        running        = False,
        cap            = None,
        engine         = None,
        eye_tracker    = None,
        head_estimator = None,
        hand_tracker   = None,
        alert_engine   = None,
        overlay        = None,
        logger         = None,
        # live data
        status         = "FOCUSED",
        direction      = "Forward",
        avg_ear        = 0.0,
        blink_count    = 0,
        pitch          = 0.0,
        yaw            = 0.0,
        violations     = 0,
        events         = deque(maxlen=50),   # recent event dicts
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
ss = st.session_state


# ── Sidebar — controls ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Behavior Monitor")
    st.divider()

    cam_index = st.number_input("Camera index", min_value=0, max_value=4,
                                value=0, step=1)

    col_start, col_stop = st.columns(2)
    start_btn = col_start.button("▶ Start", use_container_width=True,
                                  type="primary", disabled=ss.running)
    stop_btn  = col_stop.button("■ Stop",  use_container_width=True,
                                  disabled=not ss.running)

    st.divider()
    st.markdown("**Thresholds**")
    ear_thresh   = st.slider("EAR drowsy threshold", 0.10, 0.35, 0.22, 0.01)
    yaw_thresh   = st.slider("Yaw distraction (°)",  5,    45,   20,   1)
    pitch_thresh = st.slider("Pitch distraction (°)", 5,   35,   15,   1)

    st.divider()
    # CSV download from latest session
    log_files = sorted(Path("logs").glob("session_*.csv")) if Path("logs").exists() else []
    if log_files:
        latest = log_files[-1]
        with open(latest, "rb") as f:
            st.download_button(
                "⬇ Download latest CSV",
                data=f,
                file_name=latest.name,
                mime="text/csv",
                use_container_width=True,
            )
    else:
        st.caption("No session logs yet.")


# ── Start / stop logic ────────────────────────────────────────────────────────
if start_btn and not ss.running:
    ss.cap            = cv2.VideoCapture(int(cam_index))
    ss.engine         = MediaPipeEngine()
    ss.eye_tracker    = EyeTracker()
    ss.head_estimator = HeadPoseEstimator()
    ss.hand_tracker   = HandTracker()
    ss.alert_engine   = AlertEngine()
    ss.overlay        = OverlayRenderer()
    ss.logger         = SessionLogger()
    ss.running        = True
    ss.violations     = 0
    ss.events         = deque(maxlen=50)
    st.rerun()

if stop_btn and ss.running:
    if ss.cap:
        ss.cap.release()
    if ss.logger:
        ss.logger.close()
    ss.running = False
    st.rerun()


# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("## 🧠 AI Behavior Monitor")

col_feed, col_panel = st.columns([3, 2], gap="large")

# ── LEFT — webcam feed ────────────────────────────────────────────────────────
with col_feed:
    feed_placeholder = st.empty()
    if not ss.running:
        feed_placeholder.info("Click **▶ Start** in the sidebar to begin monitoring.")

# ── RIGHT — dashboard panel ───────────────────────────────────────────────────
with col_panel:
    status_ph    = st.empty()
    direction_ph = st.empty()
    st.markdown("---")

    mc1, mc2, mc3 = st.columns(3)
    ear_ph   = mc1.empty()
    blink_ph = mc2.empty()
    viol_ph  = mc3.empty()

    st.markdown("---")

    pitch_col, yaw_col = st.columns(2)
    pitch_ph = pitch_col.empty()
    yaw_ph   = yaw_col.empty()

    st.markdown("---")
    st.markdown("**Recent events**")
    event_ph = st.empty()


def _render_panel():
    """Render the right-side panel from session state."""
    status = ss.status

    # Status badge
    status_ph.markdown(
        f'<div class="status-badge status-{status}">{status}</div>',
        unsafe_allow_html=True,
    )

    # Direction pill
    direction_ph.markdown(
        f'<div class="dir-pill dir-{ss.direction}">👁 {ss.direction}</div>',
        unsafe_allow_html=True,
    )

    # Metrics
    ear_ph.metric("Avg EAR",   f"{ss.avg_ear:.3f}")
    blink_ph.metric("Blinks",  ss.blink_count)
    viol_ph.metric("Violations", ss.violations)

    pitch_ph.metric("Pitch", f"{ss.pitch:.1f}°")
    yaw_ph.metric("Yaw",     f"{ss.yaw:.1f}°")

    # Event log table
    if ss.events:
        rows = list(reversed(ss.events))[:10]
        table_html = """
        <table style="width:100%;border-collapse:collapse;font-size:0.82rem;">
          <tr style="color:#8a8fa0;">
            <th align="left">Time</th>
            <th align="left">Event</th>
            <th align="left">Severity</th>
          </tr>
        """
        for row in rows:
            sev   = row["severity"]
            color = "#e74c3c" if sev == "DANGER" else "#f39c12"
            table_html += f"""
          <tr>
            <td style="padding:4px 6px;color:#8a8fa0;">{row['time']}</td>
            <td style="padding:4px 6px;">{row['name']}</td>
            <td style="padding:4px 6px;color:{color};font-weight:600;">{sev}</td>
          </tr>
            """
        table_html += "</table>"
        event_ph.markdown(table_html, unsafe_allow_html=True)
    else:
        event_ph.caption("No events yet.")


# ── Main loop ─────────────────────────────────────────────────────────────────
if ss.running and ss.cap is not None:
    _render_panel()

    while ss.running:
        ok, frame = ss.cap.read()
        if not ok:
            st.error("Camera read failed.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_res, hand_res = ss.engine.process(rgb)

        eye_data   = ss.eye_tracker.analyze(face_res)
        head_data  = ss.head_estimator.analyze(face_res, frame.shape)
        hand_data  = ss.hand_tracker.analyze(hand_res)
        a_state    = ss.alert_engine.evaluate(eye_data, head_data)

        ss.logger.log(eye_data, head_data, a_state)

        # Update shared state
        ss.status      = a_state.status
        ss.direction   = head_data.direction
        ss.avg_ear     = eye_data.avg_ear
        ss.blink_count = eye_data.blink_count
        ss.pitch       = head_data.pitch
        ss.yaw         = head_data.yaw
        ss.violations  = a_state.violation_count

        for evt in a_state.events:
            ss.events.append({
                "time":     time.strftime("%H:%M:%S"),
                "name":     evt.name,
                "severity": evt.severity,
            })

        # Draw and show frame
        annotated = ss.overlay.draw(
            frame.copy(), face_res, hand_res,
            eye_data, head_data, a_state,
        )
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        feed_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

        _render_panel()

        time.sleep(0.01)   # ~100 fps cap; Streamlit redraws on each iteration

else:
    _render_panel()
