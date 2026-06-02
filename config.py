"""
GestureOS — Configuration
All tunable parameters in one place. Adjust thresholds here first before
touching any other module.
"""

import Quartz  # type: ignore  (only available on macOS)

# ── Camera ────────────────────────────────────────────────────────────────────
CAM_WIDTH  = 640
CAM_HEIGHT = 480
CAM_INDEX  = 0          # Change to 1, 2, … if using an external webcam

# ── MediaPipe ─────────────────────────────────────────────────────────────────
MP_DETECTION_CONFIDENCE  = 0.75
MP_TRACKING_CONFIDENCE   = 0.75
# 0 = fastest (recommended for Apple Silicon), 1 = balanced, 2 = most accurate
MP_MODEL_COMPLEXITY      = 0

# ── Smoothing (moving average) ────────────────────────────────────────────────
SMOOTHING_WINDOW = 8    # Number of past positions to average

# ── Gesture thresholds (as fraction of frame diagonal, 0.0–1.0) ───────────────
PINCH_THRESHOLD        = 0.048   # index + thumb  → left click
RIGHT_CLICK_THRESHOLD  = 0.048   # middle + thumb → right click
SCROLL_PINCH_THRESHOLD = 0.048   # ring + thumb   → scroll
SCROLL_SPEED           = 5       # scroll units per detected movement

# ── Swipe Gestures (3 fingers) ────────────────────────────────────────────────
SWIPE_THRESHOLD  = 0.15          # min distance to trigger swipe
SWIPE_COOLDOWN_S = 0.8           # seconds between consecutive swipes

# ── Dead zone (pixels) ────────────────────────────────────────────────────────
DEAD_ZONE_PX = 5        # Movements smaller than this are ignored

# ── Click debounce ────────────────────────────────────────────────────────────
CLICK_DEBOUNCE_MS = 350   # Minimum ms between consecutive clicks

# ── Drag detection ────────────────────────────────────────────────────────────
DRAG_CONFIRM_FRAMES = 3   # Frames the pinch must hold before drag starts

# ── Freeze gesture (closed fist) ──────────────────────────────────────────────
FREEZE_HOLD_SECONDS = 2.0   # Seconds to hold closed-fist before toggling freeze

# ── Coordinate mapping margins ───────────────────────────────────────────────
# The index finger only needs to reach 10%–90% of the frame to cover full screen
CAM_MARGIN_X = 0.08
CAM_MARGIN_Y = 0.08

# ── Screen resolution (auto-detected via Quartz, no manual edit needed) ───────
def _get_screen_size() -> tuple[int, int]:
    """Return the logical screen resolution, Retina-aware."""
    main = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    w = int(main.size.width)
    h = int(main.size.height)
    return w, h

try:
    SCREEN_W, SCREEN_H = _get_screen_size()
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080   # Safe fallback

# ── Visual overlay (BGR for OpenCV) ───────────────────────────────────────────
COLOR_NEON_CYAN   = (255, 240,  20)   # BGR: electric cyan
COLOR_NEON_GREEN  = ( 30, 255,  57)   # BGR: neon green
COLOR_ACTIVE      = (  0,  90, 255)   # BGR: vivid red-orange (click active)
COLOR_FREEZE_GOLD = ( 20, 180, 255)   # BGR: golden amber (freeze mode)
COLOR_TEXT        = (220, 220, 220)   # BGR: near-white for labels
COLOR_BG_DARK     = (  0,   0,   0)   # BGR: black for HUD backgrounds
