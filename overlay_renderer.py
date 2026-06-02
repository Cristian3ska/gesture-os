"""
GestureOS — Overlay Renderer
Draws the "Iron Man HUD" visuals on top of each camera frame.
All drawing is done with OpenCV primitives (no external assets needed).
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

from hand_tracker import HandData, HAND_CONNECTIONS, LM
from gesture_detector import GestureResult, GestureType, GestureMode
import config


class OverlayRenderer:
    """Stateful renderer: tracks FPS and animation timers."""

    def __init__(self) -> None:
        self._frame_times: deque[float] = deque(maxlen=30)
        self._last_gesture_label: str = ""
        self._gesture_label_until: float = 0.0

    # ── Entry point ───────────────────────────────────────────────────────────

    def render(
        self,
        frame:   np.ndarray,
        hand:    Optional[HandData],
        result:  GestureResult,
    ) -> np.ndarray:
        """Return a new frame with all HUD elements drawn on top."""
        now = time.monotonic()
        self._frame_times.append(now)
        fps = self._compute_fps()

        out = frame.copy()

        if hand is not None:
            self._draw_skeleton(out, hand, result)
            self._draw_index_ring(out, hand, result)
            self._draw_freeze_arc(out, hand, result)

        self._draw_frozen_badge(out, result)
        self._draw_gesture_label(out, result, now)
        self._draw_fps(out, fps)
        self._draw_scan_lines(out)

        return out

    # ── Sub-renderers ─────────────────────────────────────────────────────────

    def _draw_skeleton(
        self, frame: np.ndarray, hand: HandData, result: GestureResult
    ) -> None:
        """Neon-cyan skeleton connecting all 21 landmarks."""
        is_frozen  = result.mode == GestureMode.FROZEN
        bone_color = config.COLOR_FREEZE_GOLD if is_frozen else config.COLOR_NEON_CYAN
        dot_color  = config.COLOR_FREEZE_GOLD if is_frozen else config.COLOR_NEON_GREEN

        for a, b in HAND_CONNECTIONS:
            pa = hand.tip_px(a)
            pb = hand.tip_px(b)
            cv2.line(frame, pa, pb, bone_color, 1, cv2.LINE_AA)

        for i in range(21):
            px, py = hand.tip_px(i)
            cv2.circle(frame, (px, py), 3, dot_color, -1, cv2.LINE_AA)

    def _draw_index_ring(
        self, frame: np.ndarray, hand: HandData, result: GestureResult
    ) -> None:
        """
        Animated ring around the index fingertip.
        Ring radius shrinks as the pinch distance decreases (visual feedback).
        """
        ix, iy = hand.tip_px(LM.INDEX_TIP)
        is_frozen = result.mode == GestureMode.FROZEN

        # Pinch normalised: 0 = fully pinched, 1 = fully open
        norm = min(result.pinch_left / config.PINCH_THRESHOLD, 1.0)
        base_radius  = 22
        inner_radius = max(4, int(base_radius * norm))
        outer_radius = base_radius

        if is_frozen:
            ring_color = config.COLOR_FREEZE_GOLD
        elif result.gesture in (GestureType.LEFT_CLICK, GestureType.DRAG_START,
                                GestureType.DRAG_MOVE):
            ring_color = config.COLOR_ACTIVE
        else:
            ring_color = config.COLOR_NEON_CYAN

        # Outer ring
        cv2.circle(frame, (ix, iy), outer_radius, ring_color, 1, cv2.LINE_AA)
        # Inner solid dot that grows when pinched
        cv2.circle(frame, (ix, iy), inner_radius, ring_color, -1, cv2.LINE_AA)

        # Cross-hair lines
        L = 6
        cv2.line(frame, (ix - L - 6, iy), (ix - 2, iy), ring_color, 1, cv2.LINE_AA)
        cv2.line(frame, (ix + 2, iy), (ix + L + 6, iy), ring_color, 1, cv2.LINE_AA)
        cv2.line(frame, (ix, iy - L - 6), (ix, iy - 2), ring_color, 1, cv2.LINE_AA)
        cv2.line(frame, (ix, iy + 2), (ix, iy + L + 6), ring_color, 1, cv2.LINE_AA)

    def _draw_freeze_arc(
        self, frame: np.ndarray, hand: HandData, result: GestureResult
    ) -> None:
        """Radial progress arc that fills as the user holds the freeze gesture."""
        if result.freeze_progress <= 0.0:
            return
        ix, iy = hand.tip_px(LM.WRIST)
        radius  = 30
        angle   = int(360 * result.freeze_progress)
        color   = config.COLOR_FREEZE_GOLD
        # Draw background circle
        cv2.circle(frame, (ix, iy), radius, (60, 60, 60), 2, cv2.LINE_AA)
        # Draw filled arc as a filled ellipse sector approximation using polylines
        if angle > 0:
            pts = [(ix, iy)]
            for a in range(-90, -90 + angle + 1, 2):
                rad = math.radians(a)
                pts.append((
                    ix + int(radius * math.cos(rad)),
                    iy + int(radius * math.sin(rad)),
                ))
            cv2.polylines(
                frame,
                [np.array(pts, dtype=np.int32)],
                False, color, 2, cv2.LINE_AA,
            )

    def _draw_frozen_badge(
        self, frame: np.ndarray, result: GestureResult
    ) -> None:
        """Semi-transparent golden overlay + FROZEN text when in freeze mode."""
        if result.mode != GestureMode.FROZEN:
            return
        h, w = frame.shape[:2]
        overlay = frame.copy()
        # Amber vignette on the frame edges
        cv2.rectangle(overlay, (0, 0), (w, h), config.COLOR_FREEZE_GOLD, 12)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # FROZEN badge top-left
        badge_w, badge_h = 160, 30
        cv2.rectangle(frame, (8, 8), (8 + badge_w, 8 + badge_h),
                       config.COLOR_FREEZE_GOLD, -1)
        cv2.putText(
            frame, "  CURSOR FROZEN",
            (12, 8 + badge_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (0, 0, 0), 1, cv2.LINE_AA,
        )

    def _draw_gesture_label(
        self, frame: np.ndarray, result: GestureResult, now: float
    ) -> None:
        """Show the current gesture name in the bottom-left for 0.6 s."""
        label_map = {
            GestureType.LEFT_CLICK:    "◉ LEFT CLICK",
            GestureType.RIGHT_CLICK:   "◉ RIGHT CLICK",
            GestureType.DRAG_START:    "✦ DRAG START",
            GestureType.DRAG_MOVE:     "✦ DRAGGING",
            GestureType.DRAG_END:      "✦ DRAG END",
            GestureType.SCROLL_UP:     "▲ SCROLL UP",
            GestureType.SCROLL_DOWN:   "▼ SCROLL DOWN",
            GestureType.FREEZE_TOGGLE: "❄ FREEZE TOGGLE",
            GestureType.SWIPE_UP:      "⇈ MISSION CONTROL",
            GestureType.SWIPE_DOWN:    "⇊ APP EXPOSÉ",
            GestureType.SWIPE_LEFT:    "⇇ SPACE LEFT",
            GestureType.SWIPE_RIGHT:   "⇉ SPACE RIGHT",
        }
        if result.gesture in label_map:
            self._last_gesture_label = label_map[result.gesture]
            self._gesture_label_until = now + 0.6

        if now < self._gesture_label_until and self._last_gesture_label:
            h, w = frame.shape[:2]
            text = self._last_gesture_label
            font  = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.55
            thick = 1
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            x = 10
            y = h - 14

            # Background pill
            pad = 6
            cv2.rectangle(
                frame,
                (x - pad, y - th - pad),
                (x + tw + pad, y + pad),
                (20, 20, 20), -1,
            )
            cv2.rectangle(
                frame,
                (x - pad, y - th - pad),
                (x + tw + pad, y + pad),
                config.COLOR_NEON_CYAN, 1,
            )
            cv2.putText(frame, text, (x, y), font, scale,
                        config.COLOR_NEON_CYAN, thick, cv2.LINE_AA)

    def _draw_fps(self, frame: np.ndarray, fps: float) -> None:
        """FPS counter in the top-right corner."""
        text  = f"FPS {fps:.0f}"
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        thick = 1
        (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
        h, w = frame.shape[:2]
        x = w - tw - 10
        y = 22
        color = (
            config.COLOR_NEON_GREEN if fps >= 24
            else config.COLOR_ACTIVE
        )
        cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)

    def _draw_scan_lines(self, frame: np.ndarray) -> None:
        """Subtle horizontal scan-line effect every 4 pixels (very low opacity)."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        for y in range(0, h, 4):
            cv2.line(overlay, (0, y), (w, y), (0, 0, 0), 1)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

    # ── FPS helper ────────────────────────────────────────────────────────────

    def _compute_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed == 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed
