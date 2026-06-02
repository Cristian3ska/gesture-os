"""
GestureOS — Gesture Detector
State machine that maps raw landmark data to high-level gestures.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from hand_tracker import HandData, LM
import config


class GestureMode(Enum):
    ACTIVE = auto()
    FROZEN = auto()


class GestureType(Enum):
    NONE        = auto()
    MOVE        = auto()
    LEFT_CLICK  = auto()
    RIGHT_CLICK = auto()
    DRAG_START  = auto()
    DRAG_MOVE   = auto()
    DRAG_END    = auto()
    SCROLL_UP   = auto()
    SCROLL_DOWN = auto()
    FREEZE_TOGGLE = auto()
    SWIPE_UP    = auto()
    SWIPE_DOWN  = auto()
    SWIPE_LEFT  = auto()
    SWIPE_RIGHT = auto()
    CUSTOM      = auto()   # custom gesture from gesture_editor


@dataclass
class GestureResult:
    gesture:   GestureType = GestureType.NONE
    mode:      GestureMode = GestureMode.ACTIVE
    # Normalised index-finger position [0, 1]
    cursor_nx: float = 0.5
    cursor_ny: float = 0.5
    # Freeze progress 0.0–1.0
    freeze_progress: float = 0.0
    # Raw pinch distances for overlay
    pinch_left:  float = 1.0
    pinch_right: float = 1.0
    # Custom gesture action (when gesture == CUSTOM)
    custom_action: Optional[str] = None
    custom_key:    Optional[str] = None   # key string for press_key action


class GestureDetector:
    """
    Evaluates one HandData per frame and returns a GestureResult.

    State machine:
        ACTIVE ──(fist 2 s)──► FROZEN
        FROZEN ──(fist 2 s)──► ACTIVE
    """

    def __init__(self, frame_diagonal: float) -> None:
        self._diag = frame_diagonal
        self._mode = GestureMode.ACTIVE

        # Click debounce
        self._last_left_click:  float = 0.0
        self._last_right_click: float = 0.0

        # Drag state
        self._pinch_hold_frames = 0
        self._dragging          = False

        # Scroll: track previous middle-finger y
        self._prev_scroll_y: Optional[float] = None

        # Freeze: track when open-palm started
        self._freeze_start: Optional[float] = None

        # Swipe gesture state
        self._three_finger_start: Optional[tuple[float, float]] = None
        self._last_swipe_time: float = 0.0

        # Custom gestures from gesture_editor
        self._custom_gestures: list = []

    def set_custom_gestures(self, gestures: list) -> None:
        """Update the list of custom gestures (call whenever editor changes)."""
        self._custom_gestures = gestures

    def _eval_custom(self, hand: 'HandData') -> 'Optional[GestureResult]':
        """Try to match any custom gesture by finger-state pattern."""
        states = hand.get_finger_states()
        for g in self._custom_gestures:
            if g.fingers == states:
                r = GestureResult(mode=self._mode)
                r.gesture = GestureType.CUSTOM
                r.custom_action = g.action
                r.custom_key    = getattr(g, 'key', None)
                nx, ny = hand.tip_norm(LM.INDEX_TIP)
                r.cursor_nx, r.cursor_ny = nx, ny
                return r
        return None

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(self, hand: Optional[HandData]) -> GestureResult:
        """Main entry point: call once per frame."""
        result = GestureResult(mode=self._mode)

        if hand is None:
            # No hand → cancel drag if active, reset scroll ref
            if self._dragging:
                result.gesture = GestureType.DRAG_END
                self._dragging = False
            self._pinch_hold_frames = 0
            self._prev_scroll_y     = None
            self._freeze_start      = None
            return result

        # Always expose cursor position (normalised index tip)
        nx, ny = hand.tip_norm(LM.INDEX_TIP)
        result.cursor_nx = nx
        result.cursor_ny = ny

        # Compute pinch distances (normalised by diagonal)
        d_left  = hand.dist_norm(LM.INDEX_TIP, LM.THUMB_TIP)
        d_right = hand.dist_norm(LM.MIDDLE_TIP, LM.THUMB_TIP)
        result.pinch_left  = d_left
        result.pinch_right = d_right

        # ── Freeze gesture evaluation (always, regardless of mode) ────────────
        freeze_progress, toggled = self._eval_freeze(hand)
        result.freeze_progress = freeze_progress
        if toggled:
            result.gesture = GestureType.FREEZE_TOGGLE
            return result

        # ── In FROZEN mode nothing else is evaluated ─────────────────────────
        if self._mode == GestureMode.FROZEN:
            result.gesture = GestureType.NONE
            return result

        # ── Custom gestures (user-defined, highest priority) ─────────────────
        custom_result = self._eval_custom(hand)
        if custom_result is not None:
            return custom_result

        # ── 3-Finger Swipe detection ─────────────────────────────────────────
        if hand.is_three_fingers_extended():
            cur_x, cur_y = hand.tip_norm(LM.WRIST)
            if self._three_finger_start is None:
                self._three_finger_start = (cur_x, cur_y)
                result.gesture = GestureType.NONE
                return result
            else:
                start_x, start_y = self._three_finger_start
                dx = cur_x - start_x
                dy = cur_y - start_y
                thresh = config.SWIPE_THRESHOLD
                now = time.monotonic()
                
                if abs(dx) > thresh or abs(dy) > thresh:
                    if now - self._last_swipe_time > config.SWIPE_COOLDOWN_S:
                        self._last_swipe_time = now
                        self._three_finger_start = (cur_x, cur_y)
                        if abs(dx) > abs(dy):
                            result.gesture = GestureType.SWIPE_RIGHT if dx > 0 else GestureType.SWIPE_LEFT
                        else:
                            result.gesture = GestureType.SWIPE_DOWN if dy > 0 else GestureType.SWIPE_UP
                        return result
                result.gesture = GestureType.NONE
                return result
        else:
            self._three_finger_start = None

        # ── Scroll (ring + thumb pinch, moving vertically) ───────────────────
        scroll = self._eval_scroll(hand, d_left)
        if scroll is not None:
            result.gesture = scroll
            self._pinch_hold_frames = 0
            return result

        # ── Drag / Left click ─────────────────────────────────────────────────
        left_pinching = d_left < config.PINCH_THRESHOLD
        if left_pinching:
            self._pinch_hold_frames += 1
        else:
            if self._dragging:
                result.gesture  = GestureType.DRAG_END
                self._dragging  = False
                self._pinch_hold_frames = 0
                return result
            self._pinch_hold_frames = 0

        if left_pinching:
            if self._dragging:
                result.gesture = GestureType.DRAG_MOVE
                return result
            if self._pinch_hold_frames >= config.DRAG_CONFIRM_FRAMES:
                # Enough frames held → become drag
                self._dragging = True
                result.gesture = GestureType.DRAG_START
                return result
            # Short pinch → left click (debounced)
            now = time.monotonic()
            if (now - self._last_left_click) * 1000 > config.CLICK_DEBOUNCE_MS:
                self._last_left_click = now
                result.gesture = GestureType.LEFT_CLICK
                return result

        # ── Right click ───────────────────────────────────────────────────────
        right_pinching = d_right < config.RIGHT_CLICK_THRESHOLD
        if right_pinching:
            now = time.monotonic()
            if (now - self._last_right_click) * 1000 > config.CLICK_DEBOUNCE_MS:
                self._last_right_click = now
                result.gesture = GestureType.RIGHT_CLICK
                return result

        # ── Default: move cursor only if hand is extended ─────────────────────
        if hand.is_extended():
            result.gesture = GestureType.MOVE
        else:
            result.gesture = GestureType.NONE
        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    def _eval_freeze(self, hand: HandData) -> tuple[float, bool]:
        """
        Returns (progress 0–1, toggled).
        Toggled=True means the freeze state just flipped.
        """
        # Check if hand is a closed fist
        is_fist = hand.is_fist()

        if not is_fist:
            self._freeze_start = None
            return 0.0, False

        now = time.monotonic()
        if self._freeze_start is None:
            self._freeze_start = now

        elapsed  = now - self._freeze_start
        progress = min(elapsed / config.FREEZE_HOLD_SECONDS, 1.0)

        if elapsed >= config.FREEZE_HOLD_SECONDS:
            self._freeze_start = None   # reset so it doesn't keep toggling
            self._mode = (
                GestureMode.FROZEN
                if self._mode == GestureMode.ACTIVE
                else GestureMode.ACTIVE
            )
            return 1.0, True

        return progress, False

    def _eval_scroll(
        self, hand: HandData, d_left_pinch: float
    ) -> Optional[GestureType]:
        """
        Scroll is active when ring finger and thumb are pinched together.
        Detects direction from vertical delta of thumb tip.
        """
        d_ring = hand.dist_norm(LM.RING_TIP, LM.THUMB_TIP)
        is_scroll_pinching = d_ring < config.SCROLL_PINCH_THRESHOLD

        if not is_scroll_pinching:
            self._prev_scroll_y = None
            return None

        _, cur_y = hand.tip_norm(LM.THUMB_TIP)
        if self._prev_scroll_y is None:
            self._prev_scroll_y = cur_y
            return None

        delta = cur_y - self._prev_scroll_y
        self._prev_scroll_y = cur_y

        SCROLL_SENSITIVITY = 0.012
        if delta < -SCROLL_SENSITIVITY:
            return GestureType.SCROLL_UP
        if delta > SCROLL_SENSITIVITY:
            return GestureType.SCROLL_DOWN
        return None
