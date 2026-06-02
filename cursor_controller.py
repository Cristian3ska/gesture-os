"""
GestureOS — Cursor Controller
Converts normalised gesture coordinates into actual macOS cursor actions
using pynput. Implements smoothing (moving average) and a dead zone.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from pynput.mouse import Button, Controller
from pynput.keyboard import Key, Controller as KeyboardController

import config

mouse = Controller()
keyboard = KeyboardController()


class CursorController:
    """
    Maps normalised [0, 1] hand coordinates → screen pixels,
    applies a moving-average smoother and dead-zone filter,
    then drives the macOS cursor via pynput.
    """

    def __init__(self) -> None:
        self._xs: deque[float] = deque(maxlen=config.SMOOTHING_WINDOW)
        self._ys: deque[float] = deque(maxlen=config.SMOOTHING_WINDOW)
        self._last_sx: float = config.SCREEN_W / 2
        self._last_sy: float = config.SCREEN_H / 2
        self._button_down = False

    # ── Coordinate helpers ────────────────────────────────────────────────────

    def _norm_to_screen(self, nx: float, ny: float) -> tuple[float, float]:
        """
        Map normalised camera coord (with margin removed) to screen pixels.
        """
        mx, my = config.CAM_MARGIN_X, config.CAM_MARGIN_Y

        # Clamp to [margin, 1-margin] then rescale to [0, 1]
        nx = (np.clip(nx, mx, 1.0 - mx) - mx) / (1.0 - 2 * mx)
        ny = (np.clip(ny, my, 1.0 - my) - my) / (1.0 - 2 * my)

        sx = nx * config.SCREEN_W
        sy = ny * config.SCREEN_H
        return sx, sy

    def _smooth(self, nx: float, ny: float) -> tuple[float, float]:
        """Push new position into ring buffer and return the mean."""
        sx, sy = self._norm_to_screen(nx, ny)
        self._xs.append(sx)
        self._ys.append(sy)
        return float(np.mean(self._xs)), float(np.mean(self._ys))

    def _apply_dead_zone(self, sx: float, sy: float) -> tuple[float, float]:
        dx = abs(sx - self._last_sx)
        dy = abs(sy - self._last_sy)
        if dx < config.DEAD_ZONE_PX and dy < config.DEAD_ZONE_PX:
            return self._last_sx, self._last_sy
        return sx, sy

    # ── Public action methods ─────────────────────────────────────────────────

    def move(self, nx: float, ny: float) -> None:
        sx, sy = self._smooth(nx, ny)
        sx, sy = self._apply_dead_zone(sx, sy)
        self._last_sx, self._last_sy = sx, sy
        mouse.position = (sx, sy)

    def left_click(self, nx: float, ny: float) -> None:
        self.move(nx, ny)
        mouse.click(Button.left, 1)

    def right_click(self, nx: float, ny: float) -> None:
        self.move(nx, ny)
        mouse.click(Button.right, 1)

    def drag_start(self, nx: float, ny: float) -> None:
        self.move(nx, ny)
        if not self._button_down:
            mouse.press(Button.left)
            self._button_down = True

    def drag_move(self, nx: float, ny: float) -> None:
        self.move(nx, ny)

    def drag_end(self) -> None:
        if self._button_down:
            mouse.release(Button.left)
            self._button_down = False

    def scroll(self, direction_up: bool) -> None:
        dy = config.SCROLL_SPEED if direction_up else -config.SCROLL_SPEED
        mouse.scroll(0, dy)

    def trigger_mission_control(self) -> None:
        """Trigger macOS Mission Control (Control + Up Arrow)."""
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.up)
            keyboard.release(Key.up)

    def trigger_app_expose(self) -> None:
        """Trigger macOS App Exposé / Show Desktop (Control + Down Arrow)."""
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.down)
            keyboard.release(Key.down)

    def trigger_space_left(self) -> None:
        """Trigger macOS Switch Desktop Space Left (Control + Left Arrow)."""
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.left)
            keyboard.release(Key.left)

    def trigger_space_right(self) -> None:
        """Trigger macOS Switch Desktop Space Right (Control + Right Arrow)."""
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.right)
            keyboard.release(Key.right)

    def press_key(self, key_str: str) -> None:
        """
        Press and immediately release a key.
        key_str can be a single letter/digit or a special key name:
        'space', 'enter', 'tab', 'backspace', 'esc', 'delete',
        'up', 'down', 'left', 'right', 'f1'–'f12'.
        """
        _SPECIAL: dict[str, Key] = {
            "space":     Key.space,
            "enter":     Key.enter,
            "tab":       Key.tab,
            "backspace": Key.backspace,
            "esc":       Key.esc,
            "delete":    Key.delete,
            "up":        Key.up,
            "down":      Key.down,
            "left":      Key.left,
            "right":     Key.right,
            "f1":  Key.f1,  "f2":  Key.f2,  "f3":  Key.f3,  "f4":  Key.f4,
            "f5":  Key.f5,  "f6":  Key.f6,  "f7":  Key.f7,  "f8":  Key.f8,
            "f9":  Key.f9,  "f10": Key.f10, "f11": Key.f11, "f12": Key.f12,
        }
        k = _SPECIAL.get(key_str.lower())
        if k is not None:
            keyboard.press(k)
            keyboard.release(k)
        elif len(key_str) == 1:
            keyboard.press(key_str)
            keyboard.release(key_str)
        else:
            print(f"[WARN] press_key: unknown key '{key_str}'")

    def release_all(self) -> None:
        """Safety net: release any held buttons (called on exit)."""
        if self._button_down:
            mouse.release(Button.left)
            self._button_down = False
