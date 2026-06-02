"""
GestureOS — Gesture Editor & Settings Panel
Draws an interactive overlay inside the main OpenCV window to:
  • Adjust sensitivity sliders in real-time.
  • View the built-in (default) gestures and re-record their finger pattern.
  • Add custom gestures with new finger patterns.
  • Persist overrides / custom gestures to gestures.json.

Panel modes:
  CLOSED         – normal camera view
  SETTINGS       – sensitivity sliders
  GESTURE_EDITOR – gesture list + re-record panel

Interaction is via mouse events registered on the main window.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import cv2
import numpy as np

import config

# ── Path for persisting gestures ──────────────────────────────────────────────
GESTURES_FILE = os.path.join(os.path.dirname(__file__), "gestures.json")

PANEL_ALPHA = 0.88
FONT        = cv2.FONT_HERSHEY_SIMPLEX

C_PANEL      = (22,  26,  38)
C_ACCENT     = (255, 200,  40)   # gold
C_GREEN      = ( 20, 200,  70)
C_RED        = ( 40,  40, 200)
C_GRAY       = (110, 115, 130)
C_TEXT       = (225, 228, 235)
C_BTN        = ( 50,  55,  75)
C_BTN_HOVER  = ( 80,  90, 120)
C_BTN_OK     = ( 28, 120,  55)
C_BUILTIN    = ( 30,  60,  90)   # dark blue tint for built-in rows
C_CUSTOM     = ( 38,  55,  38)   # dark green tint for custom rows
C_SELECTED   = ( 60,  90, 130)

FINGER_NAMES = ["Pulgar", "Índice", "Medio", "Anular", "Meñique"]

ACTIONS = [
    "move_cursor",
    "left_click",
    "right_click",
    "scroll_up",
    "scroll_down",
    "mission_control",
    "app_expose",
    "space_left",
    "space_right",
    "freeze_toggle",
    "press_key",
]

ACTION_LABELS = {
    "move_cursor":     "Mover cursor",
    "left_click":      "Clic izquierdo",
    "right_click":     "Clic derecho",
    "scroll_up":       "Scroll arriba",
    "scroll_down":     "Scroll abajo",
    "mission_control": "Mission Control",
    "app_expose":      "App Exposé",
    "space_left":      "Escritorio ←",
    "space_right":     "Escritorio →",
    "freeze_toggle":   "Congelar cursor",
    "press_key":       "Presionar tecla",
}

# ── Key picker grid ───────────────────────────────────────────────────────────
# Each sub-list is a row; display label maps to the key_str sent to press_key().
KEY_GRID: list[list[tuple[str, str]]] = [
    # (display, key_str)
    [(c, c) for c in "abcdefghij"],
    [(c, c) for c in "klmnopqrst"],
    [(c, c) for c in "uvwxyz"] + [(c, c) for c in "0123"],
    [(c, c) for c in "456789"] + [("F1","f1"),("F2","f2"),("F3","f3"),("F4","f4")],
    [("F5","f5"),("F6","f6"),("F7","f7"),("F8","f8"),("F9","f9"),("F10","f10"),("F11","f11"),("F12","f12"),("Spc","space"),("Ent","enter")],
    [("Tab","tab"),("Bsp","backspace"),("Esc","esc"),("Del","delete"),("↑","up"),("↓","down"),("←","left"),("→","right")],
]

# ── Default (built-in) gesture definitions ────────────────────────────────────
# fingers = [thumb, index, middle, ring, pinky]
# None means "built-in logic is more complex than just finger states"
DEFAULT_GESTURES: list[dict] = [
    {"name": "Mover cursor",    "action": "move_cursor",     "fingers": [False, True,  True,  True,  True ]},
    {"name": "Clic izquierdo",  "action": "left_click",      "fingers": [True,  True,  False, False, False]},
    {"name": "Clic derecho",    "action": "right_click",     "fingers": [True,  False, True,  False, False]},
    {"name": "Scroll arriba",   "action": "scroll_up",       "fingers": [True,  False, False, True,  False]},
    {"name": "Scroll abajo",    "action": "scroll_down",     "fingers": [True,  False, False, True,  False]},
    {"name": "Mission Control", "action": "mission_control", "fingers": [False, True,  True,  True,  False]},
    {"name": "App Exposé",      "action": "app_expose",      "fingers": [False, True,  True,  True,  False]},
    {"name": "Escritorio ←",   "action": "space_left",      "fingers": [False, True,  True,  True,  False]},
    {"name": "Escritorio →",   "action": "space_right",     "fingers": [False, True,  True,  True,  False]},
    {"name": "Congelar cursor", "action": "freeze_toggle",   "fingers": [False, False, False, False, False]},
]


class PanelMode(Enum):
    CLOSED         = auto()
    SETTINGS       = auto()
    GESTURE_EDITOR = auto()


@dataclass
class CustomGesture:
    name:      str
    action:    str
    fingers:   list[bool]
    is_override: bool = False        # True = overrides a built-in gesture
    landmarks: Optional[list[float]] = None
    key:       Optional[str] = None


@dataclass
class _Slider:
    label:    str
    min_v:    float
    max_v:    float
    value:    float
    step:     float
    rect:     tuple = (0, 0, 0, 0)
    dragging: bool  = False


class GestureEditor:
    """
    Manages the settings & gesture-editor overlay.
    • on_mouse(event, x, y) — call from the OpenCV mouse callback.
    • render(frame, hand)   — returns the composited frame.
    • update_recording(hand) — call every frame to feed the recorder.
    """

    def __init__(self) -> None:
        self.mode: PanelMode = PanelMode.CLOSED

        # ── Sliders ────────────────────────────────────────────────────────────
        self._sliders: list[_Slider] = [
            _Slider("Suavizado",      1, 20, float(config.SMOOTHING_WINDOW), 1),
            _Slider("Zona muerta px", 0, 20, float(config.DEAD_ZONE_PX),    1),
            _Slider("Umbral pinch",   1, 10, config.PINCH_THRESHOLD * 1000, 1),
        ]

        # ── Custom / override gestures persisted to disk ───────────────────────
        self._custom_gestures: list[CustomGesture] = []
        self._load_gestures()

        # ── Editor form state ─────────────────────────────────────────────────
        self._edit_fingers:    list[bool]       = [False] * 5
        self._edit_action_idx: int              = 0
        self._edit_name:       str              = "Mi Gesto"
        self._edit_key:        str              = "space"   # used when action=press_key
        self._editing_idx:     Optional[int]    = None  # index in combined list being edited

        # Recording
        self._recording:       bool             = False
        self._record_start:    float            = 0.0
        self._record_lm:       list[list[float]] = []
        self._record_duration: float            = 2.0
        self._record_done:     bool             = False
        self._recorded_landmarks: Optional[list[float]] = None

        # Hit-area rects filled at draw time
        self._btn_record_rect: tuple = (0, 0, 0, 0)
        self._btn_save_rect:   tuple = (0, 0, 0, 0)
        self._btn_cancel_rect: tuple = (0, 0, 0, 0)
        self._finger_rects:    list[tuple] = []
        self._row_rects:       list[tuple] = []   # (x1,y1,x2,y2, combined_idx)
        self._btn_edit_rects:  list[tuple] = []   # (x1,y1,x2,y2, combined_idx)
        self._btn_del_rects:   list[tuple] = []   # (x1,y1,x2,y2, custom_idx)
        self._key_rects:       list[tuple] = []   # (x1,y1,x2,y2, key_str)

        self._list_offset: int = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def toggle_settings(self) -> None:
        self.mode = PanelMode.CLOSED if self.mode == PanelMode.SETTINGS else PanelMode.SETTINGS

    def toggle_gesture_editor(self) -> None:
        if self.mode == PanelMode.GESTURE_EDITOR:
            self.mode = PanelMode.CLOSED
        else:
            self.mode = PanelMode.GESTURE_EDITOR
            self._reset_form()

    def is_open(self) -> bool:
        return self.mode != PanelMode.CLOSED

    def update_recording(self, hand) -> None:
        if not self._recording or hand is None:
            return
        elapsed = time.monotonic() - self._record_start
        self._record_lm.append(hand.get_landmarks_flat())
        if elapsed >= self._record_duration:
            self._finish_recording()

    def get_custom_gestures(self) -> list[CustomGesture]:
        return self._custom_gestures

    def on_mouse(self, event: int, x: int, y: int) -> None:
        if self.mode == PanelMode.SETTINGS:
            self._handle_settings_mouse(event, x, y)
        elif self.mode == PanelMode.GESTURE_EDITOR:
            self._handle_editor_mouse(event, x, y)

    def render(self, frame: np.ndarray, hand) -> np.ndarray:
        if self.mode == PanelMode.CLOSED:
            return frame
        out = frame.copy()
        if self.mode == PanelMode.SETTINGS:
            self._draw_settings(out)
        elif self.mode == PanelMode.GESTURE_EDITOR:
            self._draw_gesture_editor(out)
        return out

    # ── Settings panel ─────────────────────────────────────────────────────────

    def _draw_settings(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        pw = min(w - 20, 420)
        ph = min(h - 40, 320)
        px = (w - pw) // 2
        py = (h - ph) // 2

        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), C_PANEL, -1)
        cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1 - PANEL_ALPHA, 0, frame)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), C_ACCENT, 1)

        cv2.putText(frame, "AJUSTES DE SENSIBILIDAD", (px + 14, py + 26),
                    FONT, 0.52, C_ACCENT, 1, cv2.LINE_AA)
        cv2.line(frame, (px + 10, py + 34), (px + pw - 10, py + 34), C_ACCENT, 1)

        sy = py + 60
        for sl in self._sliders:
            self._draw_slider(frame, sl, px + 20, sy, pw - 40)
            sy += 78

        cv2.putText(frame, "Presiona S para cerrar", (px + 14, py + ph - 12),
                    FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)

    def _draw_slider(self, frame: np.ndarray, sl: _Slider,
                     sx: int, sy: int, width: int) -> None:
        track_h = 6
        thumb_r = 9

        if sl.label == "Umbral pinch":
            val_str = f"{sl.value / 1000:.3f}"
        elif sl.step < 1:
            val_str = f"{sl.value:.2f}"
        else:
            val_str = f"{int(sl.value)}"

        cv2.putText(frame, f"{sl.label}: {val_str}",
                    (sx, sy - 6), FONT, 0.44, C_TEXT, 1, cv2.LINE_AA)

        tx1, ty1 = sx, sy + 16
        tx2, ty2 = sx + width, sy + 16 + track_h
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), C_BTN, -1)

        ratio = (sl.value - sl.min_v) / max(sl.max_v - sl.min_v, 1)
        fill_x = tx1 + int(ratio * width)
        cv2.rectangle(frame, (tx1, ty1), (fill_x, ty2), C_ACCENT, -1)

        tx = tx1 + int(ratio * width)
        ty = ty1 + track_h // 2
        cv2.circle(frame, (tx, ty), thumb_r, C_ACCENT, -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), thumb_r, C_TEXT, 1, cv2.LINE_AA)

        sl.rect = (tx1 - 4, ty1 - thumb_r, tx2 + 4, ty2 + thumb_r)

    def _handle_settings_mouse(self, event: int, x: int, y: int) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for sl in self._sliders:
                rx1, ry1, rx2, ry2 = sl.rect
                if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                    sl.dragging = True
                    self._update_slider(sl, x)
        elif event == cv2.EVENT_MOUSEMOVE:
            for sl in self._sliders:
                if sl.dragging:
                    self._update_slider(sl, x)
        elif event == cv2.EVENT_LBUTTONUP:
            for sl in self._sliders:
                sl.dragging = False

    def _update_slider(self, sl: _Slider, x: int) -> None:
        rx1, _, rx2, _ = sl.rect
        ratio = max(0.0, min(1.0, (x - rx1) / max(rx2 - rx1, 1)))
        raw   = sl.min_v + ratio * (sl.max_v - sl.min_v)
        raw   = round(raw / sl.step) * sl.step
        sl.value = max(sl.min_v, min(sl.max_v, raw))
        if sl.label == "Suavizado":
            config.SMOOTHING_WINDOW = max(1, int(sl.value))
        elif sl.label == "Zona muerta px":
            config.DEAD_ZONE_PX = max(0, int(sl.value))
        elif sl.label == "Umbral pinch":
            config.PINCH_THRESHOLD = sl.value / 1000.0

    # ── Gesture editor panel ───────────────────────────────────────────────────

    def _combined_list(self) -> list[dict]:
        """
        Returns the full gesture list shown in the editor:
        built-in defaults first, then custom-only entries.
        If a built-in action has an override in _custom_gestures, its row
        shows the override's finger pattern instead of the default one.
        """
        override_by_action = {g.action: g for g in self._custom_gestures if g.is_override}
        rows = []
        for d in DEFAULT_GESTURES:
            if d["action"] in override_by_action:
                g = override_by_action[d["action"]]
                rows.append({"name": d["name"], "action": d["action"],
                              "fingers": g.fingers, "is_override": True, "is_builtin": True})
            else:
                rows.append({"name": d["name"], "action": d["action"],
                              "fingers": d["fingers"], "is_override": False, "is_builtin": True})
        for g in self._custom_gestures:
            if not g.is_override:
                rows.append({"name": g.name, "action": g.action,
                              "fingers": g.fingers, "is_override": False, "is_builtin": False})
        return rows

    def _reset_form(self) -> None:
        self._edit_fingers     = [False] * 5
        self._edit_action_idx  = 0
        self._edit_name        = "Mi Gesto"
        self._edit_key         = "space"
        self._editing_idx      = None
        self._recording        = False
        self._record_lm        = []
        self._record_done      = False
        self._recorded_landmarks = None

    def _draw_gesture_editor(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        pw = min(w - 16, 520)
        ph = h - 16
        px = (w - pw) // 2
        py = 8

        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), C_PANEL, -1)
        cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1 - PANEL_ALPHA, 0, frame)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), C_ACCENT, 1)

        # Title
        cv2.putText(frame, "EDITOR DE GESTOS", (px + 14, py + 24),
                    FONT, 0.52, C_ACCENT, 1, cv2.LINE_AA)
        cv2.line(frame, (px + 10, py + 32), (px + pw - 10, py + 32), C_ACCENT, 1)

        half = pw // 2

        # ── LEFT: gesture list ────────────────────────────────────────────────
        lx = px + 10
        ly = py + 44
        cv2.putText(frame, "Gestos del sistema:", (lx, ly),
                    FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
        ly += 16

        self._row_rects      = []
        self._btn_edit_rects = []
        self._btn_del_rects  = []

        combined = self._combined_list()
        row_h    = 38
        max_vis  = (ph - ly + py - 30) // row_h

        for i, row in enumerate(combined[self._list_offset:
                                         self._list_offset + max_vis]):
            ci = i + self._list_offset
            y1 = ly + i * row_h
            y2 = y1 + row_h - 3
            rx2 = lx + half - 18

            # Row background
            if ci == self._editing_idx:
                bg = C_SELECTED
            elif row["is_builtin"] and row["is_override"]:
                bg = (50, 80, 50)   # overridden built-in → greenish
            elif row["is_builtin"]:
                bg = C_BUILTIN
            else:
                bg = C_CUSTOM
            cv2.rectangle(frame, (lx, y1), (rx2, y2), bg, -1)

            # Finger icons
            fi = "".join("↑" if f else "↓" for f in row["fingers"])
            cv2.putText(frame, fi, (lx + 4, y1 + 14),
                        FONT, 0.38, C_ACCENT, 1, cv2.LINE_AA)

            # Name + action label
            cv2.putText(frame, row["name"], (lx + 4, y1 + 27),
                        FONT, 0.35, C_TEXT, 1, cv2.LINE_AA)

            # Tag
            tag = "[editado]" if row["is_override"] else ("[predeter.]" if row["is_builtin"] else "[custom]")
            tag_col = C_GREEN if row["is_override"] else (C_GRAY if row["is_builtin"] else C_ACCENT)
            cv2.putText(frame, tag, (rx2 - 75, y1 + 14), FONT, 0.30, tag_col, 1, cv2.LINE_AA)

            # Edit button
            bx = rx2 - 26
            cv2.rectangle(frame, (bx, y1 + 6), (bx + 20, y1 + 28), C_BTN_OK, -1)
            cv2.putText(frame, "E", (bx + 5, y1 + 22), FONT, 0.38, C_TEXT, 1, cv2.LINE_AA)
            self._btn_edit_rects.append((bx, y1 + 6, bx + 20, y1 + 28, ci))

            # Delete button (only for non-builtin rows)
            if not row["is_builtin"] or row["is_override"]:
                dx = rx2 - 50
                cv2.rectangle(frame, (dx, y1 + 6), (dx + 20, y1 + 28), C_RED, -1)
                cv2.putText(frame, "X", (dx + 4, y1 + 22), FONT, 0.38, C_TEXT, 1, cv2.LINE_AA)
                self._btn_del_rects.append((dx, y1 + 6, dx + 20, y1 + 28, ci))

            self._row_rects.append((lx, y1, rx2, y2, ci))

        # Hint for new gesture
        ny_hint = py + ph - 26
        cv2.putText(frame, "Presiona G para cerrar", (lx, ny_hint),
                    FONT, 0.36, C_GRAY, 1, cv2.LINE_AA)

        # ── RIGHT: form ───────────────────────────────────────────────────────
        rx = px + half + 8
        fy = py + 44

        if self._editing_idx is not None:
            editing_row = combined[self._editing_idx] if self._editing_idx < len(combined) else None
            title = f"Editar: {editing_row['name']}" if editing_row else "Nuevo gesto"
        else:
            title = "Nuevo gesto"
        cv2.putText(frame, title, (rx, fy), FONT, 0.40, C_ACCENT, 1, cv2.LINE_AA)
        fy += 22

        cv2.putText(frame, "Dedos (clic = cambiar):", (rx, fy),
                    FONT, 0.36, C_TEXT, 1, cv2.LINE_AA)
        fy += 18
        fw = (half - 24) // 5
        self._finger_rects = []
        for i, name in enumerate(FINGER_NAMES):
            fx = rx + i * (fw + 4)
            col = C_GREEN if self._edit_fingers[i] else C_RED
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + 30), col, -1)
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + 30), C_TEXT, 1)
            cv2.putText(frame, name[:3], (fx + 2, fy + 14), FONT, 0.30, C_TEXT, 1, cv2.LINE_AA)
            cv2.putText(frame, "↑" if self._edit_fingers[i] else "↓",
                        (fx + fw // 2 - 5, fy + 27), FONT, 0.35, C_TEXT, 1, cv2.LINE_AA)
            self._finger_rects.append((fx, fy, fx + fw, fy + 30))
        fy += 42

        # Action selector
        cv2.putText(frame, "Acción:", (rx, fy), FONT, 0.36, C_TEXT, 1, cv2.LINE_AA)
        fy += 18
        aw = 20
        cv2.rectangle(frame, (rx, fy), (rx + aw, fy + 22), C_BTN, -1)
        cv2.putText(frame, "<", (rx + 4, fy + 16), FONT, 0.42, C_TEXT, 1, cv2.LINE_AA)
        self._btn_action_prev = (rx, fy, rx + aw, fy + 22)

        albl = ACTION_LABELS[ACTIONS[self._edit_action_idx]]
        cv2.putText(frame, albl, (rx + aw + 6, fy + 16), FONT, 0.38, C_ACCENT, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(albl, FONT, 0.38, 1)

        nxb = rx + aw + 10 + tw
        cv2.rectangle(frame, (nxb, fy), (nxb + aw, fy + 22), C_BTN, -1)
        cv2.putText(frame, ">", (nxb + 4, fy + 16), FONT, 0.42, C_TEXT, 1, cv2.LINE_AA)
        self._btn_action_next = (nxb, fy, nxb + aw, fy + 22)
        fy += 34

        # ── Key picker (only shown when action == press_key) ───────────────
        self._key_rects = []
        if ACTIONS[self._edit_action_idx] == "press_key":
            cv2.putText(frame, f"Tecla: [{self._edit_key}]", (rx, fy),
                        FONT, 0.36, C_ACCENT, 1, cv2.LINE_AA)
            fy += 16
            kw, kh, kg = 18, 16, 2   # key width, height, gap
            for row_keys in KEY_GRID:
                kx = rx
                for disp, key_str in row_keys:
                    is_sel = (key_str == self._edit_key)
                    bg = C_ACCENT if is_sel else C_BTN
                    tc = (0, 0, 0) if is_sel else C_TEXT
                    cv2.rectangle(frame, (kx, fy), (kx + kw, fy + kh), bg, -1)
                    cv2.putText(frame, disp, (kx + 1, fy + kh - 3),
                                FONT, 0.28, tc, 1, cv2.LINE_AA)
                    self._key_rects.append((kx, fy, kx + kw, fy + kh, key_str))
                    kx += kw + kg
                fy += kh + kg
            fy += 4

        # Record button
        btn_w = half - 24
        if self._recording:
            elapsed = time.monotonic() - self._record_start
            prog    = min(elapsed / self._record_duration, 1.0)
            bar_w   = int(btn_w * prog)
            cv2.rectangle(frame, (rx, fy), (rx + btn_w, fy + 28), C_BTN, -1)
            cv2.rectangle(frame, (rx, fy), (rx + bar_w, fy + 28), C_ACCENT, -1)
            cv2.putText(frame, f"Grabando... {int(prog*100)}%",
                        (rx + 6, fy + 19), FONT, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        elif self._record_done:
            cv2.rectangle(frame, (rx, fy), (rx + btn_w, fy + 28), C_GREEN, -1)
            cv2.putText(frame, "Postura grabada ✓",
                        (rx + 6, fy + 19), FONT, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (rx, fy), (rx + btn_w, fy + 28), C_BTN, -1)
            cv2.putText(frame, "Grabar postura (opc.)",
                        (rx + 6, fy + 19), FONT, 0.38, C_TEXT, 1, cv2.LINE_AA)
        self._btn_record_rect = (rx, fy, rx + btn_w, fy + 28)
        fy += 36

        # Save button
        cv2.rectangle(frame, (rx, fy), (rx + btn_w, fy + 28), C_BTN_OK, -1)
        cv2.putText(frame, "Guardar cambios",
                    (rx + 10, fy + 19), FONT, 0.40, C_TEXT, 1, cv2.LINE_AA)
        self._btn_save_rect = (rx, fy, rx + btn_w, fy + 28)
        fy += 36

        # Cancel / new
        cv2.rectangle(frame, (rx, fy), (rx + btn_w, fy + 24), C_BTN, -1)
        cv2.putText(frame, "Cancelar / Nuevo gesto",
                    (rx + 6, fy + 17), FONT, 0.36, C_GRAY, 1, cv2.LINE_AA)
        self._btn_cancel_rect = (rx, fy, rx + btn_w, fy + 24)

    def _handle_editor_mouse(self, event: int, x: int, y: int) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Finger toggles
        for i, (fx1, fy1, fx2, fy2) in enumerate(self._finger_rects):
            if fx1 <= x <= fx2 and fy1 <= y <= fy2:
                self._edit_fingers[i] = not self._edit_fingers[i]
                return

        # Key picker
        for kx1, ky1, kx2, ky2, key_str in self._key_rects:
            if kx1 <= x <= kx2 and ky1 <= y <= ky2:
                self._edit_key = key_str
                return

        # Action arrows
        if hasattr(self, '_btn_action_prev'):
            ax1, ay1, ax2, ay2 = self._btn_action_prev
            if ax1 <= x <= ax2 and ay1 <= y <= ay2:
                self._edit_action_idx = (self._edit_action_idx - 1) % len(ACTIONS)
                return
        if hasattr(self, '_btn_action_next'):
            ax1, ay1, ax2, ay2 = self._btn_action_next
            if ax1 <= x <= ax2 and ay1 <= y <= ay2:
                self._edit_action_idx = (self._edit_action_idx + 1) % len(ACTIONS)
                return

        # Record
        rx1, ry1, rx2, ry2 = self._btn_record_rect
        if rx1 <= x <= rx2 and ry1 <= y <= ry2:
            if not self._recording:
                self._start_recording()
            return

        # Save
        sx1, sy1, sx2, sy2 = self._btn_save_rect
        if sx1 <= x <= sx2 and sy1 <= y <= sy2:
            self._save_form()
            return

        # Cancel
        cx1, cy1, cx2, cy2 = self._btn_cancel_rect
        if cx1 <= x <= cx2 and cy1 <= y <= cy2:
            self._reset_form()
            return

        # Edit buttons
        for bx1, by1, bx2, by2, ci in self._btn_edit_rects:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                self._load_row_into_form(ci)
                return

        # Delete buttons
        for bx1, by1, bx2, by2, ci in self._btn_del_rects:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                self._delete_row(ci)
                return

    # ── Recording ──────────────────────────────────────────────────────────────

    def _start_recording(self) -> None:
        self._recording          = True
        self._record_start       = time.monotonic()
        self._record_lm          = []
        self._record_done        = False
        self._recorded_landmarks = None

    def _finish_recording(self) -> None:
        self._recording  = False
        self._record_done = True
        if self._record_lm:
            arr = np.array(self._record_lm)
            self._recorded_landmarks = arr.mean(axis=0).tolist()

    # ── Editor helpers ─────────────────────────────────────────────────────────

    def _load_row_into_form(self, ci: int) -> None:
        """Populate the form fields from the combined list row at index ci."""
        combined = self._combined_list()
        if ci >= len(combined):
            return
        row = combined[ci]
        self._editing_idx     = ci
        self._edit_fingers    = list(row["fingers"])
        # Handle "press_key" action — look up base action in ACTIONS list
        action = row["action"]
        if action in ACTIONS:
            self._edit_action_idx = ACTIONS.index(action)
        elif action == "press_key":
            self._edit_action_idx = ACTIONS.index("press_key")
        else:
            self._edit_action_idx = 0
        self._edit_name       = row["name"]
        # Restore selected key if gesture stores it
        self._edit_key        = row.get("key", "space") or "space"
        self._recording       = False
        self._record_lm       = []
        self._record_done     = False
        self._recorded_landmarks = None

    def _save_form(self) -> None:
        combined   = self._combined_list()
        action_key = ACTIONS[self._edit_action_idx]

        if self._editing_idx is not None and self._editing_idx < len(combined):
            row = combined[self._editing_idx]
            if row["is_builtin"]:
                # Save as override (replaces built-in behaviour)
                self._remove_override(row["action"])
                g = CustomGesture(
                    name        = row["name"],
                    action      = row["action"],
                    fingers     = list(self._edit_fingers),
                    is_override = True,
                    landmarks   = self._recorded_landmarks,
                    key         = self._edit_key if ACTIONS[self._edit_action_idx] == "press_key" else None,
                )
                self._custom_gestures.append(g)
            else:
                # Update existing custom gesture in place
                existing = self._find_custom_by_action(row["action"], override_only=False,
                                                       custom_only=True)
                if existing is not None:
                    existing.fingers   = list(self._edit_fingers)
                    existing.action    = ACTIONS[self._edit_action_idx]
                    existing.landmarks = self._recorded_landmarks
                    existing.key       = self._edit_key if ACTIONS[self._edit_action_idx] == "press_key" else None
                else:
                    self._custom_gestures.append(CustomGesture(
                        name        = self._edit_name,
                        action      = ACTIONS[self._edit_action_idx],
                        fingers     = list(self._edit_fingers),
                        is_override = False,
                        landmarks   = self._recorded_landmarks,
                        key         = self._edit_key if ACTIONS[self._edit_action_idx] == "press_key" else None,
                    ))
        else:
            # Brand-new custom gesture
            self._custom_gestures.append(CustomGesture(
                name        = self._edit_name,
                action      = ACTIONS[self._edit_action_idx],
                fingers     = list(self._edit_fingers),
                is_override = False,
                landmarks   = self._recorded_landmarks,
                key         = self._edit_key if ACTIONS[self._edit_action_idx] == "press_key" else None,
            ))

        self._save_gestures()
        self._reset_form()

    def _delete_row(self, ci: int) -> None:
        combined = self._combined_list()
        if ci >= len(combined):
            return
        row = combined[ci]
        if row["is_builtin"] and row["is_override"]:
            # Remove override → built-in default is restored
            self._remove_override(row["action"])
        elif not row["is_builtin"]:
            # Remove custom gesture
            self._custom_gestures = [
                g for g in self._custom_gestures
                if not (not g.is_override and g.action == row["action"])
            ]
        self._save_gestures()
        self._reset_form()

    def _remove_override(self, action: str) -> None:
        self._custom_gestures = [
            g for g in self._custom_gestures
            if not (g.is_override and g.action == action)
        ]

    def _find_custom_by_action(self, action: str, override_only=False,
                               custom_only=False) -> Optional[CustomGesture]:
        for g in self._custom_gestures:
            if g.action != action:
                continue
            if override_only and not g.is_override:
                continue
            if custom_only and g.is_override:
                continue
            return g
        return None

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save_gestures(self) -> None:
        data = [
            {
                "name":        g.name,
                "action":      g.action,
                "fingers":     g.fingers,
                "is_override": g.is_override,
                "landmarks":   g.landmarks,
                "key":         g.key,
            }
            for g in self._custom_gestures
        ]
        with open(GESTURES_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def _load_gestures(self) -> None:
        if not os.path.exists(GESTURES_FILE):
            return
        try:
            with open(GESTURES_FILE) as f:
                data = json.load(f)
            self._custom_gestures = [
                CustomGesture(
                    name        = d["name"],
                    action      = d["action"],
                    fingers     = d["fingers"],
                    is_override = d.get("is_override", False),
                    landmarks   = d.get("landmarks"),
                    key         = d.get("key"),
                )
                for d in data
            ]
        except Exception as e:
            print(f"[WARN] Could not load gestures.json: {e}")
