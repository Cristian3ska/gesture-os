"""
GestureOS — Hand Tracker
MediaPipe Hands wrapper. Processes each video frame and returns
the 21 normalised landmarks plus their pixel coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

import config


# ── Landmark indices (MediaPipe canonical IDs) ────────────────────────────────
class LM:
    WRIST               = 0
    THUMB_CMC           = 1
    THUMB_MCP           = 2
    THUMB_IP            = 3
    THUMB_TIP           = 4
    INDEX_MCP           = 5
    INDEX_PIP           = 6
    INDEX_DIP           = 7
    INDEX_TIP           = 8
    MIDDLE_MCP          = 9
    MIDDLE_PIP          = 10
    MIDDLE_DIP          = 11
    MIDDLE_TIP          = 12
    RING_MCP            = 13
    RING_PIP            = 14
    RING_DIP            = 15
    RING_TIP            = 16
    PINKY_MCP           = 17
    PINKY_PIP           = 18
    PINKY_DIP           = 19
    PINKY_TIP           = 20


# ── Finger-bone connection pairs for skeleton rendering ───────────────────────
HAND_CONNECTIONS: list[tuple[int, int]] = [
    # Thumb
    (LM.WRIST, LM.THUMB_CMC), (LM.THUMB_CMC, LM.THUMB_MCP),
    (LM.THUMB_MCP, LM.THUMB_IP), (LM.THUMB_IP, LM.THUMB_TIP),
    # Index
    (LM.WRIST, LM.INDEX_MCP), (LM.INDEX_MCP, LM.INDEX_PIP),
    (LM.INDEX_PIP, LM.INDEX_DIP), (LM.INDEX_DIP, LM.INDEX_TIP),
    # Middle
    (LM.WRIST, LM.MIDDLE_MCP), (LM.MIDDLE_MCP, LM.MIDDLE_PIP),
    (LM.MIDDLE_PIP, LM.MIDDLE_DIP), (LM.MIDDLE_DIP, LM.MIDDLE_TIP),
    # Ring
    (LM.WRIST, LM.RING_MCP), (LM.RING_MCP, LM.RING_PIP),
    (LM.RING_PIP, LM.RING_DIP), (LM.RING_DIP, LM.RING_TIP),
    # Pinky
    (LM.WRIST, LM.PINKY_MCP), (LM.PINKY_MCP, LM.PINKY_PIP),
    (LM.PINKY_PIP, LM.PINKY_DIP), (LM.PINKY_DIP, LM.PINKY_TIP),
    # Palm
    (LM.INDEX_MCP, LM.MIDDLE_MCP), (LM.MIDDLE_MCP, LM.RING_MCP),
    (LM.RING_MCP, LM.PINKY_MCP),
]


@dataclass
class HandData:
    """Processed hand data for one frame."""
    # Normalised coordinates [0, 1]  shape (21, 3)
    norm: np.ndarray
    # Pixel coordinates  shape (21, 2)
    px: np.ndarray
    # Frame dimensions used to compute pixel coords
    frame_w: int
    frame_h: int

    # ── Convenience accessors ─────────────────────────────────────────────────
    def tip_norm(self, lm_id: int) -> tuple[float, float]:
        return float(self.norm[lm_id, 0]), float(self.norm[lm_id, 1])

    def tip_px(self, lm_id: int) -> tuple[int, int]:
        return int(self.px[lm_id, 0]), int(self.px[lm_id, 1])

    def dist_norm(self, a: int, b: int) -> float:
        """Euclidean distance between two landmarks in normalised space."""
        ax, ay = self.norm[a, 0], self.norm[a, 1]
        bx, by = self.norm[b, 0], self.norm[b, 1]
        return math.hypot(ax - bx, ay - by)

    def is_finger_extended(self, tip: int, pip: int) -> bool:
        """
        Simple extension check: tip is higher (smaller y) than PIP joint.
        Works reliably for upright-hand orientation.
        """
        return self.norm[tip, 1] < self.norm[pip, 1]

    def is_extended(self) -> bool:
        """True if index, middle, ring, and pinky fingers are all extended."""
        return (
            self.is_finger_extended(LM.INDEX_TIP, LM.INDEX_PIP) and
            self.is_finger_extended(LM.MIDDLE_TIP, LM.MIDDLE_PIP) and
            self.is_finger_extended(LM.RING_TIP, LM.RING_PIP) and
            self.is_finger_extended(LM.PINKY_TIP, LM.PINKY_PIP)
        )

    def is_fist(self) -> bool:
        """True if index, middle, ring, and pinky fingers are all closed/curled."""
        return (
            not self.is_finger_extended(LM.INDEX_TIP, LM.INDEX_PIP) and
            not self.is_finger_extended(LM.MIDDLE_TIP, LM.MIDDLE_PIP) and
            not self.is_finger_extended(LM.RING_TIP, LM.RING_PIP) and
            not self.is_finger_extended(LM.PINKY_TIP, LM.PINKY_PIP)
        )

    def is_three_fingers_extended(self) -> bool:
        """True if index, middle, and ring are extended, and pinky is curled."""
        return (
            self.is_finger_extended(LM.INDEX_TIP, LM.INDEX_PIP) and
            self.is_finger_extended(LM.MIDDLE_TIP, LM.MIDDLE_PIP) and
            self.is_finger_extended(LM.RING_TIP, LM.RING_PIP) and
            not self.is_finger_extended(LM.PINKY_TIP, LM.PINKY_PIP)
        )

    def get_finger_states(self) -> list[bool]:
        """
        Returns [thumb_up, index_up, middle_up, ring_up, pinky_up].
        Thumb uses IP joint; others use PIP joint for extension check.
        """
        return [
            self.norm[LM.THUMB_TIP, 1] < self.norm[LM.THUMB_IP, 1],  # thumb
            self.is_finger_extended(LM.INDEX_TIP,  LM.INDEX_PIP),
            self.is_finger_extended(LM.MIDDLE_TIP, LM.MIDDLE_PIP),
            self.is_finger_extended(LM.RING_TIP,   LM.RING_PIP),
            self.is_finger_extended(LM.PINKY_TIP,  LM.PINKY_PIP),
        ]

    def get_landmarks_flat(self) -> list[float]:
        """Returns the 21 (x, y) normalised landmark positions as a flat list."""
        return [float(v) for lm in self.norm for v in (lm[0], lm[1])]


class HandTracker:
    """Wraps MediaPipe Hands with resource-safe lifecycle."""

    def __init__(self) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=config.MP_MODEL_COMPLEXITY,
            min_detection_confidence=config.MP_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_TRACKING_CONFIDENCE,
        )
        self._frame_diag: float = math.hypot(config.CAM_WIDTH, config.CAM_HEIGHT)

    @property
    def frame_diagonal(self) -> float:
        return self._frame_diag

    def process(self, bgr_frame: np.ndarray) -> Optional[HandData]:
        """
        Process one BGR frame.
        Returns a HandData if a hand is detected, else None.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None

        lms = results.multi_hand_landmarks[0].landmark
        norm = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
        px   = np.zeros((21, 2), dtype=np.int32)
        px[:, 0] = (norm[:, 0] * w).astype(int)
        px[:, 1] = (norm[:, 1] * h).astype(int)

        return HandData(norm=norm, px=px, frame_w=w, frame_h=h)

    def close(self) -> None:
        self._hands.close()

    # ── Context manager support ───────────────────────────────────────────────
    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_) -> None:
        self.close()
