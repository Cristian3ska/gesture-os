"""
GestureOS — Main Entry Point
Controls the camera loop, wires together all subsystems, and handles
keyboard shortcuts.

Keyboard shortcuts (window must be in focus):
  Q  →  Quit
  F  →  Toggle freeze manually (same as gesture)
  +  →  Increase smoothing window by 1
  -  →  Decrease smoothing window by 1
  R  →  Reset cursor to screen centre
"""

from __future__ import annotations

import sys
import time

import cv2

import config
from hand_tracker    import HandTracker
from gesture_detector import GestureDetector, GestureType, GestureMode
from cursor_controller import CursorController
from overlay_renderer  import OverlayRenderer
from gesture_editor    import GestureEditor


def _print_banner() -> None:
    print(
        "\n"
        "╔══════════════════════════════════════════════╗\n"
        "║          G E S T U R E  O S  v1.0           ║\n"
        "║     Hand-Controlled Mouse — macOS Edition    ║\n"
        "╠══════════════════════════════════════════════╣\n"
        f"║  Screen : {config.SCREEN_W}×{config.SCREEN_H:<15}              ║\n"
        f"║  Camera : {config.CAM_WIDTH}×{config.CAM_HEIGHT} @ index {config.CAM_INDEX:<6}          ║\n"
        f"║  Smooth : window={config.SMOOTHING_WINDOW}                         ║\n"
        "╠══════════════════════════════════════════════╣\n"
        "║  Gestures:                                   ║\n"
        "║   • Index tip       → move cursor            ║\n"
        "║   • Index+Thumb     → left click / drag      ║\n"
        "║   • Middle+Thumb    → right click            ║\n"
        "║   • Index+Middle up → scroll                 ║\n"
        "║   • Open palm 2 s   → freeze / unfreeze      ║\n"
        "╠══════════════════════════════════════════════╣\n"
        "║  Keys (window focus): Q=Quit  F=Freeze  R=Reset ║\n"
        "╚══════════════════════════════════════════════╝\n"
    )


def _dispatch_custom_action(cursor, result) -> None:
    """Route a custom gesture action to the cursor controller."""
    action = result.custom_action or ""
    nx, ny = result.cursor_nx, result.cursor_ny
    if action == "move_cursor":
        cursor.move(nx, ny)
    elif action == "left_click":
        cursor.left_click(nx, ny)
    elif action == "right_click":
        cursor.right_click(nx, ny)
    elif action == "scroll_up":
        cursor.scroll(direction_up=True)
    elif action == "scroll_down":
        cursor.scroll(direction_up=False)
    elif action == "mission_control":
        cursor.trigger_mission_control()
    elif action == "app_expose":
        cursor.trigger_app_expose()
    elif action == "space_left":
        cursor.trigger_space_left()
    elif action == "space_right":
        cursor.trigger_space_right()
    elif action == "press_key":
        key_str = result.custom_key or "space"
        cursor.press_key(key_str)
    elif action == "freeze_toggle":
        pass   # handled by gesture detector itself


def main() -> None:
    _print_banner()

    # ── Open camera ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(config.CAM_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera at index {config.CAM_INDEX}.")
        print("        Grant Camera permission to Terminal in System Settings.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # Reduce internal buffer size → lower latency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print(f"[INFO]  Camera opened: {int(cap.get(3))}×{int(cap.get(4))} px")
    print(f"[INFO]  Screen size  : {config.SCREEN_W}×{config.SCREEN_H} px")
    print("[INFO]  Starting loop — press Q to quit\n")

    # ── Instantiate subsystems ────────────────────────────────────────────────
    tracker    = HandTracker()
    frame_diag = tracker.frame_diagonal
    detector   = GestureDetector(frame_diagonal=frame_diag)
    cursor     = CursorController()
    renderer   = OverlayRenderer()
    editor     = GestureEditor()

    # Load persisted custom gestures into detector
    detector.set_custom_gestures(editor.get_custom_gestures())

    window_name = "GestureOS — Hand Control [Q to quit]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, config.CAM_WIDTH, config.CAM_HEIGHT)

    # Mouse callback for panel interaction
    def on_mouse(event, x, y, flags, param):
        editor.on_mouse(event, x, y)
    cv2.setMouseCallback(window_name, on_mouse)

    # ── Main loop ─────────────────────────────────────────────────────────────
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Dropped frame — skipping")
                continue

            # Horizontal flip → mirror effect (natural for cursor control)
            frame = cv2.flip(frame, 1)

            # Detect hand
            hand = tracker.process(frame)

            # Feed hand data to gesture recorder (if recording is active)
            editor.update_recording(hand)
            # Keep detector in sync with any new custom gestures
            detector.set_custom_gestures(editor.get_custom_gestures())

            # Evaluate gesture
            result = detector.evaluate(hand)

            # Act on gesture (only when not frozen)
            if result.mode == GestureMode.ACTIVE:
                if result.gesture == GestureType.MOVE:
                    cursor.move(result.cursor_nx, result.cursor_ny)
                elif result.gesture == GestureType.LEFT_CLICK:
                    cursor.left_click(result.cursor_nx, result.cursor_ny)
                elif result.gesture == GestureType.RIGHT_CLICK:
                    cursor.right_click(result.cursor_nx, result.cursor_ny)
                elif result.gesture == GestureType.DRAG_START:
                    cursor.drag_start(result.cursor_nx, result.cursor_ny)
                elif result.gesture == GestureType.DRAG_MOVE:
                    cursor.drag_move(result.cursor_nx, result.cursor_ny)
                elif result.gesture == GestureType.DRAG_END:
                    cursor.drag_end()
                elif result.gesture == GestureType.SCROLL_UP:
                    cursor.move(result.cursor_nx, result.cursor_ny)
                    cursor.scroll(direction_up=True)
                elif result.gesture == GestureType.SCROLL_DOWN:
                    cursor.move(result.cursor_nx, result.cursor_ny)
                    cursor.scroll(direction_up=False)
                elif result.gesture == GestureType.SWIPE_UP:
                    cursor.trigger_mission_control()
                elif result.gesture == GestureType.SWIPE_DOWN:
                    cursor.trigger_app_expose()
                elif result.gesture == GestureType.SWIPE_LEFT:
                    cursor.trigger_space_left()
                elif result.gesture == GestureType.SWIPE_RIGHT:
                    cursor.trigger_space_right()
                elif result.gesture == GestureType.CUSTOM and result.custom_action:
                    _dispatch_custom_action(cursor, result)

            # Render HUD + optional editor overlay
            display = renderer.render(frame, hand, result)
            display = editor.render(display, hand)
            cv2.imshow(window_name, display)

            # ── Keyboard handling ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:   # Q or Esc
                print("[INFO] Quit signal — exiting.")
                break
            elif key == ord('r'):
                cx, cy = config.SCREEN_W // 2, config.SCREEN_H // 2
                from pynput.mouse import Controller as MC
                MC().position = (cx, cy)
                print(f"[INFO] Cursor reset to ({cx}, {cy})")
            elif key == ord('f'):
                # Manual freeze toggle via keyboard
                from gesture_detector import GestureMode as GM
                detector._mode = (
                    GM.FROZEN if detector._mode == GM.ACTIVE else GM.ACTIVE
                )
                state = "FROZEN" if detector._mode == GM.FROZEN else "ACTIVE"
                print(f"[INFO] Manual freeze toggle → {state}")
            elif key == ord('+') or key == ord('='):
                config.SMOOTHING_WINDOW = min(config.SMOOTHING_WINDOW + 1, 20)
                print(f"[INFO] Smoothing window → {config.SMOOTHING_WINDOW}")
            elif key == ord('-'):
                config.SMOOTHING_WINDOW = max(config.SMOOTHING_WINDOW - 1, 1)
                print(f"[INFO] Smoothing window → {config.SMOOTHING_WINDOW}")
            elif key == ord('s'):
                editor.toggle_settings()
            elif key == ord('g'):
                editor.toggle_gesture_editor()

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cursor.release_all()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        print("[INFO] Resources released. Goodbye!")


if __name__ == "__main__":
    main()
