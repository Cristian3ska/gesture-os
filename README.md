# GestureOS — Hand-Controlled Mouse for macOS

> Control your Mac with hand gestures — no mouse, no trackpad needed.

**GestureOS** uses your webcam and MediaPipe to track your hand in real time and translate gestures into cursor movements, clicks, scrolls, keyboard shortcuts, and macOS system actions.

---

## Features

- 🖱️ **Move cursor** with an open palm
- 👆 **Left / Right click** with finger pinches
- ✋ **Drag & drop** with sustained pinch
- 📜 **Scroll** with ring + thumb pinch
- ❄️ **Freeze / unfreeze** the cursor with a closed fist
- 🪟 **Mission Control, App Exposé, Desktop switching** with 3-finger swipes
- ⌨️ **Press any key** (letters, F-keys, arrows, etc.) via custom gestures
- ⚙️ **Settings panel** — adjust sensitivity sliders live (press `S`)
- 🎨 **Gesture Editor** — view/re-record default gestures or add your own (press `G`)

---

## Quick Start

```bash
# Clone
git clone https://github.com/<your-username>/gesture-os.git
cd gesture-os

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
python main.py
```

---

## macOS Permissions (Required)

Before the first run, grant these permissions to **Terminal** (or your IDE):

| Permission | Where |
|---|---|
| **Camera** | `System Settings → Privacy & Security → Camera` |
| **Accessibility** | `System Settings → Privacy & Security → Accessibility` |

> Without Accessibility permission the cursor will not move.

---

## Built-in Gestures

| Gesture | Action |
|---|---|
| Open palm (all fingers extended) | Move cursor |
| Index + Thumb pinch | Left click |
| Middle + Thumb pinch | Right click |
| Hold index pinch + move | Drag & drop |
| Ring + Thumb pinch, move up/down | Scroll |
| Closed fist, held 2 s | Freeze / unfreeze cursor |
| 3 fingers + swipe up | Mission Control |
| 3 fingers + swipe down | App Exposé |
| 3 fingers + swipe left | Switch Desktop ← |
| 3 fingers + swipe right | Switch Desktop → |

---

## Keyboard Shortcuts (window in focus)

| Key | Action |
|---|---|
| `Q` / `Esc` | Quit |
| `S` | Open / close **Settings panel** (sensitivity sliders) |
| `G` | Open / close **Gesture Editor** |
| `F` | Toggle freeze manually |
| `R` | Reset cursor to screen centre |
| `+` / `-` | Increase / decrease smoothing window |

---

## Settings Panel (`S`)

An overlay appears with three interactive sliders:

- **Suavizado** — smoothing window (1–20). Higher = smoother, more lag.
- **Zona muerta px** — dead zone radius. Higher = less cursor tremor.
- **Umbral pinch** — pinch sensitivity for clicks.

Changes apply in real time. No restart needed.

---

## Gesture Editor (`G`)

All built-in gestures are listed on the left, tagged as `[predeter.]`.

- Click **`E`** next to any gesture to edit its finger pattern.
- Toggle fingers (↑ extended / ↓ curled) in the form.
- Optionally click **"Grabar postura"** to record your hand pose (2 s).
- Choose an **action** — including **"Presionar tecla"** to map any key.
- Click **"Guardar cambios"** → the gesture is saved to `gestures.json`.
- Click **`X`** on an edited row to restore the original default.

Custom gestures persist across restarts via `gestures.json`.

---

## Tuning (`config.py`)

| Parameter | Default | Effect |
|---|---|---|
| `PINCH_THRESHOLD` | `0.048` | Left-click pinch sensitivity |
| `SMOOTHING_WINDOW` | `8` | Moving-average window size |
| `DEAD_ZONE_PX` | `5` | Minimum pixel delta to move |
| `FREEZE_HOLD_SECONDS` | `2.0` | Fist hold time to freeze |
| `MP_MODEL_COMPLEXITY` | `0` | 0 = fastest (Apple Silicon recommended) |
| `SWIPE_THRESHOLD` | `0.15` | 3-finger swipe distance |
| `SWIPE_COOLDOWN_S` | `1.0` | Minimum time between swipe triggers |

---

## Architecture

```
main.py              ← camera loop, keyboard shortcuts, wires subsystems
├── hand_tracker.py  ← MediaPipe Hands wrapper + landmark helpers
├── gesture_detector.py ← state machine: landmarks → GestureType
├── cursor_controller.py ← pynput: move, click, drag, key press
├── overlay_renderer.py  ← OpenCV HUD ("Iron Man" style)
├── gesture_editor.py    ← settings panel + gesture editor overlay
└── config.py            ← all tuning constants
```

---

## Requirements

- macOS (Accessibility APIs required)
- Python 3.9+
- Webcam

See `requirements.txt` for Python dependencies.

---

## License

MIT
