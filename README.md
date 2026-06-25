# Virtual Mouse 🖱️

Control your system mouse using hand gestures captured by your webcam — no physical mouse required.

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger up, middle finger down | **Move** the cursor |
| ✌️ Index + middle both up, tips **far apart** | **Move** the cursor (hover) |
| ✌️ Index + middle both up, tips **close together** | **Left click** |

The active camera region is shown as a **purple rectangle** in the preview window.  
Only hand movements inside that rectangle are mapped to screen coordinates.  
Press **`d`** in the preview window to quit.

---

## Project structure

```
VirtualMouse/
├── VirtualMouse.py          # Main application — run this
├── HandTrackModule.py       # HandDetector class (MediaPipe Tasks API wrapper)
├── hand_landmarker.task     # MediaPipe model file (downloaded during setup)
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Setup & run

### Prerequisites

- Python **3.10 / 3.11 / 3.12**
- A working webcam
- Linux (Ubuntu/Debian based)

### 1 — Create a virtual environment

```bash
cd VirtualMouse
python3 -m venv .venv
source .venv/bin/activate
```

### 2 — Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3 — Download the hand landmarker model

```bash
wget -O hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
```

> This downloads the official MediaPipe hand landmark detection model (~5 MB).  
> The file must be in the same folder as `HandTrackModule.py`.

### 4 — Run

```bash
python VirtualMouse.py
```

### 5 — Deactivate when done

```bash
deactivate
```

---

## Configuration

Open `VirtualMouse.py` and adjust the constants at the top:

| Variable | Default | Description |
|---|---|---|
| `wCam`, `hCam` | `1280`, `720` | Webcam capture resolution |
| `top_margin` | `150` | Pixels excluded from the top of the frame |
| `bottom_margin` | `350` | Pixels excluded from the bottom of the frame |
| `left_margin` | `450` | Pixels excluded from the left of the frame |
| `right_margin` | `250` | Pixels excluded from the right of the frame |
| `smoothness` | `10` | Cursor smoothing factor (higher = smoother, more lag) |

The **purple rectangle** in the preview shows the active ROI.  
Increase margins to shrink the ROI (less wrist travel); decrease them to expand it.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: pynput` | Run `pip install -r requirements.txt` inside the venv |
| `ModuleNotFoundError: mediapipe` | Activate the venv first: `source .venv/bin/activate` |
| `FileNotFoundError: hand_landmarker.task` | Download the model — see Step 3 above |
| `mp.solutions` AttributeError | You have mediapipe ≥ 0.10.31 which is correct — the code uses the new Tasks API |
| Camera not opening | Check no other app uses the webcam; try `cv.VideoCapture(1)` |
| Cursor jumps erratically | Improve lighting; keep hand inside the purple ROI |

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture and frame rendering |
| `mediapipe` | Real-time hand landmark detection (Tasks API) |
| `numpy` | Coordinate interpolation |
| `pynput` | Cross-platform mouse movement and clicking |

> **Why `pynput` instead of `pyautogui`?**  
> `pyautogui` crashes on import with X11 authorization errors on most Linux setups.  
> `pynput` handles X11 display connections correctly.

> **Why the new Tasks API instead of `mp.solutions`?**  
> `mp.solutions` was removed in mediapipe 0.10.31+. The project now uses the  
> `mp.tasks.vision.HandLandmarker` API which is the current supported path.
