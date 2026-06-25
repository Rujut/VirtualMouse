# pyrefly: ignore [missing-import]
import cv2 as cv
import time as t
import math
import HandTrackModule as htm
# pyrefly: ignore [missing-import]
import numpy as np
import subprocess
import os

# ══════════════════════════════════════════════════════════════════════════════
#  Mouse Controller using evdev UInput — works on both Wayland and X11
#  by injecting events directly into the Linux kernel input layer.
# ══════════════════════════════════════════════════════════════════════════════

class VirtualMouse:
    """
    Creates a virtual absolute-pointer device via /dev/uinput.
    The Wayland compositor (and X11) both see it as a real tablet/touchscreen,
    so cursor movement works on any display server.
    """

    def __init__(self, scrnW, scrnH):
        # pyrefly: ignore [missing-import]
        import evdev
        # pyrefly: ignore [missing-import]
        from evdev import UInput, AbsInfo, ecodes
        self._ecodes = ecodes

        cap = {
            ecodes.EV_ABS: [
                (ecodes.ABS_X, AbsInfo(value=0, min=0, max=scrnW - 1, fuzz=0, flat=0, resolution=0)),
                (ecodes.ABS_Y, AbsInfo(value=0, min=0, max=scrnH - 1, fuzz=0, flat=0, resolution=0)),
            ],
            ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT],
        }
        self._ui = UInput(cap, name='virtual-mouse', vendor=0x1234, product=0x5678, version=0x1)
        # Small delay so the compositor registers the new device
        t.sleep(0.3)

    def move(self, x, y):
        self._ui.write(self._ecodes.EV_ABS, self._ecodes.ABS_X, int(x))
        self._ui.write(self._ecodes.EV_ABS, self._ecodes.ABS_Y, int(y))
        self._ui.syn()

    def click(self):
        self._ui.write(self._ecodes.EV_KEY, self._ecodes.BTN_LEFT, 1)   # press
        self._ui.syn()
        t.sleep(0.05)
        self._ui.write(self._ecodes.EV_KEY, self._ecodes.BTN_LEFT, 0)   # release
        self._ui.syn()

    def close(self):
        try:
            self._ui.close()
        except Exception:
            pass


def create_mouse(scrnW, scrnH):
    """Create the virtual mouse, with a clear error if /dev/uinput isn't accessible."""
    try:
        return VirtualMouse(scrnW, scrnH)
    except PermissionError:
        print("\n" + "=" * 65)
        print("  ERROR: Cannot access /dev/uinput")
        print()
        print("  Run this ONE command to fix it, then re-run the app:")
        print()
        print("    sudo chmod 666 /dev/uinput")
        print()
        print("  (This grants read/write access to the virtual input device)")
        print("=" * 65 + "\n")
        raise SystemExit(1)
    except Exception as e:
        print(f"\n  ERROR: Failed to create virtual mouse: {e}\n")
        raise SystemExit(1)


# ── Get screen dimensions ────────────────────────────────────────────────────
def get_screen_size():
    """Get screen resolution via xdpyinfo, xrandr, or fallback."""
    try:
        out = subprocess.check_output(
            "xdpyinfo 2>/dev/null | grep dimensions",
            shell=True, text=True
        )
        parts = out.strip().split()
        for p in parts:
            if 'x' in p and p[0].isdigit():
                w, h = p.split('x')
                return int(w), int(h)
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            "xrandr 2>/dev/null | grep '\\*'",
            shell=True, text=True
        )
        for line in out.strip().splitlines():
            parts = line.split()
            if parts and 'x' in parts[0]:
                w, h = parts[0].split('x')
                return int(w), int(h)
    except Exception:
        pass

    return 1920, 1080


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

# ── Camera dimensions ─────────────────────────────────────────────────────────
wCam, hCam = 1280, 720

# ── ROI margins ───────────────────────────────────────────────────────────────
top_margin    = 150
bottom_margin = 350
left_margin   = 450
right_margin  = 250

# ── Smoothing factor ──────────────────────────────────────────────────────────
smoothness = 10

# ── Setup ─────────────────────────────────────────────────────────────────────
ScrnW, ScrnH = get_screen_size()
mouse = create_mouse(ScrnW, ScrnH)

cap = cv.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

pTime  = 0
detector = htm.HandDetector(detectionCon=0.9)
LocX, LocY = 0.0, 0.0

y_min_roi = top_margin
y_max_roi = hCam - bottom_margin

print(f"Screen size: {ScrnW}x{ScrnH}")
print("Virtual Mouse running — press 'd' in the preview window to quit.")

# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv.flip(img, 1)

    # Draw the active ROI rectangle
    cv.rectangle(
        img,
        (left_margin, y_min_roi),
        (wCam - right_margin, y_max_roi),
        (255, 0, 255), 2
    )

    # Detect hands and get landmark positions
    detector.getHands(img, draw=False)
    lmList = detector.getPosition(img, draw=False)

    if len(lmList) != 0:
        fingers = detector.fingeropened(img, draw=False)

        if len(fingers) >= 3:
            x1, y1 = lmList[8][1], lmList[8][2]   # index fingertip

            # Map camera ROI → screen coords
            targetX = np.interp(x1, (left_margin, wCam - right_margin), (0, ScrnW))
            targetY = np.interp(y1, (y_min_roi,   y_max_roi),           (0, ScrnH))

            # Exponential smoothing
            LocX += (targetX - LocX) / smoothness
            LocY += (targetY - LocY) / smoothness

            safe_x = max(0, min(int(LocX), ScrnW - 1))
            safe_y = max(0, min(int(LocY), ScrnH - 1))

            # ── Move mode: index up, middle down ──────────────────────────
            if fingers[1] == 1 and fingers[2] == 0:
                mouse.move(safe_x, safe_y)

            # ── Click mode: index + middle both up ────────────────────────
            elif fingers[1] == 1 and fingers[2] == 1:
                ax, ay = lmList[8][1],  lmList[8][2]
                bx, by = lmList[12][1], lmList[12][2]
                length = math.hypot(ax - bx, ay - by)

                mouse.move(safe_x, safe_y)

                if length < 50:
                    mouse.click()
                    t.sleep(0.15)

    # ── FPS overlay ───────────────────────────────────────────────────────
    cTime = t.time()
    fps   = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime

    cv.putText(img, f'FPS: {int(fps)}', (20, 50),
               cv.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
    cv.imshow("Virtual Mouse", img)

    if cv.waitKey(1) & 0xFF == ord('d'):
        break

mouse.close()
detector.close()
cap.release()
cv.destroyAllWindows()
