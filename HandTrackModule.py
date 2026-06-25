"""
Hand Tracking Module — uses the new MediaPipe Tasks API (HandLandmarker).

Works with mediapipe >= 0.10.31 on Python 3.10 / 3.11 / 3.12.
Requires the hand_landmarker.task model file in the same folder.
"""

# pyrefly: ignore [missing-import]
import os
# pyrefly: ignore [missing-import]
import cv2 as cv
# pyrefly: ignore [missing-import]
import mediapipe as mp
import time as t

# ── MediaPipe Tasks imports ──────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

# Path to the .task model file (same directory as this script)
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "hand_landmarker.task")


class HandDetector:
    """
    Wraps MediaPipe HandLandmarker in a simple interface that mimics the
    old mp.solutions.hands workflow:
        detector.getHands(img)
        lmList  = detector.getPosition(img)
        fingers = detector.fingeropened(img)
    """

    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.maxHands     = maxHands
        self.detectionCon = detectionCon
        self.trackCon     = trackCon

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=self.maxHands,
            min_hand_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        # Internal state
        self._result  = None      # latest HandLandmarkerResult
        self._frame_ts = 0        # monotonically increasing timestamp (ms)

        # For drawing landmarks on the frame
        self._connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    # ─── public API ──────────────────────────────────────────────────────

    def getHands(self, img, draw=True):
        """Run detection on a BGR OpenCV frame. Returns the (possibly drawn-on) image."""
        rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33   # ~30 fps increment; must be strictly increasing
        self._result = self.landmarker.detect_for_video(mp_image, self._frame_ts)

        if draw and self._result.hand_landmarks:
            self._draw_landmarks(img)

        return img

    def getPosition(self, img, handNo=0, draw=True):
        """
        Return a list of [id, cx, cy] for each of the 21 landmarks.
        Coordinates are in pixel space of the original image.
        """
        lmList = []
        if self._result is None or not self._result.hand_landmarks:
            return lmList
        if handNo >= len(self._result.hand_landmarks):
            return lmList

        h, w = img.shape[:2]
        hand = self._result.hand_landmarks[handNo]
        for idx, lm in enumerate(hand):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append([idx, cx, cy])
            if draw:
                cv.circle(img, (cx, cy), 7, (0, 255, 0), cv.FILLED)

        return lmList

    def fingeropened(self, img, draw=True):
        """
        Return a list of 5 ints (0 or 1) indicating which fingers are open:
        [thumb, index, middle, ring, pinky].
        """
        lmList = self.getPosition(img, draw=draw)
        fingers = []
        tipNo = [8, 12, 16, 20]

        if len(lmList) == 0:
            return fingers

        # Thumb — direction depends on hand orientation
        if lmList[5][1] > lmList[9][1]:
            # Right-hand (mirrored) — thumb open when tip is right of knuckle
            fingers.append(1 if lmList[4][1] > lmList[3][1] else 0)
        else:
            # Left-hand (mirrored)
            fingers.append(1 if lmList[4][1] < lmList[3][1] else 0)

        # Four fingers — open when tip y is above (smaller than) pip joint y
        for no in tipNo:
            fingers.append(1 if lmList[no][2] < lmList[no - 2][2] else 0)

        return fingers

    def close(self):
        """Release the landmarker resources."""
        self.landmarker.close()

    # ─── internal ────────────────────────────────────────────────────────

    def _draw_landmarks(self, img):
        """Draw landmarks and connections on the BGR frame."""
        h, w = img.shape[:2]
        for hand_landmarks in self._result.hand_landmarks:
            # Draw connections
            for connection in self._connections:
                start = hand_landmarks[connection.start]
                end   = hand_landmarks[connection.end]
                sx, sy = int(start.x * w), int(start.y * h)
                ex, ey = int(end.x * w),   int(end.y * h)
                cv.line(img, (sx, sy), (ex, ey), (0, 255, 0), 2)
            # Draw landmark dots
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv.circle(img, (cx, cy), 5, (255, 0, 0), cv.FILLED)


# ── Standalone test ──────────────────────────────────────────────────────────
def main():
    cap = cv.VideoCapture(0)
    detector = HandDetector(detectionCon=0.75)
    pTime = 0

    while True:
        success, img = cap.read()
        if not success:
            break

        img = detector.getHands(img)
        lmList = detector.getPosition(img)
        if len(lmList) != 0:
            print(f"Index tip: {lmList[8]}")

        cTime = t.time()
        fps = 1 / (cTime - pTime) if pTime != 0 else 0
        pTime = cTime
        cv.putText(img, str(int(fps)), (10, 70),
                   cv.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)
        cv.imshow("Video", img)
        if cv.waitKey(1) & 0xFF == ord('d'):
            break

    detector.close()
    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
