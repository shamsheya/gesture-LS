import argparse
import runpy
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Desktop control is Windows-only. The recognition code below also runs on Linux,
# where streamlit_app.py uses it.
if sys.platform == "win32":
    import pyautogui
    import win32con
    import win32gui

# ============================================================
# Configuration
# ============================================================
CAMERA_INDEX = 0
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 320
CAMERA_FPS = 30

WINDOW_NAME = "Gesture Presenter"
WINDOW_WIDTH = 426
WINDOW_HEIGHT = 240
WINDOW_MARGIN_X = 10
WINDOW_MARGIN_Y = 40

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.6
FACE_DETECTION_CONFIDENCE = 0.6
MAX_NUM_HANDS = 1
MODEL_COMPLEXITY = 0

CURSOR_X_RANGE = (0.60, 0.86)
CURSOR_Y_RANGE = (0.20, 0.40)
CURSOR_SMOOTHING_ALPHA = 0.3
CURSOR_MOVE_DURATION = 0.01

FRAME_DELAY = 1 / CAMERA_FPS
CLICK_COOLDOWN = 0.30
SLIDE_COOLDOWN = 1.00
START_PRESENTATION_COOLDOWN = 2.00
EXIT_COOLDOWN = 1.00

# A gesture must be seen continuously for this long before it triggers anything.
GESTURE_HOLD_TIME = 0.15

CAMERA_READ_RETRIES = 30
# A real scene always has some variation; a covered lens gives a flat image.
BLANK_FRAME_STD = 2.0

# PowerPoint's editor window, which starts a slide show with F5.
POWERPOINT_WINDOW_CLASS = "PPTFrameClass"

# Gesture patterns: [thumb, index, middle, ring, pinky]
GESTURE_CLICK = [0, 1, 0, 0, 0]
GESTURE_CURSOR = [0, 1, 1, 0, 0]
GESTURE_SLIDE = [0, 1, 1, 1, 0]
GESTURE_START_PRESENTATION = [0, 1, 1, 1, 1]
GESTURE_EXIT_PRESENTATION = [0, 1, 0, 0, 1]

GESTURE_NAMES = {
    tuple(GESTURE_CLICK): "Click",
    tuple(GESTURE_CURSOR): "Cursor",
    tuple(GESTURE_SLIDE): "Slide",
    tuple(GESTURE_START_PRESENTATION): "Start",
    tuple(GESTURE_EXIT_PRESENTATION): "Exit",
}


class CameraError(RuntimeError):
    """The webcam could not be opened or stopped delivering frames."""


class GestureStabilizer:
    """Accept a gesture only after it has been held, so jitter cannot trigger it."""

    def __init__(self, hold_time: float = GESTURE_HOLD_TIME) -> None:
        self.hold_time = hold_time
        self.stable = None
        self.fired = False
        self._candidate = None
        self._since = 0.0

    def update(self, observed, now: float) -> bool:
        """Record this frame's gesture; return True if it is the stable one."""
        if observed != self._candidate:
            self._candidate = observed
            self._since = now
        if observed != self.stable and now - self._since >= self.hold_time:
            self.stable = observed
            self.fired = False
        return observed is not None and observed == self.stable


class GesturePresenter:
    """Control presentation actions using hand gestures detected above the head."""

    def __init__(self, camera_index: int = CAMERA_INDEX, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        # PyAutoGUI sleeps 0.1 s after every call by default, which stalls the video loop.
        pyautogui.PAUSE = 0
        self.capture = self.open_camera(camera_index)

        self.stabilizer = GestureStabilizer()
        self.status = ""
        self.last_action = ""
        self.last_action_time = 0.0
        self.preview_hwnd = 0
        self.target_hwnd = 0

        self.screen_width, self.screen_height = pyautogui.size()
        self.prev_cursor_x = 0
        self.prev_cursor_y = 0

        self.last_frame_time = 0.0
        self.next_click_time = 0.0
        self.next_slide_time = 0.0
        self.next_start_time = 0.0
        self.next_exit_time = 0.0

        self.load_models()

        self.window_x = self.screen_width - WINDOW_WIDTH - WINDOW_MARGIN_X
        self.window_y = self.screen_height - WINDOW_HEIGHT - WINDOW_MARGIN_Y
        self.first_show = True

    def load_models(self, static_image_mode: bool = False) -> None:
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_face = mp.solutions.face_detection

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=MAX_NUM_HANDS,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.face_detector = self.mp_face.FaceDetection(
            min_detection_confidence=FACE_DETECTION_CONFIDENCE
        )

    @staticmethod
    def open_camera(camera_index: int):
        """Open the webcam, preferring Media Foundation and falling back to DirectShow."""
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            capture = cv2.VideoCapture(camera_index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
                if capture.read()[0]:
                    return capture
            capture.release()
        raise CameraError(
            f"Unable to open camera {camera_index}. Close other apps that use it, check "
            "Settings > Privacy & security > Camera, or try --camera 1."
        )

    def read_frame(self):
        """Read a frame, tolerating short dropouts."""
        for _ in range(CAMERA_READ_RETRIES):
            ret, frame = self.capture.read()
            if ret:
                return frame
            time.sleep(0.03)
        raise CameraError("The camera stopped delivering frames.")

    @staticmethod
    def get_fingers_status(hand_landmarks, hand_label: str) -> list[int]:
        """Return five binary values representing raised fingers."""
        fingers: list[int] = []

        thumb_tip = hand_landmarks.landmark[4]
        thumb_ip = hand_landmarks.landmark[3]

        if hand_label == "Right":
            fingers.append(1 if thumb_tip.x < thumb_ip.x else 0)
        else:
            fingers.append(1 if thumb_tip.x > thumb_ip.x else 0)

        finger_tips = (8, 12, 16, 20)
        finger_pips = (6, 10, 14, 18)

        for tip, pip in zip(finger_tips, finger_pips):
            is_raised = hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y
            fingers.append(1 if is_raised else 0)

        return fingers

    def get_cursor_position(self, hand_landmarks) -> tuple[int, int]:
        """Map index-finger coordinates to the screen with EMA smoothing."""
        norm_x = hand_landmarks.landmark[8].x
        norm_y = hand_landmarks.landmark[8].y

        target_x = np.interp(
            norm_x,
            CURSOR_X_RANGE,
            (0, self.screen_width),
        )
        target_y = np.interp(
            norm_y,
            CURSOR_Y_RANGE,
            (0, self.screen_height),
        )

        smoothed_x = (
            self.prev_cursor_x * (1 - CURSOR_SMOOTHING_ALPHA)
            + target_x * CURSOR_SMOOTHING_ALPHA
        )
        smoothed_y = (
            self.prev_cursor_y * (1 - CURSOR_SMOOTHING_ALPHA)
            + target_y * CURSOR_SMOOTHING_ALPHA
        )

        self.prev_cursor_x = smoothed_x
        self.prev_cursor_y = smoothed_y

        # Stay off the screen corners, which are PyAutoGUI's emergency-stop zones.
        return (
            min(max(int(smoothed_x), 1), self.screen_width - 2),
            min(max(int(smoothed_y), 1), self.screen_height - 2),
        )

    @staticmethod
    def get_face_top(face_result, frame):
        """Return normalized Y coordinate of the detected head top, if available."""
        if not face_result.detections:
            return None

        detection = face_result.detections[0]
        bbox = detection.location_data.relative_bounding_box
        face_top = bbox.ymin

        frame_height, frame_width, _ = frame.shape
        line_y = int(face_top * frame_height)
        cv2.line(frame, (0, line_y), (frame_width, line_y), (0, 255, 0), 2)

        return face_top

    def track_target_window(self) -> None:
        """Remember the last active window that is not the camera preview."""
        hwnd = win32gui.GetForegroundWindow()
        if hwnd and hwnd != self.preview_hwnd:
            self.target_hwnd = hwnd

    def focus_target_window(self) -> bool:
        """Make sure key presses reach the presentation, not the camera preview."""
        self.track_target_window()
        if win32gui.GetForegroundWindow() != self.preview_hwnd:
            return True
        if not win32gui.IsWindow(self.target_hwnd):
            return False
        try:
            win32gui.SetForegroundWindow(self.target_hwnd)
        except win32gui.error:
            return False
        time.sleep(0.05)
        return win32gui.GetForegroundWindow() == self.target_hwnd

    def send_keys(self, action: str, *keys: str) -> None:
        if not self.dry_run:
            if not self.focus_target_window():
                self.report_action("Click your presentation first")
                return
            pyautogui.hotkey(*keys)
        self.report_action(action)

    def report_action(self, action: str) -> None:
        self.last_action = action
        self.last_action_time = time.time()
        print(action, flush=True)

    def start_keys(self) -> tuple[str, ...]:
        """PowerPoint starts with F5; other apps use the original Ctrl+Alt+P."""
        self.track_target_window()
        if (
            win32gui.IsWindow(self.target_hwnd)
            and win32gui.GetClassName(self.target_hwnd) == POWERPOINT_WINDOW_CLASS
        ):
            return ("f5",)
        return ("ctrl", "alt", "p")

    def process_gesture(
        self, fingers: list[int], hand_label: str, hand_landmarks, now: float | None = None
    ) -> None:
        """Map a recognized gesture to an operating-system command."""
        now = time.time() if now is None else now
        gesture = (tuple(fingers), hand_label) if tuple(fingers) in GESTURE_NAMES else None
        was_stable = self.stabilizer.stable == gesture
        if not self.stabilizer.update(gesture, now):
            return

        if fingers == GESTURE_CURSOR:
            if not was_stable:
                # Continue from the real cursor position instead of jumping.
                self.prev_cursor_x, self.prev_cursor_y = pyautogui.position()
            x, y = self.get_cursor_position(hand_landmarks)
            if not self.dry_run:
                pyautogui.moveTo(x, y, duration=CURSOR_MOVE_DURATION)
            return

        # Holding the slide gesture keeps paging, one slide per cooldown.
        if fingers == GESTURE_SLIDE:
            if now >= self.next_slide_time:
                self.next_slide_time = now + SLIDE_COOLDOWN
                if hand_label == "Right":
                    self.send_keys("Next slide", "right")
                else:
                    self.send_keys("Previous slide", "left")
            return

        # The remaining gestures fire once and must be released to fire again.
        if self.stabilizer.fired:
            return

        if fingers == GESTURE_CLICK and now >= self.next_click_time:
            self.stabilizer.fired = True
            self.next_click_time = now + CLICK_COOLDOWN
            if not self.dry_run:
                pyautogui.click()
            self.report_action("Click")

        elif fingers == GESTURE_START_PRESENTATION and now >= self.next_start_time:
            self.stabilizer.fired = True
            self.next_start_time = now + START_PRESENTATION_COOLDOWN
            self.send_keys("Start presentation", *self.start_keys())

        elif fingers == GESTURE_EXIT_PRESENTATION and now >= self.next_exit_time:
            self.stabilizer.fired = True
            self.next_exit_time = now + EXIT_COOLDOWN
            self.send_keys("Exit presentation", "esc")

    def draw_status(self, frame) -> None:
        """Show the detected gesture and the last action on the preview."""
        def put(text, y, color):
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        put(self.status, 22, (255, 255, 255))
        if time.time() - self.last_action_time < 1.5:
            put(self.last_action, frame.shape[0] - 12, (0, 255, 255))

    def configure_window(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
        cv2.moveWindow(WINDOW_NAME, self.window_x, self.window_y)

    def keep_window_on_top(self) -> None:
        hwnd = win32gui.FindWindow(None, WINDOW_NAME)
        if not hwnd:
            return
        self.preview_hwnd = hwnd

        style = win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE)
        win32gui.SetWindowLong(
            hwnd,
            win32con.GWL_STYLE,
            style & ~win32con.WS_OVERLAPPEDWINDOW,
        )
        win32gui.SetWindowPos(
            hwnd,
            win32con.HWND_TOPMOST,
            self.window_x,
            self.window_y,
            WINDOW_WIDTH,
            WINDOW_HEIGHT,
            win32con.SWP_SHOWWINDOW,
        )

    def run(self) -> None:
        self.track_target_window()
        self.configure_window()

        try:
            while True:
                now = time.time()
                if now - self.last_frame_time < FRAME_DELAY:
                    time.sleep(0.001)
                    continue
                self.last_frame_time = now

                frame = self.read_frame()
                self.track_target_window()
                is_blank = frame.std() < BLANK_FRAME_STD

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                face_result = self.face_detector.process(rgb)
                face_top = self.get_face_top(face_result, frame)

                hand_result = self.hands.process(rgb)
                gesture_seen = False
                if is_blank:
                    self.status = "Camera blocked: open lens cover"
                elif not hand_result.multi_hand_landmarks:
                    self.status = "Show your hand"
                if hand_result.multi_hand_landmarks:
                    for index, hand_landmarks in enumerate(hand_result.multi_hand_landmarks):
                        hand_label = (
                            hand_result.multi_handedness[index]
                            .classification[0]
                            .label
                        )

                        self.mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                        )

                        index_tip_y = hand_landmarks.landmark[8].y
                        index_above_head = (
                            face_top is not None and index_tip_y < face_top
                        )

                        fingers = self.get_fingers_status(hand_landmarks, hand_label)
                        name = GESTURE_NAMES.get(tuple(fingers), "No gesture")
                        self.status = f"{hand_label}: {name}"

                        if not index_above_head:
                            self.status += (
                                " (no face)" if face_top is None else " (raise hand)"
                            )
                            continue

                        gesture_seen = True
                        try:
                            self.process_gesture(fingers, hand_label, hand_landmarks)
                        except pyautogui.FailSafeException:
                            self.report_action("Paused: mouse is in a screen corner")

                if not gesture_seen:
                    self.stabilizer.update(None, now)

                self.draw_status(frame)
                cv2.imshow(WINDOW_NAME, frame)

                if self.first_show:
                    self.keep_window_on_top()
                    self.first_show = False

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

        finally:
            self.capture.release()
            self.hands.close()
            self.face_detector.close()
            cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Control presentations with hand gestures.")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="camera index")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="recognize gestures without moving the mouse or pressing keys",
    )
    args = parser.parse_args()

    try:
        GesturePresenter(args.camera, args.dry_run).run()
    except CameraError as error:
        print(f"Camera error: {error}", file=sys.stderr)
        if getattr(sys, "frozen", False):
            # The console closes with the packaged app, so show the error in a dialog.
            win32gui.MessageBox(0, str(error), WINDOW_NAME, win32con.MB_ICONERROR)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    if "streamlit" in sys.modules:
        # Started with "streamlit run": show the browser version instead.
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"))
    elif sys.platform != "win32":
        sys.exit("The desktop app needs Windows. Use: streamlit run streamlit_app.py")
    else:
        sys.exit(main())
