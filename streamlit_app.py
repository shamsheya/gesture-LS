"""Browser version: runs the desktop app's gesture recognition on photos and videos.

It reports the action each gesture would trigger; it cannot control a computer.
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import gesture_presenter as gp  # noqa: E402

MAX_VIDEO_SECONDS = 60
MAX_FRAME_WIDTH = 640
ANALYSIS_FPS = 15

ACTIONS = {
    "Click": "Click",
    "Cursor": "Move cursor",
    "Start": "Start presentation",
    "Exit": "Exit presentation",
}


class MediaRecognizer(gp.GesturePresenter):
    """The desktop recognizer with a media clock and a list of actions as output."""

    def __init__(self, static_image_mode: bool = False) -> None:
        self.dry_run = True
        self.stabilizer = gp.GestureStabilizer()
        self.next_click_time = self.next_slide_time = 0.0
        self.next_start_time = self.next_exit_time = 0.0
        self.now = 0.0
        self.events = []
        self.load_models(static_image_mode)

    def close(self) -> None:
        self.hands.close()
        self.face_detector.close()

    def start_keys(self) -> tuple[str, ...]:
        return ()

    def report_action(self, action: str) -> None:
        self.events.append((self.now, action))

    def recognize(self, frame):
        """Annotate a mirrored BGR frame; return (hand, fingers, landmarks, above_head)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_top = self.get_face_top(self.face_detector.process(rgb), frame)
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        landmarks = result.multi_hand_landmarks[0]
        label = result.multi_handedness[0].classification[0].label
        self.mp_draw.draw_landmarks(frame, landmarks, self.mp_hands.HAND_CONNECTIONS)
        above_head = None if face_top is None else landmarks.landmark[8].y < face_top
        return label, self.get_fingers_status(landmarks, label), landmarks, above_head

    def step(self, frame, now: float) -> None:
        """Process one video frame with the desktop app's hold and cooldown rules."""
        self.now = now
        seen = self.recognize(frame)
        if not seen or not seen[3]:
            self.stabilizer.update(None, now)
            return
        label, fingers, landmarks, _ = seen
        if fingers == gp.GESTURE_CURSOR:
            was_stable = self.stabilizer.stable
            gesture = (tuple(fingers), label)
            if self.stabilizer.update(gesture, now) and was_stable != gesture:
                self.report_action("Move cursor")
            return
        self.process_gesture(fingers, label, landmarks, now)


def prepare(frame, mirrored: bool):
    """Shrink large frames and convert to the selfie view the recognizer expects."""
    height, width = frame.shape[:2]
    if width > MAX_FRAME_WIDTH:
        frame = cv2.resize(frame, (MAX_FRAME_WIDTH, round(height * MAX_FRAME_WIDTH / width)))
    return frame if mirrored else cv2.flip(frame, 1)


def analyze_photo(data: bytes, mirrored: bool):
    """Return (annotated frame, message, whether an action would trigger)."""
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("This image could not be read.")
    frame = prepare(frame, mirrored)
    recognizer = MediaRecognizer(static_image_mode=True)
    try:
        seen = recognizer.recognize(frame)
    finally:
        recognizer.close()

    if not seen:
        return frame, "No hand found.", False
    label, fingers, _, above_head = seen
    name = gp.GESTURE_NAMES.get(tuple(fingers))
    if name is None:
        return frame, f"{label} hand found, but it is not one of the gestures.", False
    if name == "Slide":
        action = "Next slide" if label == "Right" else "Previous slide"
    else:
        action = ACTIONS[name]
    if above_head is None:
        return frame, f"{action}: ignored, because no face was found.", False
    if not above_head:
        return frame, f"{action}: ignored, because the hand is not above the head.", False
    return frame, f"{action} ({label.lower()} hand)", True


def analyze_video(path: str, mirrored: bool, on_progress=lambda fraction: None):
    """Return a list of (seconds, action, annotated frame)."""
    capture = cv2.VideoCapture(path)
    recognizer = MediaRecognizer()
    results = []
    try:
        if not capture.isOpened():
            raise ValueError("This video could not be read.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30.0
        step = max(1, round(fps / ANALYSIS_FPS))
        total = min(capture.get(cv2.CAP_PROP_FRAME_COUNT), fps * MAX_VIDEO_SECONDS)
        index = 0
        while index < fps * MAX_VIDEO_SECONDS and capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                frame = prepare(frame, mirrored)
                before = len(recognizer.events)
                recognizer.step(frame, index / fps)
                results += [(*event, frame) for event in recognizer.events[before:]]
                if total > 0:
                    on_progress(min(index / total, 1.0))
            index += 1
        if index == 0:
            raise ValueError("This video has no readable frames.")
    finally:
        capture.release()
        recognizer.close()
    return results


def show_photo(data: bytes, mirrored: bool) -> None:
    try:
        frame, message, triggered = analyze_photo(data, mirrored)
    except ValueError as error:
        st.error(str(error))
        return
    (st.success if triggered else st.info)(message)
    st.image(frame, channels="BGR")


def show_video(upload, mirrored: bool) -> None:
    progress = st.progress(0.0, "Analyzing video")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"video{Path(upload.name).suffix}"
        path.write_bytes(upload.getvalue())
        try:
            results = analyze_video(str(path), mirrored, progress.progress)
        except ValueError as error:
            st.error(str(error))
            return
        finally:
            progress.empty()
    if not results:
        st.info("No gesture was held above the head long enough to trigger an action.")
    for seconds, action, frame in results:
        st.success(f"{seconds:.1f} s: {action}")
        st.image(frame, channels="BGR", width=320)


def main() -> None:
    st.set_page_config(page_title="Gesture Presenter", page_icon="✋")
    st.title("Gesture Presenter")
    st.write(
        "Hold a hand gesture above your head and see which presentation action it triggers. "
        "This page only recognizes gestures. To control real slides, use the "
        "[Windows app](https://github.com/shamsheya/gesture-LS/releases)."
    )
    st.markdown(
        "| Fingers up, thumb folded | Action |\n|---|---|\n"
        "| Index | Click |\n| Index and middle | Move cursor |\n"
        "| Three, right / left hand | Next / previous slide |\n"
        "| Four | Start presentation |\n| Index and little | Exit presentation |"
    )

    camera, photo, video = st.tabs(["Camera", "Upload photo", "Upload video"])
    with camera:
        mirrored = st.checkbox("Mirrored (front camera)", value=True, key="camera_mirrored")
        shot = st.camera_input("Take a photo with your hand above your head")
        if shot:
            show_photo(shot.getvalue(), mirrored)
    with photo:
        mirrored = st.checkbox("Photo is mirrored", key="photo_mirrored")
        upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
        if upload:
            show_photo(upload.getvalue(), mirrored)
    with video:
        mirrored = st.checkbox("Video is mirrored", key="video_mirrored")
        upload = st.file_uploader(
            f"Video (first {MAX_VIDEO_SECONDS} seconds are used)", type=["mp4", "mov", "avi"]
        )
        if upload and st.button("Analyze video"):
            show_video(upload, mirrored)


if __name__ in ("__main__", "<run_path>"):
    main()
