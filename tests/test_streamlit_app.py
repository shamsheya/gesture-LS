"""Browser version tests. Set GESTURE_TEST_IMAGE to a photo of an index finger
raised above the head to test recognition as well."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit_app as app  # noqa: E402

TEST_IMAGE = os.environ.get("GESTURE_TEST_IMAGE")


def write_video(path, frames, fps=15):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


class StreamlitAppTests(unittest.TestCase):
    def test_page_starts_from_either_entry_file(self):
        for entry in ("streamlit_app.py", "src/gesture_presenter.py"):
            with self.subTest(entry=entry):
                page = AppTest.from_file(str(ROOT / entry), default_timeout=60).run()
                self.assertFalse(page.exception)
                self.assertEqual(page.title[0].value, "Gesture Presenter")
                self.assertEqual(len(page.tabs), 3)

    def test_photo_without_hand(self):
        data = cv2.imencode(".png", np.full((240, 320, 3), 200, np.uint8))[1].tobytes()
        self.assertEqual(app.analyze_photo(data, False)[1:], ("No hand found.", False))

    def test_unreadable_files(self):
        with self.assertRaises(ValueError):
            app.analyze_photo(b"not an image", False)
        with self.assertRaises(ValueError):
            app.analyze_video("missing.mp4", False)

    @unittest.skipUnless(TEST_IMAGE, "GESTURE_TEST_IMAGE is not set")
    def test_real_hand_in_photo_and_video(self):
        data = Path(TEST_IMAGE).read_bytes()
        _, message, triggered = app.analyze_photo(data, False)
        self.assertTrue(triggered, message)
        self.assertTrue(message.startswith("Click"), message)

        frame = cv2.resize(cv2.imread(TEST_IMAGE), (480, 480))
        blank = np.full_like(frame, 200)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "clip.mp4")
            write_video(path, [frame] * 20 + [blank] * 15 + [frame] * 20)
            actions = [action for _, action, _ in app.analyze_video(path, False)]
        self.assertEqual(actions, ["Click", "Click"])


if __name__ == "__main__":
    unittest.main()
