"""Gesture logic tests. No webcam is used and no real input is sent."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gesture_presenter as gp  # noqa: E402


def make_hand(fingers, label, x=0.7, y=0.3):
    """Build landmarks for a [thumb, index, middle, ring, pinky] pattern."""
    points = [SimpleNamespace(x=x, y=y + 0.2) for _ in range(21)]
    outward = -0.05 if label == "Right" else 0.05
    points[4].x = points[3].x + (outward if fingers[0] else -outward)
    for up, tip in zip(fingers[1:], (8, 12, 16, 20)):
        points[tip].y = y
        points[tip - 2].y = y + (0.1 if up else -0.1)
    return SimpleNamespace(landmark=points)


@unittest.skipUnless(sys.platform == "win32", "desktop control is Windows-only")
class GestureTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.calls = []
        for name in ("moveTo", "click", "hotkey"):
            self.patch(gp.pyautogui, name, self.recorder(name))
        self.patch(gp.pyautogui, "position", lambda: (500, 400))
        self.patch(gp.pyautogui, "size", lambda: (1366, 768))
        self.patch(gp.time, "time", lambda: self.now)
        capture = mock.Mock(read=lambda: (True, None))
        self.patch(gp.GesturePresenter, "open_camera", staticmethod(lambda i: capture))
        self.app = gp.GesturePresenter()
        self.addCleanup(self.app.hands.close)
        self.addCleanup(self.app.face_detector.close)
        self.app.focus_target_window = lambda: True
        self.app.start_keys = lambda: ("ctrl", "alt", "p")

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def recorder(self, name):
        return lambda *args, **kwargs: self.calls.append((name, *args))

    def hold(self, fingers, label="Right", seconds=0.5, **position):
        for _ in range(round(seconds * 30)):
            if fingers is None:
                self.app.stabilizer.update(None, self.now)
            else:
                hand = make_hand(fingers, label, **position)
                seen = self.app.get_fingers_status(hand, label)
                self.assertEqual(seen, fingers)
                self.app.process_gesture(seen, label, hand)
            self.now += 1 / 30

    def test_each_gesture_maps_to_its_action(self):
        cases = [
            (gp.GESTURE_CLICK, "Right", ("click",)),
            (gp.GESTURE_SLIDE, "Right", ("hotkey", "right")),
            (gp.GESTURE_SLIDE, "Left", ("hotkey", "left")),
            (gp.GESTURE_START_PRESENTATION, "Left", ("hotkey", "ctrl", "alt", "p")),
            (gp.GESTURE_EXIT_PRESENTATION, "Right", ("hotkey", "esc")),
        ]
        for fingers, label, expected in cases:
            with self.subTest(expected=expected):
                self.calls.clear()
                self.hold(fingers, label)
                self.assertEqual(self.calls, [expected])
                self.hold(None, seconds=3)

    def test_passing_through_one_finger_does_not_click(self):
        self.hold(gp.GESTURE_CLICK, seconds=0.1)
        self.hold(gp.GESTURE_CURSOR, seconds=0.1)
        self.hold(gp.GESTURE_SLIDE)
        self.assertEqual(self.calls, [("hotkey", "right")])

    def test_flicker_does_not_repeat_a_held_click(self):
        for _ in range(5):
            self.hold(gp.GESTURE_CLICK, seconds=0.5)
            self.hold(None, seconds=0.07)
        self.assertEqual(self.calls, [("click",)])

    def test_held_slide_repeats_once_per_cooldown(self):
        self.hold(gp.GESTURE_SLIDE, seconds=2.9)
        self.assertEqual(self.calls, [("hotkey", "right")] * 3)

    def test_unknown_patterns_do_nothing(self):
        self.hold([1, 1, 1, 1, 1])
        self.hold([0, 0, 0, 0, 0])
        self.assertEqual(self.calls, [])

    def test_cursor_starts_at_mouse_and_never_reaches_a_corner(self):
        self.hold(gp.GESTURE_CURSOR, seconds=4, x=0.1, y=0.0)
        moves = [(x, y) for name, x, y in self.calls]
        self.assertGreater(moves[0][0], 300)
        self.assertEqual(moves[-1], (1, 1))
        self.hold(gp.GESTURE_CURSOR, seconds=4, x=0.99, y=0.9)
        self.assertEqual(self.calls[-1], ("moveTo", 1364, 766))

    def test_dry_run_sends_nothing(self):
        self.app.dry_run = True
        for fingers in gp.GESTURE_NAMES:
            self.hold(list(fingers))
            self.hold(None, seconds=3)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.app.last_action, "Exit presentation")

    def test_keys_go_back_to_the_presentation_when_preview_has_focus(self):
        del self.app.focus_target_window  # use the real method
        preview, slides = 11, 22
        active = [preview]
        self.app.preview_hwnd, self.app.target_hwnd = preview, slides
        self.patch(gp.win32gui, "GetForegroundWindow", lambda: active[0])
        self.patch(gp.win32gui, "IsWindow", lambda hwnd: hwnd == slides)
        self.patch(gp.win32gui, "SetForegroundWindow", lambda h: active.__setitem__(0, h))
        self.app.send_keys("Exit presentation", "esc")
        self.assertEqual((active[0], self.calls), (slides, [("hotkey", "esc")]))

        # With no presentation to return to, nothing is sent.
        self.calls.clear()
        active[0], self.app.target_hwnd = preview, 0
        self.app.send_keys("Exit presentation", "esc")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
