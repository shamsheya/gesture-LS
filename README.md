# Gesture Presenter

A real-time hand-gesture presentation control system built with Python, OpenCV, and MediaPipe. The application uses a webcam to recognize predefined hand gestures and maps them to mouse and keyboard actions for presentation control.

## Features

- Move the mouse cursor using a two-finger gesture.
- Perform a left click using a one-finger gesture.
- Move to the next slide with a right-hand three-finger gesture.
- Move to the previous slide with a left-hand three-finger gesture.
- Start presentation mode with a four-finger gesture.
- Exit presentation mode with the configured exit gesture.
- Accept gesture commands only when the hand is detected above the head.
- Smooth cursor movement using an exponential moving average (EMA).
- Display the camera preview as a compact always-on-top Windows window.
- Show the detected gesture and the last action on the preview.
- Ignore jitter: a gesture must be held for 0.15 seconds, and click, start and exit fire once per gesture.
- Send keys to the presentation even if the preview window was clicked last.

## System Architecture

```text
Webcam Input
     |
     v
OpenCV Frame Processing
     |
     +--> Face Detection --> Head-Top Reference
     |
     v
MediaPipe Hand Detection
     |
     v
Hand Landmarks
     |
     v
Finger-State Analysis
     |
     v
Gesture Recognition
     |
     v
Above-Head Validation
     |
     v
Command Mapping
     |
     v
Mouse / Keyboard Presentation Control
```

## Gesture Controls

| Gesture | Action |
|---|---|
| One finger | Left click |
| Two fingers | Move cursor |
| Three fingers - right hand | Next slide |
| Three fingers - left hand | Previous slide |
| Four fingers, thumb folded | Start presentation mode (`F5` in PowerPoint, `Ctrl+Alt+P` elsewhere) |
| Index and little finger | Exit presentation mode (`Esc`) |

Keep the thumb folded for every gesture. Gesture commands are executed only when the detected index fingertip is above the top boundary of the detected face.

## Technologies

- Python 3.11 (MediaPipe 0.10.20 does not support Python 3.13 or newer)
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI
- PyWin32

## Project Structure

```text
gesture-LS/
|-- src/
|   `-- gesture_presenter.py
|-- tests/
|   `-- test_gestures.py
|-- .gitignore
|-- packages.txt
|-- requirements.txt
|-- run.bat
|-- streamlit_app.py
`-- README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/shamsheya/gesture-LS.git
cd gesture-LS
```

### 2. Create a virtual environment

```bash
py -3.11 -m venv .venv
```

### 3. Activate the virtual environment on Windows

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the application with:

```powershell
.\run.bat
```

or, with the virtual environment active, `python src/gesture_presenter.py`.

| Option | Effect |
|---|---|
| `--dry-run` | Recognize gestures without moving the mouse or pressing keys |
| `--camera 1` | Use another camera |

To close the application, click the preview and press `Esc`, or press `Ctrl+C` in the terminal. After starting, click your presentation so it is the active window.

If the preview says "Camera blocked", open the lens cover or turn off the laptop's camera privacy mode.

Run the tests with `python tests/test_gestures.py`.

## Browser Version (Streamlit)

`streamlit_app.py` runs the same recognition on a photo from the visitor's browser camera, or on an uploaded photo or video. A cloud server cannot see a local webcam directly or control another computer, so the browser version only reports which action each gesture would trigger. Use the Windows app to control presentations.

```bash
streamlit run streamlit_app.py
```

On Streamlit Community Cloud, set the main file to `streamlit_app.py` and Python to 3.12. `packages.txt` lists the Linux libraries OpenCV needs.

## How It Works

Each webcam frame is processed using OpenCV. MediaPipe Face Detection provides a reference for the top of the user's head, while MediaPipe Hands provides hand landmarks and handedness information. Finger states are derived from landmark positions and matched against predefined gesture patterns.

Before a recognized gesture can trigger an action, the system checks whether the index fingertip is above the detected head boundary. Cursor coordinates are mapped from normalized landmark coordinates to the screen and smoothed using an exponential moving average.

## Platform

The current implementation is designed for Windows because it uses PyWin32 for window management and PyAutoGUI for operating-system input control.

## Author

Tidarut Doo-saard ([original project](https://github.com/nunanina/gesture-presenter))
