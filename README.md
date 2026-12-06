# TrueForm — Explainable AI Gym Exercise Corrector (PC)

TrueForm is a Windows PC desktop application powered by Python, OpenCV, MediaPipe Pose, NumPy, Scikit-learn, PySide6, SQLite, and offline voice coaching (`pyttsx3`), with an optional FastAPI backend and Firebase Firestore sync adapter.

## Unique Feature: Explainable Exercise Correction
1. **Detect the form issue**: Analyzes 33 MediaPipe body landmarks, smoothed joint angles, adaptive personal calibration thresholds, and Scikit-learn ML form-quality regression with feature attribution.
2. **Explain how to improve**: Renders a live **Ghost Pose Target Overlay** on the video canvas, highlights affected joints, captures automatic **Mistake Snapshots** at the worst frame of faulty reps, and speaks actionable coaching cues.
3. **Track improvement**: Records per-rep errors, **eccentric/concentric tempo & fatigue-drift**, and **cue-to-correction effectiveness** in SQLite—comparing blocks over time (e.g., *"Shallow Squat Depth occurred in 4 of the first 5 reps, then 2 of the next 5 — improving!"*) and exporting standalone **HTML Workout Report Cards**.

## Supported Exercises
- **Squat** (depth, forward torso lean, knee symmetry)
- **Push-Up** (elbow depth, hip sag, hip pike)
- **Lunge** (front knee depth, torso lean, knee compression)
- **Plank** (neutral spine alignment, hip sag/pike, elbow-shoulder stacking in 5s intervals)
- **Bicep Curl** (peak curl angle, full bottom extension, upper-arm swing)

## Easy Setup & Launch (Windows PC)
**Requirements:** Windows 10/11 and [Python 3.10–3.12](https://www.python.org/downloads/) (check *"Add Python to PATH"* when installing).

1. **First time:** Double-click **`setup_and_run.bat`** (creates `.venv`, installs dependencies, and starts TrueForm).
2. **Next times:** Double-click **`run.bat`** (or run `.\.venv\Scripts\python.exe main.py`).

### Input Modes in the Desktop App
- **Start Webcam**: Real-time analysis using your PC webcam.
- **Analyze Video File**: Load any `.mp4`, `.avi`, `.mov`, or `.mkv` workout clip.
- **Run Guided Demo (10 Reps)**: Built-in biomechanical simulator showing 4/5 early issues improving to 2/5 in the next 5 reps.

### Optional FastAPI Backend
```powershell
.\.venv\Scripts\python.exe run_api.py
```

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
