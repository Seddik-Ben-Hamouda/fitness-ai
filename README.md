<div align="center">

<h1>🏋️ Fitness AI</h1>

<h3>Camera in. Reps counted. Progress saved.</h3>

An interactive fitness prototype that counts **squats** and **push-ups** with
camera-based pose estimation.

<img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python" alt="Python 3.10">
<img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI">
<img src="https://img.shields.io/badge/YOLO-Pose%20Estimation-6B46C1" alt="YOLO pose estimation">
<img src="https://img.shields.io/badge/Supabase-Progress-3ECF8E" alt="Supabase">
<img src="https://img.shields.io/badge/MQTT-Optional-FF9A5C" alt="Optional MQTT">

</div>

> **Learning prototype, not a personal trainer.** It gives simple movement
> feedback; it cannot guarantee safe exercise or perfect form.

## The idea

The app looks at body **keypoints**, measures how joints move, then counts a rep
only after the movement reaches its required positions.

| Exercise | What the counter follows | A rep counts when… |
|---|---|---|
| Squat | Hip, knee, and ankle | You lower to the squat threshold and stand back up |
| Push-up | Shoulder, elbow, and wrist | You lower to the push-up threshold and return to the top |

A side-on camera view with the needed joints visible usually works best.

## How the system fits together

```mermaid
flowchart LR
    USER([You]) --> WEB["Browser UI<br/>HTML · CSS · JavaScript<br/>Webcam"]

    subgraph LOCAL["LOCAL PYTHON BACKEND"]
        API["FastAPI<br/>Web · Auth · WebSocket"]
        POSE["YOLO Pose + OpenCV<br/>Find body keypoints"]
        COUNT["Exercise counters<br/>Angles + movement stages"]
        PUB["MQTT publisher<br/>Optional"]

        API -->|"Frame for analysis"| POSE
        POSE -->|"Keypoints"| COUNT
        COUNT -->|"Count + annotated result"| API
        COUNT -.->|"New rep"| PUB
    end

    WEB -->|"JPEG camera frames<br/>WebSocket"| API
    API -->|"Processed frame · count · prompt"| WEB
    API -->|"REST API · account / session / XP"| DB[("Supabase")]
    PUB -->|"MQTT over TLS"| BROKER[("EMQX broker")]
```

The browser and Python backend run locally. Supabase stores account and XP
data; MQTT sends small repetition updates. **Camera frames are not sent to
Supabase or the MQTT broker.**

## What happens during a workout

1. Sign in, choose **Squat** or **Push-up**, and allow browser camera access.
2. The browser sends JPEG frames (up to 640 pixels wide) to the backend over a
   WebSocket.
3. YOLO estimates body keypoints. The backend checks joint visibility and
   smooths recent angle measurements.
4. The exercise counter follows the movement stages, updates the rep count,
   and returns an annotated frame and a short prompt to the browser.
5. Finish the workout to save **1 XP per counted rep** and refresh the
   leaderboard.

### How a rep is measured

- **Squat:** knee angle reaches **110° or less**, then returns to **155° or
  more**.
- **Push-up:** elbow angle reaches **100° or less**, then returns to **155° or
  more**.

These are movement thresholds for this prototype—not a general assessment of
exercise form.

## The main pieces

| Part | What it does |
|---|---|
| **Browser frontend** | Requests camera access, sends frames, and displays the live result, workout controls, XP, and leaderboard. |
| **FastAPI backend** | Serves the web app, handles account/session APIs and the live workout WebSocket, and coordinates inference and data services. |
| **YOLO pose model** | Uses `yolo26m-pose.pt` to estimate body keypoints. The model finds the pose; the counter rules decide whether a rep is complete. |
| **Squat / push-up counters** | Calculate knee or elbow angles, smooth measurements, show prompts, and count completed movement cycles. |
| **Supabase** | Stores account and session records and each account’s total XP. The schema does not store camera video or detailed workout rows. |
| **MQTT / EMQX** | Optionally publishes the current rep count for external subscribers. The app publishes; it does not include an MQTT subscriber. |

## MQTT updates

The web app’s MQTT option is **on by default** and can be turned off before a
workout. Standalone counters publish only when started with `--mqtt`.

| Exercise | Topic |
|---|---|
| Squat | `fitness/squat/reps` |
| Push-up | `fitness/push-up/reps` |

Example message:

```json
{
  "exercise": "squat",
  "repetitions": 8,
  "timestamp": "2026-12-11T18:00:00+00:00"
}
```

Messages use TLS on port `8883` with QoS 1. Keep broker credentials, the
Supabase service-role key, and other secrets in the project-root `.env` file.
Never put private keys in browser code or commit them.

## Run the web app

With the project environment, model, Supabase schema, and `.env` already
configured, run this from the repository folder:

```powershell
python -m backend.app
```

Open `http://127.0.0.1:8000`, sign in, allow camera access, and start a workout.
Keep the terminal open while using the app. If MQTT is not configured, switch
off its option before starting a workout.

<details>
<summary><strong>Fresh Windows setup</strong></summary>

Use Python 3.10, install the project packages, and make sure
`yolo26m-pose.pt` is in the project root:

```powershell
py -3.10 -m venv venv-pose
venv-pose\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-pose.txt
```

For website accounts and XP, create a Supabase project, run
`backend/supabase_schema.sql` in its SQL Editor, and add `SUPABASE_URL` and
`SUPABASE_SERVICE_ROLE_KEY` to `.env`. Keep any existing MQTT settings there,
too. CUDA is optional; the backend selects it automatically when available.

</details>

## Run a counter without the website

The command-line counters can use a webcam or a saved video. They show the
annotated result in an OpenCV window; press **Q** or **Esc** to close it.

```powershell
python scripts\squat_counter.py --source camera
python scripts\pushup_counter.py --source camera
python scripts\squat_counter.py --source "C:\Videos\my-squats.mp4"
```

These scripts run independently of the web app, FastAPI, and Supabase.

## Project map

```text
backend/
  app.py                         FastAPI app, auth, workouts, XP, leaderboard
  supabase_schema.sql            Account and session tables
web/
  index.html · styles.css · app.js
scripts/
  squat_counter.py               Squat pose-angle counter
  pushup_counter.py              Push-up pose-angle counter
  mqtt_publisher.py              Secure MQTT repetition publisher
  extract_video_poses.py         Prepare pose sequences for the experiment
  train_exercise_classifier.py   Separate squat-vs-push-up experiment
  test_exercise_classifier.py    Test that experimental classifier
dataset/                          Exercise video examples
docs/                             Project report (PDF) and architecture diagram
yolo26m-pose.pt                   YOLO pose weights used by the app
```

The exercise-classifier scripts are a **separate experiment**. They predict
whether a video shows a squat or push-up; they do not power the live rep
counters.
