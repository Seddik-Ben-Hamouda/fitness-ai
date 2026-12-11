# Fitness AI

**Turn a camera feed into live squat and push-up rep counts.**

Fitness AI is a local web workout prototype. Its browser app sends camera
frames to a FastAPI backend, where YOLO pose estimation and movement rules count
repetitions. Supabase stores accounts and XP; MQTT can publish rep updates.

> **This is a learning prototype, not a personal trainer.** It does not certify
> exercise safety or guarantee correct form.

## Run the backend

From the project folder, with the project environment and configuration ready:

```powershell
python -m backend.app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and allow camera access.

## Explore the project

Open [docs/index.html](docs/index.html) in a browser (or preview it with VS Code
Live Server) to explore the interactive guide. GitHub displays the HTML source
rather than running its CSS and JavaScript. The guide explains the idea,
architecture, camera-to-repetition workflow, YOLO pose estimation, MQTT
publishing, Supabase, and the command-line counters.

For a fresh setup, the guide also covers the Python environment, model weights,
Supabase schema and configuration, and standalone webcam/video commands.
