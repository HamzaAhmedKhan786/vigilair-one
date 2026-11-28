# Start here

After cloning, run `git lfs pull` from the repository root to download the model weights. Then run these commands in a Command Prompt to install the dependencies and configure the model paths.

```cmd
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
cd dashboard
npm ci
npm run build
cd ..
```

Open this whole folder in VS Code. From its Command Prompt terminal:

```cmd
.venv\Scripts\python.exe live_demo.py
```

Open http://127.0.0.1:5173. Refresh an already-open dashboard after code updates.

## Live audio and camera

1. On **Overview**, find **Live audio and visual detection**.
2. Select **LIF SNN · 250 ms** or **Trigger SNN · 250 ms**, and a visual model.
3. Click **Start listening** and allow the microphone.
4. Keep the room drone-free for three seconds, then click **Calibrate from last 3 s (no drone)**. This arms the background veto; it does not retrain model weights.
5. A sustained new audio cue opens the camera. It keeps searching until a drone candidate is confirmed, then tracks within its first observed hex cell. Three confirmed observations outside that zone switch the camera off. Continuing audio cannot immediately reopen it.

Both live SNNs collect 250 ms and update approximately every 100 ms. Model compute, collection and local request times are shown separately. Older 2–5-second models are available for recorded clips and evaluation.

Periodic visual checks are off by default and can be enabled independently. Temporary visual loss keeps the camera on for reacquisition. **Stop listening** always releases both devices. A false audio wake can keep the camera searching until manually stopped.

Zones are image hex cells. Geographic coordinates and automatic activation of a second physical camera require calibration and camera coverage configuration.

## Upload audio and video

Click **Upload audio + video** on Overview, or open **Video replay**. Select a matching MP4 and 16-bit PCM WAV with the same start time and duration. Use constant-frame-rate footage up to 30 seconds and 1080p.

The default mode is **Audio → search → track → zone exit**, using the 250 ms LIF and RF-DETR. Click **Analyze recording**, then play the video to see detection boxes, target labels, camera stages and the hex movement path. Analysis completes before playback. The file workflow does not use your physical webcam.

**Download tracked MP4 (silent)** renders annotations into a playable video without an audio track. **Compare all visual models** runs each visual pipeline with its own target/zone state. Use **Continuous visual benchmark** to check every frame regardless of audio.

Try `media/replay-demo.mp4` and `media/replay-demo.wav` with a short-window model. The longer repeated demonstration in `media/snn-rfdetr-demo/` is useful for the original five-second LIF.

## Compare the models

**Model evaluation** lists listening models first, then visual models. It includes fitting accuracy, tuning accuracy, validation accuracy, confusion counts, precision, recall, F1, error rates, AUC, timing, window size and model size. Switch the detailed metric split or download CSV/JSON.

Visual image-presence accuracy and localization AP are separate metrics. The official test clips/images have no labels, so test accuracy is unavailable. The linked original SNN selected its epoch and threshold on validation, so those validation results are marked optimistic. No model is established as perfect or validated for your actual room.

Read [Models and dashboard](docs/MODELS_AND_DASHBOARD.md) for the evaluation protocol, training commands and limitations. Thermal UI features have been removed.

## Folder map

| Folder | Contents |
| --- | --- |
| `audio_detector/` | Audio inference adapters, training scripts, and trained checkpoints in `out/` |
| `backend/` | FastAPI endpoints, visual inference, recording analysis, camera lifecycle and video export |
| `dashboard/` | React frontend, browser tests and built app |
| `models/trigger-snn-v1/` | Exact user-linked package and checksum-verified original checkpoint |
| `models/visual-replay/` | RF-DETR, YOLO26n and YOLOv8n detector checkpoints |
| `media/` | Sample audio, videos and paired demonstrations |
| `artifacts/model-audit/` | Per-split model evaluation details and predictions |
| `artifacts/model-audit.json` | Complete measured comparison after audit completion |
| `artifacts/visual-training/` | Visual training data and reproduction scripts |
| `data/` and `testsampledata/` | Site configuration and development fixtures |
| `docs/` | Architecture, usage and model protocol notes |
| `scripts/` and `tests/` | Evaluation utilities and backend tests |

## Standalone audio prediction

```cmd
.venv\Scripts\python.exe -m audio_detector.predict_suite --model lif250 --wav media\sample.wav
.venv\Scripts\python.exe -m audio_detector.predict_suite --model trigger250 --wav media\sample.wav
.venv\Scripts\python.exe -m audio_detector.predict_suite --model trigger-v1 --wav media\sample.wav
```

The last command uses the original linked checkpoint and requires a complete five-second window. The first two use separately trained 250 ms models.


The live and uploaded-recording selectors now keep three listeners: LIF 250 ms, Trigger SNN 250 ms and EfficientAT 500 ms. Visual choices remain RF-DETR Nano, YOLO26n and YOLOv8n. The optional RF-DETR small-drone crop setting is slower; compare its measured results before using it. Full archived candidate metrics remain downloadable from Model evaluation. Research and experiment results are in docs/drone-model-improvement-report.html and artifacts/improvement/.
