# VIGILAIR ONE

Low-cost aerial awareness and operator decision support for critical-infrastructure sites.

**Overview** opens by default with the fictional MapLibre honeycomb, synthetic replay, incident queue, camera replay, local evidence preview and operator review. **Research Lab** offers virtual sensors, media uploads, annotations, WAV analysis, model-package readiness and mathematical validation. Both use shared application state and the same FastAPI services. Optional local camera and microphone toggles support hardware-free input checks; drone classification remains unavailable without validated model weights. See [Research demonstration](docs/RESEARCH_DEMO.md) for provenance, setup, endpoints and limits.

Dashboard captures: [Overview 1440×900 dark 2D](docs/screenshots/overview-1440.png), [Overview 1920×1080 light 3D](docs/screenshots/overview-1920-light.png), [Research Lab dark 2D](docs/screenshots/research-1440.png), and [Research Lab light 3D](docs/screenshots/research-1920-light.png). Capture the running API and Vite app again with `node scripts/capture_research.mjs` from `frontend/`.

## Run the demo

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Backend on Windows, in a second terminal at the project root:

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Or use `scripts/run_demo.ps1`.

The startup script binds to loopback. Pass `-InstallDependencies` for first-time setup if the active Python environment is missing dependencies.

### Offline detector replay and evaluation

From the repository root, put approved footage and trusted weights in an ignored local directory such as `artifacts/`. Use the checkpoint digest from a trusted release or internal model registry. A matching checksum cannot establish that an unknown PyTorch checkpoint is safe.

```powershell
python -m scripts.replay_tools yolo artifacts/clip.mp4 artifacts/model.pt artifacts/predictions.json --weights-sha256 TRUSTED_SHA256 --require-class drone --require-class bird
python -m scripts.replay_tools validate artifacts/predictions.json --video artifacts/clip.mp4
python -m scripts.replay_tools evaluate artifacts/predictions.json artifacts/annotations.json
```

The runner uses frame indexes divided by FPS, so use constant frame rate footage. The evaluator expects version 1 bundles with the same video digest, dimensions, FPS and frame indexes. Reference annotations use `source: manual` and pixel boxes with `label` and `xyxy`; include an empty boxes array for labeled frames without objects. Results use one-to-one class-aware matching at IoU 0.5. Reported prediction latency excludes video decoding and includes the initial inference call.

Experimental SNN outputs can use the same evaluator with `source: snn`, `weights_sha256`, and `input_kind` set to `recorded_events` or `simulated_events`. An SNN runtime and event data are needed to generate predictions.

### Hybrid YOLO and SNN activity replay

Open **Model evaluation** to run the bundled hybrid experiment, or run `python -m backend.replay.hybrid` from the repository root. The spiking branch runs a CPU leaky integrate-and-fire simulation on paired temporal windows. The console reports synthetic vision labels, simulated event counts, actual simulated spikes, and measured CPU compute time for the spiking step.

Use `python -m backend.replay.hybrid path/to/paired-windows.json` with data shaped like `data/samples/hybrid_replay.json`. Pair event windows and vision detections from the same time interval and image region before exporting them. Supply the YOLO class and confidence for that region and ordered relative event timestamps in milliseconds. Mark the input provenance explicitly. The evaluator accepts recorded event windows and YOLO prediction values, but does not ingest raw event-camera files or automatically align camera streams. Optional activity labels allow an activity agreement score. This experiment does not measure drone classification accuracy, sensor power, or end-to-end latency.

### Challenge 05 model integration

The local Challenge 05 adapter audits the organizer's train, validation and held-out test manifests and accepts a trusted acoustic `.onnx` model or the starter kit's plain `.pt` state dict. It provides CLI batch submissions and bounded PNG inference endpoints. RF-DETR Nano is available as an optional **full ONNX** still-frame adapter with an explicit class map; the existing YOLO `.pt` replay remains available. See [Challenge 05 integration](docs/CHALLENGE05_INTEGRATION.md) for setup, model transfer, commands and input contracts. The demo-trained checkpoints are distributed through Git LFS. See [Start here](START_HERE.md) for setup.

Open **Video replay** in the console and select the original video and the version 1 replay JSON. Files are opened locally in the browser. The video must match the digest and metadata in the bundle. Boxes can include `track_id`, `camera_id`, and `observation_timestamp` to link to an existing observation in the selected site. Select a linked frame as evidence to include its reference in the incident JSON export. Raw video and the browser's evidence selection are not stored by the API.

### Analyze a recorded MP4 and WAV

Open **Video replay**, select a constant-frame-rate MP4 up to 30 seconds and 1080p, select its synchronized 16-bit PCM WAV if available, and click **Analyze recording**. The separate WAV supplies the audio input. Use the same start time for both files. The analysis works through a local FastAPI request and plays back the completed results alongside the video.

An LIF score becomes available at the end of each audio window. Audio and video motion can both request a visual check. **Analysis timeline** shows the current audio decision, what requested the check, and whether the detector checked that frame. The playback view shows visual boxes and the selected tracker's IDs. Tracks are scoped to the recording and the continuous check interval. Their boxes use image pixels.

The default visual pipeline is **RF-DETR Nano + IoU**. Choose **SNN only** under **Activation** to check video after an audio trigger. **SNN + motion fallback** also allows video motion to request a check. The first SNN result arrives after five seconds of audio. A five-second clip ends when that first score becomes available, so use a longer recording to see subsequent audio-triggered visual checks.

The backend reads `audio_detector/out/drone_lif.pt` by default. For the visual models, follow the setup in [YOLO + ByteTrack](models/visual-replay/yolo-bytetrack/README.md) and [RF-DETR Nano + IoU](models/visual-replay/rfdetr-iou/README.md). Restart the backend after changing `.env`. The timeline marks visual checks unavailable until a compatible checkpoint is configured. The file-only replay saves no observations to the incident store.

Select **Compare both** in **Video replay** to run the two pipelines on the same frames using the same audio and motion cues. Use **Overlay** to switch which pipeline's boxes and IDs are displayed at the current playback time. Mean check time includes preprocessing, model execution and tracking after the first check. To measure detection accuracy, attach a matching version 1 **manual** replay JSON with drone boxes and reviewed negative frames with empty `boxes` lists. The table reports precision, recall and F1 at box IoU 0.5 on those annotated frames. Gated skips count as misses when a reference drone box is present. Track ID counts describe the output and have no ground-truth identity comparison. Use held-out clips to compare the two pipelines.

Operator decisions are stored in local SQLite at `DECISION_DB_PATH`. Reloading the same synthetic incident retrieves its history after restart. Track observations are still stored in memory.

To score the forecast against a held-out observation in the same site and track, run `python -m scripts.evaluate_forecast data/scenario.json --horizon 10 --tolerance 1`. Review the sample count and input provenance before interpreting error. Sparse replay tracks may yield no comparable samples.

Run the browser workflow test from `frontend/` using `npm run test:browser`. Set `PLAYWRIGHT_CHANNEL=msedge` in the environment to use installed Edge, or install Playwright Chromium with `npx playwright install chromium`.

Run the complete local verification suite with:

```powershell
.\scripts\verify_project.ps1
```

## Replay the dummy scenario

```powershell
curl -X POST http://localhost:8000/api/replay/reset
curl http://localhost:8000/api/tracks
curl http://localhost:8000/api/incidents/VIG-042
curl http://localhost:8000/api/tracks/VIG-042/analytics
curl http://localhost:8000/api/tracks/VIG-042/resource-allocation
curl http://localhost:8000/api/sites
curl http://localhost:8000/api/global-tracks
curl -X POST http://localhost:8000/api/calibration/pixel-to-site -H "Content-Type: application/json" -d '{"camera_id":"CAM-01","x":100,"y":900}'
```

The console refreshes observations and regional history every five seconds. The site map draws observed positions and a dashed forecast for the newest metric observation when there are at least two observations at that site. The forecast projects the current speed and heading up to 30 seconds. For nonsynthetic observations, it is hidden when the newest position is more than 15 seconds old. Regional history displays reported associations, including candidates and rejections, without drawing an observed path through coverage gaps.

The scenario contains a likely drone crossing cameras and a bird false alarm. The risk score is deliberately transparent and independent of any language model.

## Site weather and local clock

The console displays the selected site's local date and time and regional weather estimates from [Open-Meteo](https://open-meteo.com/). Set a site's latitude, longitude, and IANA timezone in `data/sites.json`. This sends the selected site's coordinates to Open-Meteo. The non-commercial hosted API requires no key. Set `WEATHER_ENABLED=false` in the backend `.env` to disable external requests and keep the clock visible.

The API caches each site for 15 minutes and clearly labels stale data during provider outages. Provider validity time and retrieval time are displayed separately. Weather estimates are contextual and separate from on-site sensor measurements, incident timestamps, and the risk engine.

## Repository map

```text
vigilair-one/
├── frontend/            React operator console (Vite): Overview, live detection, video replay, model evaluation
│   ├── src/             components, styles, theme, unit tests (*.test.mjs)
│   ├── public/          static assets and the synthetic demo frame
│   ├── tests/           Playwright browser tests
│   └── scripts/         dashboard screenshot capture
├── backend/             FastAPI service (Python); run from the repository root
│   ├── main.py          HTTP API entry point (uvicorn backend.main:app)
│   ├── core/            settings, typed schemas, security helpers
│   ├── sensors/         audio features, video, detector, hardware adapters, weather, sensor fusion, camera gate, small-object refinement
│   ├── tracking/        track store, Kalman filter, association, geometry, geospatial, calibration, multi-site
│   ├── decision/        risk engine, optional XGBoost risk, decision packet and store, resource allocation, operator brief
│   ├── replay/          scenario loader, hybrid YOLO + SNN replay, recorded MP4/WAV replay and tracked-video export
│   ├── model_integration/  Challenge 05 acoustic and RF-DETR adapters, model lab API
│   ├── research/        Research Lab API, media store, hex grid, package registry
│   ├── tests/           pytest suite
│   └── requirements.txt
├── audio_detector/      SNN audio detectors (LIF, trigger SNN, model suite)
├── models/              model registry and packages (weights through Git LFS)
├── data/                site, camera, calibration and scenario configuration
│   └── samples/         synthetic multimodal fixtures (video, detections, tracks, radar, thermal, Remote ID, acoustic, weather, health, incidents)
├── media/               local demo recordings (git-ignored except README)
├── scripts/             run, verify, security check, training, evaluation and audit tools
├── live_demo.py         one-command local demo launcher (see START_HERE.md)
└── docs/                design, algorithms, data contract, hardware, datasets, Challenge 05 brief, screenshots
```

Key documents: [system design](docs/SYSTEM_DESIGN.md), [data contract](docs/DATA_CONTRACT.md), [models and environment](docs/MODELS_AND_ENV.md), [algorithms](docs/ALGORITHMS.md), [hardware plan](docs/HARDWARE_PLAN.md) and [datasets](docs/DATASETS.md).

## Dashboard preview

![VigilairOne operations console at 1440 × 900](docs/screenshots/console-1440.png)

[View the 1920 × 1080 screenshot](docs/screenshots/console-1920.png)

The live-demo camera panel uses the project-owned synthetic frame at `frontend/public/demo/night-camera-synthetic.png` and overlays the drone and bird detections in the browser.

![Synthetic night camera source frame](frontend/public/demo/night-camera-synthetic.png)


## Control boundary

The app includes observation and coordination controls only: camera focus, evidence replay, operator summaries, track annotation, and recommendation logging. It intentionally cannot pilot or redirect a drone, control a weapon, operate a jammer, trigger an interceptor, or command any physical response system.
