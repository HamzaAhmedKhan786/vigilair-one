# Models and dashboard

Run from the project root in the VS Code Command Prompt terminal:

```cmd
.venv\Scripts\python.exe live_demo.py
```

Open http://127.0.0.1:5173. **Model evaluation** contains the listening table first, then the visual table. Results are loaded from `artifacts/model-comparison.json`.

## Live microphone and camera

On **Overview**, select **LIF SNN · 250 ms (streaming)** and a visual model, then **Start listening**. Model weights are warmed before microphone capture. First raw scores use 250 ms of sound and update on fresh audio approximately every 100 ms. Warm model compute measured 2.46 ms on this CPU; collection time, local request time, temporal confirmation and camera startup are additional delays. Older models retain their original 2- or 5-second windows.

Keep the room drone-free for three seconds and click **Calibrate from last 3 s (no drone)**. This profiles the microphone's background spectrum and level; it does not retrain the model. Audio wake is disarmed until calibrated. A high raw score is vetoed when the sound resembles that background. A raw score is not a calibrated probability of a drone. Recalibrate after changing environment, input gain or microphone. Profiles remain in backend RAM for up to two hours and are reused on the same microphone while the Overview component stays open.

The live camera follows these states:

1. **Listening** waits for an audio cue that passes the model threshold, background veto and two-of-three/EMA confirmation.
2. **Searching** opens the camera and keeps it on until a visual drone candidate is located. There is no search timeout.
3. **Tracking** starts after two associated detections at confidence 0.5 or higher. The target's first confirmed image hex cell becomes this camera's home zone. Its outline is shown on the movement grid.
4. **Reacquiring** keeps the camera on when the target temporarily disappears. Missing detections are not interpreted as a confirmed zone exit.
5. **Handed-off** switches the camera off after three associated detections beyond the home zone, allowing a ten-percent boundary margin to reduce jitter. Continuing audio cannot immediately reopen it. A full second without an eligible positive audio cue rearms listening.

These are image-coordinate zones, not geographic camera coverage areas. No second physical camera is activated automatically. Target association tolerates nearby fragmented IoU IDs, but has not been validated as a reliable identity tracker. **Stop listening**, leaving Overview, or closing the page releases local devices at any stage. An audio false wake can leave the camera searching until manually stopped; the persistent search policy follows the requested behavior.

Periodic visual checks are **off by default**. When enabled, they open the camera for a brief scan independently of audio and show that reason explicitly. If a target is confirmed, the scan becomes tracking. These checks can cover some missed audio cues. They remain suppressed while a zone-exit latch is waiting for the old cue to clear.

The fast SNN was separately trained on 250 ms crops with gain changes and 600 synthetic noise/hum negatives. The threshold was selected using 55 tuning clips, prioritizing fewer false wakes. On the 56 held-out clips it produced TP 8, TN 38, FP 5 and FN 5, with 61.5% precision and recall. This uses sustained streaming wake decisions across each five-second clip; short crops inherit weak clip-level labels. It is an experimental fast baseline, and these results do not demonstrate performance in your actual room. Background profiling can also veto a quiet drone resembling the calibrated sound. Real drone-free room recordings are needed for further hard-negative training.

## Your uploaded video

Open **Upload audio + video** on Overview, or open **Video replay**, and select an MP4. For acoustic activation, also select a separate synchronized 16-bit PCM WAV with the same start time and duration. Embedded audio in the MP4 is not extracted. Use a constant-frame-rate video up to 30 seconds and 1080p. The file limits are 100 MiB video and 12 MiB WAV.

Select a listening model, a visual pipeline, and an activation mode. The default is the 250 ms LIF with **Audio → search → track → zone exit**:

- **Audio → search → track → zone exit** performs the same persistent search, target confirmation and image-zone exit behavior as the live panel, on the recorded timeline. Each model in compare mode has its own target and zone state.
- **Audio only** runs vision after a completed positive audio window.
- **Audio + motion fallback** also runs vision after measured frame changes.
- **Audio + periodic visual checks** checks one second in every five seconds, including the beginning, even when audio is missed.
- **Continuous visual benchmark** checks every frame regardless of audio.

**Compare all visual models** runs YOLO26n, YOLOv8n and RF-DETR on the same decoded frames and activation cues. Analysis completes before playback. The overlay selector switches the displayed pipeline. **Download tracked MP4 (silent)** renders boxes, track IDs, short trails and camera-stage timestamps into a playable H.264 video; it omits audio. The preview itself uses the original uploaded video plus synchronized overlays. The result table reports frames, IDs and timing. Precision/recall/F1 for your video need a matching manual annotation JSON; a detection count is not an accuracy measurement.

Use the paired five-second `media/replay-demo.mp4` and `media/replay-demo.wav` with a two-second listening model or a fallback mode. For the LIF-only demonstration, use the files in `media/snn-rfdetr-demo`: that ten-second sample repeats a five-second recording so the visual stage can run after the first five-second audio window closes.

## Movement in hex cells

The video player and live panel show detected box centers and paths on an image-coordinate hex grid. Recorded paths are restricted to the current playback time. The table includes axial hex cell, pixel center, pixel speed and image heading clockwise from image-up.

Latitude, longitude, altitude, geographic heading and meters/second remain unavailable. A single uncalibrated camera cannot provide those values. Camera motion affects image speed. Track IDs come from ByteTrack or the basic IoU baseline; fragmentation is possible, and IDF1/HOTA have not been benchmarked. The older fictional geographic research map is a separate synthetic demonstration.

## Measured comparison

Audio uses 221 fitting clips and 55 tuning clips from the 276 training clips. Thresholds and head selection use tuning clips only. The official 56 validation clips contain 13 positives and 43 negatives. Three independently seeded heads are trained for up to 120 epochs on frozen pretrained features. LIF keeps the existing 30-epoch checkpoint. This is an architecture comparison with local adaptations, rather than a reproduction of the reference release's external training data and augmentation.

Visual detectors were fine-tuned for one epoch on 859 training images and evaluated on the same 422 held-out images, containing 276 drone boxes. YOLOv8n matches the reference architecture but starts from official COCO weights, because the reference drone checkpoint's training split is not independently documented. Detector AP is drone-only. Precision/recall/F1 use confidence 0.25 and IoU 0.5. Short CPU training produces preliminary baselines.

Acoustic latency includes feature extraction and all heads, with one warm window at a time and four Torch CPU threads. Visual times use different runtimes (PyTorch versus ONNX Runtime); the YOLOv8 run used two Torch threads. These timings are not measurements of power use. Uploaded-video tracking can produce different detection counts from still-image evaluation.

## Reproduce or use a listening model

```cmd
.venv\Scripts\python.exe -m audio_detector.predict_suite --model mn10as --wav media\sample.wav
.venv\Scripts\python.exe -m audio_detector.train_suite --archive "%USERPROFILE%\Downloads\EDTH Hackathon 2026.zip" --epochs 120
.venv\Scripts\python.exe scripts\finalize_model_comparison.py
```

The project already contains the required pretrained weights and trained local heads. Training overwrites the suite's heads and comparison JSON. Feature caches are separated by a fingerprint of the manifests and WAV contents, so changed datasets receive a new cache. The fast SNN can be retrained with `python -m audio_detector.train_fast_lif --archive "...zip" --epochs 60`. Restart the demo after retraining to reload cached weights. The original SNN training CLI remains available in `audio_detector/train_lif_audio.py`. The additional visual architecture can be retrained with `artifacts/visual-training/train_yolov8.py`.


## Linked trigger SNN and audited results

`models/trigger-snn-v1/` contains the exact user-linked package from branch `acoustic-trigger-snn-v1`, including the SHA256-verified seed-0 checkpoint. The adapter in `audio_detector/trigger_snn.py` uses snntorch and the original saved STFT window and mel filterbank, without needing a torchaudio binary. Re-evaluation reproduced the source's official validation confusion counts: TP 13, TN 31, FP 12, FN 0. The source selected both its epoch and threshold on that validation set, so this is optimistic and cannot establish independent test performance.

The original checkpoint retains its five-second contract and is selectable for uploaded recordings and evaluation. `trigger250` is a separate 250 ms model trained from fresh classifier/LIF weights using the same 256-neuron architecture and fixed analytic frontend. It uses 100 ms live updates. Live microphone selection contains only the two 250 ms models, preventing accidental five-second capture waits.

**Model evaluation** now includes training fit accuracy, tuning accuracy, official validation accuracy, unavailable test fields, TP/TN/FP/FN, precision, recall, F1, false-positive and false-negative rates, balanced accuracy, ROC AUC, window duration, compute time and model size. Download JSON or CSV from the dashboard. Full measured results are in `artifacts/model-audit.json`. Confidence intervals and full per-split details are in JSON.

Visual tables distinguish image-presence accuracy from box-localization AP. They include training and validation AP50, AP50–95, precision/recall/F1 and box errors. Training and validation were re-evaluated at 384 px using two CPU threads. Test accuracy is unavailable because the official 54 audio test clips and 328 test images have no ground-truth labels. No metric has been filled with an assumed value.

There is no validated perfect model. The short trigger variant traded recall for fewer false positives. The old LIF has the strongest binary F1 among the measured local checkpoints but has a five-second input window. Use the full comparison to choose an operating point. Real room recordings and an independent labelled test set are needed before claiming live reliability. The thermal dashboard component has been removed.


## Selected dashboard models, November 2026

Only LIF 250 ms, Trigger SNN 250 ms and EfficientAT 500 ms are offered for listening. The original linked five-second Trigger SNN and other candidates remain archived in the full benchmark download. The three visual families are RF-DETR Nano + IoU, YOLO26n + ByteTrack and the YOLOv8n baseline.

RF-DETR uses the selected refined ONNX checkpoint and a measured class-conflict check. YOLO26n uses the refined 512 px checkpoint. Original checkpoint files are preserved. The RF crop checkbox is optional, off by default, and uses anchored crop refinement followed by class-conflict rejection. Input resolution, postprocessing and weight hashes are included in the benchmark JSON and replay detector_config. The live visual loop polls for a fresh frame every 100 ms and allows one visual request at a time; slower models determine the actual update rate. Audio has a separate request lock.

The ESC-50 room-trained LIF is a separate experiment, not an automatic replacement: it reduced false positives but also reduced drone recall. Source attribution is in data/esc50-room/LICENSE and manifest.json. There is no recording of the actual user room in the benchmark. Calibrate three seconds of verified drone-free microphone background before automatic audio wake. Periodic visual safety checks are an independent optional backstop for missed audio cues.

Open docs/drone-model-improvement-report.html for the dataset analysis, experiment comparisons and primary sources. Validation was used for model selection. Official test labels are absent; test accuracy is unavailable. Image hex cells do not establish geographic coordinates.

Regenerate report files from the completed audit using Command Prompt in the project root:

```bat
.venv\Scripts\python.exe scripts\publish_improvement_report.py
```

Default report destination: artifacts/comparison-reports/. Training scripts and experiment logs are in scripts/ and artifacts/improvement/. Training reruns change checkpoints; evaluate the new files before replacing the selected runtime weights and their .env checksums.
