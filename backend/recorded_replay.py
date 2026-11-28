"""Analyze paired files on a recorded timeline for the replay player."""

from functools import lru_cache
from hashlib import file_digest
from hmac import compare_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import logging
from math import isclose, isfinite
from pathlib import Path
from pickle import UnpicklingError
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
import wave

import cv2

from scripts.replay_tools import evaluate, validate
from .config import ROOT, Settings
from .model_integration.acoustic import InvalidModelInput, ModelUnavailable
from .model_integration.visual import RFDETRNanoModel
from .replay_iou import IoUTracker


LOG = logging.getLogger(__name__)
MAX_SECONDS = 30
WAKE_SECONDS = 5
DRONE_CLASSES = {"drone", "uav", "uas", "quadcopter"}
ReplayPipeline = Literal["yolo", "yolov8", "rfdetr", "compare", "compare-all"]
ReplayActivation = Literal["audio-or-motion", "audio-only", "audio-or-periodic", "always", "audio-zone-handoff"]


class ReplayError(ValueError):
    pass


@lru_cache(maxsize=1)
def lif_module():
    path = ROOT / "audio_detector" / "train_lif_audio.py"
    spec = spec_from_file_location("vigilair_lif_trainer", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audio_windows(audio, checkpoint: Path, duration: float):
    if audio is None:
        return [], None, "Matching WAV not supplied"
    audio.seek(0)
    try:
        with wave.open(audio, "rb") as reader:
            rate = reader.getframerate()
            if not 8_000 <= rate <= 96_000 or not 1 <= reader.getnchannels() <= 2 or reader.getsampwidth() != 2:
                raise ReplayError("Use mono or stereo 16-bit PCM WAV at 8–96 kHz")
            length = reader.getnframes() / rate
        if not 0 < length <= MAX_SECONDS + 0.25 or abs(length - duration) > 0.5:
            raise ReplayError("The WAV must start with the video and match its duration within 0.5 seconds")
        audio.seek(0)
        module = lif_module() if checkpoint.is_file() else None
        if module is None:
            return [], None, "LIF checkpoint unavailable"
        samples = module.read_wav(audio)
    except (wave.Error, EOFError, ZeroDivisionError, ValueError) as exc:
        raise ReplayError(str(exc) or "Invalid PCM WAV") from exc
    try:
        model, threshold = module.load_audio_model(checkpoint)
        windows = module.score_audio_windows(model, samples)
        if not isfinite(threshold) or not 0 <= threshold <= 1 or any(
            not isfinite(window["score"]) for window in windows
        ):
            raise ValueError("Invalid LIF checkpoint scores")
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, UnpicklingError):
        LOG.exception("Could not score the replay WAV with the LIF checkpoint")
        return [], None, "LIF checkpoint could not score this recording"
    return [dict(window, flagged=window["score"] >= threshold) for window in windows], threshold, None


class ReplayVision:
    def __init__(self, settings: Settings):
        self.model = None
        self.device = settings.detector_device
        self.image_size = settings.replay_visual_image_size
        self.path = None
        self.digest = None
        self.message = "Visual checkpoint is not configured"
        if settings.replay_visual_weights:
            path = settings.resolve(settings.replay_visual_weights)
            if path.is_file() and path.suffix.lower() == ".pt" and settings.replay_visual_weights_sha256:
                with path.open("rb") as weights:
                    digest = file_digest(weights, "sha256").hexdigest()
                if compare_digest(digest, settings.replay_visual_weights_sha256.lower()):
                    self.path, self.digest, self.message = path, digest, None
                    return
            self.message = "Configure a local visual .pt checkpoint with its matching SHA-256"

    def boxes(self, image, width: int, height: int, segment: int, reset: bool):
        if self.model is None:
            from ultralytics import YOLO

            import ultralytics.utils.torch_utils as utils
            utils.NUM_THREADS=2
            self.model = YOLO(str(self.path), task="detect")
            self.classes = [index for index, name in self.model.names.items()
                            if str(name).strip().lower() in DRONE_CLASSES]
            if not self.classes:
                raise ReplayError("The visual checkpoint must include a drone, UAV, UAS or quadcopter class")
        if reset:
            for tracker in getattr(self.model.predictor, "trackers", []):
                tracker.reset()
        result = self.model.track(image, tracker="bytetrack.yaml", persist=True, classes=self.classes,
                                  device=self.device, imgsz=self.image_size, conf=.25, verbose=False)[0].boxes
        if result is None or not len(result):
            return []
        coords = result.xyxy.cpu().tolist()
        scores = result.conf.cpu().tolist()
        ids = result.id.int().cpu().tolist() if result.id is not None else [None] * len(coords)
        boxes = []
        for (left, top, right, bottom), score, track_id in zip(coords, scores, ids):
            bounds = [max(0.0, left), max(0.0, top), min(width, right), min(height, bottom)]
            if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                box = {"label": "drone", "confidence": score, "xyxy": bounds}
                if track_id is not None:
                    box["track_id"] = f"{segment}-{track_id}"
                boxes.append(box)
        return boxes


class RFDETRReplayVision:
    def __init__(self, settings: Settings):
        self.digest = None
        self.message = "RF-DETR Nano checkpoint and class map are not configured"
        self.tracker = IoUTracker()
        self.refinement_mode = settings.rfdetr_refinement_mode
        self.postprocess=settings.rfdetr_postprocess
        if not settings.rfdetr_onnx_path or not settings.rfdetr_class_names:
            return
        path = settings.resolve(settings.rfdetr_onnx_path)
        if not path.is_file() or path.suffix.lower() != ".onnx":
            self.message = "Full RF-DETR Nano ONNX checkpoint is missing"
            return
        names = tuple(settings.rfdetr_class_names.split(","))
        try:
            self.model = RFDETRNanoModel(path, names, expected_sha256=settings.rfdetr_onnx_sha256,postprocess=settings.rfdetr_postprocess if settings.rfdetr_refinement_mode=='none' else 'none')
        except InvalidModelInput as exc:
            self.message = str(exc)
            return
        if not any(name.lower() in DRONE_CLASSES for name in self.model.class_names):
            self.message = "The RF-DETR class map must include a drone, UAV, UAS or quadcopter class"
            return
        self.message = None

    def boxes(self, image, _width, _height, _segment, reset):
        rgb=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.refinement_mode!='none':
            from .small_object_refinement import refine
            full=self.model.predict_frame(rgb,confidence=.001)
            detections=refine(rgb,lambda im:self.model.predict_frame(im,confidence=.001)['detections'],self.refinement_mode,full['detections'])
            if self.postprocess=='exclusive':
                from .small_object_refinement import reject_class_conflicts
                target_ids=tuple(i for i,n in enumerate(self.model.class_names) if n.lower() in DRONE_CLASSES)
                detections=reject_class_conflicts(detections,target_ids)
            result=dict(full,detections=[p for p in detections if p['confidence']>=.25])
        else:result = self.model.predict_frame(rgb)
        self.digest = result["model_sha256"]
        boxes = []
        for detection in result["detections"]:
            left, top, right, bottom = detection["bbox_xyxy"]
            if detection["class_name"].lower() in DRONE_CLASSES and left < right and top < bottom:
                boxes.append({"label": "drone", "confidence": detection["confidence"],
                              "xyxy": detection["bbox_xyxy"]})
        return self.tracker.update(boxes, reset=reset)


class VisualRun:
    def __init__(self, source, vision):
        self.source = source
        self.vision = vision
        self.frames = []
        self.samples_ms = []
        self.checked_frames = 0
        self.segment = 0
        self.was_checking = False

    def record(self, index, offset, image, cues):
        state, boxes = "skipped", []
        if cues:
            state = "unavailable"
            if self.vision.message is None:
                start_segment = not self.was_checking
                if start_segment:
                    self.segment += 1
                try:
                    started = perf_counter()
                    height, width = image.shape[:2]
                    boxes = self.vision.boxes(image, width, height, self.segment, start_segment)
                    elapsed_ms = (perf_counter() - started) * 1000
                    if self.checked_frames:
                        self.samples_ms.append(elapsed_ms)
                    self.checked_frames += 1
                    state = "detected" if boxes else "clear"
                except (ReplayError, InvalidModelInput, ModelUnavailable) as exc:
                    self.vision.message = str(exc)
                except Exception:
                    LOG.exception("%s failed during recorded replay", self.source)
                    self.vision.message = "Visual checkpoint could not analyze the recording"
        self.was_checking = state in ("detected", "clear")
        self.frames.append({"index": index, "offset_s": offset, "boxes": boxes,
                            "cues": cues, "visual_state": state})

    def result(self, metadata, shared, reference):
        bundle = dict(metadata, version=1, source=self.source if self.vision.digest else "recorded", frames=self.frames)
        bundle["detector_config"]={"input_size":getattr(self.vision,"image_size",384),"refinement":getattr(self.vision,"refinement_mode","none"),"postprocess":getattr(self.vision,"postprocess","none")}
        if self.vision.digest:
            bundle["weights_sha256"] = self.vision.digest
        quality = None
        if reference and self.checked_frames and self.vision.message is None:
            annotated = {frame["index"] for frame in reference["frames"]}
            measured = dict(bundle, frames=[frame for frame in self.frames if frame["index"] in annotated])
            quality = evaluate(measured, reference)
            tp, fp, fn = (quality[key] for key in ("tp", "fp", "fn"))
            quality["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        ids = {box["track_id"] for frame in self.frames for box in frame["boxes"] if "track_id" in box}
        return dict(shared, bundle=bundle, pipeline=self.source, visual_message=self.vision.message,
                    visual_checked_frames=self.checked_frames,
                    visual_detected_frames=sum(frame["visual_state"] == "detected" for frame in self.frames),
                    visual_track_ids=len(ids), visual_mean_ms=(round(sum(self.samples_ms) / len(self.samples_ms), 3)
                                                              if self.samples_ms else None), quality=quality)


def load_reference(upload, metadata, count):
    if upload is None:
        return None
    try:
        bundle = validate(json.load(upload))
        if bundle["source"] != "manual":
            raise ValueError("Use a manual annotation bundle as the reference")
        if any(bundle[key] != metadata[key] for key in ("video_sha256", "width", "height")) or not isclose(
            bundle["fps"], metadata["fps"], rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError("Reference annotations do not match this video")
        if bundle["frames"][-1]["index"] >= count:
            raise ValueError("Reference contains a frame outside this video")
        frames = [dict(frame, boxes=[dict(box, label="drone") for box in frame["boxes"]
                                     if box["label"].strip().lower() in DRONE_CLASSES]) for frame in bundle["frames"]]
        return dict(bundle, frames=frames, fps=metadata["fps"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ReplayError(f"Invalid reference annotations: {exc}") from exc


def analyze_recording(video, audio, settings: Settings, pipeline: ReplayPipeline = "yolo", reference=None,
                      activation: ReplayActivation = "audio-or-motion", acoustic_model: str = "lif"):
    if activation in ("audio-only","audio-zone-handoff") and audio is None:
        raise ReplayError("Select a matching WAV for audio-only activation")
    if video.read(12)[4:8] != b"ftyp":
        raise ReplayError("Use a recorded MP4 file")
    video.seek(0)
    with TemporaryDirectory(prefix="vigilair-replay-") as directory:
        path = Path(directory) / "recording.mp4"
        with path.open("wb") as target:
            copyfileobj(video, target)
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ReplayError("OpenCV could not decode this MP4")
            return analyze_frames(capture, audio, settings, digest, pipeline, reference, activation, acoustic_model)
        finally:
            capture.release()


def analyze_frames(capture, audio, settings: Settings, digest: str,
                   pipeline: ReplayPipeline = "yolo", reference=None,
                   activation: ReplayActivation = "audio-or-motion", acoustic_model: str = "lif"):
    fps, raw_width, raw_height, raw_count = (capture.get(prop) for prop in (
        cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT,
    ))
    if not all(isfinite(value) for value in (fps, raw_width, raw_height, raw_count)):
        raise ReplayError("The MP4 has invalid video metadata")
    width, height, count = int(raw_width), int(raw_height), int(raw_count)
    if not 1 <= fps <= 60 or not 0 < count / fps <= MAX_SECONDS:
        raise ReplayError("Use a constant-frame-rate MP4 up to 30 seconds at 1–60 FPS")
    if min(width, height) < 1 or width * height > 1920 * 1080 or max(width, height) > 1920:
        raise ReplayError("Use an MP4 at 1080p or smaller")
    metadata = {"video_sha256": digest, "width": width, "height": height, "fps": fps}
    truth = load_reference(reference, metadata, count)
    if acoustic_model == 'lif':
        windows, threshold, audio_message = audio_windows(audio, settings.resolve(settings.replay_audio_weights), count / fps)
    else:
        from audio_detector import model_suite
        if audio is None: windows,threshold,audio_message=[],None,'Matching WAV not supplied'
        else:
            # Reuse PCM and duration validation before the selected model runs.
            _,_,message=audio_windows(audio,settings.resolve(settings.replay_audio_weights),count/fps)
            audio.seek(0)
            try:
                samples=lif_module().read_wav(audio)
                windows=model_suite.score_windows(acoustic_model,samples);threshold=model_suite.threshold(acoustic_model)
                windows=[dict(w,flagged=w.get('flagged',w['score']>=threshold)) for w in windows];audio_message=None
            except (OSError,ValueError,KeyError) as exc: raise ReplayError(str(exc)) from exc
    runs = []
    if pipeline in ("yolo", "compare", "compare-all"):
        runs.append(VisualRun("yolo", ReplayVision(settings)))
    if pipeline in ('yolov8','compare-all'):
        runs.append(VisualRun('yolov8', ReplayVision(yolov8_settings(settings))))
    if pipeline in ("rfdetr", "compare", "compare-all"):
        runs.append(VisualRun("rfdetr", RFDETRReplayVision(settings)))
    from .camera_gate import CameraGate
    gates={run.source:CameraGate() for run in runs} if activation=='audio-zone-handoff' else {}
    run_cues={run.source:[] for run in runs}
    cue_events = []
    previous_cues = []
    windows_ready = 0
    audio_until = motion_until = 0.0
    previous = None
    motion_step = max(1, round(fps / 5))

    for index in range(count):
        ok, image = capture.read()
        if not ok or image.shape[:2] != (height, width):
            raise ReplayError("The MP4 ended early or changed dimensions")
        offset = index / fps
        while windows_ready < len(windows) and windows[windows_ready]["end_s"] <= offset:
            window = windows[windows_ready]
            for gate in gates.values():gate.audio(window['flagged'],window['end_s'])
            if window["flagged"]:
                audio_until = window["end_s"] + WAKE_SECONDS
            windows_ready += 1
        if index % motion_step == 0:
            reduced = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
            if previous is not None and cv2.countNonZero(cv2.inRange(cv2.absdiff(reduced, previous), 25, 255)) >= 20:
                motion_until = offset + WAKE_SECONDS
            previous = reduced

        active_cues = [("audio", audio_until)]
        if activation == "audio-or-motion":
            active_cues.append(("motion", motion_until))
        if activation == 'audio-or-periodic' and offset % 5 < 1:
            active_cues.append(('periodic',offset+1))
        if activation == 'always': active_cues.append(('continuous',offset+1))
        cues = [name for name, until in active_cues if offset < until]
        if cues and cues != previous_cues:
            cue_events.append({"offset_s": offset, "cues": cues})
        previous_cues = cues
        for run in runs:
            if gates:
                gate=gates[run.source]
                selected_cues=['audio'] if gate.active else []
                if selected_cues and (not run.frames or not run.frames[-1]['cues']):
                    run_cues[run.source].append({'offset_s':offset,'cues':selected_cues})
                run.record(index,offset,image,selected_cues)
                before=gate.target
                gate.observe(run.frames[-1]['boxes'],width,height,offset)
                if before is None and gate.target is not None:run.target_sequence=getattr(run,'target_sequence',0)+1
                if gate.target:
                    for box in run.frames[-1]['boxes']:
                        if box.get('track_id') is not None and box.get('track_id')==gate.target['id']:
                            box['native_track_id']=box['track_id'];box['track_id']=f'target-{run.target_sequence}'
                run.frames[-1].update(gate.snapshot())
            else:run.record(index, offset, image, cues)

    if capture.grab():
        raise ReplayError("The MP4 frame count does not match its metadata")
    shared = {"audio_windows": windows, "audio_threshold": threshold, "cue_events": cue_events,
              "audio_message": audio_message, "activation": activation, "acoustic_model": acoustic_model,
              "reference_frames": len(truth["frames"]) if truth else None}
    results = [run.result(metadata,dict(shared,cue_events=run_cues[run.source],last_handoff=gates[run.source].last_handoff) if gates else shared,truth) for run in runs]
    return {"runs": results} if pipeline in ("compare", "compare-all") else results[0]


def yolov8_settings(settings):
    path=ROOT/'models'/'visual-replay'/'yolov8-bytetrack'/'drone-yolov8n.pt'
    digest=None
    if path.exists():
        with path.open('rb') as source:digest=file_digest(source,'sha256').hexdigest()
    return settings.model_copy(update={'replay_visual_weights':str(path),'replay_visual_weights_sha256':digest,'replay_visual_image_size':384})
