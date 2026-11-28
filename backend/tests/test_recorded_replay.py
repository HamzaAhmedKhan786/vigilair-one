import io
import json

import cv2
import numpy as np
import pytest

from backend.replay import recorded_replay
from backend.core.config import Settings
from backend.replay.replay_iou import IoUTracker


class RecordedFrames:
    def __init__(self, motion=False):
        self.index = 0
        self.motion = motion

    def get(self, key):
        return {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_WIDTH: 160,
                cv2.CAP_PROP_FRAME_HEIGHT: 90, cv2.CAP_PROP_FRAME_COUNT: 65}[key]

    def read(self):
        image = np.zeros((90, 160, 3), dtype=np.uint8)
        if self.motion and self.index >= 10:
            image[10:20, 10:20] = 255
        self.index += 1
        return True, image

    def grab(self):
        return False


def test_replay_does_not_use_audio_before_window_closes(monkeypatch):
    def scores(*_):
        return ([{"start_s": 0, "end_s": 5, "score": 0.8, "flagged": True}], 0.65, None)

    monkeypatch.setattr(recorded_replay, "audio_windows", scores)
    result = recorded_replay.analyze_frames(RecordedFrames(), None, Settings(replay_visual_weights=None), "a" * 64)
    frames = result["bundle"]["frames"]
    assert all(frame["visual_state"] == "skipped" for frame in frames[:50])
    assert frames[50]["cues"] == ["audio"]
    assert frames[50]["visual_state"] == "unavailable"
    assert result["visual_checked_frames"] == 0


def test_motion_requests_check_without_audio(monkeypatch):
    class FixtureTracker:
        def __init__(self, _settings):
            self.message = None
            self.digest = "b" * 64

        def boxes(self, _image, _width, _height, segment, first):
            return [] if first else [{"label": "drone", "confidence": 0.8,
                                       "xyxy": [10, 10, 20, 20], "track_id": f"{segment}-1"}]

    monkeypatch.setattr(recorded_replay, "ReplayVision", FixtureTracker)
    result = recorded_replay.analyze_frames(RecordedFrames(motion=True), None, Settings(), "a" * 64)
    frames = result["bundle"]["frames"]
    assert result["audio_message"] == "Matching WAV not supplied"
    assert result["cue_events"] == [{"offset_s": 1, "cues": ["motion"]}]
    assert frames[9]["visual_state"] == "skipped"
    assert frames[10]["visual_state"] == "clear"
    assert frames[11]["visual_state"] == "detected"
    assert frames[11]["boxes"][0]["track_id"] == frames[12]["boxes"][0]["track_id"]
    assert frames[60]["visual_state"] == "skipped"


def test_comparison_uses_shared_cues_and_reference_frames(monkeypatch):
    class Candidate:
        def __init__(self, label):
            self.message = None
            self.digest = "b" * 64
            self.label = label

        def boxes(self, *_):
            return [{"label": "drone", "confidence": 0.8,
                     "xyxy": [10, 10, 20, 20], "track_id": "1"}] if self.label else []

    monkeypatch.setattr(recorded_replay, "ReplayVision", lambda _: Candidate(True))
    monkeypatch.setattr(recorded_replay, "RFDETRReplayVision", lambda _: Candidate(False))
    annotations = {"source": "manual", "version": 1, "video_sha256": "a" * 64, "width": 160, "height": 90, "fps": 10,
                   "frames": [{"index": index, "offset_s": index / 10,
                               "boxes": [{"label": "UAV", "xyxy": [10, 10, 20, 20]}] if index != 11 else []}
                              for index in (9, 10, 11)]}
    reference = io.BytesIO(json.dumps(annotations).encode())
    result = recorded_replay.analyze_frames(RecordedFrames(motion=True), None, Settings(), "a" * 64, "compare", reference)
    yolo, rfdetr = result["runs"]
    assert (yolo["pipeline"], rfdetr["pipeline"]) == ("yolo", "rfdetr")
    assert [frame["cues"] for frame in yolo["bundle"]["frames"]] == [frame["cues"] for frame in rfdetr["bundle"]["frames"]]
    assert yolo["visual_checked_frames"] == rfdetr["visual_checked_frames"] == 50
    assert yolo["visual_mean_ms"] is not None and rfdetr["visual_mean_ms"] is not None
    assert yolo["quality"]["tp"] == yolo["quality"]["fp"] == yolo["quality"]["fn"] == 1
    assert rfdetr["quality"]["fn"] == 2
    assert yolo["quality"]["f1"] == 0.5 and rfdetr["quality"]["f1"] == 0
    with pytest.raises(recorded_replay.ReplayError, match="do not match"):
        recorded_replay.analyze_frames(RecordedFrames(), None, Settings(), "c" * 64, "compare",
                                      io.BytesIO(json.dumps(annotations).encode()))


def test_rf_detr_recorded_adapter_tracks_only_drone_classes(tmp_path, monkeypatch):
    class Stub:
        def __init__(self, path, names, **kwargs):
            self.class_names = names

        def predict_frame(self, rgb):
            assert list(rgb[0, 0]) == [3, 2, 1]
            return {"model_sha256": "b" * 64, "detections": [
                {"class_name": "drone", "confidence": 0.8, "bbox_xyxy": [10, 10, 20, 20]},
                {"class_name": "bird", "confidence": 0.9, "bbox_xyxy": [20, 20, 30, 30]},
            ]}

    model_path = tmp_path / "drone.onnx"
    model_path.touch()
    monkeypatch.setattr(recorded_replay, "RFDETRNanoModel", Stub)
    vision = recorded_replay.RFDETRReplayVision(Settings(rfdetr_onnx_path=str(model_path), rfdetr_class_names="drone,bird"))
    image = np.full((90, 160, 3), [1, 2, 3], dtype=np.uint8)
    first = vision.boxes(image, 160, 90, 1, True)
    continued = vision.boxes(image, 160, 90, 1, False)
    assert vision.digest == "b" * 64 and first == continued
    assert [box["label"] for box in first] == ["drone"]


def test_iou_ids_remain_unique_and_reset_after_a_gap():
    tracker = IoUTracker()
    first = tracker.update([{"xyxy": [10, 10, 20, 20]}])
    next_boxes = tracker.update([{"xyxy": [11, 10, 21, 20]}, {"xyxy": [12, 10, 22, 20]}])
    assert next_boxes[0]["track_id"] == first[0]["track_id"]
    assert next_boxes[0]["track_id"] != next_boxes[1]["track_id"]
    tracker.update([])
    after_missing = tracker.update([{"xyxy": [11, 10, 21, 20]}])
    after_reset = tracker.update([{"xyxy": [11, 10, 21, 20]}], reset=True)
    assert len({first[0]["track_id"], next_boxes[1]["track_id"],
                after_missing[0]["track_id"], after_reset[0]["track_id"]}) == 4


def test_snn_only_waits_for_audio_despite_video_motion(monkeypatch):
    monkeypatch.setattr(recorded_replay, "audio_windows", lambda *_: (
        [{"start_s": 0, "end_s": 5, "score": 0.8, "flagged": True}], 0.65, None))
    settings = Settings(rfdetr_onnx_path=None, rfdetr_class_names=None)
    result = recorded_replay.analyze_frames(RecordedFrames(motion=True), None, settings, "a" * 64,
                                            "rfdetr", activation="audio-only")
    assert result["activation"] == "audio-only"
    assert result["cue_events"] == [{"offset_s": 5, "cues": ["audio"]}]
    assert all(frame["visual_state"] == "skipped" for frame in result["bundle"]["frames"][:50])
    assert result["bundle"]["frames"][50]["cues"] == ["audio"]
    with pytest.raises(recorded_replay.ReplayError, match="matching WAV"):
        recorded_replay.analyze_recording(None, None, settings, activation="audio-only")
