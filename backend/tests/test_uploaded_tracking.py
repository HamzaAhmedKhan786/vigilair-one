import hashlib,io,json
from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.sensors.camera_gate import CameraGate
from backend.replay.tracked_video_api import render
from backend.main import app
from backend.replay import recorded_replay as replay

def box(x=320):return {'label':'drone','confidence':.9,'track_id':'a','xyxy':[x-10,230,x+10,250]}

def test_camera_gate_search_loss_and_zone_exit():
    gate=CameraGate();gate.audio(True,.35)
    gate.audio(False,60);assert gate.active and gate.phase=='searching'
    gate.observe([box()],640,480,61);gate.observe([box()],640,480,62);assert gate.phase=='tracking'
    gate.observe([],640,480,63);assert gate.phase=='reacquiring' and gate.active
    for t in [64,65,66]:gate.observe([box(400)],640,480,t)
    assert gate.phase=='handed-off' and not gate.active
    gate.audio(True,67);assert not gate.active

def test_uploaded_audio_is_causal_and_handoff_stops_visual_checks(monkeypatch):
    class Frames:
        def __init__(self):self.index=0
        def get(self,key):return {cv2.CAP_PROP_FPS:10,cv2.CAP_PROP_FRAME_WIDTH:640,cv2.CAP_PROP_FRAME_HEIGHT:480,cv2.CAP_PROP_FRAME_COUNT:100}[key]
        def read(self):self.index+=1;return True,np.zeros((480,640,3),np.uint8)
        def grab(self):return False
    class Vision:
        def __init__(self,*args):self.message=None;self.digest='b'*64;self.count=0
        def boxes(self,*args):self.count+=1;return [box(320 if self.count<6 else 400)]
    monkeypatch.setattr(replay,'ReplayVision',Vision)
    monkeypatch.setattr(replay,'audio_windows',lambda *args:([{'start_s':.1,'end_s':.35,'score':.99,'flagged':True}],.93,None))
    result=replay.analyze_frames(Frames(),None,replay.Settings(),'a'*64,activation='audio-zone-handoff')
    frames=result['bundle']['frames']
    assert all(not f['boxes'] for f in frames[:4])
    assert any(f['camera_phase']=='tracking' for f in frames)
    assert frames[-1]['camera_phase']=='handed-off' and frames[-1]['visual_state']=='skipped'
    assert result['last_handoff']

def test_annotated_video_export_is_playable_and_contains_annotations(tmp_path):
    source=tmp_path/'source.mp4';writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),5,(96,96))
    for _ in range(5):writer.write(np.zeros((96,96,3),np.uint8))
    writer.release();data=source.read_bytes()
    bundle={'version':1,'source':'manual','video_sha256':hashlib.sha256(data).hexdigest(),'fps':5,'width':96,'height':96,
      'frames':[{'index':i,'offset_s':i/5,'boxes':[{'label':'drone','confidence':.9,'track_id':'a','xyxy':[30,40,60,70]}]} for i in range(5)]}
    rendered=render(io.BytesIO(data),io.StringIO(json.dumps(bundle)))
    assert rendered[4:8]==b'ftyp'
    target=tmp_path/'tracked.mp4';target.write_bytes(rendered);capture=cv2.VideoCapture(str(target));ok,image=capture.read();capture.release()
    assert ok and int(image.max())>100
    bundle['video_sha256']='0'*64
    with pytest.raises(ValueError,match='different video'):render(io.BytesIO(data),io.StringIO(json.dumps(bundle)))

def test_export_requires_file_uploads():
    with TestClient(app) as client:assert client.post('/api/experiments/render-tracked-video',json={}).status_code==415
