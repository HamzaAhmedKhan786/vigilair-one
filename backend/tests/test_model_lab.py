import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.replay import recorded_replay
from backend.model_integration import model_lab_api
from backend.tests.test_recorded_replay import RecordedFrames

def test_periodic_checks_without_audio_do_not_become_audio_cues():
    result=recorded_replay.analyze_frames(RecordedFrames(),None,recorded_replay.Settings(replay_visual_weights=None),'a'*64,activation='audio-or-periodic')
    frames=result['bundle']['frames']
    assert frames[0]['cues']==['periodic']
    assert frames[15]['cues']==[]
    assert frames[50]['cues']==['periodic']
    assert result['audio_windows']==[]

def test_new_endpoints_validate_model_session_and_image():
    with TestClient(app) as client:
        assert client.post('/api/model-lab/audio?model=unknown',content=b'').status_code==422
        assert client.post('/api/model-lab/frame?session=invalid',content=b'').status_code==422
        assert client.post('/api/model-lab/frame?session=00000000-0000-0000-0000-000000000000',content=b'bad').status_code==415
        assert client.post('/api/model-lab/audio',content=b'bad').status_code==422

def test_quiet_audio_does_not_wake(monkeypatch):
    import wave
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(np.zeros(80000,dtype='<i2').tobytes())
    monkeypatch.setattr(model_lab_api,'comparison',lambda:{'audio':[{'id':'lif','available':True,'threshold':.65,'window_s':5}]})
    r=model_lab_api.score_audio(f.getvalue(),'lif')
    assert r['quiet_gated'] and r['score']==0

def test_short_window_is_rejected(monkeypatch):
    import wave
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(np.zeros(16000,dtype='<i2').tobytes())
    monkeypatch.setattr(model_lab_api,'comparison',lambda:{'audio':[{'id':'lif','available':True,'threshold':.65,'window_s':5}]})
    with pytest.raises(ValueError,match='complete 5-second'):model_lab_api.score_audio(f.getvalue(),'lif')

