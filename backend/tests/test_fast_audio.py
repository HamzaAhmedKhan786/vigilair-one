import io
import uuid
import wave
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.model_integration import model_lab_api as api
from backend.main import app
from audio_detector.fast_lif import Features,background_profile,background_change

def wav(x):
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
        w.writeframes(np.clip(np.asarray(x)*32767,-32768,32767).astype('<i2').tobytes())
    return f.getvalue()

def test_short_features_and_no_five_second_padding():
    assert Features()(np.zeros(4000,np.float32)).shape==(1,25,48)
    with pytest.raises(ValueError,match='exactly 250 ms'):Features()(np.zeros(80000,np.float32))

def test_unchanged_room_sound_is_vetoed_even_with_high_model_score(monkeypatch):
    rng=np.random.default_rng(123)
    room=rng.normal(0,.02,48000).astype(np.float32)
    calibrated=api.calibrate(wav(room))
    monkeypatch.setattr(api,'comparison',lambda:{'audio':[{'id':'lif250','window_s':.25,'threshold':.93,'available':True}]})
    monkeypatch.setattr('audio_detector.fast_lif.predict',lambda samples:(.99,.93))
    r=api.score_audio(wav(room[-4000:]),'lif250',calibrated['id'])
    assert r['score']==.99 and r['wake_eligible'] is False
    assert r['suppression_reason']=='Matches calibrated background'
    assert r['capture_ms']==250
    r=api.score_audio(wav(room[-4000:]),'lif250')
    assert r['wake_eligible'] is False and r['suppression_reason']=='Background calibration required'

def test_novel_sound_is_only_eligible_not_automatic_drone_proof():
    rng=np.random.default_rng(321)
    room=rng.normal(0,.002,48000).astype(np.float32)
    profile=background_profile(room)
    t=np.arange(4000)/16000
    changed,detail=background_change((.2*np.sin(2*np.pi*700*t)).astype(np.float32),profile)
    assert changed and detail['rms_change_db']>6

def test_camera_inference_does_not_lock_out_audio(monkeypatch):
    monkeypatch.setattr(api,'comparison',lambda:{'audio':[{'id':'lif250','window_s':.25,'threshold':.93,'available':True}]})
    api.inference_lock.acquire()
    try:
        with TestClient(app) as client:
            r=client.post('/api/model-lab/audio?model=lif250',content=wav(np.zeros(4000,np.float32)))
            assert r.status_code==200 and r.json()['quiet_gated']
    finally:api.inference_lock.release()

def test_background_bounds_and_expiration():
    with pytest.raises(ValueError,match='2–5 seconds'):api.calibrate(wav(np.zeros(16000)))
    with pytest.raises(ValueError,match='expired'):api.score_audio(wav(np.zeros(4000)),'lif250',str(uuid.uuid4()))
