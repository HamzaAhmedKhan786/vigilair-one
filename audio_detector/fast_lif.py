"""A separate LIF model trained for 250 ms windows; never pads into the 5 s model."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from .train_lif_audio import AudioLIF

ROOT=Path(__file__).resolve().parents[1]
SR=16000
SAMPLES=4000
WINDOW_S=.25
HOP_S=.1

class Features:
    def __init__(self):
        self.window=torch.hann_window(512)
        frequencies=torch.linspace(0,SR/2,257)
        mel=2595*torch.log10(1+frequencies/700)
        edges=torch.linspace(float(mel[0]),float(mel[-1]),50)
        up=(mel[:,None]-edges[:-2])/(edges[1:-1]-edges[:-2])
        down=(edges[2:]-mel[:,None])/(edges[2:]-edges[1:-1])
        self.bank=torch.minimum(up,down).clamp_min(0)
    def __call__(self,waves):
        x=torch.as_tensor(np.asarray(waves,dtype=np.float32))
        if x.ndim==1:x=x[None]
        if x.shape[1]!=SAMPLES:raise ValueError('Fast LIF requires exactly 250 ms at 16 kHz')
        power=torch.stft(x,512,160,window=self.window,pad_mode='constant',return_complex=True).abs().square()
        return 10*torch.log10((power.transpose(1,2)[:,:25]@self.bank).clamp_min(1e-10))

@lru_cache(maxsize=1)
def load():
    checkpoint=torch.load(ROOT/'audio_detector'/'out'/'drone_lif_250ms.pt',weights_only=True,map_location='cpu')
    if checkpoint['window_samples']!=SAMPLES:raise ValueError('Fast LIF checkpoint window mismatch')
    model=AudioLIF().eval();model.load_state_dict(checkpoint['model'])
    return model,float(checkpoint['threshold'])

def predict(samples):
    model,threshold=load()
    with torch.inference_mode():score=float(model(Features()(samples[-SAMPLES:])).sigmoid()[0])
    return score,threshold

def background_profile(samples):
    if not 2<=len(samples)/SR<=5.1:raise ValueError('Record 2–5 seconds of drone-free background')
    windows=np.stack([samples[s:s+SAMPLES] for s in range(0,len(samples)-SAMPLES+1,SAMPLES)])
    with torch.inference_mode():spectrum=Features()(windows).mean(1).numpy()
    rms=20*np.log10(np.maximum(np.sqrt(np.mean(windows*windows,axis=1)),1e-12))
    return {'mean':spectrum.mean(0),'std':np.maximum(spectrum.std(0),3.),
            'rms_p95':float(np.percentile(rms,95))}

def background_change(samples,profile):
    with torch.inference_mode():spectrum=Features()(samples[-SAMPLES:]).mean(1)[0].numpy()
    distance=float(np.sqrt(np.mean(((spectrum-profile['mean'])/profile['std'])**2)))
    rms=float(20*np.log10(max(float(np.sqrt(np.mean(samples[-SAMPLES:]**2))),1e-12)))
    # Novelty is an additional veto, never proof of a drone.
    changed=distance>=3. or rms>=profile['rms_p95']+6.
    return changed,{'spectral_distance':distance,'background_rms_dbfs':profile['rms_p95'],'rms_change_db':rms-profile['rms_p95']}


def confirm_windows(windows,threshold):
    recent=[];smooth=None;result=[]
    for window in windows:
        score=window['score'];recent=(recent+[score>=threshold])[-3:]
        smooth=score if smooth is None else .5*score+.5*smooth
        result.append(dict(window,flagged=sum(recent)>=2 and smooth>=threshold))
    return result
