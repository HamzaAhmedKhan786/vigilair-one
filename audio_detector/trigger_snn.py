"""Adapter for the user-linked snntorch checkpoint, plus a separately trained short model.

The original model's saved Hann window and mel filterbank are loaded unchanged.
Torch STFT replaces the torchaudio wrapper; no incompatible torchaudio binary is required.
"""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
import snntorch as snn
from snntorch import surrogate

ROOT=Path(__file__).resolve().parents[1]
SR=16000
SOURCE=ROOT/'models'/'trigger-snn-v1'

class Spectrogram(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('window',torch.hann_window(640))
    def forward(self,x):
        return torch.stft(x,n_fft=1024,hop_length=320,win_length=640,window=self.window,
          center=True,pad_mode='reflect',normalized=False,onesided=True,return_complex=True).abs().square()

class MelScale(nn.Module):
    def __init__(self):
        super().__init__()
        frequencies=torch.linspace(0,8000,513)
        edge=torch.linspace(2595*np.log10(1+50/700),2595*np.log10(1+8000/700),66)
        hz=700*(10**(edge/2595)-1)
        up=(frequencies[:,None]-hz[:-2])/(hz[1:-1]-hz[:-2])
        down=(hz[2:]-frequencies[:,None])/(hz[2:]-hz[1:-1])
        self.register_buffer('fb',torch.minimum(up,down).clamp_min(0))
    def forward(self,x):return (x.transpose(-1,-2)@self.fb).transpose(-1,-2)

class Mel(nn.Module):
    def __init__(self):super().__init__();self.spectrogram=Spectrogram();self.mel_scale=MelScale()
    def forward(self,x):return self.mel_scale(self.spectrogram(x))

class Frontend(nn.Module):
    def __init__(self):super().__init__();self.mel=Mel()
    def forward(self,x):
        mel=torch.log(self.mel(x)+1e-8)
        return (mel-mel.mean((1,2),keepdim=True))/4

class TriggerSNN(nn.Module):
    def __init__(self,short=False):
        super().__init__();self.frontend=Frontend();self.window_steps=12 if short else 50
        self.fcs=nn.ModuleList([nn.Linear(64,256)])
        self.lifs=nn.ModuleList([snn.Leaky(beta=.9,spike_grad=surrogate.fast_sigmoid(slope=25),learn_beta=True,learn_threshold=False)])
        self.fc_out=nn.Linear(256,1);self.readout=snn.Leaky(beta=.9,learn_beta=True,reset_mechanism='none')
        self.last_spike_rate=None
    def forward_features(self,x):
        batch,steps,_=x.shape
        mem=torch.zeros(batch,256,device=x.device);mem_out=torch.zeros(batch,1,device=x.device)
        outputs=[];spikes=torch.zeros(batch,device=x.device)
        for i in range(steps):
            spike,mem=self.lifs[0](self.fcs[0](x[:,i]),mem)
            spikes=spikes+spike.mean(1)
            _,mem_out=self.readout(self.fc_out(spike),mem_out);outputs.append(mem_out[:,0])
        self.last_spike_rate=(spikes/steps).detach()
        values=torch.stack(outputs,1);n=steps//self.window_steps*self.window_steps
        if not n:raise ValueError('Too few audio frames for the selected trigger model')
        return values[:,:n].reshape(batch,-1,self.window_steps).mean(-1).max(1).values
    def forward(self,waves):return self.forward_features(self.frontend(waves).transpose(1,2))

@lru_cache(maxsize=2)
def load(variant='trigger-v1'):
    short=variant=='trigger250';model=TriggerSNN(short=short)
    if short:
        path=ROOT/'audio_detector'/'out'/'trigger_250ms.pt'
        checkpoint=torch.load(path,weights_only=True,map_location='cpu');state=checkpoint['model'];threshold=checkpoint['threshold']
    else:
        package=json.loads((SOURCE/'package.json').read_text(encoding='utf-8'));artifact=package['artifacts'][0]
        path=SOURCE/'snn_seed0.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=artifact['sha256']:raise ValueError('Linked SNN checkpoint checksum mismatch')
        state=torch.load(path,weights_only=True,map_location='cpu');threshold=package['provenance']['validation_threshold']
    model.load_state_dict(state,strict=True)
    return model.eval(),float(threshold)

def predict(samples,variant='trigger-v1'):
    n=4000 if variant=='trigger250' else 80000
    if len(samples)<n:raise ValueError(f'{variant} needs a complete {n/16000:g}-second window')
    model,threshold=load(variant)
    with torch.inference_mode():score=float(model(torch.tensor(np.asarray(samples[-n:],np.float32))[None]).sigmoid()[0])
    return score,threshold

def score_windows(samples,variant):
    from .fast_lif import confirm_windows
    n=4000 if variant=='trigger250' else 80000;hop=1600 if variant=='trigger250' else 40000
    starts=list(range(0,len(samples)-n+1,hop))
    if not starts:return []
    if starts[-1]!=len(samples)-n:starts.append(len(samples)-n)
    windows=[{'start_s':s/16000,'end_s':(s+n)/16000,'score':predict(samples[s:s+n],variant)[0]} for s in starts]
    return confirm_windows(windows,load(variant)[1]) if variant=='trigger250' else windows
