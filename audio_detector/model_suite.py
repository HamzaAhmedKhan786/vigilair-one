"""Reference acoustic backbones with frozen features and locally trained heads.

The three heads per backbone are trained only on EDTH train clips. The reference
repository's final weights are deliberately not used (their training includes
field validation recordings). This CPU baseline is head adaptation, not a
reproduction of the reference's external-data fine-tuning recipe.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .reference.common import TorchSpectrogram, aggregate_windows, sliding_windows

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['drone_buzz', 'vehicle_mechanical', 'explosion', 'ambient_outdoor']
VARIANTS = {'small': ('MobileNetV3 Small', 2), 'large': ('MobileNetV3 Large', 2),
            'mn10as': ('EfficientAT MobileNet', 2), 'cnn14': ('PANNs CNN14', 2),
            'legacy5s': ('MobileNetV3 Small · 5 s', 5),
            'vehicle': ('MobileNetV3 Small · balanced classes', 2)}
ENSEMBLES = {'pair': ['small', 'mn10as'], 'triple': ['small', 'mn10as', 'cnn14']}

class Backbone(nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        self.name = name
        if name in ('small', 'large'):
            import torchvision.models as tv
            model = getattr(tv, f'mobilenet_v3_{name}')(weights=None)
            if pretrained:
                model.load_state_dict(torch.load(ROOT/'models'/'mobilenetv3'/
                    ('mobilenet_v3_small-047dcff4.pth' if name=='small' else 'mobilenet_v3_large-8738ca79.pth'), weights_only=True))
            self.features = model.features
            self.channels = 576 if name=='small' else 960
            self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])
        elif name=='mn10as':
            from .reference.audio_mn import LogMelFrontend, mn10_backbone
            self.frontend = LogMelFrontend()
            self.features, self.neck, self.channels = mn10_backbone(pretrained)
        elif name=='cnn14':
            from .reference.audio_panns import PannsLogMel, cnn14_backbone
            self.frontend = PannsLogMel()
            self.features, self.channels = cnn14_backbone(pretrained)
        else: raise ValueError('Unknown acoustic backbone')
        self.eval().requires_grad_(False)

    def forward(self, wave):
        if self.name in ('small','large'):
            image = TorchSpectrogram('cpu')(wave)
            return self.features((image-self.mean)/self.std).mean((2,3))
        features = self.features(self.frontend(wave))
        return self.neck(features) if self.name=='mn10as' else features

class Head(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.neck = nn.Sequential(nn.Linear(channels,256), nn.Hardswish(), nn.Dropout(.3))
        self.classes = nn.Linear(256,4)
        self.wake = nn.Linear(256,1)
    def forward(self,x):
        x=self.neck(x)
        return self.classes(x), self.wake(x).squeeze(-1)

@lru_cache(maxsize=4)
def load_backbone(name):
    model=Backbone(name)
    model.load_state_dict(torch.load(ROOT/'audio_detector'/'out'/'suite'/f'{name}-backbone.pt',weights_only=True))
    return model.eval()

@lru_cache(maxsize=8)
def load_variant(name):
    checkpoint=torch.load(ROOT/'audio_detector'/'out'/'suite'/f'{name}.pt',weights_only=True)
    heads=[]
    for state in checkpoint['heads']:
        head=Head(len(checkpoint['mean']))
        head.load_state_dict(state); heads.append(head.eval())
    return checkpoint,heads

def predict_window(name, samples):
    if name in ENSEMBLES:
        predictions=[predict_window(n,samples) for n in ENSEMBLES[name]]
        return np.mean([p[0] for p in predictions],axis=0),float(np.mean([p[1] for p in predictions]))
    checkpoint,heads=load_variant(name)
    x=torch.as_tensor(samples,dtype=torch.float32).reshape(1,-1)
    with torch.inference_mode():
        feature=load_backbone(checkpoint['backbone'])(x)
        feature=(feature-checkpoint['mean'])/checkpoint['std']
        outputs=[h(feature) for h in heads]
        cp=torch.stack([o[0].softmax(-1) for o in outputs]).mean(0)[0].numpy()
        wp=float(torch.stack([o[1].sigmoid() for o in outputs]).mean())
    return cp,wp

def threshold(name):
    import json
    if name in ('trigger-v1','trigger250'):
        from .trigger_snn import load
        return load(name)[1]
    if name=='lif250':
        from .fast_lif import load
        return load()[1]
    path=ROOT/'artifacts'/'model-audit.json'
    if not path.exists():path=ROOT/'artifacts'/'model-comparison.json'
    return next(m['threshold'] for m in json.loads(path.read_text())['audio'] if m['id']==name)

def score_windows(name,samples):
    if name in ('trigger-v1','trigger250'):
        from .trigger_snn import score_windows as trigger_windows
        return trigger_windows(samples,name)
    if name=='lif250':
        from .fast_lif import predict,confirm_windows
        windows=[{'start_s':s/16000,'end_s':(s+4000)/16000,'score':predict(samples[s:s+4000])[0]} for s in range(0,len(samples)-4000+1,1600)]
        return confirm_windows(windows,threshold(name))
    if name=='eff500':
        from .fast_lif import confirm_windows
        if len(samples)<8000:raise ValueError('Supply at least 500 ms of audio')
        windows=[{'start_s':s/16000,'end_s':(s+8000)/16000,'score':predict_window(name,samples[s:s+8000])[1]} for s in range(0,len(samples)-8000+1,1600)]
        return confirm_windows(windows,threshold(name))
    seconds=5 if name in ('lif','legacy5s') else 2
    win=seconds*16000
    starts=list(range(0,max(0,len(samples)-win)+1,8000))
    if not starts: starts=[0]
    last=max(0,len(samples)-win)
    if starts[-1]!=last:starts.append(last)
    results=[]
    for start in starts:
        wave=np.pad(samples[start:start+win],(0,max(0,start+win-len(samples))))
        cp,wp=predict_window(name,wave)
        results.append({'start_s':start/16000,'end_s':min(start+win,len(samples))/16000,
                        'score':wp,'sound_class':CLASSES[int(np.argmax(cp))], 'class_probs':cp.tolist()})
    return results
