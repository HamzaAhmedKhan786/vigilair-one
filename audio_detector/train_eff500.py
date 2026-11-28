"""Frozen AudioSet EfficientAT with new 500 ms heads for live listening."""
from pathlib import Path
import json,io,copy,time
import numpy as np
import torch
from torch import nn
from . import train_lif_audio as lif,model_suite as suite
from .train_fast_lif import synthetic
from scripts.audit_audio_models import metrics,temporal_score
ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(2);rng=np.random.default_rng(42);started=time.perf_counter()
    clips,rows=lif.read_dataset(Path.home()/'Downloads/EDTH Hackathon 2026.zip');allrows=rows['train']+rows['valid']
    waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows]);y=np.array([r['has_drone_audio'] for r in allrows],bool)
    cls=np.array([suite.CLASSES.index(r['sound_class']) for r in allrows]);fit,tune=lif.split_training(torch.tensor(y[:276],dtype=torch.float32),42)
    fi,tu=fit.numpy(),tune.numpy();va=np.arange(276,332);backbone=suite.load_backbone('mn10as')
    def extract(w):
        output=[]
        with torch.inference_mode():
            for i in range(0,len(w),16):
                output.append(backbone(torch.tensor(w[i:i+16])).numpy())
                if i%1000==0:print('Eff500 features',i,'/',len(w),flush=True)
        return np.concatenate(output)
    starts=list(range(0,72001,1600));ev=np.stack([waves[:,s:s+8000] for s in starts],1)
    features=extract(ev.reshape(-1,8000)).reshape(332,len(starts),-1)
    aug=[];target=[];class_target=[]
    for i in fi:
        for j in range(6):
            s=int(rng.integers(0,72001));w=waves[i,s:s+8000].copy()*10**(rng.uniform(-12,9)/20)
            aug.append(np.clip(w,-1,1));target.append(float(y[i]));class_target.append(cls[i])
    # The synthetic source is 250 ms; join two independently generated pieces for a 500 ms negative.
    neg=synthetic(1200,rng).reshape(600,8000)
    train=extract(np.concatenate([np.stack(aug),neg]));target=torch.tensor(target+[0.]*600);classes=torch.tensor(class_target+[3]*600)
    mean=torch.tensor(train.mean(0));std=torch.tensor(train.std(0)).clamp_min(.01)
    tx=(torch.tensor(train)-mean)/std;ex=(torch.tensor(features)-mean)/std
    bce=nn.BCEWithLogitsLoss(pos_weight=(len(target)-target.sum())/target.sum());ce=nn.CrossEntropyLoss()
    heads=[];predictions=[];cps=[]
    for seed in [42,43,44]:
        torch.manual_seed(seed);head=suite.Head(train.shape[-1]);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        best=float('inf');state=None
        for epoch in range(100):
            head.train()
            for ids in torch.randperm(len(tx)).split(64):
                cl,w=head(tx[ids]);loss=ce(cl,classes[ids])+bce(w,target[ids]);opt.zero_grad();loss.backward();opt.step()
            head.eval()
            with torch.inference_mode():
                cl,w=head(ex[tu].flatten(0,1));value=float(ce(cl,torch.tensor(cls[tu]).repeat_interleave(len(starts)))+bce(w,torch.tensor(y[tu],dtype=torch.float32).repeat_interleave(len(starts))))
            if value<best:best=value;state=copy.deepcopy(head.state_dict())
        head.load_state_dict(state);head.eval();heads.append(state)
        with torch.inference_mode():
            cl,w=head(ex.flatten(0,1));predictions.append(w.sigmoid().numpy().reshape(332,-1));cps.append(cl.softmax(-1).numpy().reshape(332,-1,4))
    scores=temporal_score(np.mean(predictions,0));cp=np.mean(cps,0).mean(1)
    choices=[]
    for t in np.arange(.5,.996,.005):
        m=metrics(scores[tu],y[tu],t);choices.append((-m['fp'],m['recall'],m['precision'],-t,float(t)))
    threshold=max(choices)[-1];out=ROOT/'audio_detector/out/suite/eff500.pt'
    torch.save({'backbone':'mn10as','mean':mean,'std':std,'heads':heads,'threshold':threshold,'window_s':.5},out)
    timing=[]
    for i in range(15):
        t=time.perf_counter();suite.predict_window('eff500',waves[276,:8000]);timing.append((time.perf_counter()-t)*1000)
    splits={s:metrics(scores[idx],y[idx],threshold) for s,idx in [('train',fi),('tuning',tu),('validation',va)]};splits['test']=None
    for s,idx in [('train',fi),('tuning',tu),('validation',va)]:splits[s]['class_accuracy']=float((cp[idx].argmax(-1)==cls[idx]).mean())
    result={'id':'eff500','name':'EfficientAT · 500 ms','window_s':.5,'threshold':threshold,'splits':splits,
      'mean_window_ms':float(np.mean(timing[1:])),'model_mb':(out.stat().st_size+(ROOT/'audio_detector/out/suite/mn10as-backbone.pt').stat().st_size)/1024**2,
      'training':{'fit_clips':221,'epochs':100,'head_seeds':3,'synthetic_negative_windows':600,'method':'Frozen AudioSet backbone; new 500 ms heads; threshold selected on 55 tuning clips only.'},
      'class_accuracy':splits['validation']['class_accuracy'],**splits['validation'],'seconds':time.perf_counter()-started}
    (ROOT/'artifacts/eff500-results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
