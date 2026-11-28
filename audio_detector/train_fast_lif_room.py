"""Train a short-window LIF with gain variation and synthetic background negatives."""
import argparse,copy,hashlib,io,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import train_lif_audio as lif
from .fast_lif import Features,SAMPLES,SR,ROOT

def sustained(scores,threshold):
    # Live rule: at least 2 of 3 decisions and EMA >= threshold.
    smooth=scores[:,0].copy();recent=[];awake=np.zeros(len(scores),bool)
    for i in range(scores.shape[1]):
        if i:smooth=.5*scores[:,i]+.5*smooth
        recent.append(scores[:,i]>=threshold);recent=recent[-3:]
        awake|=(np.stack(recent).sum(0)>=2)&(smooth>=threshold)
    return awake

def evaluate(scores,y,threshold):
    pred=sustained(scores,threshold);truth=y.astype(bool)
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());tn=int((~pred&~truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),accuracy=(tp+tn)/len(y),false_positive_clip_rate=fp/max(1,fp+tn))

def synthetic(n,rng):
    waves=[];t=np.arange(SAMPLES)/SR
    for i in range(n):
        kind=i%5
        noise=rng.normal(size=SAMPLES).astype(np.float32)
        if kind==0:wave=noise
        elif kind==1:
            wave=np.cumsum(noise);wave-=wave.mean()
        elif kind==2:
            hz=rng.uniform(40,180)
            wave=sum(rng.uniform(.05,1)/h*np.sin(2*np.pi*hz*h*t+rng.uniform(0,6.28)) for h in range(1,8))+.2*noise
        elif kind==3:wave=np.sin(2*np.pi*rng.uniform(180,3000)*t)+rng.uniform(.01,.4)*noise
        else:wave=np.zeros(SAMPLES)
        wave=np.asarray(wave,dtype=np.float32);wave/=max(float(np.sqrt(np.mean(wave*wave))),1e-6)
        wave*=10**(rng.uniform(-75,-12)/20)
        waves.append(np.clip(wave,-1,1))
    return np.stack(waves)

def main(args):
    torch.set_num_threads(1);torch.manual_seed(42);rng=np.random.default_rng(42);started=time.perf_counter()
    clips,rows=lif.read_dataset(args.archive);train=rows['train'];valid=rows['valid'];allrows=train+valid
    waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows])
    y=np.array([float(r['has_drone_audio']) for r in allrows],np.float32)
    fit,tune=lif.split_training(torch.tensor(y[:len(train)]),42);fi=fit.numpy();tu=tune.numpy();va=np.arange(len(train),len(allrows))
    starts=list(range(0,80000-SAMPLES+1,1600));starts.append(80000-SAMPLES)
    features=Features()
    def extract(w):
        out=[]
        with torch.inference_mode():
            for part in np.array_split(w,max(1,int(np.ceil(len(w)/128)))):out.append(features(part))
        return torch.cat(out)
    evalwaves=np.stack([waves[:,s:s+SAMPLES] for s in starts],axis=1)
    allx=extract(evalwaves.reshape(-1,SAMPLES)).reshape(len(waves),len(starts),25,48)
    aug=[];targets=[]
    for i in fi:
        for j in range(8):
            s=int(rng.integers(0,80000-SAMPLES+1));w=waves[i,s:s+SAMPLES].copy()*10**(rng.uniform(-15,9)/20)
            if j%3==0:w+=rng.normal(0,10**(rng.uniform(-65,-30)/20),SAMPLES).astype(np.float32)
            aug.append(np.clip(w,-1,1));targets.append(y[i])
    manifest=json.loads((ROOT/'data/esc50-room/manifest.json').read_text())
    external=[]
    for row in manifest['records']:
        if row['usage']!='training_negative':continue
        sound=lif.read_wav(str(ROOT/'data/esc50-room/audio'/row['filename']))
        for start in [0,32000,76000]:external.append(sound[start:start+4000])
    negatives=np.concatenate([synthetic(600,rng),np.stack(external)])
    trainx=extract(np.concatenate([np.stack(aug),negatives]));trainy=torch.tensor(targets+[0.]*len(negatives))
    model=lif.AudioLIF();model.feature_mean.copy_(trainx.mean((0,1)));model.feature_std.copy_(trainx.std((0,1)).clamp_min(.1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    criterion=nn.BCEWithLogitsLoss(pos_weight=(len(trainy)-trainy.sum())/trainy.sum())
    best=float('inf');state=None;best_epoch=0
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(trainx)).split(96):
            optimizer.zero_grad(set_to_none=True);loss=criterion(model(trainx[ids]),trainy[ids]);loss.backward();optimizer.step()
        model.eval()
        with torch.inference_mode():
            tune_logits=torch.cat([model(part) for part in allx[tu].flatten(0,1).split(128)])
            tune_loss=float(criterion(tune_logits,torch.tensor(y[tu]).repeat_interleave(len(starts))))
        if tune_loss<best:best=tune_loss;state=copy.deepcopy(model.state_dict());best_epoch=epoch+1
        if epoch%5==0:print('Epoch',epoch+1,'tuning loss',round(tune_loss,4),flush=True)
    model.load_state_dict(state);model.eval()
    with torch.inference_mode():
        scores=torch.cat([model(part).sigmoid() for part in allx.flatten(0,1).split(128)]).numpy().reshape(len(waves),-1)
    candidates=[]
    for threshold in np.arange(.5,.996,.005):
        m=evaluate(scores[tu],y[tu],threshold)
        # Prefer zero tuning false activations, then recall; a stricter objective than F1.
        candidates.append((-m['fp'],m['recall'],m['precision'],-threshold,float(threshold)))
    threshold=max(candidates)[-1]
    result={'id':'lif250','name':'LIF SNN · 250 ms','window_s':.25,'hop_s':.1,'threshold':threshold,
      'fit_clips':len(fi),'tuning_clips':len(tu),'validation_clips':len(va),'best_epoch':best_epoch,
      'max_epochs':args.epochs,'synthetic_training_negatives':600,'external_training_negative_windows':len(external),'external_source':'ESC-50 folds 1–4 household subset','tuning':evaluate(scores[tu],y[tu],threshold),
      'validation':evaluate(scores[va],y[va],threshold),'seconds':time.perf_counter()-started,
      'protocol':'Clip labels are weak labels for short crops. Validation reports whether a 5-second clip produces a sustained wake from 250 ms windows with 100 ms hops. Threshold minimizes tuning false-positive clips first. ESC-50 household folds 1–4 add real environmental negatives. Fold 5 remains held out; no recording of the actual user room is available.'}
    checkpoint=ROOT/'audio_detector'/'out'/'drone_lif_250ms_room.pt'
    torch.save({'model':state,'threshold':threshold,'window_samples':SAMPLES,'version':1},checkpoint)
    result['checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    t=[]
    with torch.inference_mode():
        for i in range(21):
            start=time.perf_counter();model(features(waves[va[0],:SAMPLES]));t.append((time.perf_counter()-start)*1000)
    result['mean_inference_ms']=float(np.mean(t[1:]))
    (ROOT/'artifacts'/'fast-lif-room-results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--epochs',type=int,default=60)
    main(p.parse_args())
