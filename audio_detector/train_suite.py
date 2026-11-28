"""Train acoustic comparison baselines from the original EDTH archive."""
import argparse,copy,io,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import train_lif_audio as lif
from .model_suite import Backbone,Head,VARIANTS,ENSEMBLES,CLASSES,ROOT

def metrics(p,y,t):
    m=lif.scores_at(torch.tensor(p),torch.tensor(y),t)
    m['accuracy']=(m['tp']+m['tn'])/len(y)
    return m

def choose(p,y):
    return max((metrics(p,y,t/100)['f1'],metrics(p,y,t/100)['precision'],-abs(t/100-.5),t/100) for t in range(5,96))[-1]

def aggregate(cp,wp):
    # Three non-overlapping-endpoint views: 0, 1.5, 3 seconds. Top-two mean wake.
    return cp.mean(1),np.sort(wp,axis=1)[:,-((wp.shape[1]+1)//2):].mean(1)

def run(args):
    torch.set_num_threads(4)
    out=ROOT/'audio_detector'/'out'/'suite';out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'artifacts'/'audio-training';cache.mkdir(parents=True,exist_ok=True)
    clips,rows=lif.read_dataset(args.archive)
    train=rows['train'];valid=rows['valid'];allrows=train+valid
    fingerprint=hashlib.sha256(json.dumps(rows,sort_keys=True).encode())
    for row in allrows:fingerprint.update(clips[row['audio']])
    cache=cache/fingerprint.hexdigest()[:16];cache.mkdir(parents=True,exist_ok=True)
    waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows])
    ys=np.array([float(r['has_drone_audio']) for r in allrows],np.float32)
    classes=np.array([CLASSES.index(r['sound_class']) for r in allrows])
    fit,tune=lif.split_training(torch.tensor(ys[:len(train)]),42)
    fi,tu=fit.numpy(),tune.numpy();va=np.arange(len(train),len(allrows))
    report={'audio':[], 'audio_protocol':{'fit':len(fi),'tune':len(tu),'validation':len(va),'seed':42,
      'training':'Frozen official pretrained features; three independently trained 256-unit heads per variant; no external training audio.',
      'aggregation':'Mean of the highest two of three 2-second window scores at 0, 1.5, 3 seconds. Legacy and SNN use full 5-second clip.',
      'threshold_selection':'Maximum F1 on 55 tuning clips only; official 56 validation clips never used for training or selection.',
      'latency':'CPU, 4 Torch threads, one forward pass per window, excluding initialization; ensemble times are sums of component means.',
      'manifest_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}}
    probs={};timings={}
    for variant,(name,seconds) in VARIANTS.items():
        backbone='small' if variant in ('legacy5s','vehicle') else variant
        featurefile=cache/f'{backbone}-{seconds}s-features.npz'
        if featurefile.exists():
            saved=np.load(featurefile);features=saved['features'];ms=float(saved['mean_ms'])
        else:
            print('Extracting',variant,'features',flush=True)
            model=Backbone(backbone,pretrained=True)
            if not (out/f'{backbone}-backbone.pt').exists():torch.save(model.state_dict(),out/f'{backbone}-backbone.pt')
            starts=[0] if seconds==5 else [0,24000,48000]
            chunks=np.stack([waves[:,s:s+seconds*16000] for s in starts],axis=1)
            flat=chunks.reshape(-1,seconds*16000);parts=[];elapsed=[]
            with torch.inference_mode():
                for i in range(0,len(flat),2):
                    t=time.perf_counter();parts.append(model(torch.tensor(flat[i:i+2])).numpy());elapsed.append((time.perf_counter()-t)*1000/len(flat[i:i+2]))
                    if i%100==0:print(variant,i,'/',len(flat),flush=True)
            features=np.concatenate(parts).reshape(len(allrows),len(starts),-1)
            ms=float(np.mean(elapsed[1:]));np.savez(featurefile,features=features,mean_ms=ms)
            del model
        timings[variant]=ms
        x=torch.tensor(features);mean=x[fi].mean((0,1));std=x[fi].std((0,1)).clamp_min(.01);x=(x-mean)/std
        nwin=x.shape[1];y=torch.tensor(ys);yc=torch.tensor(classes)
        heads=[];cps=[];wps=[]
        for seed in (42,43,44):
            torch.manual_seed(seed);head=Head(x.shape[-1]);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
            weights=None
            if variant=='vehicle':weights=1/torch.bincount(yc[fi],minlength=4).float().clamp_min(1);weights=weights/weights.mean()
            ce=nn.CrossEntropyLoss(weight=weights);bce=nn.BCEWithLogitsLoss(pos_weight=(len(fi)-y[fi].sum())/y[fi].sum())
            best=float('inf');state=None
            for epoch in range(args.epochs):
                head.train()
                for ids in torch.randperm(len(fi)).split(32):
                    idx=fit[ids];cl,w=head(x[idx].flatten(0,1))
                    loss=ce(cl,yc[idx].repeat_interleave(nwin))+bce(w,y[idx].repeat_interleave(nwin))
                    opt.zero_grad();loss.backward();opt.step()
                head.eval()
                with torch.no_grad():
                    cl,w=head(x[tu].flatten(0,1));val=float(ce(cl,yc[tu].repeat_interleave(nwin))+bce(w,y[tu].repeat_interleave(nwin)))
                if val<best:best=val;state=copy.deepcopy(head.state_dict())
            head.load_state_dict(state);head.eval();heads.append(state)
            with torch.no_grad():
                cl,w=head(x.flatten(0,1));cps.append(cl.softmax(-1).numpy().reshape(len(x),nwin,4));wps.append(w.sigmoid().numpy().reshape(len(x),nwin))
        cp,wp=aggregate(np.mean(cps,0),np.mean(wps,0));probs[variant]=(cp,wp)
        t=choose(wp[tu],ys[tu]);m={'id':variant,'name':name,'threshold':t,'window_s':seconds,'mean_window_ms':ms,
          'class_accuracy':float((cp[va].argmax(-1)==classes[va]).mean()),**metrics(wp[va],ys[va],t)}
        torch.save({'backbone':backbone,'mean':mean,'std':std,'heads':heads,'threshold':t,'window_s':seconds},out/f'{variant}.pt')
        report['audio'].append(m);print(json.dumps(m),flush=True)
        (cache.parent/'progress.json').write_text(json.dumps(report,indent=2))
    for variant,members in ENSEMBLES.items():
        cp=np.mean([probs[n][0] for n in members],0);wp=np.mean([probs[n][1] for n in members],0)
        t=choose(wp[tu],ys[tu]);report['audio'].append({'id':variant,'name':' + '.join(VARIANTS[n][0] for n in members),
          'threshold':t,'window_s':2,'mean_window_ms':sum(timings[n] for n in members),
          'class_accuracy':float((cp[va].argmax(-1)==classes[va]).mean()),**metrics(wp[va],ys[va],t)})
    model,t=lif.load_audio_model(ROOT/'audio_detector'/'out'/'drone_lif.pt');transform=lif.LogMel();pred=[];times=[]
    with torch.inference_mode():
        for wave in waves[va]:
            start=time.perf_counter();pred.append(float(model(transform([wave])).sigmoid()));times.append((time.perf_counter()-start)*1000)
    report['audio'].insert(0,{'id':'lif','name':'LIF SNN','threshold':t,'window_s':5,'mean_window_ms':float(np.mean(times[1:])),
                            'class_accuracy':None,**metrics(np.array(pred),ys[va],t)})
    visual=json.loads((ROOT/'artifacts'/'visual-training'/'visual-model-results.json').read_text())
    report['visual']=visual['models'];report['visual_protocol']={k:v for k,v in visual.items() if k!='models'}
    (ROOT/'artifacts'/'model-comparison.json').write_text(json.dumps(report,indent=2))
    np.savez(cache/'clip-predictions.npz',**{n:p[1] for n,p in probs.items()},labels=ys,fit=fi,tune=tu,validation=va)
    print('COMPLETED acoustic training and held-out evaluation',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--epochs',type=int,default=120)
    run(ap.parse_args())
