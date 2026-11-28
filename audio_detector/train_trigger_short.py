"""Train the linked 256-neuron architecture from scratch for 250 ms input."""
import argparse,copy,hashlib,io,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import train_lif_audio as lif
from .train_fast_lif import synthetic,evaluate
from .trigger_snn import TriggerSNN,ROOT,SOURCE

def main(args):
    torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42);started=time.perf_counter()
    clips,rows=lif.read_dataset(args.archive);allrows=rows['train']+rows['valid']
    waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows]);y=np.array([float(r['has_drone_audio']) for r in allrows],np.float32)
    fi,tu=lif.split_training(torch.tensor(y[:276]),42);fi=fi.numpy();tu=tu.numpy();va=np.arange(276,332)
    model=TriggerSNN(short=True)
    # Analytic frontend buffers only. Classifier and LIF weights are initialized afresh.
    original=torch.load(SOURCE/'snn_seed0.pt',weights_only=True,map_location='cpu')
    model.frontend.load_state_dict({k[len('frontend.'):]:v for k,v in original.items() if k.startswith('frontend.')})
    starts=list(range(0,76001,1600));starts.append(76000)
    def extract(w):
        with torch.inference_mode():return torch.cat([model.frontend(torch.tensor(part)).transpose(1,2) for part in np.array_split(w,max(1,int(np.ceil(len(w)/128))))])
    allx=extract(np.stack([waves[:,s:s+4000] for s in starts],1).reshape(-1,4000)).reshape(332,len(starts),13,64)
    aug=[];labels=[]
    for i in fi:
        for j in range(8):
            s=int(rng.integers(0,76001));w=waves[i,s:s+4000].copy()*10**(rng.uniform(-15,9)/20)
            if j%3==0:w+=rng.normal(0,10**(rng.uniform(-65,-30)/20),4000).astype(np.float32)
            aug.append(np.clip(w,-1,1));labels.append(y[i])
    negative=synthetic(600,rng);x=extract(np.concatenate([np.stack(aug),negative]));target=torch.tensor(labels+[0.]*600)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=(len(target)-target.sum())/target.sum());best=float('inf');state=None;best_epoch=0
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(96):
            opt.zero_grad(set_to_none=True);loss=lossfn(model.forward_features(x[ids]),target[ids]);loss.backward();opt.step()
        model.eval()
        with torch.inference_mode():
            logits=torch.cat([model.forward_features(part) for part in allx[tu].flatten(0,1).split(128)])
            tl=float(lossfn(logits,torch.tensor(y[tu]).repeat_interleave(len(starts))))
        if tl<best:best=tl;state=copy.deepcopy(model.state_dict());best_epoch=epoch+1
        if epoch%5==0:print('Trigger short epoch',epoch+1,'tuning loss',round(tl,4),flush=True)
    model.load_state_dict(state);model.eval()
    with torch.inference_mode():scores=torch.cat([model.forward_features(part).sigmoid() for part in allx.flatten(0,1).split(128)]).numpy().reshape(332,-1)
    candidates=[]
    for threshold in np.arange(.5,.996,.005):
        m=evaluate(scores[tu],y[tu],threshold);candidates.append((-m['fp'],m['recall'],m['precision'],-threshold,float(threshold)))
    threshold=max(candidates)[-1]
    path=ROOT/'audio_detector'/'out'/'trigger_250ms.pt'
    torch.save({'model':state,'threshold':threshold,'window_samples':4000,'version':1},path)
    timings=[]
    with torch.inference_mode():
        for i in range(21):
            t=time.perf_counter();model(torch.tensor(waves[va[0],:4000])[None]);timings.append((time.perf_counter()-t)*1000)
    result={'id':'trigger250','name':'Trigger SNN · 250 ms (local training)','window_s':.25,'threshold':threshold,
      'fit_clips':221,'tuning_clips':55,'validation_clips':56,'best_epoch':best_epoch,'max_epochs':args.epochs,
      'training':'Randomly initialized classifier/LIF weights; fixed analytic frontend from linked architecture; 600 synthetic negative windows; no linked trained classifier weights used.',
      'protocol':'Weak clip labels on 250 ms crops; sustained 2-of-3/EMA wake across each five-second clip; threshold chosen on tuning clips to minimize false wakes first.',
      'tuning':evaluate(scores[tu],y[tu],threshold),'validation':evaluate(scores[va],y[va],threshold),
      'mean_inference_ms':float(np.mean(timings[1:])),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seconds':time.perf_counter()-started}
    (ROOT/'artifacts'/'trigger-short-results.json').write_text(json.dumps(result,indent=2))
    np.savez(ROOT/'artifacts'/'trigger-short-predictions.npz',scores=scores,labels=y,fit=fi,tune=tu,validation=va)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--epochs',type=int,default=60);main(p.parse_args())
