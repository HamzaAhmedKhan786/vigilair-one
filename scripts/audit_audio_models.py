"""Audit real fit, tuning and official validation data; do not invent test labels."""
from pathlib import Path
import sys,io,json,time,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_detector import train_lif_audio as lif,model_suite as suite,fast_lif
from audio_detector.trigger_snn import load as load_trigger

def metrics(scores,y,threshold):
    scores=np.asarray(scores);y=np.asarray(y,bool);p=scores>=threshold
    tp=int((p&y).sum());tn=int((~p&~y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
    recall=tp/max(1,tp+fn);specificity=tn/max(1,tn+fp)
    # ROC area via tie-aware pair rankings; average precision groups equal scores.
    order=np.argsort(scores);ranks=np.empty(len(scores),float);i=0
    while i<len(scores):
        j=i+1
        while j<len(scores) and scores[order[j]]==scores[order[i]]:j+=1
        ranks[order[i:j]]=(i+1+j)/2;i=j
    pos=int(y.sum());neg=len(y)-pos
    auc=(float(ranks[y].sum())-pos*(pos+1)/2)/(pos*neg) if pos and neg else None
    order=np.argsort(-scores);cum=np.cumsum(y[order]);ap=0.;last_recall=0.
    for i in range(len(order)):
        if i+1<len(order) and scores[order[i+1]]==scores[order[i]]:continue
        recall_at=float(cum[i])/max(1,pos);ap+=(recall_at-last_recall)*float(cum[i])/(i+1);last_recall=recall_at
    return {'n':len(y),'accuracy':(tp+tn)/len(y),'precision':tp/max(1,tp+fp),'recall':recall,'f1':2*tp/max(1,2*tp+fp+fn),
      'specificity':specificity,'balanced_accuracy':(recall+specificity)/2,'false_positive_rate':1-specificity,
      'false_negative_rate':1-recall,'npv':tn/max(1,tn+fn),'roc_auc':auc,'average_precision':ap,'tp':tp,'tn':tn,'fp':fp,'fn':fn}

def temporal_score(scores):
    smooth=scores[:,0].copy();recent=[];best=np.zeros(len(scores))
    for i in range(scores.shape[1]):
        if i:smooth=.5*scores[:,i]+.5*smooth
        recent=(recent+[scores[:,i]])[-3:]
        if len(recent)>=2:best=np.maximum(best,np.minimum(smooth,np.sort(np.stack(recent),axis=0)[-2]))
    return best

def main():
    torch.set_num_threads(2)
    archive=Path.home()/'Downloads'/'EDTH Hackathon 2026.zip';clips,rows=lif.read_dataset(archive)
    allrows=rows['train']+rows['valid'];waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows])
    y=np.array([r['has_drone_audio'] for r in allrows],bool);classes=np.array([suite.CLASSES.index(r['sound_class']) for r in allrows])
    fit,tune=lif.split_training(torch.tensor(y[:276],dtype=torch.float32),42);fit=fit.numpy();tune=tune.numpy();valid=np.arange(276,332)
    old=json.loads((ROOT/'artifacts/model-comparison.json').read_text());lookup={m['id']:m for m in old['audio']}
    out=ROOT/'artifacts/model-audit';out.mkdir(exist_ok=True);rows_out=[];score_store={};window_probs={};class_probs={}
    def add(name,scores,threshold,window_s,mean_ms,training,weights,cp=None,source_warning=None,actual_fit=fit):
        splits={'train':metrics(scores[actual_fit],y[actual_fit],threshold),'tuning':metrics(scores[tune],y[tune],threshold) if name!='trigger-v1' else None,
          'validation':metrics(scores[valid],y[valid],threshold),'test':None}
        if cp is not None:
            for split,idx in [('train',actual_fit),('tuning',tune),('validation',valid)]:splits[split]['class_accuracy']=float((cp[idx].argmax(-1)==classes[idx]).mean())
        row={'id':name,'name':training.pop('name'),'window_s':window_s,'threshold':float(threshold),'mean_window_ms':mean_ms,
          'splits':splits,'training':training,'test_accuracy':None,'test_note':'54 official test WAV clips have no ground-truth drone labels.',
          'model_mb':sum(p.stat().st_size for p in weights)/1024**2,'validation_warning':source_warning,
          'checkpoint_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in weights},
          'class_accuracy':splits['validation'].get('class_accuracy'),**splits['validation']}
        score_store[name]=scores;rows_out.append(row)
        (out/'audio-audit.json').write_text(json.dumps(rows_out,indent=2));print(name,json.dumps(splits['validation']),flush=True)
    for variant in suite.VARIANTS:
        info=lookup[variant];checkpoint,heads=suite.load_variant(variant)
        backbone=checkpoint['backbone'];seconds=checkpoint['window_s']
        f=np.load(ROOT/'artifacts/audio-training'/f'{backbone}-{seconds}s-features.npz')['features']
        assert len(f)==332
        x=(torch.tensor(f)-checkpoint['mean'])/checkpoint['std'];shape=x.shape[:2]
        with torch.inference_mode():
            outputs=[h(x.flatten(0,1)) for h in heads]
            wp=torch.stack([p[1].sigmoid() for p in outputs]).mean(0).numpy().reshape(shape)
            cp=torch.stack([p[0].softmax(-1) for p in outputs]).mean(0).numpy().reshape(*shape,4).mean(1)
        window_probs[variant]=wp;class_probs[variant]=cp
        clip_scores=np.sort(wp,axis=1)[:,-((wp.shape[1]+1)//2):].mean(1)
        add(variant,clip_scores,info['threshold'],seconds,info['mean_window_ms'],{'name':info['name'],'epochs':120,'fit_clips':221,'head_seeds':3,
          'method':'Frozen official pretrained backbone; best tuning-loss heads.'},
          [ROOT/'audio_detector/out/suite'/f'{variant}.pt',ROOT/'audio_detector/out/suite'/f'{backbone}-backbone.pt'],cp)
    for variant,members in suite.ENSEMBLES.items():
        wp=np.mean([window_probs[m] for m in members],0);cp=np.mean([class_probs[m] for m in members],0)
        clip_scores=np.sort(wp,axis=1)[:,-2:].mean(1)
        # Select again on tuning only, using window-level ensemble averaging as in live inference.
        threshold=max((metrics(clip_scores[tune],y[tune],t/100)['f1'],metrics(clip_scores[tune],y[tune],t/100)['precision'],-abs(t/100-.5),t/100) for t in range(5,96))[-1]
        weights=[]
        for m in members:weights.extend([ROOT/'audio_detector/out/suite'/f'{m}.pt',ROOT/'audio_detector/out/suite'/f'{m}-backbone.pt'])
        add(variant,clip_scores,threshold,2,lookup[variant]['mean_window_ms'],{'name':lookup[variant]['name'],'method':'Average member window probabilities, then top-half clip aggregation; threshold selected on tuning only.'},weights,cp)
    net,threshold=lif.load_audio_model(ROOT/'audio_detector/out/drone_lif.pt');features=lif.LogMel();values=[]
    with torch.inference_mode():
        for offset in range(0,332,16):values.extend(net(features(waves[offset:offset+16])).sigmoid().tolist())
    add('lif',np.array(values),threshold,5,lookup['lif']['mean_window_ms'],{'name':'LIF SNN · 5 s','epochs':30,'fit_clips':221,'method':'Existing trained checkpoint; tuning-based model and threshold selection.'},[ROOT/'audio_detector/out/drone_lif.pt'])
    for variant in ['lif250','trigger250']:
        info=json.loads((ROOT/'artifacts'/('fast-lif-results.json' if variant=='lif250' else 'trigger-short-results.json')).read_text())
        if variant=='trigger250':
            scores=np.load(ROOT/'artifacts/trigger-short-predictions.npz')['scores']
        else:
            net,_=fast_lif.load();features=fast_lif.Features();starts=list(range(0,76001,1600))+[76000]
            chunks=np.stack([waves[:,s:s+4000] for s in starts],1);parts=[]
            with torch.inference_mode():
                for chunk in np.array_split(chunks.reshape(-1,4000),128):parts.append(net(features(chunk)).sigmoid().numpy())
            scores=np.concatenate(parts).reshape(332,-1)
        score=temporal_score(scores)
        add(variant,score,info['threshold'],.25,info['mean_inference_ms'],{'name':info['name'],'epochs':info['max_epochs'],'selected_epoch':info['best_epoch'],
            'fit_clips':221,'synthetic_negative_windows':600,'method':info['protocol']},
            [ROOT/'audio_detector/out'/('drone_lif_250ms.pt' if variant=='lif250' else 'trigger_250ms.pt')])
    net,threshold=load_trigger('trigger-v1');scores=[];timings=[]
    with torch.inference_mode():
        for offset in range(0,332,16):scores.extend(net(torch.tensor(waves[offset:offset+16])).sigmoid().tolist())
        for i in range(12):
            start=time.perf_counter();net(torch.tensor(waves[276:277]));timings.append((time.perf_counter()-start)*1000)
    add('trigger-v1',np.array(scores),threshold,5,float(np.mean(timings[1:])),{'name':'Linked Trigger SNN v1 · 5 s','epochs':None,'fit_clips':276,
      'method':'User-linked original checkpoint; source trained on all 276 official train clips.'},[ROOT/'models/trigger-snn-v1/snn_seed0.pt'],
      source_warning='Source selected both threshold and epoch on these same 56 validation clips. This result is not an independent holdout.',actual_fit=np.arange(276))
    order=['lif250','trigger250','lif','trigger-v1','small','large','mn10as','cnn14','legacy5s','vehicle','pair','triple']
    rows_out.sort(key=lambda r:order.index(r['id']))
    (out/'audio-audit.json').write_text(json.dumps(rows_out,indent=2))
    np.savez(out/'audio-clip-scores.npz',**score_store,labels=y,fit=fit,tune=tune,validation=valid)
    print('Completed all listening model audits',flush=True)
if __name__=='__main__':main()
