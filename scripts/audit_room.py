"""Fixed-threshold external negative-only check, with no threshold tuning."""
from pathlib import Path
import sys,json,io,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_detector import fast_lif,train_lif_audio as lif,model_suite as suite
from audio_detector.trigger_snn import load as trigger_load
from scripts.audit_audio_models import metrics,temporal_score

def main():
    torch.set_num_threads(2)
    manifest=json.loads((ROOT/'data/esc50-room/manifest.json').read_text())
    records=[r for r in manifest['records'] if r['usage']=='background_test']
    waves=np.stack([lif.read_wav(str(ROOT/'data/esc50-room/audio'/r['filename'])) for r in records])
    report={'source':manifest['source'],'license':manifest['license'],'clips':len(records),'positive_clips':0,'fold':5,
      'note':'External negative-only check: measures false wakes, not drone recall or complete test accuracy. Fold 5 excluded from local supervised training. Pretraining source overlap cannot be ruled out. No actual user room recording available.','models':[]}
    for name in ['lif250','lif250-room','trigger250','eff500']:
        start=time.perf_counter();win=8000 if name=='eff500' else 4000;starts=range(0,80000-win+1,1600)
        chunks=np.stack([waves[:,s:s+win] for s in starts],1);values=[]
        if name=='eff500':
            checkpoint,heads=suite.load_variant(name)
            with torch.inference_mode():
                for batch in np.array_split(chunks.reshape(-1,win),128):
                    f=(suite.load_backbone('mn10as')(torch.tensor(batch))-checkpoint['mean'])/checkpoint['std']
                    values.extend(torch.stack([h(f)[1].sigmoid() for h in heads]).mean(0).tolist())
            threshold=checkpoint['threshold']
        else:
            if name=='lif250-room':
                c=torch.load(ROOT/'audio_detector/out/drone_lif_250ms_room.pt',weights_only=True);net=lif.AudioLIF().eval();net.load_state_dict(c['model']);threshold=c['threshold']
            elif name=='lif250':net,threshold=fast_lif.load()
            else:net,threshold=trigger_load('trigger250')
            with torch.inference_mode():
                for batch in np.array_split(chunks.reshape(-1,win),128):
                    x=torch.tensor(batch) if name=='trigger250' else fast_lif.Features()(batch)
                    values.extend(net(x).sigmoid().tolist())
        scores=temporal_score(np.array(values).reshape(len(records),-1));pred=scores>=threshold
        by_class={c:{'n':sum(r['category']==c for r in records),'false_wakes':int(sum(p and r['category']==c for p,r in zip(pred,records)))} for c in manifest['categories']}
        report['models'].append({'id':name,'threshold':threshold,'false_wakes':int(pred.sum()),'negative_clips':len(pred),'false_positive_rate':float(pred.mean()),'by_class':by_class,'seconds':time.perf_counter()-start})
        (ROOT/'artifacts/improvement/room-background-test.json').write_text(json.dumps(report,indent=2));print(report['models'][-1],flush=True)
    # The room variant remains a candidate: complete EDTH train/tune/validation metrics.
    clips,rows=lif.read_dataset(Path.home()/'Downloads/EDTH Hackathon 2026.zip');allrows=rows['train']+rows['valid']
    waves=np.stack([lif.read_wav(io.BytesIO(clips[r['audio']])) for r in allrows]);y=np.array([r['has_drone_audio'] for r in allrows],bool)
    fit,tune=lif.split_training(torch.tensor(y[:276],dtype=torch.float32),42)
    c=torch.load(ROOT/'audio_detector/out/drone_lif_250ms_room.pt',weights_only=True);net=lif.AudioLIF().eval();net.load_state_dict(c['model']);values=[]
    chunks=np.stack([waves[:,s:s+4000] for s in range(0,76001,1600)],1)
    with torch.inference_mode():
        for batch in np.array_split(chunks.reshape(-1,4000),128):values.extend(net(fast_lif.Features()(batch)).sigmoid().tolist())
    scores=temporal_score(np.array(values).reshape(332,-1))
    report['room_candidate_edth']={s:metrics(scores[idx],y[idx],c['threshold']) for s,idx in [('train',fit.numpy()),('tuning',tune.numpy()),('validation',np.arange(276,332))]}
    (ROOT/'artifacts/improvement/room-background-test.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
