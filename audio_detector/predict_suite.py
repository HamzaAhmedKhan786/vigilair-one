"""Predict audio windows with any locally trained listening baseline."""
import argparse,json
from pathlib import Path
import torch
from . import model_suite,train_lif_audio as lif

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=['eff500','trigger-v1','trigger250','lif250','lif',*model_suite.VARIANTS,*model_suite.ENSEMBLES],default='lif')
    ap.add_argument('--wav',type=Path,required=True)
    args=ap.parse_args();torch.set_num_threads(4)
    samples=lif.read_wav(str(args.wav))
    if args.model in ('trigger-v1','trigger250'):
        from .trigger_snn import load,score_windows
        threshold=load(args.model)[1];windows=score_windows(samples,args.model)
    elif args.model=='lif250':
        from .fast_lif import predict,WINDOW_S
        windows=[]
        for start in range(0,max(0,len(samples)-4000)+1,1600):
            chunk=samples[start:start+4000]
            if len(chunk)<4000:continue
            score,threshold=predict(chunk);windows.append({'start_s':start/16000,'end_s':(start+4000)/16000,'score':score})
        if not windows:raise ValueError('Supply at least 250 ms of audio')
        from .fast_lif import confirm_windows
        windows=confirm_windows(windows,threshold)
    elif args.model=='lif':
        model,threshold=lif.load_audio_model(model_suite.ROOT/'audio_detector'/'out'/'drone_lif.pt')
        windows=lif.score_audio_windows(model,samples)
    else:
        threshold=model_suite.threshold(args.model);windows=model_suite.score_windows(args.model,samples)
    print(json.dumps({'model':args.model,'drone_sound_detected':any(w.get('flagged',w['score']>=threshold) for w in windows),
      'threshold':threshold,'windows':windows},indent=2))
if __name__=='__main__':main()
