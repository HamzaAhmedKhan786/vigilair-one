"""Combine measured results and benchmark warm single-window acoustic inference."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_detector import model_suite,train_lif_audio as lif

def main():
    torch.set_num_threads(4)
    path=ROOT/'artifacts'/'model-comparison.json';report=json.loads(path.read_text())
    v8=json.loads((ROOT/'artifacts'/'visual-training'/'yolov8-evaluation.json').read_text())
    report['visual']=[v8]+[r for r in report['visual'] if r['pipeline']!='yolov8']
    report['visual_protocol']['checkpoint_sha256']['drone-yolov8n.pt']=v8['checkpoint_sha256']
    report['source_repository']='https://github.com/Sumesh18/Acoustic_and_Visual_Processing_Drone'
    report['adaptation_note']='Architecture comparison on supplied EDTH data. Frozen acoustic backbones with new 3-seed heads; balanced-class and 5-second variants are local adaptations. This does not reproduce the reference external-data augmentation or release weights. Visual architectures start from official general-purpose pretraining; all have one epoch of EDTH training.'
    samples=lif.read_wav(str(ROOT/'media'/'sample.wav'))
    network,_=lif.load_audio_model(ROOT/'audio_detector'/'out'/'drone_lif.pt')
    for row in report['audio']:
        n=row['window_s']*16000
        def infer():
            if row['id']=='lif':return lif.score_audio_windows(network,samples)
            return model_suite.predict_window(row['id'],samples[:n])
        infer();times=[]
        for i in range(12):
            start=time.perf_counter();infer();times.append((time.perf_counter()-start)*1000)
        row.setdefault('feature_extraction_batch2_ms',row['mean_window_ms'])
        row['mean_window_ms']=float(np.mean(times));row['median_window_ms']=float(np.median(times))
        row['latency_samples']=len(times)
        print(row['id'],round(row['mean_window_ms'],2),'ms',flush=True)
    report['audio_protocol']['latency']='Warm end-to-end feature extraction plus all heads, batch 1, CPU Torch 4 threads, 12 repeated windows, excluding initialization. Pair/triple execute their members sequentially.'
    report['checkpoint_sha256']={}
    for f in [ROOT/'audio_detector'/'out'/'drone_lif.pt',*(ROOT/'audio_detector'/'out'/'suite').glob('*.pt')]:
        with f.open('rb') as stream:report['checkpoint_sha256'][str(f.relative_to(ROOT))]=hashlib.file_digest(stream,'sha256').hexdigest()
    report['completed']=True
    path.write_text(json.dumps(report,indent=2))
    print('Saved',path,flush=True)
if __name__=='__main__':main()
