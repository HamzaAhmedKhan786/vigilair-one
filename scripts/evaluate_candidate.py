"""Evaluate a candidate on complete labeled splits without modifying active models."""
from pathlib import Path
import sys,json,time,argparse,contextlib,io,hashlib
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'artifacts/visual-training'))
from evaluate_samples import summarize
from scripts.audit_visual_models import binary

def main(a):
    torch.set_num_threads(2)
    out=ROOT/'artifacts/improvement';path=ROOT/a.weights
    if a.kind=='rfdetr':
        from backend.model_integration.visual import RFDETRNanoModel
        from backend.small_object_refinement import refine
        model=RFDETRNanoModel(path,('drone','airplane','helicopter'),postprocess=a.postprocess if a.refine=='none' else 'none');model.load()
        def predict(rgb):
            full=model.predict_frame(rgb,confidence=.001)['detections']
            d=refine(rgb,lambda im:model.predict_frame(im,confidence=.001)['detections'],a.refine,full) if a.refine!='none' else full
            if a.refine!='none' and a.postprocess=='exclusive':
                from backend.small_object_refinement import reject_class_conflicts
                d=reject_class_conflicts(d)
            return d
    else:
        from ultralytics import YOLO
        import ultralytics.utils.torch_utils as utils
        utils.NUM_THREADS=2;model=YOLO(str(path))
        def predict(rgb):
            r=model.predict(rgb[:,:,::-1].copy(),device='cpu',imgsz=a.size,conf=.001,verbose=False)[0]
            torch.set_num_threads(2)
            return [dict(class_id=int(c),confidence=float(s),bbox_xyxy=b) for c,s,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist())]
    report={'candidate':a.name,'weights':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'resolution':a.size,'refinement':a.refine,'postprocess':a.postprocess,'splits':{}}
    previous=out/f'{a.name}-evaluation.json'
    if previous.exists():
        saved=json.loads(previous.read_text())
        if saved.get('sha256')==report['sha256'] and saved.get('refinement')==a.refine and saved.get('postprocess','none')==a.postprocess and saved.get('resolution')==a.size:report['splits']=saved['splits']
    for split in a.splits.split(','):
        truth=ROOT/f'artifacts/visual-training/dataset/{split}/_annotations.coco.json';data=json.loads(truth.read_text())
        predictions=[];times=[];presence=[];labels=[];ids={x['image_id'] for x in data['annotations'] if x['category_id']==0}
        for i,img in enumerate(data['images']):
            rgb=np.asarray(Image.open(truth.parent/img['file_name']).convert('RGB'));t=time.perf_counter();d=predict(rgb)
            if i:times.append((time.perf_counter()-t)*1000)
            presence.append(any(p['class_id']==0 and p['confidence']>=.25 for p in d));labels.append(img['id'] in ids)
            for p in d:
                l,t,r,b=p['bbox_xyxy'];predictions.append(dict(image_id=img['id'],category_id=p['class_id'],score=p['confidence'],bbox=[l,t,r-l,b-t]))
            if i%50==0:print(a.name,split,i,'/',len(data['images']),flush=True)
        with contextlib.redirect_stdout(io.StringIO()):boxes=summarize(truth,predictions)
        report['splits']['validation' if split=='valid' else split]={'boxes':boxes,'image_presence':binary(presence,labels),'mean_inference_ms':float(np.mean(times))}
        (out/f'{a.name}-{split}-predictions.json').write_text(json.dumps(predictions))
        (out/f'{a.name}-evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['splits']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['yolo','rfdetr'],required=True);p.add_argument('--weights',required=True);p.add_argument('--name',required=True);p.add_argument('--size',type=int,default=384);p.add_argument('--refine',default='none');p.add_argument('--postprocess',choices=['none','exclusive'],default='none');p.add_argument('--splits',default='valid');main(p.parse_args())
