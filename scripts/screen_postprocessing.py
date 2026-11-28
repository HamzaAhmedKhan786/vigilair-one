"""Cached-output experiments: class-conflict rejection and duplicate suppression."""
from pathlib import Path
import sys,json,contextlib,io
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'artifacts/visual-training'))
from backend.sensors.small_object_refinement import overlap,merge
from evaluate_samples import summarize
from scripts.audit_visual_models import binary

def cleanup(detections,mode):
    if mode in ('exclusive','exclusive-nms'):
        other=[p for p in detections if p['class_id']!=0]
        detections=[p for p in detections if p['class_id']!=0 or not any(q['confidence']>p['confidence'] and overlap(q['bbox_xyxy'],p['bbox_xyxy'])>=.5 for q in other)]
    return merge(detections) if mode in ('nms','exclusive-nms') else detections

def evaluate(source,truth,mode,name):
    data=json.loads(truth.read_text());by_image={i['id']:[] for i in data['images']}
    for p in json.loads(source.read_text()):
        if p['image_id'] not in by_image:continue
        x,y,w,h=p['bbox'];by_image[p['image_id']].append(dict(class_id=p['category_id'],confidence=p['score'],bbox_xyxy=[x,y,x+w,y+h]))
    predictions=[];presence=[];labels=[];gtids={a['image_id'] for a in data['annotations'] if a['category_id']==0}
    for im in data['images']:
        ds=cleanup(by_image[im['id']],mode);presence.append(any(p['class_id']==0 and p['confidence']>=.25 for p in ds));labels.append(im['id'] in gtids)
        for p in ds:
            l,t,r,b=p['bbox_xyxy'];predictions.append(dict(image_id=im['id'],category_id=p['class_id'],score=p['confidence'],bbox=[l,t,r-l,b-t]))
    with contextlib.redirect_stdout(io.StringIO()):m=summarize(truth,predictions)
    return {'candidate':name,'postprocess':mode,'splits':{'validation':{'boxes':m,'image_presence':binary(presence,labels)}}},predictions

def main():
    folder=ROOT/'artifacts/improvement';results=[]
    source=ROOT/'artifacts/model-audit/rfdetr-valid-predictions.json'
    for mode in ['nms','exclusive','exclusive-nms']:
        dev,_=evaluate(source,folder/'development-sample.coco.json',mode,'baseline-'+mode)
        row,pred=evaluate(source,ROOT/'artifacts/visual-training/dataset/valid/_annotations.coco.json',mode,'rfdetr-'+mode)
        row['development_sample']=dev['splits']['validation'];row['weights']='models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx';row['resolution']=384;row['refinement']='none'
        (folder/f'rfdetr-{mode}-valid-predictions.json').write_text(json.dumps(pred));(folder/f'rfdetr-{mode}-evaluation.json').write_text(json.dumps(row,indent=2));results.append(row);print(json.dumps(row),flush=True)
    (folder/'postprocess-screen.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
