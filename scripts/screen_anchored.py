"""Test candidate-conditioned localization refinement on declared development scenes."""
from pathlib import Path
import sys,json,time,contextlib,io
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'artifacts/visual-training'))
from backend.model_integration.visual import RFDETRNanoModel
from backend.sensors.small_object_refinement import refine
from evaluate_samples import summarize
def main():
 out=ROOT/'artifacts/improvement';truth=out/'development-sample.coco.json';data=json.loads(truth.read_text());preds=[];times=[]
 model=RFDETRNanoModel(ROOT/'models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx',('drone','airplane','helicopter'))
 cache=json.loads((out/'baseline-dev-predictions.json').read_text())
 for i,im in enumerate(data['images']):
  full=[]
  for p in cache:
   if p['image_id']==im['id']:
    x,y,w,h=p['bbox'];full.append(dict(class_id=p['category_id'],class_name=('drone','airplane','helicopter')[p['category_id']],confidence=p['score'],bbox_xyxy=[x,y,x+w,y+h]))
  rgb=np.asarray(Image.open(ROOT/'artifacts/visual-training/dataset/valid'/im['file_name']).convert('RGB'));t=time.perf_counter()
  ds=refine(rgb,lambda im:model.predict_frame(im,confidence=.001)['detections'],'anchored',full);times.append((time.perf_counter()-t)*1000)
  for p in ds:
   l,t,r,b=p['bbox_xyxy'];preds.append(dict(image_id=im['id'],category_id=p['class_id'],score=p['confidence'],bbox=[l,t,r-l,b-t]))
  if i%10==0:print(i,'/',len(data['images']),flush=True)
 with contextlib.redirect_stdout(io.StringIO()):metrics=summarize(truth,preds)
 (out/'anchored-dev-predictions.json').write_text(json.dumps(preds));row=dict(mode='anchored',images=len(data['images']),mean_incremental_ms=float(np.mean(times)),**metrics)
 (out/'anchored-screen.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
