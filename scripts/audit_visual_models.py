"""Evaluate fit/validation image presence and drone box metrics consistently."""
from pathlib import Path
import sys,json,time,hashlib,contextlib,io
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'artifacts'/'visual-training'))
from evaluate_samples import summarize

def binary(pred,truth):
    pred=np.asarray(pred,bool);truth=np.asarray(truth,bool)
    tp=int((pred&truth).sum());tn=int((~pred&~truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
    recall=tp/max(1,tp+fn);specificity=tn/max(1,tn+fp)
    return {'n':len(truth),'accuracy':(tp+tn)/len(truth),'precision':tp/max(1,tp+fp),'recall':recall,
      'f1':2*tp/max(1,2*tp+fp+fn),'specificity':specificity,'balanced_accuracy':(recall+specificity)/2,
      'false_positive_rate':fp/max(1,fp+tn),'false_negative_rate':fn/max(1,fn+tp),'tp':tp,'tn':tn,'fp':fp,'fn':fn}

def main():
    torch.set_num_threads(2)
    folder=ROOT/'artifacts'/'visual-training';out=ROOT/'artifacts'/'model-audit';out.mkdir(exist_ok=True)
    model_paths={'yolov8':ROOT/'models/visual-replay/yolov8-bytetrack/drone-yolov8n.pt',
      'yolo':ROOT/'models/visual-replay/yolo-bytetrack/drone-yolo26n.pt',
      'rfdetr':ROOT/'models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx'}
    report=[]
    for name,path in model_paths.items():
        print('Evaluating visual model',name,flush=True)
        if name=='rfdetr':
            import onnxruntime as ort
            from backend.model_integration.visual import RFDETRNanoModel
            def factory(p):
                opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
                return ort.InferenceSession(str(p),sess_options=opts,providers=['CPUExecutionProvider'])
            model=RFDETRNanoModel(path,('drone','airplane','helicopter'),session_factory=factory);model.load()
        else:
            from ultralytics import YOLO
            model=YOLO(str(path))
        splits={};timings=[]
        for split in ('train','valid'):
            truthpath=folder/'dataset'/split/'_annotations.coco.json';dataset=json.loads(truthpath.read_text())
            predictions=[];presence=[];labels=[];gtids={a['image_id'] for a in dataset['annotations'] if a['category_id']==0}
            for i,img in enumerate(dataset['images']):
                image=np.asarray(Image.open(truthpath.parent/img['file_name']).convert('RGB'))
                t=time.perf_counter()
                if name=='rfdetr':d=model.predict_frame(image,confidence=.001)['detections']
                else:
                    r=model.predict(image[:,:,::-1].copy(),device='cpu',imgsz=384,conf=.001,verbose=False)[0]
                    d=[{'class_id':int(c),'confidence':float(s),'bbox_xyxy':b} for c,s,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist())]
                if i:timings.append((time.perf_counter()-t)*1000)
                labels.append(img['id'] in gtids);presence.append(any(p['class_id']==0 and p['confidence']>=.25 for p in d))
                for p in d:
                    x,y,r,b=p['bbox_xyxy'];predictions.append({'image_id':img['id'],'category_id':p['class_id'],'score':p['confidence'],'bbox':[x,y,r-x,b-y]})
                if i%100==0:print(name,split,i,'/',len(dataset['images']),flush=True)
            with contextlib.redirect_stdout(io.StringIO()):boxes=summarize(truthpath,predictions)
            image_metrics=binary(presence,labels)
            splits['train' if split=='train' else 'validation']={'image_presence':image_metrics,'boxes':boxes,
              'images':len(dataset['images']),'drone_boxes':sum(a['category_id']==0 for a in dataset['annotations'])}
            (out/f'{name}-{split}-predictions.json').write_text(json.dumps(predictions))
        row={'pipeline':name,'name':{'yolo':'YOLO26n + ByteTrack','yolov8':'YOLOv8n + ByteTrack','rfdetr':'RF-DETR Nano + IoU'}[name],
          'splits':splits,'test':None,'test_note':'328 official test images have no ground-truth box labels.',
          'epochs':1,'confidence_cutoff':.25,'box_iou_cutoff':.5,'resolution':384,'threads':2,'mean_inference_ms':float(np.mean(timings)),
          'runtime':'ONNX Runtime CPU' if name=='rfdetr' else 'PyTorch CPU','model_mb':path.stat().st_size/1024**2,
          'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tracking_accuracy_measured':False}
        row.update(splits['validation']['boxes']);report.append(row)
        (out/'visual-audit.json').write_text(json.dumps(report,indent=2))
        print('Completed',name,json.dumps(splits['validation']),flush=True)
    print('Completed all visual model audits',flush=True)
if __name__=='__main__':main()
