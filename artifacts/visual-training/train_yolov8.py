"""Train the reference YOLOv8n architecture from official COCO weights on EDTH.

We do not initialize from the repository's drone checkpoint, whose training data
are not independently documented. This preserves the supplied validation split.
"""
from pathlib import Path
import sys,os,json,time,hashlib
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(FOLDER))
from train_samples import prepare
from evaluate_samples import summarize

def main():
    from ultralytics import YOLO
    os.environ['YOLO_CONFIG_DIR']=str(FOLDER/'cache'/'ultralytics')
    os.environ['YOLO_AUTOINSTALL']='false'
    torch.set_num_threads(2)
    config,_=prepare(FOLDER)
    model=YOLO(str(ROOT/'models'/'visual-replay'/'yolov8-bytetrack'/'yolov8n-coco.pt'))
    model.train(data=str(config),epochs=1,imgsz=384,batch=4,workers=0,device='cpu',
      project=str(FOLDER/'runs'),name='yolov8',exist_ok=True,seed=42,deterministic=True,
      plots=False,amp=False,optimizer='AdamW',lr0=.0001,mosaic=0,close_mosaic=0)
    target=ROOT/'models'/'visual-replay'/'yolov8-bytetrack'/'drone-yolov8n.pt'
    import shutil
    shutil.copy2(FOLDER/'runs'/'yolov8'/'weights'/'best.pt',target)
    model=YOLO(str(target));truth=FOLDER/'dataset'/'valid'/'_annotations.coco.json'
    annotations=json.loads(truth.read_text());predictions=[];times=[]
    for index,image in enumerate(annotations['images']):
        pixels=np.asarray(Image.open(truth.parent/image['file_name']).convert('RGB'))
        start=time.perf_counter();r=model.predict(pixels[:,:,::-1].copy(),device='cpu',imgsz=384,conf=.001,verbose=False)[0]
        if index:times.append((time.perf_counter()-start)*1000)
        for category,score,box in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist()):
            x,y,right,bottom=box;predictions.append({'image_id':image['id'],'category_id':int(category),'score':score,'bbox':[x,y,right-x,bottom-y]})
        if index%50==0:print('YOLOv8 validation',index,'/',len(annotations['images']),flush=True)
    result=summarize(truth,predictions)
    result.update(pipeline='yolov8',epochs=1,validation_images=len(annotations['images']),confidence_cutoff=.25,
      box_iou_cutoff=.5,mean_inference_ms=float(np.mean(times)),runtime='PyTorch CPU, 2 threads',
      initialization='Official COCO YOLOv8n, matching the reference architecture; no reference drone weights',
      checkpoint_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (FOLDER/'yolov8-evaluation.json').write_text(json.dumps(result,indent=2))
    (FOLDER/'yolov8-predictions.json').write_text(json.dumps(predictions))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
