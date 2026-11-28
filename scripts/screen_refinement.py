"""Screen inference-scale variants on a declared development sample only."""
from pathlib import Path
import sys,json,time,contextlib,io
from collections import defaultdict
import numpy as np
from PIL import Image
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'artifacts/visual-training'))
from backend.model_integration.visual import RFDETRNanoModel
from backend.sensors.small_object_refinement import refine
from evaluate_samples import summarize

def main():
    folder=ROOT/'artifacts/improvement';truthpath=ROOT/'artifacts/visual-training/dataset/valid/_annotations.coco.json'
    data=json.loads(truthpath.read_text());groups=defaultdict(list)
    # Baseline full-validation results were already observed; this is development, not a fresh test set.
    for im in data['images']:
        if im.get('video_id') in [15,17,19,21]:groups[im['video_id']].append(im)
    selected=[]
    for group in groups.values():
        for i in np.linspace(0,len(group)-1,min(10,len(group)),dtype=int):selected.append(group[i])
    ids={i['id'] for i in selected};sample=dict(data,images=selected,annotations=[a for a in data['annotations'] if a['image_id'] in ids])
    samplepath=folder/'development-sample.coco.json';samplepath.write_text(json.dumps(sample))
    def factory(p):
        o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.add_session_config_entry('session.intra_op.allow_spinning','0')
        return ort.InferenceSession(str(p),sess_options=o,providers=['CPUExecutionProvider'])
    model=RFDETRNanoModel(ROOT/'models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx',('drone','airplane','helicopter'),session_factory=factory)
    predict=lambda image:model.predict_frame(image,confidence=.001)['detections']
    full_cache={};results=[]
    for mode in ['baseline','roi','quad']:
        predictions=[];times=[]
        for i,im in enumerate(selected):
            rgb=np.asarray(Image.open(truthpath.parent/im['file_name']).convert('RGB'));started=time.perf_counter()
            if mode=='baseline':d=predict(rgb);full_cache[im['id']]=d
            else:d=refine(rgb,predict,mode,full_cache[im['id']])
            times.append((time.perf_counter()-started)*1000)
            for p in d:
                l,t,r,b=p['bbox_xyxy'];predictions.append({'image_id':im['id'],'category_id':p['class_id'],'score':p['confidence'],'bbox':[l,t,r-l,b-t]})
            if i%10==0:print(mode,i,'/',len(selected),flush=True)
        with contextlib.redirect_stdout(io.StringIO()):metrics=summarize(samplepath,predictions)
        row={'mode':mode,'images':len(selected),'mean_incremental_ms':float(np.mean(times)),**metrics};results.append(row)
        (folder/f'{mode}-dev-predictions.json').write_text(json.dumps(predictions))
        (folder/'refinement-screen.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
    print('Finished refinement screening',flush=True)
if __name__=='__main__':main()
