"""Warm CPU latency, measured after training jobs end; no power estimates."""
from pathlib import Path
import sys,json,time
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.config import get_settings
from backend.replay.recorded_replay import ReplayVision,RFDETRReplayVision,yolov8_settings
from audio_detector import fast_lif,model_suite,trigger_snn,train_lif_audio
def main():
 torch.set_num_threads(2);settings=get_settings();report=json.loads((ROOT/'artifacts/model-audit.json').read_text());timing={'threads':2,'note':'Warm local CPU latency on sample inputs, measured with training stopped. Capture/window time is separate; no wattage measured.','audio':{},'visual':{}}
 audio=train_lif_audio.read_wav(str(ROOT/'media/sample.wav'))
 for name in report['dashboard_selection']['audio']:
  run=(lambda:fast_lif.predict(audio[:4000])) if name=='lif250' else (lambda:trigger_snn.predict(audio[:4000],'trigger250')) if name=='trigger250' else (lambda:model_suite.predict_window('eff500',audio[:8000]))
  run();times=[]
  for _ in range(30):t=time.perf_counter();run();times.append((time.perf_counter()-t)*1000)
  timing['audio'][name]={'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'samples':len(times)}
  next(m for m in report['audio'] if m['id']==name)['mean_window_ms']=float(np.mean(times))
 data=json.loads((ROOT/'artifacts/visual-training/dataset/valid/_annotations.coco.json').read_text());images=[np.asarray(Image.open(ROOT/'artifacts/visual-training/dataset/valid'/im['file_name']).convert('RGB')) for im in data['images'][::42]][:10]
 for name in ['yolov8','yolo','rfdetr','rfdetr-quality']:
  config=settings.model_copy(update={'rfdetr_refinement_mode':'anchored' if name=='rfdetr-quality' else 'none'})
  vision=RFDETRReplayVision(config) if name.startswith('rfdetr') else ReplayVision(yolov8_settings(config) if name=='yolov8' else config)
  import cv2
  vision.boxes(cv2.cvtColor(images[0],cv2.COLOR_RGB2BGR),images[0].shape[1],images[0].shape[0],1,False);torch.set_num_threads(2);times=[]
  for im in images:
   t=time.perf_counter();vision.boxes(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),im.shape[1],im.shape[0],1,False);times.append((time.perf_counter()-t)*1000)
  timing['visual'][name]={'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'samples':len(times),'includes_tracker':True}
  if name!='rfdetr-quality':next(m for m in report['visual'] if m['pipeline']==name)['mean_inference_ms']=float(np.mean(times))
 (ROOT/'artifacts/improvement/warm-latency.json').write_text(json.dumps(timing,indent=2));p=ROOT/'artifacts/model-audit.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2));t.replace(p);print(json.dumps(timing,indent=2))
if __name__=='__main__':main()
