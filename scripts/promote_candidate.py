"""Select an evaluated checkpoint, preserve baseline, and bind runtime to its hash."""
from pathlib import Path
import json,hashlib,shutil,re,argparse
ROOT=Path(__file__).resolve().parents[1]
def main(a):
    report=json.loads((ROOT/'artifacts/model-audit.json').read_text());evaluation=json.loads((ROOT/a.evaluation).read_text())
    v=evaluation['splits']['validation']['boxes'];base=json.loads((ROOT/'artifacts/improvement/baseline-model-audit.json').read_text());old=next(m for m in base['visual'] if m['pipeline']==a.pipeline)
    assert v['drone_AP50']>old['splits']['validation']['boxes']['drone_AP50'],'Candidate does not improve baseline AP50'
    source=ROOT/evaluation['weights'];assert hashlib.sha256(source.read_bytes()).hexdigest()==evaluation['sha256']
    rf=a.pipeline=='rfdetr';dest=ROOT/('models/visual-replay/rfdetr-iou/drone-rfdetr-nano-refined.onnx' if rf else 'models/visual-replay/yolo-bytetrack/drone-yolo26n-refined.pt')
    shutil.copy2(source,dest);digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    env=ROOT/'.env';text=env.read_text(encoding='utf-8')
    values={'RFDETR_ONNX_PATH':dest.relative_to(ROOT).as_posix(),'RFDETR_ONNX_SHA256':digest,'RFDETR_POSTPROCESS':evaluation.get('postprocess','none')} if rf else {'REPLAY_VISUAL_WEIGHTS':dest.relative_to(ROOT).as_posix(),'REPLAY_VISUAL_WEIGHTS_SHA256':digest,'REPLAY_VISUAL_IMAGE_SIZE':str(evaluation['resolution'])}
    for k,value in values.items():
        if re.search(rf'(?m)^{k}=',text):text=re.sub(rf'(?m)^{k}=.*$',lambda m:f'{k}={value}',text)
        else:text+='\n'+f'{k}={value}'+'\n'
    env.write_text(text,encoding='utf-8')
    if a.checkpoint:shutil.copy2(ROOT/a.checkpoint,ROOT/'models/visual-replay/rfdetr-iou/drone-rfdetr-nano-refined.pth')
    m=next(m for m in report['visual'] if m['pipeline']==a.pipeline)
    splits=evaluation['splits'].copy();splits.setdefault('train',None);splits['test']=None
    for name,data in splits.items():
        if data:data.update(images=data['image_presence']['n'],drone_boxes=276 if name=='validation' else 592)
    m.update(name=('RF-DETR Nano + IoU · refined' if rf else 'YOLO26n + ByteTrack · refined'),splits=splits,epochs=a.epochs,
        resolution=evaluation['resolution'],refinement=evaluation['refinement'],postprocess=evaluation.get('postprocess','none'),weights=dest.relative_to(ROOT).as_posix(),
        checkpoint_sha256=digest,model_mb=dest.stat().st_size/1024**2,
        mean_inference_ms=splits['validation']['mean_inference_ms'],**v,
        improvement={'baseline_AP50':old['splits']['validation']['boxes']['drone_AP50'],'baseline_AP50_95':old['splits']['validation']['boxes']['drone_AP50_95'],
          'baseline_FP':old['splits']['validation']['boxes']['fp'],'baseline_FN':old['splits']['validation']['boxes']['fn'],
          'candidate':evaluation['candidate'],'validation_used_for_selection':True,'note':'Development validation used to compare variants; no labeled independent test available.'})
    p=ROOT/'artifacts/model-audit.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2));t.replace(p)
    print(json.dumps({'selected':a.pipeline,'AP50':v['drone_AP50'],'FP':v['fp'],'FN':v['fn'],'weights':dest.relative_to(ROOT).as_posix(),'sha256':digest}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pipeline',choices=['rfdetr','yolo'],required=True);p.add_argument('--evaluation',required=True);p.add_argument('--checkpoint');p.add_argument('--epochs',type=int,required=True);main(p.parse_args())
