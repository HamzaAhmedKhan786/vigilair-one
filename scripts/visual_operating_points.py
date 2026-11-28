from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.replay_tools import iou
def score(data,predictions,threshold):
    gt={im['id']:[] for im in data['images']}
    for a in data['annotations']:
        if a['category_id']==0:gt[a['image_id']].append(a['bbox'])
    ds={im['id']:[] for im in data['images']}
    for p in predictions:
        if p['category_id']==0 and p['score']>=threshold:ds[p['image_id']].append(p)
    tp=fp=fn=0
    for key,refs in gt.items():
        remaining=list(refs)
        for p in sorted(ds[key],key=lambda d:-d['score']):
            x,y,w,h=p['bbox'];v,j=max(((iou([x,y,x+w,y+h],[a,b,a+c,b+d]),i) for i,(a,b,c,d) in enumerate(remaining)),default=(0,None))
            if v>=.5:tp+=1;remaining.pop(j)
            else:fp+=1
        fn+=len(remaining)
    return {'confidence':threshold,'box_tp':tp,'box_fp':fp,'box_fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn)}
def main():
    data=json.loads((ROOT/'artifacts/visual-training/dataset/valid/_annotations.coco.json').read_text());report={}
    paths=[*sorted((ROOT/'artifacts/improvement').glob('*-valid-predictions.json')),*sorted((ROOT/'artifacts/model-audit').glob('*-valid-predictions.json'))]
    for f in paths:
        predictions=json.loads(f.read_text());report[f.stem]=[score(data,predictions,t) for t in [.1,.25,.5,.75]]
    (ROOT/'artifacts/improvement/visual-operating-points.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
