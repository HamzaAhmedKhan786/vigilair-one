from pathlib import Path
from collections import Counter,defaultdict
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
report={}
for split in ['train','valid']:
    d=json.loads((ROOT/'artifacts/visual-training/dataset'/split/'_annotations.coco.json').read_text())
    images={i['id']:i for i in d['images']};sizes=[];groups=defaultdict(Counter)
    for a in d['annotations']:
        im=images[a['image_id']];groups[im.get('video_id','unknown')][a['category_id']]+=1
        if a['category_id']==0:
            _,_,w,h=a['bbox'];sizes.append(max(w*384/im['width'],h*384/im['height']))
    report[split]={'images':len(images),'classes':dict(Counter(a['category_id'] for a in d['annotations'])),
      'video_groups':{str(k):dict(v) for k,v in groups.items()},'drone_boxes':len(sizes),
      'max_side_under_16px_at_384':int(sum(s<16 for s in sizes)),
      'median_drone_side_at_384':float(np.median(sizes))}
(ROOT/'artifacts/improvement/dataset-diagnostics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
