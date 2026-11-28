"""Evaluate the saved sample detectors on identical EDTH validation images."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def summarize(truth_path, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(str(truth_path))
    # COCO loading supports empty predictions when created as an indexed dataset.
    if predictions:
        predicted = truth.loadRes(predictions)
    else:
        predicted = COCO()
        predicted.dataset = dict(truth.dataset, annotations=[])
        predicted.createIndex()
    evaluator = COCOeval(truth, predicted, 'bbox')
    evaluator.params.catIds = [0]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    reference = {}
    for annotation in truth.dataset['annotations']:
        if annotation['category_id'] == 0:
            reference.setdefault(annotation['image_id'], []).append(annotation['bbox'])
    from scripts.replay_tools import iou
    tp = fp = fn = 0
    for image in truth.dataset['images']:
        boxes = reference.get(image['id'], []).copy()
        detections = sorted((p for p in predictions if p['image_id'] == image['id'] and p['category_id'] == 0
                             and p['score'] >= .25), key=lambda p: -p['score'])
        for detection in detections:
            x, y, w, h = detection['bbox']
            matches = [(iou([x,y,x+w,y+h], [a,b,a+c,b+d]), index) for index,(a,b,c,d) in enumerate(boxes)]
            overlap, index = max(matches, default=(0, None))
            if overlap >= .5:
                boxes.pop(index)
                tp += 1
            else:
                fp += 1
        fn += len(boxes)
    return {'drone_AP50': float(evaluator.stats[1]), 'drone_AP50_95': float(evaluator.stats[0]),
            'drone_precision_at_025': tp / max(1,tp+fp), 'drone_recall_at_025': tp / max(1,tp+fn),
            'drone_f1_at_025': 2*tp / max(1,2*tp+fp+fn), 'tp':tp,'fp':fp,'fn':fn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pipeline', choices=['yolo','rfdetr'])
    parser.add_argument('--project', required=True, type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    os.environ['HF_HOME'] = str(folder / 'cache' / 'huggingface')
    os.environ['RF_HOME'] = str(folder / 'cache' / 'rfdetr')
    os.environ['TORCH_HOME'] = str(folder / 'cache' / 'torch')
    os.environ['YOLO_CONFIG_DIR'] = str(folder / 'cache' / 'ultralytics')
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.project))
    annotations_path = folder / 'dataset' / 'valid' / '_annotations.coco.json'
    annotations = json.loads(annotations_path.read_text())
    if args.pipeline == 'yolo':
        from ultralytics import YOLO
        model = YOLO(str(folder / 'runs' / 'yolo' / 'weights' / 'best.pt'))
    else:
        from rfdetr import RFDETRNano
        checkpoint = folder / 'runs' / 'rfdetr' / 'checkpoint_best_regular.pth'
        model = RFDETRNano.from_checkpoint(str(checkpoint), trust_checkpoint=True, device='cpu')
        exported = model.export(output_dir=str(folder / 'runs' / 'rfdetr' / 'onnx'), shape=(384,384),
                                batch_size=1, dynamic_batch=False, verbose=False)
        (folder / 'runs' / 'rfdetr-export-path.txt').write_text(str(exported))
        from backend.model_integration.visual import RFDETRNanoModel
        model = RFDETRNanoModel(Path(exported), ('drone','airplane','helicopter'))
        model.load()
    predictions = []
    timings = []
    for index, image in enumerate(annotations['images']):
        path = folder / 'dataset' / 'valid' / image['file_name']
        pixels = np.asarray(Image.open(path).convert('RGB'))
        started = time.perf_counter()
        if args.pipeline == 'yolo':
            result = model.predict(pixels[:,:,::-1].copy(), device='cpu', imgsz=384, conf=.001, verbose=False)[0]
            detections = [{'class_id':int(category),'confidence':float(score),'bbox_xyxy':box}
                          for category,score,box in zip(result.boxes.cls.tolist(),result.boxes.conf.tolist(),result.boxes.xyxy.tolist())]
        else:
            detections = model.predict_frame(pixels, confidence=.001)['detections']
        if index:
            timings.append((time.perf_counter()-started)*1000)
        for detection in detections:
            x,y,right,bottom = detection['bbox_xyxy']
            predictions.append({'image_id':image['id'],'category_id':detection['class_id'],
                                'bbox':[x,y,right-x,bottom-y],'score':detection['confidence']})
        if index % 50 == 0:
            print(f"Evaluated {index+1}/{len(annotations['images'])}",flush=True)
    metrics = summarize(annotations_path,predictions)
    metrics.update(validation_images=len(annotations['images']),confidence_cutoff=.25,box_iou_cutoff=.5,
                   mean_inference_ms=float(np.mean(timings)),pipeline=args.pipeline,epochs=1)
    (folder / 'runs' / f'{args.pipeline}-predictions.json').write_text(json.dumps(predictions))
    (folder / 'runs' / f'{args.pipeline}-evaluation.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2),flush=True)


if __name__ == '__main__':
    main()
