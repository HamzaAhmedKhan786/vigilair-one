"""Install the completed sample checkpoints and save their validation report."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--outputs', type=Path, required=True)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    runs = folder / 'runs'
    project = args.project.resolve()
    metrics = [json.loads((runs / f'{pipeline}-evaluation.json').read_text()) for pipeline in ('yolo','rfdetr')]
    export = Path((runs / 'rfdetr-export-path.txt').read_text())
    trained = [(runs/'yolo'/'weights'/'best.pt', project/'models'/'visual-replay'/'yolo-bytetrack'/'drone-yolo26n.pt'),
               (export, project/'models'/'visual-replay'/'rfdetr-iou'/'drone-rfdetr-nano.onnx'),
               (runs/'rfdetr'/'checkpoint_best_regular.pth',project/'models'/'visual-replay'/'rfdetr-iou'/'drone-rfdetr-nano.pth')]
    digests = {}
    for source,target in trained:
        target.parent.mkdir(parents=True,exist_ok=True)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f'A different checkpoint already exists at {target}')
        if not target.exists():
            shutil.copyfile(source,target)
        digests[target.name] = digest
    from dotenv import set_key
    values = {'REPLAY_VISUAL_WEIGHTS':'models/visual-replay/yolo-bytetrack/drone-yolo26n.pt',
              'REPLAY_VISUAL_WEIGHTS_SHA256':digests['drone-yolo26n.pt'],
              'RFDETR_ONNX_PATH':'models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx',
              'RFDETR_ONNX_SHA256':digests['drone-rfdetr-nano.onnx'],
              'RFDETR_CLASS_NAMES':'drone,airplane,helicopter'}
    for key,value in values.items():
        set_key(str(project/'.env'), key, value)
    report = {'date':'2026-11-28', 'description':'One-epoch CPU fine-tuning baselines on the supplied EDTH sample',
              'train_images':859, 'validation_images':422, 'validation_drone_boxes':276,
              'evaluation':'Drone-only COCO AP plus precision/recall/F1 at confidence 0.25 and box IoU 0.5',
              'tracking_accuracy_measured':False, 'models':metrics,'checkpoint_sha256':digests,
              'package_versions':{name:importlib.metadata.version(name) for name in ('torch','rfdetr','ultralytics','onnxruntime','pycocotools')}}
    args.outputs.mkdir(parents=True,exist_ok=True)
    report_path=args.outputs/'visual-model-results.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    for pipeline,dirname in (('yolo','yolo-bytetrack'),('rfdetr','rfdetr-iou')):
        shutil.copyfile(runs/f'{pipeline}-evaluation.json',project/'models'/'visual-replay'/dirname/'sample-validation.json')
    reproducible=project/'artifacts'/'visual-training'
    reproducible.mkdir(parents=True,exist_ok=True)
    shutil.copytree(folder/'dataset',reproducible/'dataset',dirs_exist_ok=True)
    for name in ('train_samples.py','evaluate_samples.py','collect_results.py'):
        shutil.copyfile(folder/name,reproducible/name)
    for name in ('yolo-summary.json','rfdetr-summary.json','yolo-predictions.json','rfdetr-predictions.json'):
        shutil.copyfile(runs/name,reproducible/name)
    for name in ('yolo-training.log','rfdetr-training.log','yolo-evaluation.log','rfdetr-evaluation.log'):
        shutil.copyfile(folder/name,reproducible/name)
    shutil.copyfile(report_path,reproducible/report_path.name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
