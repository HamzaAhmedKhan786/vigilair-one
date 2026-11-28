"""Reproduce short CPU fine-tuning runs on the EDTH aircraft sample dataset."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def prepare(folder):
    dataset = folder / 'dataset'
    counts = {}
    for split in ('train', 'valid'):
        source = dataset / split / '_annotations.coco.json'
        labels = json.loads(source.read_text(encoding='utf-8'))
        for category in labels['categories']:
            if category['name'] == 'drone_air':
                category['name'] = 'drone'
        source.write_text(json.dumps(labels), encoding='utf-8')
        by_image = defaultdict(list)
        for box in labels['annotations']:
            by_image[box['image_id']].append(box)
        images = folder / 'yolo' / 'images' / split
        annotations = folder / 'yolo' / 'labels' / split
        images.mkdir(parents=True, exist_ok=True)
        annotations.mkdir(parents=True, exist_ok=True)
        for image in labels['images']:
            name = Path(image['file_name']).name
            target = images / name
            if not target.exists():
                shutil.copyfile(dataset / split / name, target)
            rows = []
            for box in by_image[image['id']]:
                x, y, w, h = box['bbox']
                if w <= 0 or h <= 0:
                    continue
                rows.append(f"{box['category_id']} {(x+w/2)/image['width']:.8f} {(y+h/2)/image['height']:.8f} {w/image['width']:.8f} {h/image['height']:.8f}")
            (annotations / (Path(name).stem + '.txt')).write_text('\n'.join(rows), encoding='utf-8')
        counts[split] = {'images': len(labels['images']), 'boxes': len(labels['annotations'])}
    configuration = folder / 'yolo' / 'dataset.yaml'
    configuration.write_text(f"path: {str((folder / 'yolo').resolve()).replace(chr(92), '/')}\ntrain: images/train\nval: images/valid\nnames: [drone, airplane, helicopter]\n", encoding='utf-8')
    return configuration, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pipeline', choices=['yolo', 'rfdetr'])
    parser.add_argument('--folder', type=Path, default=Path(__file__).parent)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    folder = args.folder.resolve()
    os.environ['YOLO_CONFIG_DIR'] = str(folder / 'cache' / 'ultralytics')
    os.environ['HF_HOME'] = str(folder / 'cache' / 'huggingface')
    os.environ['RF_HOME'] = str(folder / 'cache' / 'rfdetr')
    os.environ['TORCH_HOME'] = str(folder / 'cache' / 'torch')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    configuration, counts = prepare(folder)
    print(json.dumps({'pipeline': args.pipeline, 'dataset': counts, 'epochs': args.epochs}), flush=True)
    started = time.time()
    if args.pipeline == 'yolo':
        from ultralytics import YOLO
        model = YOLO('yolo26n.pt')
        result = model.train(data=str(configuration), epochs=args.epochs, imgsz=384, batch=4,
                             workers=0, device='cpu', project=str(folder / 'runs'), name='yolo',
                             exist_ok=True, seed=42, deterministic=True, plots=False, amp=False,
                             optimizer='AdamW', lr0=0.0001, mosaic=0, close_mosaic=0)
        metrics = result.results_dict
    else:
        from rfdetr import RFDETRNano
        import rfdetr.training as training
        from pytorch_lightning import Callback

        class ProgressCheckpoint(Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                if batch_idx % 100 == 0:
                    trainer.save_checkpoint(str(folder / 'runs' / 'rfdetr' / 'progress.ckpt'))
                    print(f'Saved progress checkpoint after batch {batch_idx + 1}', flush=True)

            def on_validation_start(self, trainer, module):
                trainer.save_checkpoint(str(folder / 'runs' / 'rfdetr' / 'pre-validation.ckpt'))
                print('Saved checkpoint before validation reporting', flush=True)

        build_trainer = training.build_trainer

        def trainer_with_progress(*args, **kwargs):
            return build_trainer(*args, **kwargs, extra_callbacks=[ProgressCheckpoint()])

        training.build_trainer = trainer_with_progress
        model = RFDETRNano(device='cpu')
        model.train(dataset_dir=str(folder / 'dataset'), output_dir=str(folder / 'runs' / 'rfdetr'),
                    epochs=args.epochs, batch_size=2, grad_accum_steps=2, lr=0.0001,
                    num_workers=0, device='cpu', seed=42, resolution=384, multi_scale=False,
                    expanded_scales=False, run_test=False, use_ema=False, early_stopping=False,
                    tensorboard=False, wandb=False, class_names=['drone', 'airplane', 'helicopter'])
        metrics = {'training_complete': True}
    output = folder / 'runs' / f'{args.pipeline}-summary.json'
    output.write_text(json.dumps({'pipeline': args.pipeline, 'epochs': args.epochs,
                                 'seconds': time.time()-started, 'dataset': counts,
                                 'metrics': metrics}, indent=2), encoding='utf-8')
    print(output.read_text(), flush=True)


if __name__ == '__main__':
    main()
