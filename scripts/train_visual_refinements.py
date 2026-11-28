"""CPU refinements using only the supplied EDTH training split."""
from pathlib import Path
import argparse,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main(args):
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    folder=ROOT/'artifacts/improvement';folder.mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(ROOT/'artifacts/visual-training/cache/ultralytics')
    os.environ['HF_HOME']=str(ROOT/'artifacts/visual-training/cache/huggingface')
    os.environ['RF_HOME']=str(ROOT/'artifacts/visual-training/cache/rfdetr')
    started=time.perf_counter()
    if args.model=='yolo':
        from ultralytics import YOLO
        import ultralytics.utils.torch_utils as utils
        utils.NUM_THREADS=2
        model=YOLO(str(ROOT/'models/visual-replay/yolo-bytetrack/drone-yolo26n.pt'))
        model.train(data=str(ROOT/'artifacts/visual-training/yolo/dataset.yaml'),epochs=8,imgsz=512,
          batch=4,workers=0,device='cpu',project=str(folder),name='yolo26-refined',exist_ok=True,
          seed=42,deterministic=True,plots=False,amp=False,optimizer='AdamW',lr0=.0003,
          weight_decay=.001,freeze=10,mosaic=0,close_mosaic=0,scale=.2,translate=.05,
          patience=3,save_period=1)
    else:
        from rfdetr import RFDETRNano
        model=RFDETRNano.from_checkpoint(str(ROOT/'models/visual-replay/rfdetr-iou/drone-rfdetr-nano.pth'),
          trust_checkpoint=True,device='cpu',freeze_encoder=True,group_detr=1)
        print('RF config',model.model_config.model_dump(),flush=True)
        model.train(dataset_dir=str(ROOT/'artifacts/visual-training/dataset'),output_dir=str(folder/'rfdetr-refined'),
          epochs=3,batch_size=2,grad_accum_steps=2,lr=.00005,lr_encoder=0.,weight_decay=.001,
          num_workers=0,device='cpu',seed=42,resolution=384,multi_scale=False,expanded_scales=False,
          run_test=False,use_ema=False,early_stopping=False,tensorboard=False,wandb=False,
          class_names=['drone','airplane','helicopter'])
    print(json.dumps({'model':args.model,'seconds':time.perf_counter()-started,'complete':True}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['yolo','rfdetr']);main(p.parse_args())
