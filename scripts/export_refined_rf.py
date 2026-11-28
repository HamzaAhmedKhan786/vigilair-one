from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 import torch
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 from rfdetr import RFDETRNano
 source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
 model=RFDETRNano.from_checkpoint(str(source),trust_checkpoint=True,device='cpu')
 exported=model.export(output_dir=str(out),shape=(384,384),batch_size=1,dynamic_batch=False,verbose=False)
 (out/'export.json').write_text(json.dumps({'checkpoint':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'onnx':str(exported)},indent=2));print(exported,flush=True)
if __name__=='__main__':main()
