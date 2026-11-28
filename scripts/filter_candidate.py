"""Re-score cached detector outputs using the same runtime class-conflict check."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.screen_postprocessing import evaluate
def main():
 source_name=sys.argv[1];name=sys.argv[2];folder=ROOT/'artifacts/improvement';source=json.loads((folder/f'{source_name}-evaluation.json').read_text());result={**source,'candidate':name,'postprocess':'exclusive','splits':{}}
 for split,data in source['splits'].items():
  disk='valid' if split=='validation' else split
  if split not in ['train','validation']:continue
  row,pred=evaluate(folder/f'{source_name}-{disk}-predictions.json',ROOT/f'artifacts/visual-training/dataset/{disk}/_annotations.coco.json','exclusive',name)
  result['splits'][split]={**row['splits']['validation'],'mean_inference_ms':data['mean_inference_ms'],'timing_note':'Reuses identical detector pass; final warm runtime benchmark includes conflict rejection.'}
  (folder/f'{name}-{disk}-predictions.json').write_text(json.dumps(pred),encoding='utf-8')
 (folder/f'{name}-evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result['splits'],indent=2),flush=True)
if __name__=='__main__':main()
