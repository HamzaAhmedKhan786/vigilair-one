"""Evaluate fitting images, publish filtered metrics, then activate the selected RF checkpoint."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_candidate import main as evaluate
from scripts.filter_candidate import main as filter_scores
from scripts.promote_candidate import main as promote
def main():
 c=json.loads((ROOT/'artifacts/improvement/selected-rf-candidate.json').read_text())
 evaluate(SimpleNamespace(kind='rfdetr',weights=c['weights'],name=c['source_name'],size=384,refine='none',postprocess='none',splits='train'))
 sys.argv=[sys.argv[0],c['source_name'],c['filter_name']];filter_scores()
 promote(SimpleNamespace(pipeline='rfdetr',evaluation=f"artifacts/improvement/{c['filter_name']}-evaluation.json",checkpoint=c['checkpoint'],epochs=c['epochs']))
 print('Completed selected RF train/validation audit and activation.',flush=True)
if __name__=='__main__':main()
