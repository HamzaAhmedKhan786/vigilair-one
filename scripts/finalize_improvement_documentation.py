from pathlib import Path
import json,csv,runpy
P=Path(__file__).resolve().parents[1]
def main():
 f=P/'artifacts/model-audit.json';r=json.loads(f.read_text(encoding='utf-8'))
 selected_rf=json.loads((P/'artifacts/improvement/selected-rf-candidate.json').read_text(encoding='utf-8'))
 for m in r['visual']:
  if m['pipeline']=='rfdetr':m['training']={'initial_checkpoint_epochs':1,'fine_tune_completed_epochs':3,'selected_fine_tune_epoch':selected_rf['selected_fine_tune_epoch'],'encoder_frozen':True,'training_query_groups':1,'learning_rate':.00005,'method':'Frozen encoder; three extra fine-tune epochs; selected best native validation checkpoint, then evaluated drone-only class-conflict rejection.'}
  elif m['pipeline']=='yolo':m['training']={'initial_checkpoint_epochs':1,'fine_tune_max_epochs':8,'fine_tune_completed_epochs':7,'selected_fine_tune_epoch':4,'frozen_backbone_layers':10,'learning_rate':.0003,'method':'512 px AdamW fine-tuning; early stopping after seven extra epochs; best checkpoint at extra epoch four.'}
  m['latency_method']='Warm CPU samples with tracker; two threads. Capture and request time excluded.'
 q=P/'artifacts/improvement/rfdetr-selected-quality-evaluation.json'
 if q.exists():r['optional_visual_modes']={'rfdetr_anchored':json.loads(q.read_text(encoding='utf-8'))}
 temp=f.with_suffix('.tmp');temp.write_text(json.dumps(r,indent=2),encoding='utf-8');temp.replace(f)
 summary={'baseline':json.loads((P/'artifacts/improvement/baseline-model-audit.json').read_text(encoding='utf-8'))['visual'],'selected':r['visual'],'optional_modes':r.get('optional_visual_modes',{}),'test_labels_available':False}
 (P/'artifacts/improvement/improvement-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 doc=P/'docs/MODELS_AND_DASHBOARD.md';s=doc.read_text(encoding='utf-8')
 s+='''

## Selected dashboard models, November 2026

Only LIF 250 ms, Trigger SNN 250 ms and EfficientAT 500 ms are offered for listening. The original linked five-second Trigger SNN and other candidates remain archived in the full benchmark download. The three visual families are RF-DETR Nano + IoU, YOLO26n + ByteTrack and the YOLOv8n baseline.

RF-DETR uses the selected refined ONNX checkpoint and a measured class-conflict check. YOLO26n uses the refined 512 px checkpoint. Original checkpoint files are preserved. The RF crop checkbox is optional, off by default, and uses anchored crop refinement followed by class-conflict rejection. Input resolution, postprocessing and weight hashes are included in the benchmark JSON and replay detector_config. The live visual loop polls for a fresh frame every 100 ms and allows one visual request at a time; slower models determine the actual update rate. Audio has a separate request lock.

The ESC-50 room-trained LIF is a separate experiment, not an automatic replacement: it reduced false positives but also reduced drone recall. Source attribution is in data/esc50-room/LICENSE and manifest.json. There is no recording of the actual user room in the benchmark. Calibrate three seconds of verified drone-free microphone background before automatic audio wake. Periodic visual safety checks are an independent optional backstop for missed audio cues.

Open docs/drone-model-improvement-report.html for the dataset analysis, experiment comparisons and primary sources. Validation was used for model selection. Official test labels are absent; test accuracy is unavailable. Image hex cells do not establish geographic coordinates.

Regenerate report files from the completed audit using Command Prompt in the project root:

```bat
.venv\\Scripts\\python.exe scripts\\publish_improvement_report.py
```

Default report destination: artifacts/comparison-reports/. Training scripts and experiment logs are in scripts/ and artifacts/improvement/. Training reruns change checkpoints; evaluate the new files before replacing the selected runtime weights and their .env checksums.
'''
 doc.write_text(s,encoding='utf-8')
 # Keep the old publication command from reverting the selected audit to old baseline results.
 (P/'scripts/finalize_audit.py').write_text('from pathlib import Path\nimport runpy\nrunpy.run_path(str(Path(__file__).with_name("publish_improvement_report.py")),run_name="__main__")\n',encoding='utf-8')
 print('Recorded training provenance, selected versions, optional crop mode and repeatable report command.')
if __name__=='__main__':main()
