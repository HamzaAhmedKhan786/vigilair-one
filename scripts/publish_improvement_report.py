"""Publish honest, reproducible tables and a source-linked research report."""
from pathlib import Path
import json,csv,html,hashlib,shutil,sys,math
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'artifacts/comparison-reports'

def main():
    report=json.loads((ROOT/'artifacts/model-audit.json').read_text());selection=json.loads((ROOT/'artifacts/dashboard-models.json').read_text())
    report['dashboard_selection']=selection
    room=ROOT/'artifacts/improvement/room-background-test.json'
    if room.exists():report['external_background_check']=json.loads(room.read_text())
    for m in report['audio']:
        for s in m.get('splits',{}).values():
            if s and s.get('n'):
                n=s['n'];p=(s['tp']+s['tn'])/n;z=1.95996398454;c=(p+z*z/(2*n))/(1+z*z/n);d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
                s['accuracy_ci95']={'low':c-d,'high':c+d,'confidence':.95,'method':'Wilson'}
        if room.exists():
            row=next((r for r in report['external_background_check']['models'] if r['id']==m['id']),None)
            if row:m['external_background_check']=row
    report['visual_protocol']['note']='Selected models may use different input resolutions or optional ROI refinement. Each row records its configuration. Validation has been used to compare experimental variants and is not an untouched final test.'
    report['visual_protocol']['accuracy_definition']='Binary image-presence accuracy is distinct from bounding-box AP and precision/recall. Confidence 0.25, box IoU 0.5; resolution and processing configuration are listed per model.'
    report['improvement_experiments']=[json.loads(f.read_text()) for f in sorted((ROOT/'artifacts/improvement').glob('*-evaluation.json'))]
    path=ROOT/'artifacts/model-audit.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(path)
    (ROOT/'artifacts/model-audit/audio-audit.json').write_text(json.dumps(report['audio'],indent=2))
    (ROOT/'artifacts/model-audit/visual-audit.json').write_text(json.dumps(report['visual'],indent=2))
    OUT.mkdir(exist_ok=True);(OUT/'model-comparison.json').write_text(json.dumps(report,indent=2))
    shortlisted={**report,'audio':[m for m in report['audio'] if m['id'] in selection['audio']],'visual':[m for m in report['visual'] if m['pipeline'] in selection['visual']]}
    shortlisted['audio'].sort(key=lambda m:-m['splits']['validation']['f1'])
    shortlisted['visual'].sort(key=lambda m:-m['splits']['validation']['boxes']['drone_AP50'])
    (OUT/'selected-models.json').write_text(json.dumps(shortlisted,indent=2))
    for filename,models in [('listening-model-comparison.csv',report['audio']),('selected-listening-models.csv',shortlisted['audio'])]:
        with (OUT/filename).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['model','split','n','accuracy_percent','precision_percent','recall_percent','f1_percent','tp','tn','fp','fn','FPR_percent','FNR_percent','balanced_accuracy_percent','ROC_AUC_percent','average_precision_percent','window_ms','compute_ms','size_MB','note'])
            for m in models:
                for split in ['train','tuning','validation','test']:
                    s=m.get('splits',{}).get(split) or {};pct=lambda k:round(s[k]*100,3) if s.get(k) is not None else None
                    w.writerow([m['name'],split,s.get('n'),*[pct(k) for k in ['accuracy','precision','recall','f1']],*[s.get(k) for k in ['tp','tn','fp','fn']],*[pct(k) for k in ['false_positive_rate','false_negative_rate','balanced_accuracy','roc_auc','average_precision']],m['window_s']*1000,m.get('mean_window_ms'),m.get('model_mb'),m.get('validation_warning') or ('Unlabeled official test' if split=='test' else '')])
    with (OUT/'visual-model-comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['model','split','presence_accuracy_percent','AP50_percent','AP50_95_percent','precision_percent','recall_percent','F1_percent','TP_boxes','FP_boxes','FN_boxes','image_FPR_percent','image_FNR_percent','resolution','compute_ms','selected_epochs','refinement','class_processing'])
        for m in shortlisted['visual']:
            for split in ['train','validation','test']:
                s=m.get('splits',{}).get(split) or {};p=s.get('image_presence',{});b=s.get('boxes',{});pct=lambda v:round(v*100,3) if v is not None else None
                w.writerow([m['name'],split,pct(p.get('accuracy')),*[pct(b.get(k)) for k in ['drone_AP50','drone_AP50_95','drone_precision_at_025','drone_recall_at_025','drone_f1_at_025']],*[b.get(k) for k in ['tp','fp','fn']],pct(p.get('false_positive_rate')),pct(p.get('false_negative_rate')),m.get('resolution'),m.get('mean_inference_ms'),m.get('epochs'),m.get('refinement','none'),m.get('postprocess','none')])
    pct=lambda x:'Unavailable' if x is None else f'{100*x:.1f}%'
    def table(headers,rows):return '<table><tr>'+''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    audio_rows=[]
    for m in shortlisted['audio']:
        v=m['splits']['validation'];audio_rows.append([m['name'],pct(m['splits']['train']['accuracy']),pct(v['accuracy']),pct(v['precision']),pct(v['recall']),pct(v['f1']),v['fp'],v['fn'],f"{m['window_s']*1000:.0f} ms"])
    visual_rows=[]
    for m in shortlisted['visual']:
        v=m['splits']['validation']['boxes'];visual_rows.append([m['name'],pct(v['drone_AP50']),pct(v['drone_AP50_95']),pct(v['drone_precision_at_025']),pct(v['drone_recall_at_025']),v['fp'],v['fn'],m.get('resolution')])
    candidates=[]
    for f in sorted((ROOT/'artifacts/improvement').glob('*-evaluation.json')):
        d=json.loads(f.read_text());v=d.get('splits',{}).get('validation',{}).get('boxes',{})
        candidates.append([d['candidate'],pct(v.get('drone_AP50')),pct(v.get('drone_AP50_95')),pct(v.get('drone_precision_at_025')),pct(v.get('drone_recall_at_025')),pct(v.get('drone_f1_at_025')),v.get('fp'),v.get('fn'),f"{d.get('refinement','none')} / {d.get('postprocess','none')}"])
    sources=[('RF-DETR training and checkpoint guidance','https://rfdetr.roboflow.com/learn/train/'),('SAHI: sliced inference for small objects','https://arxiv.org/abs/2202.06934'),('EfficientAT official implementation and AudioSet weights','https://github.com/fschmid56/EfficientAT'),('DUT Anti-UAV dataset and study','https://github.com/wangdongdut/DUT-Anti-UAV'),('Det-Fly drone-target images','https://github.com/Jake-WU/Det-Fly'),('Drone-vs-Bird challenge study','https://www.iti.gr/iti/wp-content/uploads/m-files/document/publications/sensors-21-02824-v2.pdf'),('ESC-50 household audio and attribution','https://github.com/karolpiczak/ESC-50'),('MMAUD synchronized audio/camera data','https://ntu-aris.github.io/MMAUD/'),('UAV acoustic localization with GPS recordings','https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/')]
    body='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Vigilair model improvement research</title><style>body{max-width:1200px;margin:40px auto;padding:0 24px;font:16px/1.55 system-ui;color:#172334}h1,h2{line-height:1.2}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{border:1px solid #c8d4e0;padding:9px;text-align:left}th{background:#e8f1f8}a{color:#075b9a}.note{background:#fff4dc;padding:18px;border-left:4px solid #d78b00}</style><h1>Vigilair: measured improvements and practical model choices</h1><p>Local EDTH semester-project evaluation, 28 November 2026. The dashboard shows three listeners and three visual detector families. Full JSON/CSV preserves all earlier candidates.</p><h2>Why RF-DETR struggles on this data</h2><p>The supplied visual set has 859 training and 422 validation images. At the original 384-pixel input, 239 of 276 validation drone boxes (86.6%) have a longest side under 16 pixels; the median is 7.7 pixels, compared with 24 pixels in training. Source video IDs are disjoint between training and validation. This creates a large target-scale and scene shift. The original RF-DETR already achieved 90.4% training AP50 but 40.9% validation AP50: more fitting alone does not guarantee better unseen-scene performance.</p><p>Research-informed experiments include extra RF-DETR decoder/head fine-tuning with a frozen encoder and a smaller learning rate, YOLO26n fine-tuning at 512 pixels, and bounded crop/detect/merge inference. The crop method follows the slicing principle described by SAHI; it is a local implementation, not an installation of the SAHI package. ROI mode refines at most two candidate crops and merges duplicate detections. It can improve tiny-target detail but requires up to three detector calls and can add false positives.</p><h2>Three short-window listeners</h2>'''
    body+=table(['Model','Train accuracy','Validation accuracy','Precision','Recall','F1','FP / 43 negatives','FN / 13 positives','Input window'],audio_rows)
    body+='''<p>The 500 ms EfficientAT variant was newly trained with three classification heads over a frozen AudioSet backbone. The two SNNs use 250 ms input. Scores refresh from new audio every 100 ms when the previous request completes; input collection, sustained confirmation and model/request compute are separate delays. Raw sigmoid values are not calibrated probabilities. Microphone background calibration remains necessary before automatic audio wake.</p><h2>Three visual detector families</h2>'''
    body+=table(['Model','Validation AP50','AP50–95','Box precision','Box recall','FP boxes','FN boxes','Input size'],visual_rows)
    body+='<p>Box precision/recall use confidence 0.25 and IoU 0.5. AP50 evaluates ranked localized boxes and is distinct from image-presence accuracy. IoU/ByteTrack tracking is connected but IDF1/HOTA has not been established.</p><h2>Improvement experiments</h2>'
    body+='<p>A class-conflict check rejects a drone box when an overlapping non-drone class has a higher score (IoU at least 0.5). This adds no detector pass. It reduced airplane/helicopter-video false alarms on the supplied validation data. A real drone overlapping a stronger alternative-class prediction can also be rejected, so this does not establish perfect field performance. The selected configuration is recorded in JSON. The crop checkbox uses anchored refinement: a small coarse query is replaced only by a stronger nearby crop prediction, rather than appending every crop detection.</p>'
    body+=table(['Candidate','AP50','AP50–95','Precision','Recall','F1','FP boxes','FN boxes','Crops / class check'],candidates)
    if room.exists():
        r=json.loads(room.read_text());body+='<h2>Held-out household backgrounds</h2>'+table(['Model','False wakes / 64 clips','False-positive rate'],[[m['id'],f"{m['false_wakes']} / 64",pct(m['false_positive_rate'])] for m in r['models']])
        body+='<p>ESC-50: 320 five-second recordings from eight household categories. Folds 1–4 supplied 256 negative training clips for a separate LIF experiment; fold 5 supplied 64 held-out negatives. The room-trained variant reduced false wakes but lost EDTH drone recall, so the original active LIF is retained. This negative-only check cannot measure drone recall or full drone-detection test accuracy. Pretraining-source overlap cannot be excluded. ESC-50 attribution and CC BY-NC terms are preserved locally. No actual user-room recording was used.</p>'
    body+='''<h2>Relevant additional datasets</h2><ul><li><b>DUT Anti-UAV:</b> the closest next RGB source for ground-based drone-as-target detection and tracking. Preserve its source-video splits and map only true drone labels to the drone class. Inspect dataset terms before redistribution.</li><li><b>Drone-vs-Bird:</b> valuable bird confusers and distant RGB video; access may require its data-use process. No access request was sent.</li><li><b>Det-Fly:</b> useful additional drone silhouettes, but its air-to-air viewpoint differs from a fixed ground camera. Validate separately rather than assuming transfer.</li><li><b>MMAUD:</b> synchronized cameras and acoustic arrays match the eventual multimodal goal; data and sensor layouts are much larger than the current laptop demo. Multichannel array localization is a separate task from a mono microphone classifier.</li><li><b>UAV acoustic localization/GPS dataset:</b> useful for future calibrated acoustic localization experiments; its 24-channel input is not interchangeable with the present mono input.</li></ul><p>These additional drone datasets were researched, not downloaded or included in the reported training. VisDrone/UAVDT-style imagery of cars and people viewed from a drone is not a substitute for detecting a drone as the target.</p><h2>What will make the next improvement credible</h2><ol><li>Collect independent flight sessions at the intended camera resolution, range and weather, plus birds, planes, foliage, wires and empty sky. Add human-reviewed tight boxes, including tiny targets.</li><li>Split by recording session and source video before extracting images/windows. Prevent adjacent frames or overlapping audio crops crossing splits.</li><li>Collect microphone-specific no-drone environments and low-SNR positive passes. Train on mixtures at several gains/SNRs and keep entire sessions held out.</li><li>Choose the confidence threshold on tuning data for a declared false-alarm budget; evaluate recall at that budget. More recall generally costs more false alarms.</li><li>Use a GPU for a longer, early-stopped training study and measure latency on the actual deployment hardware. Audit temporal track identity using labeled video.</li></ol><p class="note">No model is perfect. The official 54 audio test clips and 328 visual test images lack labels, so their test accuracy is unavailable. The validation set has been used for variant comparison; these results are development estimates, not an untouched independent test. Training accuracy is resubstitution. Real microphone accuracy, watts consumed, geographic position accuracy and tracking identity accuracy remain unmeasured. Image hex cells are pixel-space zones, not longitude/latitude.</p><h2>Primary research sources</h2><ul>'''
    body+=''.join(f'<li><a href="{url}">{name}</a></li>' for name,url in sources)+'</ul></html>'
    (OUT/'drone-model-improvement-report.html').write_text(body,encoding='utf-8')
    shutil.copy2(OUT/'drone-model-improvement-report.html',ROOT/'docs/drone-model-improvement-report.html')
    if room.exists():shutil.copy2(room,OUT/'external-background-test.json')
    for name in ['dataset-diagnostics.json','visual-error-analysis.json','visual-operating-points.json','warm-latency.json']:
        f=ROOT/'artifacts/improvement'/name
        if f.exists():shutil.copy2(f,OUT/name)
    print('Published selected and full comparisons, external background check and research report.')
if __name__=='__main__':main()
