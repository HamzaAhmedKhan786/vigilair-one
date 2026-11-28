import React,{useEffect,useState} from 'react'

import {request} from './api'

const pct=v=>v==null?'—':`${(100*v).toFixed(1)}%`

const ms=v=>v==null?'—':`${v.toFixed(1)} ms`

const num=v=>v==null?'—':v

function download(name,data,type='application/json'){

 const blob=new Blob([typeof data==='string'?data:JSON.stringify(data,null,2)],{type}),url=URL.createObjectURL(blob),a=document.createElement('a')

 a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),60000)

}

function csv(data){

 const columns=['family','model','split','n','accuracy','precision','recall','f1','tp','tn','fp','fn','false_positive_rate','false_negative_rate','roc_auc','AP50','AP50_95','window_s','mean_ms']

 const rows=[]

 for(const m of data.audio??[])for(const split of ['train','tuning','validation','test']){

   const r=m.splits?.[split]??(split==='validation'?m:null)

   rows.push(['audio',m.name,split,r?.n,r?.accuracy,r?.precision,r?.recall,r?.f1,r?.tp,r?.tn,r?.fp,r?.fn,r?.false_positive_rate,r?.false_negative_rate,r?.roc_auc,null,null,m.window_s,m.mean_window_ms])

 }

 for(const m of data.visual??[])for(const split of ['train','validation','test']){

   const r=m.splits?.[split],image=r?.image_presence,box=r?.boxes

   rows.push(['visual',m.name??m.pipeline,split,image?.n,image?.accuracy,box?.drone_precision_at_025,box?.drone_recall_at_025,box?.drone_f1_at_025,box?.tp,null,box?.fp,box?.fn,image?.false_positive_rate,image?.false_negative_rate,null,box?.drone_AP50,box?.drone_AP50_95,null,m.mean_inference_ms])

 }

 const quote=v=>`"${v==null?'':String(v).replaceAll('"','""')}"`

 const percentages=[4,5,6,7,12,13,14,15,16]

 return [columns.map((name,i)=>percentages.includes(i)?`${name}_percent`:name),...rows.map(row=>row.map((value,i)=>value!=null&&percentages.includes(i)?Number((value*100).toFixed(3)):value))].map(r=>r.map(quote).join(',')).join('\r\n')

}

export function ModelComparison(){

 const [data,setData]=useState(null),[error,setError]=useState(''),[split,setSplit]=useState('validation')

 useEffect(()=>{let active=true;const load=()=>request('/api/model-lab/comparison').then(r=>{if(active){setData(r);setError('')}}).catch(e=>{if(active)setError(e.message)})

   load();const timer=setInterval(load,15000);return()=>{active=false;clearInterval(timer)}},[])

 return <div className="model-comparison">

   <div className="model-settings"><label>Detailed metric split<select aria-label="Detailed metric split" value={split} onChange={e=>setSplit(e.target.value)}><option value="validation">Official validation</option><option value="train">Training fit data</option><option value="tuning">Audio tuning</option><option value="test">Official test (unlabelled)</option></select></label>

     <button disabled={!data} onClick={()=>download('model-comparison.json',data)}>Download full benchmark JSON</button>

     <button disabled={!data} onClick={()=>download('model-comparison.csv',csv(data),'text/csv')}>Download full benchmark CSV</button>

   </div>

   {error&&<p role="alert">Comparison unavailable: {error}</p>}

   {split==='test'&&<p className="padded">Official test labels are absent: 54 audio clips and 328 images. Test accuracy, precision, recall and error counts cannot be calculated.</p>}

   <section className="panel"><div className="panel-heading"><div><small>DRONE / BACKGROUND · 56 VALIDATION CLIPS · 13 DRONE POSITIVES</small><h2>Listening models</h2><small>Three selected short-window models · ordered by validation F1</small></div></div>

     <div className="comparison-scroll"><table><thead><tr><th>Model</th><th>Train accuracy</th><th>Tune accuracy</th><th>Validation accuracy</th><th>Test accuracy</th><th>{split} precision</th><th>Recall</th><th>F1</th><th>FP</th><th>FN</th><th>FPR</th><th>FNR</th><th>Balanced accuracy</th><th>ROC AUC</th><th>4-class accuracy</th><th>External background FP / 64</th><th>Threshold</th><th>Window</th><th>Compute</th><th>Size</th></tr></thead><tbody>

       {data?.audio.filter(m=>(data.dashboard_selection?.audio??['lif250','trigger250','eff500']).includes(m.id)).sort((a,b)=>(b.splits?.validation?.f1??b.f1??0)-(a.splits?.validation?.f1??a.f1??0)).map(m=>{const r=m.splits?.[split]??(split==='validation'?m:null);return <tr key={m.id}>

         <th title={m.validation_warning??m.training?.method??m.name}>{m.name}{m.validation_warning&&<small style={{display:'block',color:'var(--amber)'}}>Validation used for source selection*</small>}</th>

         <td>{pct(m.splits?.train?.accuracy)}</td><td>{pct(m.splits?.tuning?.accuracy)}</td><td>{pct(m.splits?.validation?.accuracy??m.accuracy)}</td><td>Unavailable</td>

         <td>{pct(r?.precision)}</td><td>{pct(r?.recall)}</td><td>{pct(r?.f1)}</td><td>{num(r?.fp)}</td><td>{num(r?.fn)}</td><td>{pct(r?.false_positive_rate)}</td><td>{pct(r?.false_negative_rate)}</td><td>{pct(r?.balanced_accuracy)}</td><td>{pct(r?.roc_auc)}</td><td>{pct(r?.class_accuracy??(split==='validation'?m.class_accuracy:null))}</td><td>{num(m.external_background_check?.false_wakes)}</td><td>{m.threshold?.toFixed(3)}</td><td>{Math.round(m.window_s*1000)} ms</td><td>{ms(m.mean_window_ms)}</td><td>{m.model_mb==null?'—':`${m.model_mb.toFixed(2)} MB`}</td>

       </tr>})}</tbody></table></div>

     <p className="padded research-note">Train accuracy measures fitting clips again; it is not generalization. Local models fit 221 clips and tune on 55; the linked original fit all 276. *The linked original selected its threshold and epoch on official validation, so its validation result is optimistic. The dashboard keeps three listeners with 250–500 ms windows; full downloads retain all evaluated candidates. Fast variants use short windows with sustained wake confirmation. Other models use their documented clip aggregation. FPR is FP / negative clips; FNR is FN / positive clips. Window collection time is additional to compute. External backgrounds are 64 negative-only ESC-50 clips, not a full drone test or the current room. These are file-based evaluations; live microphone accuracy has not been measured. Raw scores are not calibrated probabilities.</p>

   </section>

   <section className="panel"><div className="panel-heading"><div><small>859 TRAINING IMAGES · 422 VALIDATION IMAGES · 276 VALIDATION DRONE BOXES</small><h2>Visual models</h2><small>Three selected detector families · ordered by validation AP50</small></div></div>

     <div className="comparison-scroll"><table><thead><tr><th>Model / tracker</th><th>Train presence accuracy</th><th>Validation presence accuracy</th><th>Test accuracy</th><th>Train AP50</th><th>Validation AP50</th><th>AP50–95</th><th>{split} box precision</th><th>Recall</th><th>F1</th><th>FP boxes</th><th>FN boxes</th><th>Image FPR</th><th>Image FNR</th><th>Compute / image</th><th>Size</th><th>Training</th></tr></thead><tbody>

       {data?.visual.filter(m=>(data.dashboard_selection?.visual??['rfdetr','yolo','yolov8']).includes(m.pipeline)).sort((a,b)=>(b.splits?.validation?.boxes?.drone_AP50??b.drone_AP50??0)-(a.splits?.validation?.boxes?.drone_AP50??a.drone_AP50??0)).map(m=>{const r=m.splits?.[split],b=r?.boxes??(split==='validation'?m:null),p=r?.image_presence;return <tr key={m.pipeline}>

         <th>{m.name??({yolo:'YOLO26n + ByteTrack',yolov8:'YOLOv8n + ByteTrack',rfdetr:'RF-DETR Nano + IoU'})[m.pipeline]}<small style={{display:'block',fontWeight:400}}>{m.resolution??384} px · {m.postprocess==='exclusive'?'Class conflict check':'Native classes'}</small></th>

         <td>{pct(m.splits?.train?.image_presence?.accuracy)}</td><td>{pct(m.splits?.validation?.image_presence?.accuracy)}</td><td>Unavailable</td><td>{pct(m.splits?.train?.boxes?.drone_AP50)}</td><td>{pct(m.splits?.validation?.boxes?.drone_AP50??m.drone_AP50)}</td><td>{pct(b?.drone_AP50_95)}</td>

         <td>{pct(b?.drone_precision_at_025)}</td><td>{pct(b?.drone_recall_at_025)}</td><td>{pct(b?.drone_f1_at_025)}</td><td>{num(b?.fp)}</td><td>{num(b?.fn)}</td><td>{pct(p?.false_positive_rate)}</td><td>{pct(p?.false_negative_rate)}</td><td>{ms(m.mean_inference_ms)}</td><td>{m.model_mb==null?'—':`${m.model_mb.toFixed(1)} MB`}</td><td>{m.epochs} selected epochs</td>

       </tr>})}</tbody></table></div>

     <p className="padded research-note">Presence accuracy asks whether any drone was predicted in an image. It does not verify box location. Detector AP and box precision/recall measure localization separately. These validation images were used for variant selection; independent test performance is unavailable. Box precision/recall/F1 use confidence 0.25 and IoU 0.5. Each model lists its evaluated configuration in the benchmark download; higher resolution and crop refinement increase compute. Timings depend on CPU load. PyTorch and ONNX Runtime differ. Optional RF crop mode can increase false boxes and latency; it is off by default. Camera location confirmation uses two detections at confidence 0.5, whereas the table uses 0.25. Tracking IDF1/HOTA have not been measured, and image-cell association is provisional.</p>

   </section>

 </div>

}

