import React,{useEffect,useState} from 'react'
import {request} from './api'
export function SelectedModelCards(){
 const [data,setData]=useState(null),[error,setError]=useState(false)
 useEffect(()=>{let active=true;const load=()=>request('/api/model-lab/comparison').then(r=>{if(active){setData(r);setError(false)}}).catch(()=>{if(active)setError(true)});load();const timer=setInterval(load,15000);return()=>{active=false;clearInterval(timer)}},[])
 const audio=data?.audio.filter(m=>(data.dashboard_selection?.audio??['lif250','eff500','trigger250']).includes(m.id))??[]
 const visual=data?.visual.filter(m=>(data.dashboard_selection?.visual??['rfdetr','yolo','yolov8']).includes(m.pipeline))??[]
 const pct=n=>n==null?'Unavailable':`${(n*100).toFixed(1)}%`
 return <div className="research-models selected-model-cards">
  {error&&<p>Selected model metrics unavailable.</p>}
  <small>LISTENING · THREE SHORT-WINDOW MODELS</small><div data-testid="selected-audio-models">{audio.map(m=><div className="research-model" key={m.id}><strong>{m.name}</strong><p>Validation F1 {pct(m.splits?.validation?.f1??m.f1)} · {m.window_s*1000} ms input</p></div>)}</div>
  <small>VISUAL · THREE DETECTOR FAMILIES</small><div data-testid="selected-visual-models">{visual.map(m=><div className="research-model" key={m.pipeline}><strong>{m.name}</strong><p>Validation AP50 {pct(m.splits?.validation?.boxes?.drone_AP50??m.drone_AP50)}</p></div>)}</div>
  <p>Choose a listener and detector in Overview or Video replay. Model evaluation contains the measured comparisons.</p>
 </div>
}
