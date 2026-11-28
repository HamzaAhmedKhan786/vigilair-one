import {imageHex} from './modelLab.mjs'

export const cameraActive=s=>['searching','scanning','tracking','reacquiring'].includes(s.phase)
export const initialCamera=()=>({phase:'listening',target:null,home:null,locateCount:0,exitCount:0})
export function audioCamera(s,{wake,rawPositive,now}){
  if(s.phase==='handed-off'){
    if(rawPositive)return {...s,quietSince:null}
    const quietSince=s.quietSince??now
    return now-quietSince>=1000?{...initialCamera(),lastHandoff:s.lastHandoff}:{...s,quietSince}
  }
  if(wake&&['listening','scanning'].includes(s.phase))return {...s,phase:'searching',reason:'Confirmed audio cue',scanUntil:null}
  return s
}
export function periodicCamera(s,now){
  return s.phase==='listening'?{...s,phase:'scanning',reason:'Periodic visual check',scanUntil:now+2000}:s
}
export function expireScan(s,now){
  return s.phase==='scanning'&&now>=s.scanUntil?{...initialCamera(),lastHandoff:s.lastHandoff}:s
}
function point(box){
  const [l,t,r,b]=box.xyxy
  return {x:(l+r)/2,y:(t+b)/2,area:(r-l)*(b-t)}
}
function associate(target,boxes,width,height){
  if(!target)return [...boxes].sort((a,b)=>b.confidence-a.confidence)[0]??null
  const same=boxes.find(b=>b.track_id===target.id)
  if(same)return same
  // A short spatial re-association tolerates the basic IoU tracker's fragmented IDs.
  const candidates=boxes.map(box=>{const p=point(box);return {box,d:Math.hypot(p.x-target.x,p.y-target.y),ratio:p.area/target.area}})
    .filter(p=>p.d<=Math.hypot(width,height)*.12&&p.ratio>=.2&&p.ratio<=5).sort((a,b)=>a.d-b.d)
  return candidates[0]?.box??null
}
export function observeCamera(s,boxes,width,height,now){
  if(!cameraActive(s))return s
  const candidates=boxes.filter(b=>b.confidence>=.5)
  const chosen=associate(s.target??s.pending,candidates,width,height)
  if(!chosen)return s.target?{...s,phase:'reacquiring',exitCount:0}:{...s,locateCount:0,pending:null}
  const p=point(chosen),size=Math.max(width,height)/14,cell=imageHex(p.x,p.y,size)
  const target={...p,id:chosen.track_id,cell,seen:now,confidence:chosen.confidence}
  if(!s.target){
    const locateCount=(s.locateCount??0)+1
    if(locateCount<2)return {...s,pending:target,locateCount}
    return {...s,phase:'tracking',target,home:cell,exitCount:0,locateCount,pending:null}
  }
  const dx=p.x-s.home.x,dy=p.y-s.home.y
  const outside=Math.max(Math.abs(dx),Math.abs(.5*dx+Math.sqrt(3)/2*dy),Math.abs(-.5*dx+Math.sqrt(3)/2*dy))>size*Math.sqrt(3)/2*1.1
  const changed=cell.q!==s.home.q||cell.r!==s.home.r
  const exitCount=outside&&changed?(s.exitCount??0)+1:0
  if(exitCount>=3){
    const handoff={from:s.home,to:cell,at:now,target_id:target.id}
    return {...s,phase:'handed-off',target,exitCount,lastHandoff:handoff,quietSince:null,reason:'Confirmed hex-zone exit'}
  }
  return {...s,phase:'tracking',target,exitCount}
}
