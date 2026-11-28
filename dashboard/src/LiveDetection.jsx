import React,{useEffect,useRef,useState} from 'react'
import {request} from './api'
import {wakeStep,expiredBackground,audioTriggerDecision,cameraAccessError} from './modelLab.mjs'
import {MovementHex} from './MovementHex'
import {initialCamera,cameraActive,audioCamera,periodicCamera,expireScan,observeCamera} from './cameraGate.mjs'
const BASE=(import.meta.env.VITE_API_BASE_URL??'').replace(/\/$/,'')

function wav(samples){
  const b=new ArrayBuffer(44+samples.length*2),v=new DataView(b)
  const txt=(o,s)=>[...s].forEach((c,i)=>v.setUint8(o+i,c.charCodeAt(0)))
  txt(0,'RIFF');v.setUint32(4,b.byteLength-8,true);txt(8,'WAVE');txt(12,'fmt ')
  v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true)
  v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);txt(36,'data');v.setUint32(40,samples.length*2,true)
  samples.forEach((x,i)=>v.setInt16(44+i*2,Math.max(-32768,Math.min(32767,Math.round(x*32767))),true))
  return new Blob([b],{type:'audio/wav'})
}
async function inference(path,body,signal){
  const r=await fetch(`${BASE}/api/model-lab/${path}`,{method:'POST',body,signal})
  if(!r.ok){const p=await r.json().catch(()=>({})),detail=p.detail;const e=new Error(typeof detail==='string'?detail:detail?.message??`Inference failed (${r.status})`);e.status=r.status;e.code=detail?.code;throw e}
  return r.json()
}
function recentSamples(r,n){
  const all=new Float32Array(r.length);let pos=0
  for(const b of r.buffer){all.set(b,pos);pos+=b.length}
  return all.slice(-n)
}
export function LiveDetection({onUpload}){
  const video=useRef(null),runtime=useRef(null),savedBackground=useRef(null)
  const [visualModels,setVisualModels]=useState([])
  const [models,setModels]=useState([]),[acoustic,setAcoustic]=useState('lif250'),[visual,setVisual]=useState('rfdetr'),[refinement,setRefinement]=useState(false)
  const [threshold,setThreshold]=useState(.93),[fallback,setFallback]=useState(false),[scan,setScan]=useState(10)
  const [cameraOpening,setCameraOpening]=useState(false),[cameraError,setCameraError]=useState('')
  const [running,setRunning]=useState(false),[starting,setStarting]=useState(false),[cameraOn,setCameraOn]=useState(false)
  const [calibrating,setCalibrating]=useState(false),[canCalibrate,setCanCalibrate]=useState(false),[background,setBackground]=useState(null)
  const [gate,setGate]=useState(initialCamera)
  const applyGate=(r,next)=>{r.gate=next;if(r.active)setGate(next)}
  const [cameraReason,setCameraReason]=useState('None'),[dimensions,setDimensions]=useState({width:640,height:480})
  const [message,setMessage]=useState('Start listening for live scores, then calibrate three seconds of drone-free room background to arm audio wake.'),[audio,setAudio]=useState(null),[frame,setFrame]=useState(null),[history,setHistory]=useState([])
  useEffect(()=>{let active=true;request('/api/model-lab/comparison').then(r=>{if(active){
    setVisualModels(r.visual??[]);const chosen=r.audio.filter(m=>(r.dashboard_selection?.audio??['lif250','trigger250','eff500']).includes(m.id));setModels(chosen);const selected=chosen.find(m=>m.id==='lif250'&&m.available)??chosen.find(m=>m.window_s<=.5&&m.available)
    if(selected){setAcoustic(selected.id);setThreshold(Number(selected.threshold.toFixed(3)))}
  }}).catch(()=>{});return()=>{active=false}},[])
  const closeCamera=r=>{
    r.cameraGeneration=(r.cameraGeneration??0)+1
    if(r.camera){const old=r.session;r.session=crypto.randomUUID();r.segment=(r.segment??0)+1;void fetch(`${BASE}/api/model-lab/sessions/${old}`,{method:'DELETE'}).catch(()=>{})}
    r.camera?.getTracks().forEach(t=>t.stop());r.camera=null
    if(video.current)video.current.srcObject=null
    setCameraOn(false);setCameraOpening(false);setFrame(null)
  }
  const stop=()=>{
    const r=runtime.current;if(!r)return
    runtime.current=null;r.active=false;clearInterval(r.timer);r.abort.abort()
    r.mic?.getTracks().forEach(t=>t.stop());closeCamera(r)
    r.processor?.disconnect();r.source?.disconnect();void r.context?.close()
    void fetch(`${BASE}/api/model-lab/sessions/${r.session}`,{method:'DELETE'}).catch(()=>{})
    setCameraError('');setAudio(null);setRunning(false);setStarting(false);setCalibrating(false);setCanCalibrate(false);setGate(initialCamera());setCameraReason('None')
    setMessage('Listening stopped. Microphone and camera released.')
  }
  useEffect(()=>()=>{const r=runtime.current;if(r){r.active=false;clearInterval(r.timer);r.abort.abort();r.mic?.getTracks().forEach(t=>t.stop());r.camera?.getTracks().forEach(t=>t.stop());r.processor?.disconnect();r.source?.disconnect();void r.context?.close()}},[])
  async function calibrate(){
    const r=runtime.current;if(!r?.active||r.length<48000)return
    r.calibrating=true;r.wake={};r.background=null;savedBackground.current=null;setAudio(null);applyGate(r,initialCamera());closeCamera(r);setCameraReason('None')
    setCalibrating(true);setBackground(null)
    const blob=wav(recentSamples(r,48000))
    try{
      await r.audioPromise?.catch(()=>{})
      const profile=await inference('background',blob,r.abort.signal)
      if(!r.active)return
      r.background={...profile,deviceId:r.deviceId};savedBackground.current=r.background
      setBackground(r.background);setMessage('Background calibrated. Audio wake armed; unchanged room sound is vetoed.')
      r.nextScan=performance.now()+scan*1000
    }catch(e){if(r.active)setMessage(`Calibration failed: ${e.message}`)}
    finally{r.calibrating=false;if(r.active)setCalibrating(false)}
  }
  async function openCamera(r){
    if(!r.active||r.camera||r.cameraBusy||!cameraActive(r.gate))return
    r.cameraBusy=true
    const generation=r.cameraGeneration??0
    setCameraOpening(true);setCameraError('')
    setMessage('Camera requested. Allow the browser camera permission prompt if it appears.')
    let stream=null
    try{
      stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:refinement?1280:640},height:{ideal:refinement?720:480}},audio:false})
      if(!r.active||generation!==(r.cameraGeneration??0)||!cameraActive(r.gate)){stream.getTracks().forEach(t=>t.stop());return}
      if(!video.current)throw new Error('Camera preview is unavailable')
      r.camera=stream;video.current.srcObject=stream;await video.current.play()
      if(!r.active||generation!==(r.cameraGeneration??0)||!cameraActive(r.gate)){
        if(r.camera===stream)closeCamera(r);else stream.getTracks().forEach(t=>t.stop())
        return
      }
      r.cameraDenied=false;setCameraOn(true);setMessage('Camera active. Searching for a drone in the video.')
    }catch(e){
      stream?.getTracks().forEach(t=>t.stop())
      if(r.camera===stream)r.camera=null
      if(video.current?.srcObject===stream)video.current.srcObject=null
      if(r.active&&generation===(r.cameraGeneration??0)){
        r.cameraDenied=true;setCameraOn(false);setCameraError(cameraAccessError(e));setMessage('Audio cue received, but camera access failed. See the camera error below.')
      }
    }finally{r.cameraBusy=false;if(r.active)setCameraOpening(false)}
  }
  function retryCamera(){
    const r=runtime.current;if(!r?.active)return
    r.cameraDenied=false;void openCamera(r)
  }
  async function start(){
    if(runtime.current)return
    const r={active:true,session:crypto.randomUUID(),abort:new AbortController(),buffer:[],length:0,totalSamples:0,lastAudioSample:0,
      gate:initialCamera(),nextScan:performance.now()+scan*1000,nextFrame:0,wake:{},audioBusy:false,frameBusy:false,started:performance.now(),frames:[]}
    runtime.current=r;setCameraError('');setCameraOpening(false);setGate(r.gate);setStarting(true);setHistory([]);setAudio(null);setFrame(null);setCanCalibrate(false)
    try{
      setMessage('Preparing the selected model before microphone capture…')
      await inference(`warm-audio?model=${acoustic}`,undefined,r.abort.signal)
      if(!r.active)return
      r.mic=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false},video:false})
      if(!r.active){r.mic.getTracks().forEach(t=>t.stop());return}
      r.deviceId=r.mic.getAudioTracks()[0]?.getSettings().deviceId
      if(r.deviceId&&savedBackground.current?.deviceId===r.deviceId){r.background=savedBackground.current;setBackground(r.background)}else setBackground(null)
      r.context=new AudioContext({sampleRate:16000});await r.context.resume()
      if(!r.active)return
      if(r.context.sampleRate!==16000)throw new Error('This browser must support a 16 kHz AudioContext')
      r.source=r.context.createMediaStreamSource(r.mic);r.processor=r.context.createScriptProcessor(512,1,1)
      r.source.connect(r.processor);r.processor.connect(r.context.destination)
      const seconds=models.find(m=>m.id===acoustic)?.window_s??(acoustic==='lif250'?.25:5),n=Math.round(seconds*16000)
      r.processor.onaudioprocess=e=>{
        if(!r.active)return
        const samples=e.inputBuffer.getChannelData(0).slice();r.buffer.push(samples);r.length+=samples.length;r.totalSamples+=samples.length
        while(r.length-r.buffer[0].length>=Math.max(n,48000)){r.length-=r.buffer.shift().length}
        if(!r.readyCalibration&&r.totalSamples>=48000){r.readyCalibration=true;setCanCalibrate(true)}
      }
      setRunning(true);setStarting(false);r.started=performance.now();r.nextScan=r.started+scan*1000
      setMessage(`Listening with ${acoustic}. Audio window ${Math.round(seconds*1000)} ms. ${r.background?'Audio wake armed.':'Calibrate drone-free background to arm audio wake.'}`)
      const tick=async()=>{
        if(!r.active||r.calibrating)return
        const now=performance.now()
        if(fallback&&now>=r.nextScan&&r.gate.phase==='listening'){applyGate(r,periodicCamera(r.gate,now));r.nextScan=now+scan*1000;setCameraReason('Periodic visual check');setMessage('Camera requested by periodic check, independently of audio')}
        if(!r.frameBusy)applyGate(r,expireScan(r.gate,now))
        if(cameraActive(r.gate)&&!r.camera&&!r.cameraBusy&&!r.cameraDenied)void openCamera(r)
        if(!r.active)return
        if(!cameraActive(r.gate)&&r.camera&&!r.frameBusy)closeCamera(r)
        const hop=seconds<=.5?1600:8000
        if(r.length>=n&&r.totalSamples-r.lastAudioSample>=hop&&!r.audioBusy){
          r.audioBusy=true;r.lastAudioSample=r.totalSamples
          const profile=r.background?.id,params=new URLSearchParams({model:acoustic})
          if(profile)params.set('background_id',profile)
          const sent=performance.now()
          r.audioPromise=inference(`audio?${params}`,wav(recentSamples(r,n)),r.abort.signal).then(a=>{
            if(!r.active||profile!==r.background?.id)return
            r.wake=wakeStep(r.wake,a.wake_eligible?a.score:0,{threshold})
            setAudio({...a,smooth:r.wake.smooth,decision:audioTriggerDecision(a,r.wake,threshold,r.gate.phase),round_trip_ms:performance.now()-sent})
            const before=r.gate.phase
            applyGate(r,audioCamera(r.gate,{wake:r.wake.wake,rawPositive:a.wake_eligible&&a.score>=threshold&&!a.quiet_gated,now:performance.now()}))
            if(r.gate.phase==='searching'&&before!=='searching'){setCameraReason('Confirmed audio cue');setMessage('Audio wake: camera will search until a drone candidate is located; then track until a confirmed hex-zone exit')}
          }).catch(e=>{
            if(!r.active)return
            if(expiredBackground(e)&&profile===r.background?.id){
              r.background=null;r.wake={};savedBackground.current=null;setBackground(null);setAudio(null)
              setMessage('Background calibration expired or was lost after a backend restart. Calibrate from the last 3 seconds of drone-free sound to rearm camera wake.')
            }else setMessage(e.message)
          }).finally(()=>{r.audioBusy=false})
        }
        if(r.camera&&video.current?.readyState>=2&&!r.frameBusy&&now>=r.nextFrame){
          r.frameBusy=true;r.nextFrame=now+100
          const canvas=document.createElement('canvas'),vw=video.current.videoWidth,vh=video.current.videoHeight,scale=Math.min((refinement?1280:640)/vw,1080/vh,1);canvas.width=Math.max(1,Math.round(vw*scale));canvas.height=Math.max(1,Math.round(vh*scale))
          canvas.getContext('2d').drawImage(video.current,0,0,canvas.width,canvas.height)
          const offset=(performance.now()-r.started)/1000
          canvas.toBlob(async blob=>{
            try{
              if(!r.active||!blob)return
              const f=await inference(`frame?session=${r.session}&pipeline=${visual}&refinement=${refinement?'anchored':'none'}`,blob,r.abort.signal)
              if(!r.active||!r.camera)return
              const previous=r.gate
              applyGate(r,observeCamera(r.gate,f.boxes,f.width,f.height,performance.now()))
              if(!previous.target&&r.gate.target)r.targetSequence=(r.targetSequence??0)+1
              const associated=r.gate.target?.id
              f.boxes=f.boxes.map(b=>({...b,track_id:associated!=null&&b.track_id===associated?`target-${r.targetSequence}`:`${r.segment??0}-${b.track_id}`}));setDimensions({width:f.width,height:f.height});setFrame(f)
              r.frames.push({offset_s:offset,boxes:f.boxes});r.frames=r.frames.filter(p=>p.offset_s>=offset-60);setHistory([...r.frames])
              if(r.gate.phase==='handed-off'){setCameraReason('Confirmed hex-zone exit');setMessage('Target left the camera hex zone. Camera off; waiting for the audio cue to clear before rearming.');closeCamera(r)}
              else if(r.gate.phase==='tracking')setMessage('Drone candidate located. Camera stays on while tracking within the first observed hex zone.')
              else if(r.gate.phase==='reacquiring')setMessage('Target temporarily missing. Camera stays on to reacquire; zone exit has not been confirmed.')
            }catch(e){if(r.active)setMessage(e.message)}finally{r.frameBusy=false}
          },'image/jpeg',.85)
        }
      }
      r.timer=setInterval(()=>{void tick().catch(e=>{if(r.active)setMessage(e.message)})},100)
    }catch(e){stop();setMessage(`Listening unavailable: ${e.message}`);setStarting(false)}
  }
  return <section className="panel live-detection" aria-label="Live model detection"><div className="panel-heading"><div><small>OPT-IN MICROPHONE → BACKGROUND VETO → CAMERA → TRACKING</small><h2>Live audio and visual detection</h2></div><span className="badge cyan">{cameraOn?'Camera active':cameraOpening?'Opening camera…':cameraError?'Camera blocked':running?'Listening':'Stopped'}</span></div>
    <p className="padded"><button onClick={onUpload}>Upload audio + video</button> Analyze saved recordings instead of the microphone and camera.</p>
    <div className="model-settings"><label>Listening model<select aria-label="Listening model" value={acoustic} disabled={running||starting} onChange={e=>{setAcoustic(e.target.value);setThreshold(Number((models.find(m=>m.id===e.target.value)?.threshold??.93).toFixed(3)))}}>
      {(models.length?models.filter(m=>m.window_s<=.5):[{id:'lif250',name:'LIF SNN · 250 ms',available:true}]).map(m=><option key={m.id} value={m.id} disabled={!m.available}>{m.name}</option>)}</select></label>
      <label>Visual model<select value={visual} disabled={running||starting} onChange={e=>setVisual(e.target.value)}>{['rfdetr','yolo','yolov8'].map(id=><option key={id} value={id}>{visualModels.find(m=>m.pipeline===id)?.name??({rfdetr:'RF-DETR Nano + IoU',yolo:'YOLO26n + ByteTrack',yolov8:'YOLOv8n + ByteTrack'})[id]}</option>)}</select></label>
      <label><input type="checkbox" checked={refinement} disabled={running||starting||visual!=='rfdetr'} onChange={e=>setRefinement(e.target.checked)}/>RF-DETR small-drone crops (slower)</label>
      <label>Wake threshold<input type="number" min=".05" max=".999" step=".001" value={threshold} disabled={running||starting} onChange={e=>setThreshold(Math.max(.05,Math.min(.999,Number(e.target.value))))}/></label>
      
      <label><input type="checkbox" checked={fallback} disabled={running||starting} onChange={e=>setFallback(e.target.checked)}/>Periodic visual safety check</label>
      <label>Scan interval (s)<input type="number" min="5" max="60" value={scan} disabled={running||starting} onChange={e=>setScan(Math.max(5,Math.min(60,Number(e.target.value))))}/></label>
      <button onClick={start} disabled={running||starting}>{starting?'Preparing model…':'Start listening'}</button><button onClick={stop} disabled={!running&&!starting}>Stop listening</button>
      <button onClick={calibrate} disabled={!running||!canCalibrate||calibrating}>{calibrating?'Calibrating…':'Calibrate from last 3 s (no drone)'}</button>
    </div>
    <p className="padded" role="status">{message}</p>
    {cameraOpening&&<p className="padded" aria-label="Camera permission pending">Opening camera: check the browser camera permission prompt. Audio scoring continues while permission is pending.</p>}
    {cameraError&&<div className="padded" role="alert" aria-label="Camera access error"><p>{cameraError}</p>{cameraActive(gate)&&<button onClick={retryCamera} disabled={cameraOpening}>Retry camera</button>}</div>}
    <p className="padded" aria-label="Audio trigger decision"><strong>Camera wake decision: </strong>{!running?'Listening stopped':calibrating?'Calibrating background':!background?'Blocked: background calibration required. Click Calibrate from last 3 s (no drone) while only background sound is present.':audio?.decision??'Waiting for the next audio result'}</p>
    <div className="padded" aria-label="Camera lifecycle"><strong>Camera stage: {gate.phase}</strong>
      <p>Camera zone: {gate.home?`hex (${gate.home.q}, ${gate.home.r})`:'assigned after two visual confirmations'} · Target zone: {gate.target?`hex (${gate.target.cell.q}, ${gate.target.cell.r})`:'unavailable'}</p>
      {gate.lastHandoff&&<p>Last image-zone transition: ({gate.lastHandoff.from.q}, {gate.lastHandoff.from.r}) → ({gate.lastHandoff.to.q}, {gate.lastHandoff.to.r}). Another physical camera is not configured automatically.</p>}
    </div>
    <p className="padded">Audio wake: {background?'armed with measured background':'disarmed · background calibration required'} · Camera trigger: <strong>{cameraReason}</strong></p>
    <p className="padded research-note">Live selection includes the two 250 ms SNNs and EfficientAT with 500 ms input. A high raw score alone does not confirm a camera wake: background change and sustained audio confirmation must also pass. The app polls every 100 ms; compute and network times are shown separately. Calibrate only when no drone is present, after three seconds of listening. Unchanged room sound is vetoed even if the raw score is high. This gate can miss a quiet drone resembling the background. Periodic camera checks are off by default and can be enabled independently. After an audio wake, search has no timeout; temporary visual loss keeps the camera on. Two visual checks at confidence 0.5 or higher locate the target; three checks beyond the initial hex boundary confirm exit. Stop listening always releases devices.</p>
    {audio&&<div className="padded" aria-label="Live audio result"><p>Raw model score: <strong>{audio.score.toFixed(3)}</strong> · threshold {threshold.toFixed(3)} · {audio.wake_eligible?'new sound eligible for confirmation':audio.suppression_reason}</p>
      <p>Audio window {Math.round(audio.capture_ms??audio.window_s*1000)} ms · model compute {audio.inference_ms.toFixed(1)} ms · local request {audio.round_trip_ms.toFixed(1)} ms</p>
      <small>A raw score is not a calibrated probability that a drone is present. Top predicted sound class: {audio.sound_class}.</small></div>}
    <div className="annotated-stage" style={{aspectRatio:`${dimensions.width}/${dimensions.height}`,maxWidth:700,margin:'auto'}}><video ref={video} muted playsInline/>
      {frame?.boxes.map((b,i)=><span className="video-box amber" key={i} style={{left:`${100*b.xyxy[0]/frame.width}%`,top:`${100*b.xyxy[1]/frame.height}%`,width:`${100*(b.xyxy[2]-b.xyxy[0])/frame.width}%`,height:`${100*(b.xyxy[3]-b.xyxy[1])/frame.height}%`}}><span>drone · {b.track_id} · {(100*b.confidence).toFixed(0)}%</span></span>)}</div>
    <MovementHex homeZone={gate.home} until={history.at(-1)?.offset_s??0} frames={history} width={dimensions.width} height={dimensions.height}/>
  </section>
}
