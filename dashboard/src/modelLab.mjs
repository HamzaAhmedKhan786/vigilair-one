export function wakeStep(state, score, { threshold, alpha = .5, k = 2, n = 3 }) {
  const recent = [...(state.recent ?? []), score >= threshold].slice(-n)
  const smooth = state.smooth == null ? score : alpha * score + (1 - alpha) * state.smooth
  return { recent, smooth, wake: recent.filter(Boolean).length >= k && smooth >= threshold }
}

export function imageTracks(frames, until = Infinity) {
  const paths = new Map()
  for (const frame of frames) {
    if (frame.offset_s > until + 1e-6) continue
    for (const box of frame.boxes ?? []) {
      if (!box.track_id) continue
      const [l,t,r,b] = box.xyxy
      const points = paths.get(box.track_id) ?? []
      points.push({ x: (l+r)/2, y: (t+b)/2, time: frame.offset_s, confidence: box.confidence })
      paths.set(box.track_id, points)
    }
  }
  return [...paths].map(([id, points]) => {
    const last = points.at(-1), previous = points.at(-2)
    const dt = previous ? last.time - previous.time : 0
    const dx = previous ? last.x-previous.x : 0, dy = previous ? last.y-previous.y : 0
    return { id, points, last, speed: dt > 0 ? Math.hypot(dx,dy)/dt : null,
      heading: dt > 0 && (dx || dy) ? (Math.atan2(dx,-dy)*180/Math.PI+360)%360 : null }
  })
}

// Pointy-top axial cells; coordinates remain in image space.
export function imageHex(x,y,size=45) {
  const q=(Math.sqrt(3)/3*x-y/3)/size, r=(2*y/3)/size
  let a=Math.round(q), b=Math.round(r), c=Math.round(-q-r)
  const da=Math.abs(a-q),db=Math.abs(b-r),dc=Math.abs(c+q+r)
  if(da>db && da>dc)a=-b-c;else if(db>dc)b=-a-c
  return { q:a,r:b,x:size*Math.sqrt(3)*(a+b/2),y:size*1.5*b }
}


export function expiredBackground(error){
  return error?.code==='background_expired'||error?.status===422&&/background calibration expired/i.test(error.message)
}

export function audioTriggerDecision(audio,wake,threshold,phase){
  if(!audio.wake_eligible)return `Blocked: ${audio.suppression_reason??'Background calibration required'}`
  if(audio.quiet_gated)return 'Waiting: quiet audio'
  if(phase==='handed-off')return 'Camera search completed: waiting for the audio cue to clear before rearming'
  if(wake.wake)return 'Confirmed drone audio cue: camera requested'
  if(audio.score<threshold)return 'Waiting: model score below wake threshold'
  const votes=wake.recent.filter(Boolean).length
  return `Confirming audio cue: ${votes}/3 positive windows; filtered score ${wake.smooth.toFixed(3)} / ${threshold.toFixed(3)}`
}

export function cameraAccessError(error){
  if(['NotAllowedError','SecurityError'].includes(error?.name))return 'Camera access is blocked. Allow camera access for this site in the browser and Windows privacy settings, then click Retry camera.'
  if(error?.name==='NotFoundError')return 'No camera was found. Connect a webcam, then click Retry camera.'
  if(error?.name==='NotReadableError')return 'The camera could not be opened. Close other apps using it and check Windows camera access, then click Retry camera.'
  return `Camera could not start: ${error?.message??'unknown device error'}. Click Retry camera after checking camera access.`
}
