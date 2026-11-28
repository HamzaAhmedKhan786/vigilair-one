import React, { useEffect, useRef, useState } from 'react'
import { analyzeRecordedReplay, exportTrackedVideo, request } from './api'
import { MovementHex } from './MovementHex'
import { detectionStatus } from './selectors.mjs'
import { frameAtTime, linkedTrack, parseReplay } from './videoReplay.mjs'

const VISUAL_STATES = {
  skipped: 'Visual check skipped', unavailable: 'Visual check unavailable',
  clear: 'Checked · no detection', detected: 'Visual detection',
}
const PIPELINES = { yolov8: 'YOLOv8n + ByteTrack', yolo: 'YOLO26n + ByteTrack', rfdetr: 'RF-DETR Nano + IoU' }
const CUES = { audio: 'audio detector', motion: 'motion fallback', periodic: 'periodic safety check', continuous: 'continuous benchmark' }

function replayClock(player, bundle) {
  if (player.currentTime >= player.duration - 0.000001) {
    const endOfFrames = bundle.frames.at(-1).offset_s + 1 / bundle.fps
    return Math.max(player.currentTime, endOfFrames)
  }
  return player.currentTime
}

function ReplayTimeline({ analysis, frame, time, seek, ready }) {
  const audio = analysis.audio_windows.findLast(window => window.end_s <= time + 0.000001)
  const flaggedAudio = analysis.audio_windows.filter(window => window.flagged)
  const state = VISUAL_STATES[frame?.visual_state] ?? 'No frame selected'
  const reason = frame?.cues?.map(cue => CUES[cue]).join(' + ')
  return <div className="replay-timeline">
    <h3>Analysis timeline</h3>
    <p><small>Listening model · {analysis.acoustic_model ?? 'lif'}</small>{audio ? <><strong>{audio.flagged ? 'Possible drone sound' : 'Audio below threshold'}</strong>
      <small>Score {audio.score.toFixed(3)} · cutoff {analysis.audio_threshold.toFixed(2)}</small></>
      : <strong>{analysis.audio_message ?? 'Waiting for the first audio window'}</strong>}</p>
    <p><small>{PIPELINES[analysis.pipeline]}</small><strong>{state}</strong>{reason && <small>Triggered by {reason}</small>}
      {analysis.visual_message && <small>{analysis.visual_message}</small>}</p>
    {frame?.camera_phase&&<p><small>Uploaded camera stage</small><strong>{frame.camera_phase}</strong></p>}
    {analysis.visual_checked_frames===0&&flaggedAudio.length>0&&<p>The audio cue may finish at the clip boundary. Use a 250 ms model or a longer recording to leave video frames for visual checking.</p>}
    <p><small>{analysis.visual_checked_frames} of {analysis.bundle.frames.length} frames checked</small></p>
    {(analysis.cue_events.length > 0 || flaggedAudio.length > 0) && <div className="replay-cues" aria-label="Recording cues">
      {flaggedAudio.map(window => <button type="button" key={window.end_s} disabled={!ready} onClick={() => seek(window.end_s)}>
        {window.start_s.toFixed(2)}–{window.end_s.toFixed(2)} s · audio window
      </button>)}
      {analysis.cue_events.map(event => <button type="button" key={event.offset_s} disabled={!ready} onClick={() => seek(event.offset_s)}>
        {event.offset_s.toFixed(2)} s · {event.cues.map(cue => CUES[cue]).join(' + ')}
      </button>)}
    </div>}
  </div>
}

function PipelineResults({ runs, overlay, onOverlay }) {
  const referenceFrames = runs[0].reference_frames
  const percent = value => value == null ? '—' : `${(value * 100).toFixed(1)}%`
  return <section className="replay-comparison" aria-label="Visual pipeline results">
    <div className="replay-comparison-header">
      <h3>{runs.length > 1 ? 'Pipeline comparison' : 'Pipeline result'}</h3>
      {runs.length > 1 && <label>Overlay <select aria-label="Overlay" value={overlay} onChange={event => onOverlay(Number(event.target.value))}>
        {runs.map((run, index) => <option key={run.pipeline} value={index}>{PIPELINES[run.pipeline]}</option>)}
      </select></label>}
    </div>
    <div className="replay-comparison-scroll"><table>
      <thead><tr><th scope="col">Pipeline</th><th scope="col">Frames checked</th>
        <th scope="col">Frames with boxes</th><th scope="col">Track IDs</th><th scope="col">Mean check</th>
        {referenceFrames != null && <><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></>}
      </tr></thead>
      <tbody>{runs.map(run => <tr key={run.pipeline}>
        <th scope="row">{PIPELINES[run.pipeline]}{run.visual_message && <small>{run.visual_message}</small>}</th>
        <td>{run.visual_checked_frames}</td><td>{run.visual_checked_frames ? run.visual_detected_frames : '—'}</td>
        <td>{run.visual_checked_frames ? run.visual_track_ids : '—'}</td>
        <td>{run.visual_mean_ms == null ? '—' : `${run.visual_mean_ms.toFixed(1)} ms`}</td>
        {referenceFrames != null && <><td>{percent(run.quality?.precision)}</td>
          <td>{percent(run.quality?.recall)}</td><td>{percent(run.quality?.f1)}</td></>}
      </tr>)}</tbody>
    </table></div>
    <p>{referenceFrames == null
      ? 'Add manual replay JSON for precision, recall and F1.'
      : `Accuracy uses ${referenceFrames} annotated frames at IoU 0.5.`} Mean check time excludes the first check.</p>
  </section>
}

export function AnnotatedVideo({ active, tracks, onSelectObservation, onEvidence }) {
  const [visualNames,setVisualNames]=useState(PIPELINES)
  useEffect(()=>{let active=true;request('/api/model-lab/comparison').then(r=>{if(active)setVisualNames(Object.fromEntries(['rfdetr','yolo','yolov8'].map(id=>[id,r.visual?.find(m=>m.pipeline===id)?.name??PIPELINES[id]])))}).catch(()=>{});return()=>{active=false}},[])
  const [clip, setClip] = useState(null)
  const [frame, setFrame] = useState(null)
  const [ready, setReady] = useState(false)
  const [busy, setBusy] = useState(null)
  const [playbackTime, setPlaybackTime] = useState(0)
  const [overlay, setOverlay] = useState(0)
  const [error, setError] = useState('')
  const video = useRef(null)
  const analysis = clip?.runs?.[overlay]
  const bundle = analysis?.bundle ?? clip?.bundle

  useEffect(() => { if (!active) video.current?.pause() }, [active])

  useEffect(() => {
    if (!clip) return
    return () => URL.revokeObjectURL(clip.url)
  }, [clip])

  useEffect(() => {
    const player = video.current
    if (!player || !ready || !player.requestVideoFrameCallback) return
    let callback
    function render(_now, metadata) {
      setFrame(frameAtTime(bundle, metadata.mediaTime))
      setPlaybackTime(replayClock(player, bundle))
      callback = player.requestVideoFrameCallback(render)
    }
    callback = player.requestVideoFrameCallback(render)
    return () => player.cancelVideoFrameCallback(callback)
  }, [bundle, ready, clip])

  async function load(event) {
    event.preventDefault()
    const { footage, audio, annotations, visualPipeline, activation, acousticModel, refinement } = event.currentTarget.elements
    const mode = event.nativeEvent.submitter?.value === 'manual' ? 'manual' : 'analyze'
    setBusy(mode)
    setError('')
    try {
      const file = footage.files[0]
      const manifest = annotations.files[0]
      const wav = audio.files[0]
      if (mode === 'analyze' && ['audio-only','audio-zone-handoff'].includes(activation.value) && !wav) {
        throw new Error('Select a matching WAV for audio-only activation.')
      }
      if (mode === 'manual' && (!file || !manifest || file.size > 128 * 1024 ** 2 || manifest.size > 16 * 1024 ** 2)) {
        throw new Error('Select a video up to 128 MiB and a JSON bundle up to 16 MiB.')
      }
      if (mode === 'analyze' && (!file || file.size > 100 * 1024 ** 2 || wav?.size > 12 * 1024 ** 2 || manifest?.size > 16 * 1024 ** 2)) {
        throw new Error('Select an MP4 up to 100 MiB, an optional WAV up to 12 MiB and optional JSON up to 16 MiB.')
      }
      if (!globalThis.crypto?.subtle) throw new Error('Open the console on localhost or HTTPS.')
      const result = mode === 'analyze' ? await analyzeRecordedReplay(file, wav, visualPipeline.value, manifest, activation.value, acousticModel.value, refinement.checked?'anchored':'none') : null
      const runs = result && (result.runs ?? [result]).map(run => ({ ...run, bundle: parseReplay(JSON.stringify(run.bundle)) }))
      const manual = runs ? null : parseReplay(await manifest.text())
      const hash = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
      const digest = Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join('')
      const bundles = runs ? runs.map(run => run.bundle) : [manual]
      if (bundles.some(bundle => digest !== bundle.video_sha256)) throw new Error('This annotation bundle belongs to a different video.')
      setReady(false)
      setFrame(null)
      setPlaybackTime(0)
      setOverlay(0)
      setClip({ file, bundle: manual, runs, url: URL.createObjectURL(file), name: file.name })
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(null)
    }
  }

  const sync = event => {
    if (!ready) return
    const player = event.currentTarget
    setFrame(frameAtTime(bundle, player.currentTime))
    setPlaybackTime(replayClock(player, bundle))
  }
  return <section className="panel regional-panel annotated-panel">
    <div className="panel-heading"><div><small>LOCAL FILES</small><h2>Upload audio and video</h2></div>
      {bundle && <span className="badge cyan">{analysis ? PIPELINES[analysis.pipeline] : PIPELINES[bundle.source] ??
        (bundle.source === 'manual' ? 'Manual annotations' : 'Recorded analysis')}</span>}
    </div>
    <form className="video-inputs" onSubmit={load}>
      <label>Video <input type="file" name="footage" accept="video/*" required /></label>
      <label>Matching audio WAV <input type="file" name="audio" accept=".wav,audio/wav" /></label>
      <label>Visual pipeline <select name="visualPipeline" aria-label="Visual pipeline" defaultValue="rfdetr">
        {Object.entries(visualNames).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        <option value="compare-all">Compare all visual models</option>
      </select></label>
      <label>Listening model <select name="acousticModel" aria-label="Replay listening model" defaultValue="lif250">
        {['lif250','eff500','trigger250'].map(id=><option key={id} value={id}>{({lif250:'LIF SNN · 250 ms',eff500:'EfficientAT · 500 ms',trigger250:'Trigger SNN · 250 ms'})[id]}</option>)}
      </select></label>
      <label>Activation <select name="activation" aria-label="Activation" defaultValue="audio-zone-handoff">
        <option value="audio-zone-handoff">Audio → search → track → zone exit</option>
        <option value="audio-or-motion">Audio + motion fallback</option>
        <option value="audio-only">Audio only</option>
        <option value="audio-or-periodic">Audio + periodic visual checks</option>
        <option value="always">Continuous visual benchmark</option>
      </select></label>
      <label><input type="checkbox" name="refinement"/>RF-DETR small-drone crops (slower)</label>
      <label>Replay JSON <input type="file" name="annotations" accept=".json" /></label>
      <button value="analyze" disabled={busy != null}>{busy === 'analyze' ? 'Analyzing…' : 'Analyze recording'}</button>
      <button value="manual" formNoValidate disabled={busy != null}>{busy === 'manual' ? 'Verifying…' : 'Open replay'}</button>
    </form>
    <p className="padded replay-input-note">Use a synchronized MP4 and PCM WAV up to 30 seconds. The two SNN listeners collect 250 ms; EfficientAT collects 500 ms. Sustained confirmation needs additional updates. Optional RF-DETR crops trade speed for small-object detail. Audio triggers detection on the matching video; playback shows boxes, IDs and paths after analysis. The exported MP4 contains visible annotations and no audio track.</p>
    {error && <p className="padded" role="alert">{error}</p>}
    {clip?.runs && <div className="padded"><button disabled={busy!=null||!ready||bundle.source==='recorded'} onClick={async()=>{
      setBusy('export');setError('')
      try{
        const result=await exportTrackedVideo(clip.file,bundle)
        const url=URL.createObjectURL(result),link=document.createElement('a')
        link.href=url;link.download=`${clip.name.replace(/\.[^.]+$/,'')}-${analysis.pipeline}-tracked.mp4`;link.click()
        setTimeout(()=>URL.revokeObjectURL(url),60000)
      }catch(e){setError(e.message)}finally{setBusy(null)}
    }}>{busy==='export'?'Rendering tracked video…':'Download tracked MP4 (silent)'}</button></div>}
    {clip?.runs && <PipelineResults runs={clip.runs} overlay={overlay} onOverlay={index => {
      setOverlay(index)
      if (ready) setFrame(frameAtTime(clip.runs[index].bundle, video.current.currentTime))
    }} />}
    {clip && <div className="annotated-content">
      <div className="annotated-stage" style={{ aspectRatio: bundle.width + '/' + bundle.height }}>
        <video key={clip.url} ref={video} src={clip.url} controls muted playsInline onSeeked={sync} onEnded={sync}
          onTimeUpdate={event => { if (!video.current?.requestVideoFrameCallback) sync(event) }}
          onError={() => { setReady(false); setError('This browser could not decode the video.') }}
          onLoadedMetadata={event => {
            const player = event.currentTarget
            if (player.videoWidth !== bundle.width || player.videoHeight !== bundle.height ||
                !Number.isFinite(player.duration) || bundle.frames.at(-1).offset_s >= player.duration) {
              setError('Video dimensions or duration do not match the replay bundle.')
              return
            }
            setReady(true)
            setFrame(frameAtTime(bundle, player.currentTime))
            setPlaybackTime(player.currentTime)
          }}/>
        {ready && frame?.boxes.map((box, index) => {
          const [left, top, right, bottom] = box.xyxy
          const { width, height } = bundle
          const tone = detectionStatus(box.label, box.confidence).tone
          return <span className={'video-box ' + tone} key={index} style={{
            left: left / width * 100 + '%', top: top / height * 100 + '%',
            width: (right - left) / width * 100 + '%', height: (bottom - top) / height * 100 + '%',
          }}><span>{box.label}{box.track_id ? ` · ${box.track_id}` : ''}</span></span>
        })}
      </div>
      <div className="video-observations">
        <p>{ready && frame ? `Frame ${frame.index} · +${frame.offset_s.toFixed(3)} s` : 'No annotation for this frame'}</p>
        {analysis && <ReplayTimeline analysis={analysis} frame={frame} time={playbackTime} ready={ready}
          seek={time => {
            if (!ready) return
            const player = video.current
            player.currentTime = Math.min(time, player.duration)
            setPlaybackTime(replayClock(player, bundle))
          }} />}
        {ready && frame?.boxes.map((box, index) => {
          const link = linkedTrack(box, tracks)
          return <button key={index} title={link ? 'Inspect linked observation' : 'Select this frame as local evidence'}
            onClick={() => {
              if (link) onSelectObservation(link.id, link.index)
              onEvidence({ video: clip.name, video_sha256: bundle.video_sha256,
                source: bundle.source, frame: frame.index, offset_s: frame.offset_s, label: box.label,
                linked_track_id: link?.id ?? null, camera_id: link ? box.camera_id : null,
                observation_timestamp: link ? box.observation_timestamp : null })
            }}>{box.label}{box.confidence != null ? ` · ${Math.round(box.confidence * 100)}%` : ''} · {link ? 'Inspect track' : 'Select evidence'}</button>
        })}
      </div>
    </div>}
    {clip && <MovementHex homeZone={frame?.home_hex} frames={bundle.frames} width={bundle.width} height={bundle.height} until={playbackTime}/>}
  </section>
}
