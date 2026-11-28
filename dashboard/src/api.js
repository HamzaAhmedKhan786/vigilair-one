const BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, { signal: AbortSignal.timeout(4000), ...options, headers: { 'Content-Type': 'application/json', ...options.headers } })
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`)
  return response.json()
}

export const api = {
  sites: () => request('/api/sites'),
  cameras: () => request('/api/cameras'),
  tracks: () => request('/api/tracks'),
  reset: () => request('/api/replay/reset', { method: 'POST' }),
  analytics: (id, site) => request(`/api/tracks/${encodeURIComponent(id)}/analytics?site_id=${encodeURIComponent(site)}`),
  globalTracks: () => request('/api/global-tracks'),
  globalTrack: id => request(`/api/global-tracks/${encodeURIComponent(id)}`),
  incident: id => request(`/api/incidents/${encodeURIComponent(id)}`),
  allocation: id => request(`/api/tracks/${encodeURIComponent(id)}/resource-allocation`),
  brief: id => request(`/api/tracks/${encodeURIComponent(id)}/brief`),
  decide: (id, decision) => request(`/api/tracks/${encodeURIComponent(id)}/decisions`, { method: 'POST', body: JSON.stringify(decision) }),
  researchScenario: () => request('/api/research/scenario'),
  researchModels: () => request('/api/research/models'),
  refreshResearchModels: () => request('/api/research/models/refresh', { method: 'POST' }),
  researchSensors: () => request('/api/research/sensors'),
  createResearchSensor: sensor => request('/api/research/sensors', { method: 'POST', body: JSON.stringify(sensor) }),
  deleteResearchSensor: id => request(`/api/research/sensors/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  researchMedia: () => request('/api/research/media'),
  researchMediaDetail: id => request(`/api/research/media/${encodeURIComponent(id)}`),
  researchVisualization: id => request(`/api/research/media/${encodeURIComponent(id)}/visualization`),
  researchAnnotate: (id, value) => request(`/api/research/media/${encodeURIComponent(id)}/annotations`, { method: 'POST', body: JSON.stringify(value) }),
  researchHealth: () => request('/api/research/health'),
}

export const researchContentUrl = id => `${BASE}/api/research/media/${encodeURIComponent(id)}/content`

export async function analyzeRecordedReplay(video, audio, pipeline, reference, activation = 'audio-or-motion', acousticModel = 'lif', refinement = 'none') {
  const body = new FormData()
  body.append('video', video)
  if (audio) body.append('audio', audio)
  if (reference) body.append('reference', reference)
  const params = new URLSearchParams({ pipeline, activation, acoustic_model: acousticModel, refinement })
  const response = await fetch(`${BASE}/api/experiments/recorded-replay?${params}`, {
    method: 'POST', body, signal: AbortSignal.timeout(300000),
  })
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}))
    throw new Error(typeof detail === 'string' ? detail : `Analysis failed (${response.status})`)
  }
  return response.json()
}

export async function uploadResearchMedia(file, siteId, sensorId) {
  const params = new URLSearchParams({ filename: file.name, site_id: siteId, sensor_id: sensorId })
  const response = await fetch(`${BASE}/api/research/media?${params}`, {
    method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
    signal: AbortSignal.timeout(60000),
  })
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}))
    throw new Error(detail.detail || `${response.status} ${response.statusText}`)
  }
  return response.json()
}


export async function exportTrackedVideo(video,bundle){
  const {byIndex,...serializable}=bundle
  const body=new FormData();body.append('video',video)
  body.append('replay',new Blob([JSON.stringify(serializable)],{type:'application/json'}),'replay.json')
  const response=await fetch(`${BASE}/api/experiments/render-tracked-video`,{method:'POST',body,signal:AbortSignal.timeout(300000)})
  if(!response.ok){const {detail}=await response.json().catch(()=>({}));throw new Error(typeof detail==='string'?detail:`Video export failed (${response.status})`)}
  return response.blob()
}
