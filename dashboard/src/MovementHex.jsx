import React from 'react'
import { imageTracks,imageHex } from './modelLab.mjs'

export function MovementHex({ frames = [], width = 640, height = 480, until = Infinity, homeZone = null }) {
  const tracks=imageTracks(frames,until), size=Math.max(width,height)/14
  const cells=new Map()
  for(let y=0;y<=height+size;y+=size)for(let x=0;x<=width+size;x+=size){
    const cell=imageHex(x,y,size);cells.set(`${cell.q},${cell.r}`,cell)
  }
  const occupied=new Set(tracks.filter(t=>until-t.last.time<2 || !Number.isFinite(until)).map(t=>{
    const c=imageHex(t.last.x,t.last.y,size);return `${c.q},${c.r}`
  }))
  return <section className="panel movement-hex" aria-label="Measured image movement">
    <div className="panel-heading"><div><small>DETECTED BOX CENTERS · IMAGE COORDINATES</small><h2>Movement in hex cells</h2></div></div>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Observed image paths on a hexagonal grid">
      {[...cells].map(([id,c])=><polygon key={id} points={Array.from({length:6},(_,i)=>{
        const angle=(60*i-30)*Math.PI/180;return `${c.x+size*Math.cos(angle)},${c.y+size*Math.sin(angle)}`
      }).join(' ')} fill={occupied.has(id)?'#b4994a55':'transparent'} stroke={homeZone&&c.q===homeZone.q&&c.r===homeZone.r?'#f8e8a0':'#77877755'} strokeWidth={homeZone&&c.q===homeZone.q&&c.r===homeZone.r?Math.max(width,height)/350:Math.max(width,height)/1600}/>)}
      {tracks.map(t=><g key={t.id}><polyline points={t.points.map(p=>`${p.x},${p.y}`).join(' ')} fill="none" stroke="#d3c075" strokeWidth={Math.max(width,height)/500}/>
        <circle cx={t.last.x} cy={t.last.y} r={Math.max(width,height)/180} fill="#e8c35b"/>
        <text x={t.last.x+size/4} y={t.last.y} fill="currentColor" fontSize={size/3}>{t.id}</text></g>)}
    </svg>
    <div className="comparison-scroll"><table><thead><tr><th>Track</th><th>Hex (q,r)</th><th>Center (px)</th><th>Speed (px/s)</th><th>Image heading</th><th>Lat / lon / altitude</th></tr></thead>
      <tbody>{tracks.slice(-20).map(t=>{const c=imageHex(t.last.x,t.last.y,size);return <tr key={t.id}><td>{t.id}</td><td>{c.q}, {c.r}</td><td>{t.last.x.toFixed(1)}, {t.last.y.toFixed(1)}</td><td>{t.speed?.toFixed(1)??'—'}</td><td>{t.heading==null?'—':`${t.heading.toFixed(1)}°`}</td><td>Unavailable</td></tr>})}</tbody></table></div>
    <p className="padded research-note">{tracks.length?'Paths show detections up to the selected timestamp.':'No tracked detections yet.'} The outlined cell is the camera zone when assigned. Hex cells use image pixels. Image heading is clockwise from image-up; camera motion affects these measurements. Geographic position, altitude and speed in m/s require calibration or telemetry.</p>
  </section>
}
