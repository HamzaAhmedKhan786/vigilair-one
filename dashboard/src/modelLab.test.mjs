import test from 'node:test'
import assert from 'node:assert/strict'
import {wakeStep,imageTracks,imageHex} from './modelLab.mjs'
test('single cue does not wake, sustained cue wakes, misses age out',()=>{
  let s=wakeStep({},.9,{threshold:.65});assert.equal(s.wake,false)
  s=wakeStep(s,.9,{threshold:.65});assert.equal(s.wake,true)
  for(let i=0;i<3;i++)s=wakeStep(s,0,{threshold:.65})
  assert.equal(s.wake,false)
})
test('image movement uses matching IDs, elapsed time and no future positions',()=>{
  const box=(x)=>({track_id:'a',xyxy:[x,10,x+10,20]})
  const frames=[{offset_s:0,boxes:[box(0)]},{offset_s:2,boxes:[box(20)]},{offset_s:4,boxes:[box(100)]}]
  const [track]=imageTracks(frames,2);assert.equal(track.last.x,25);assert.equal(track.speed,10);assert.equal(track.heading,90)
  assert.deepEqual(imageHex(0,0),{q:0,r:0,x:0,y:0})
})
