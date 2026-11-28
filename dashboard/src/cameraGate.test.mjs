import test from 'node:test'
import assert from 'node:assert/strict'
import {initialCamera,audioCamera,observeCamera,cameraActive,periodicCamera,expireScan} from './cameraGate.mjs'
const box=(x,y=240,id='a')=>({track_id:id,confidence:.9,xyxy:[x-10,y-10,x+10,y+10]})
function located(){
  let s=audioCamera(initialCamera(),{wake:true,rawPositive:true,now:0})
  s=observeCamera(s,[box(320)],640,480,100)
  return observeCamera(s,[box(320)],640,480,800)
}
test('audio wakes camera and search has no five-second timeout',()=>{
  let s=audioCamera(initialCamera(),{wake:true,rawPositive:true,now:0})
  assert.equal(s.phase,'searching')
  s=audioCamera(s,{wake:false,rawPositive:false,now:60000})
  s=expireScan(s,60000);s=observeCamera(s,[],640,480,60000)
  assert.equal(cameraActive(s),true);assert.equal(s.phase,'searching')
})
test('two visual checks locate target, lost detections keep camera on',()=>{
  let s=located();assert.equal(s.phase,'tracking');assert.ok(s.home)
  s=observeCamera(s,[],640,480,900);assert.equal(s.phase,'reacquiring');assert.equal(cameraActive(s),true)
  s=observeCamera(s,[box(321,240,'new-id')],640,480,1600)
  assert.equal(s.phase,'tracking');assert.equal(s.target.id,'new-id')
})
test('three observed zone exits switch off and continuing audio cannot re-open camera',()=>{
  let s=located()
  for(let i=0;i<2;i++)s=observeCamera(s,[box(420)],640,480,1000+i*700)
  assert.equal(cameraActive(s),true)
  s=observeCamera(s,[box(420)],640,480,2400)
  assert.equal(s.phase,'handed-off');assert.equal(cameraActive(s),false);assert.ok(s.lastHandoff)
  s=audioCamera(s,{wake:true,rawPositive:true,now:2500});assert.equal(s.phase,'handed-off')
  s=periodicCamera(s,2600);assert.equal(s.phase,'handed-off')
  s=audioCamera(s,{wake:false,rawPositive:false,now:3000});assert.equal(s.phase,'handed-off')
  s=audioCamera(s,{wake:false,rawPositive:false,now:4100});assert.equal(s.phase,'listening')
})
test('brief boundary jitter and another detection do not cause a handoff',()=>{
  let s=located(),home=s.home
  s=observeCamera(s,[box(420)],640,480,1000)
  s=observeCamera(s,[box(320)],640,480,1700);assert.equal(s.exitCount,0)
  s=observeCamera(s,[box(50,50,'unrelated')],640,480,2400)
  assert.equal(s.phase,'reacquiring');assert.deepEqual(s.home,home)
})
test('a periodic scan ends without detections and an audio cue upgrades it to search',()=>{
  let s=periodicCamera(initialCamera(),0);assert.equal(cameraActive(s),true)
  assert.equal(expireScan(s,2100).phase,'listening')
  s=audioCamera(s,{wake:true,rawPositive:true,now:1000});assert.equal(expireScan(s,10000).phase,'searching')
})
