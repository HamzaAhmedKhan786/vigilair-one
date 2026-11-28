import test from 'node:test'
import assert from 'node:assert/strict'
import {wakeStep,audioTriggerDecision,expiredBackground,cameraAccessError} from './modelLab.mjs'

test('a positive raw score is not labelled confirmed when calibration blocks it',()=>{
 const audio={score:.99,wake_eligible:false,suppression_reason:'Background calibration required'}
 assert.match(audioTriggerDecision(audio,{wake:true},.93),/Blocked: Background calibration required/)
})

test('camera decision agrees with sustained wake and exposes the zone-exit latch',()=>{
 const audio={score:.99,wake_eligible:true,quiet_gated:false}
 const one=wakeStep({},.99,{threshold:.93}),two=wakeStep(one,.99,{threshold:.93})
 assert.match(audioTriggerDecision(audio,one,.93,'listening'),/Confirming/)
 assert.match(audioTriggerDecision(audio,two,.93,'listening'),/Confirmed drone audio cue/)
 assert.match(audioTriggerDecision(audio,two,.93,'handed-off'),/waiting for the audio cue to clear/)
 assert.match(audioTriggerDecision({...audio,score:.272},wakeStep({},.272,{threshold:.93}),.93),/below wake threshold/)
})

test('lost calibration is distinguished from invalid audio and device errors are actionable',()=>{
 assert.equal(expiredBackground({status:422,message:'Background calibration expired; recalibrate this microphone'}),true)
 assert.equal(expiredBackground({status:422,message:'Use a valid WAV'}),false)
 assert.match(cameraAccessError({name:'NotAllowedError'}),/blocked/)
 assert.match(cameraAccessError({name:'NotReadableError'}),/Close other apps/)
})
