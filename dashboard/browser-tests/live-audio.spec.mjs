import {test,expect} from '@playwright/test'

async function setup(page,context,state){
 await context.grantPermissions(['camera','microphone'])
 await page.addInitScript(()=>{
   const original=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
   window.testMedia=[]
   navigator.mediaDevices.getUserMedia=async options=>{
     if(options.video){window.testVideoAttempts=(window.testVideoAttempts??0)+1;if(window.testDenyVideo)throw new DOMException('Permission denied','NotAllowedError')}
     const stream=await original(options)
     window.testMedia.push({audio:Boolean(options.audio),video:Boolean(options.video),at:Date.now(),stream})
     return stream
   }
 })
 await page.route('**/api/**',route=>{
   const url=new URL(route.request().url()),path=url.pathname
   if(path==='/api/model-lab/comparison')return route.fulfill({json:{audio:[{id:'lif250',name:'LIF SNN · 250 ms',window_s:.25,threshold:.93,available:true}],visual:[]}})
   if(path==='/api/model-lab/warm-audio')return route.fulfill({json:{ready:true}})
   if(path==='/api/model-lab/background'){
     state.expired=false
     state.backgroundBytes=route.request().postDataBuffer().length
     return route.fulfill({json:{id:'00000000-0000-0000-0000-000000000001',seconds:3,rms_dbfs:-35}})
   }
   if(path==='/api/model-lab/audio'){
     state.audio.push({at:Date.now(),bytes:route.request().postDataBuffer().length,profile:url.searchParams.get('background_id')})
     if(url.searchParams.has('background_id')&&state.expired)return route.fulfill({status:422,json:{detail:'Background calibration expired; recalibrate this microphone'}})
     const eligible=Boolean(url.searchParams.get('background_id')&&state.novel)
     return route.fulfill({json:{score:.99,threshold:.93,wake_eligible:eligible,
       suppression_reason:eligible?null:url.searchParams.has('background_id')?'Matches calibrated background':'Background calibration required',
       inference_ms:2.5,window_s:.25,capture_ms:250,sound_class:'drone_candidate'}})
   }
   if(path==='/api/model-lab/frame')return route.fulfill({json:{pipeline:'rfdetr',width:640,height:480,boxes:state.boxes??[],inference_ms:40}})
   if(path.startsWith('/api/model-lab/sessions/'))return route.fulfill({json:{stopped:true}})
   return route.fulfill({status:503})
 })
 await page.goto('/')
 await expect(page.getByLabel('Listening model',{exact:true})).toHaveValue('lif250')
 await expect(page.getByLabel('Periodic visual safety check')).not.toBeChecked()
 await page.getByRole('button',{name:'Start listening',exact:true}).click()
}

test('short windows return quickly, high background scores never open camera',async({page,context})=>{
 const state={audio:[],novel:false};await setup(page,context,state)
 await expect(page.getByLabel('Live audio result')).toContainText('0.990',{timeout:5000})
 const micAt=await page.evaluate(()=>window.testMedia.find(x=>x.audio).at)
 expect(state.audio[0].at-micAt).toBeLessThan(1500)
 expect(state.audio[0].bytes).toBe(8044)
 await expect(page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true})).toBeEnabled({timeout:6000})
 await page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true}).click()
 await expect(page.getByText('Background calibrated.',{exact:false})).toBeVisible()
 await expect(page.getByLabel('Live audio result')).toContainText('Matches calibrated background')
 const before=state.audio.length
 await expect.poll(()=>state.audio.length).toBeGreaterThan(before+5)
 expect(await page.evaluate(()=>window.testMedia.filter(x=>x.video).length)).toBe(0)
 expect(state.backgroundBytes).toBe(96044)
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
 expect(await page.evaluate(()=>window.testMedia.every(x=>x.stream.getTracks().every(t=>t.readyState==='ended')))).toBe(true)
})

test('a new sustained cue after calibration activates camera and stop releases devices',async({page,context})=>{
 const state={audio:[],novel:false};await setup(page,context,state)
 await expect(page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true})).toBeEnabled({timeout:6000})
 await page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true}).click()
 await expect(page.getByText('Background calibrated.',{exact:false})).toBeVisible()
 const cueAt=Date.now();state.novel=true
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible({timeout:5000})
 const cameraAt=await page.evaluate(()=>window.testMedia.find(x=>x.video).at)
 expect(cameraAt-cueAt).toBeLessThan(2500)
 await expect(page.getByText('Confirmed audio cue',{exact:true})).toBeVisible()
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
 await expect(page.getByText('Listening stopped. Microphone and camera released.')).toBeVisible()
 expect(await page.locator('.live-detection video').evaluate(v=>v.srcObject)).toBeNull()
})

test('periodic camera activation is explicit and independent of audio',async({page,context})=>{
 const state={audio:[],novel:false}
 await setup(page,context,state)
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
 await page.getByLabel('Periodic visual safety check').check()
 await page.getByLabel('Scan interval (s)').fill('5')
 await page.getByRole('button',{name:'Start listening',exact:true}).click()
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible({timeout:9000})
 await expect(page.getByText('Periodic visual check',{exact:true})).toBeVisible()
 expect(state.audio.every(a=>!a.profile)).toBe(true)
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
})


test('camera searches without timeout, tracks, and switches off after confirmed zone exit',async({page,context})=>{
 const state={audio:[],novel:false,boxes:[]};await setup(page,context,state)
 await expect(page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true})).toBeEnabled({timeout:6000})
 await page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true}).click()
 await expect(page.getByText('Background calibrated.',{exact:false})).toBeVisible()
 state.novel=true
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible({timeout:5000})
 await expect(page.getByLabel('Camera lifecycle')).toContainText('Camera stage: searching')
 await page.waitForTimeout(5500)
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible()
 state.boxes=[{track_id:'a',confidence:.9,label:'drone',xyxy:[310,230,330,250]}]
 await expect(page.getByLabel('Camera lifecycle')).toContainText('Camera stage: tracking',{timeout:4000})
 state.boxes=[]
 await expect(page.getByLabel('Camera lifecycle')).toContainText('Camera stage: reacquiring')
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible()
 state.boxes=[{track_id:'b',confidence:.9,label:'drone',xyxy:[390,230,410,250]}]
 await expect(page.getByLabel('Camera lifecycle')).toContainText('Camera stage: handed-off',{timeout:5000})
 await expect(page.getByText('Camera active',{exact:true})).not.toBeVisible()
 await page.waitForTimeout(1000)
 expect(await page.evaluate(()=>window.testMedia.filter(x=>x.video).length)).toBe(1)
 state.novel=false
 await expect(page.getByLabel('Camera lifecycle')).toContainText('Camera stage: listening',{timeout:4000})
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
})


test('lost background calibration disarms the cue and can be recalibrated without restarting',async({page,context})=>{
 const state={audio:[],novel:false};await setup(page,context,state)
 const calibrate=page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true})
 await expect(calibrate).toBeEnabled({timeout:6000});await calibrate.click()
 await expect(page.getByText('Audio wake:',{exact:false})).toContainText('armed with measured background')
 state.expired=true
 await expect(page.getByText('Audio wake:',{exact:false})).toContainText('disarmed',{timeout:5000})
 await expect(page.getByLabel('Audio trigger decision')).toContainText('calibration required')
 expect(await page.evaluate(()=>window.testMedia.filter(x=>x.video).length)).toBe(0)
 await calibrate.click();state.novel=true
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible({timeout:5000})
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
})

test('a denied camera request is visible and can be retried after a confirmed cue',async({page,context})=>{
 const state={audio:[],novel:false};await setup(page,context,state)
 await page.evaluate(()=>{window.testDenyVideo=true})
 const calibrate=page.getByRole('button',{name:'Calibrate from last 3 s (no drone)',exact:true})
 await expect(calibrate).toBeEnabled({timeout:6000});await calibrate.click();state.novel=true
 await expect(page.getByLabel('Camera access error')).toContainText('blocked',{timeout:5000})
 expect(await page.evaluate(()=>window.testVideoAttempts)).toBe(1)
 const before=state.audio.length;await expect.poll(()=>state.audio.length).toBeGreaterThan(before+2)
 await page.evaluate(()=>{window.testDenyVideo=false})
 await page.getByRole('button',{name:'Retry camera',exact:true}).click()
 await expect(page.getByText('Camera active',{exact:true})).toBeVisible({timeout:5000})
 expect(await page.evaluate(()=>window.testVideoAttempts)).toBe(2)
 await page.getByRole('button',{name:'Stop listening',exact:true}).click()
})
