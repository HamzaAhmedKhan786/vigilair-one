"""Local model comparison and bounded, opt-in microphone/camera inference."""
from functools import lru_cache
from threading import Lock
from time import monotonic,perf_counter
from typing import Literal
import io,json,math,uuid
import cv2
import numpy as np
from fastapi import APIRouter,HTTPException,Request,Query
from starlette.concurrency import run_in_threadpool
from .config import ROOT,get_settings
from .recorded_replay import lif_module,ReplayVision,RFDETRReplayVision,yolov8_settings

router=APIRouter(prefix='/api/model-lab')
AudioModel=Literal['eff500','trigger-v1','trigger250','lif250','lif','small','large','mn10as','cnn14','legacy5s','vehicle','pair','triple']
inference_lock=Lock()
audio_lock=Lock()
backgrounds={}
sessions={}

def comparison():
    path=ROOT/'artifacts'/'model-audit.json'
    if not path.exists():path=ROOT/'artifacts'/'model-comparison.json'
    if path.exists():report=json.loads(path.read_text())
    else:
        p=ROOT/'artifacts'/'audio-training'/'progress.json'
        report=json.loads(p.read_text()) if p.exists() else {'audio':[]}
        report['training_in_progress']=True
        if not any(m['id']=='lif' for m in report['audio']):
            report['audio'].insert(0,{'id':'lif','name':'LIF SNN','threshold':.65,'window_s':5})
        report['visual']=json.loads((ROOT/'artifacts'/'visual-training'/'visual-model-results.json').read_text())['models']
    fast=ROOT/'artifacts'/'fast-lif-results.json'
    if not any(m['id']=='lif250' for m in report['audio']) and fast.exists() and (ROOT/'audio_detector'/'out'/'drone_lif_250ms.pt').exists():
        result=json.loads(fast.read_text(encoding='utf-8'))
        report['audio']=[m for m in report['audio'] if m['id']!='lif250']
        report['audio'].insert(0,{'id':'lif250','name':'LIF SNN · 250 ms (streaming)',
          'window_s':.25,'threshold':result['threshold'],'mean_window_ms':result['mean_inference_ms'],
          'class_accuracy':None,'evaluation_mode':'sustained wake over held-out 5-second clips',**result['validation']})
        report['fast_audio_protocol']=result['protocol']
    if not any(m['id']=='trigger-v1' for m in report['audio']):
        package=json.loads((ROOT/'models/trigger-snn-v1/package.json').read_text(encoding='utf-8'))
        report['audio'].append({'id':'trigger-v1','name':'Linked Trigger SNN v1 · 5 s','window_s':5,
          'threshold':package['provenance']['validation_threshold'],'class_accuracy':None,
          'validation_warning':'Source selected its epoch and threshold on official valid; this validation is optimistic.'})
    short=ROOT/'artifacts/trigger-short-results.json'
    if short.exists() and not any(m['id']=='trigger250' for m in report['audio']):
        result=json.loads(short.read_text(encoding='utf-8'))
        report['audio'].append({'id':'trigger250','name':result['name'],'window_s':.25,
          'threshold':result['threshold'],'mean_window_ms':result['mean_inference_ms'],'class_accuracy':None,**result['validation']})
    efficient=ROOT/'artifacts/eff500-results.json'
    if efficient.exists() and not any(m['id']=='eff500' for m in report['audio']):
        report['audio'].append(json.loads(efficient.read_text()))
    selection=ROOT/'artifacts/dashboard-models.json'
    report['dashboard_selection']=json.loads(selection.read_text()) if selection.exists() else {'audio':['lif250','trigger250','eff500'],'visual':['rfdetr','yolo','yolov8']}
    for m in report['audio']:
        if m['id']=='trigger-v1':m['available']=(ROOT/'models/trigger-snn-v1/snn_seed0.pt').exists()
        elif m['id']=='trigger250':m['available']=(ROOT/'audio_detector/out/trigger_250ms.pt').exists()
        else:m['available']=m['id'] in ('lif','lif250') or all((ROOT/'audio_detector'/'out'/'suite'/f'{n}.pt').exists()
             for n in ({'pair':['small','mn10as'],'triple':['small','mn10as','cnn14']}.get(m['id'],[m['id']])))

    return report

@router.get('/comparison')
def get_comparison():return comparison()

@lru_cache(maxsize=1)
def snn():return lif_module().load_audio_model(get_settings().resolve(get_settings().replay_audio_weights))

def score_audio(data,model,background_id=None):
    module=lif_module()
    import torch
    torch.set_num_threads(2)
    try:samples=module.read_wav(io.BytesIO(data))
    except Exception as e:raise ValueError('Use a valid 16-bit PCM WAV') from e
    seconds=len(samples)/16000
    if not .1<=seconds<=5.1:raise ValueError('Audio window must be 0.1–5 seconds')
    info=next((m for m in comparison()['audio'] if m['id']==model and m['available']),None)
    if info is None:raise ValueError('This acoustic model has not finished training')
    if seconds<info['window_s']-.05:raise ValueError(f"Collect a complete {info['window_s']}-second window")
    rms=float(20*np.log10(max(float(np.sqrt(np.mean(samples*samples))),1e-12)))
    t=perf_counter();cp=None
    if rms < -60:score=0.;sound='quiet'
    elif model in ('trigger-v1','trigger250'):
        from audio_detector.trigger_snn import predict
        score,_=predict(samples,model);sound='drone_candidate' if score>=info['threshold'] else 'background'
    elif model=='lif250':
        from audio_detector.fast_lif import predict
        score,_=predict(samples[-4000:]);sound='drone_candidate' if score>=info['threshold'] else 'background'
    elif model=='lif':
        network,_=snn();score=module.score_audio_windows(network,samples[-80000:])[0]['score'];sound='drone_candidate' if score>=info['threshold'] else 'background'
    else:
        from audio_detector.model_suite import predict_window,CLASSES
        cp,score=predict_window(model,samples[-int(info['window_s']*16000):]);sound=CLASSES[int(np.argmax(cp))]
    inference_ms=(perf_counter()-t)*1000
    eligible=False;reason='Background calibration required';change={}
    if background_id:
        profile=backgrounds.get(str(background_id))
        if profile is None or monotonic()-profile['created']>7200:
            raise ValueError('Background calibration expired; recalibrate this microphone')
        from audio_detector.fast_lif import background_change
        changed,change=background_change(samples,profile)
        eligible=bool(changed and rms>=-60)
        reason=None if eligible else ('Quiet window' if rms < -60 else 'Matches calibrated background')
    return {'model':model,'score':score,'wake_eligible':eligible,'suppression_reason':reason,**change,'threshold':info['threshold'],'sound_class':sound,
            'class_probs':cp.tolist() if cp is not None else None,'rms_dbfs':rms,
            'quiet_gated':rms < -60,'inference_ms':inference_ms,'window_s':seconds,'decision_ms':(perf_counter()-t)*1000,'capture_ms':info['window_s']*1000}

async def bounded(request,limit):
    body=bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body)>limit:raise HTTPException(413,'Input exceeds this endpoint limit')
    return bytes(body)

@router.post('/audio')
async def audio(request:Request,model:AudioModel='lif',background_id:uuid.UUID|None=None):
    data=await bounded(request,2*1024*1024)
    if not audio_lock.acquire(False):raise HTTPException(409,'Inference busy; retry the next window')
    try:return await run_in_threadpool(score_audio,data,model,background_id)
    except ValueError as e:raise HTTPException(422,str(e)) from e
    finally:audio_lock.release()

def infer_frame(data,session,pipeline,refinement='none'):
    now=monotonic()
    for key in list(sessions):
        if now-sessions[key]['updated']>300:del sessions[key]
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as header:
            w,h=header.size
            if w*h>1920*1080 or max(w,h)>1920:raise ValueError('Use a JPEG frame at 1080p or smaller')
    except OSError as e:raise ValueError('Invalid JPEG frame') from e
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[0]*image.shape[1]>1920*1080 or max(image.shape[:2])>1920:
        raise ValueError('Use a JPEG frame at 1080p or smaller')
    key=(session,pipeline,refinement)
    if key not in sessions:
        if len(sessions)>=4:del sessions[min(sessions,key=lambda k:sessions[k]['updated'])]
        vision=RFDETRReplayVision(get_settings().model_copy(update={'rfdetr_refinement_mode':refinement})) if pipeline=='rfdetr' else ReplayVision(yolov8_settings(get_settings()) if pipeline=='yolov8' else get_settings())
        if vision.message:raise ValueError(vision.message)
        sessions[key]={'vision':vision,'updated':now}
    state=sessions[key];state['updated']=now
    h,w=image.shape[:2];start=perf_counter()
    boxes=state['vision'].boxes(image,w,h,1,False)
    return {'pipeline':pipeline,'refinement':refinement,'boxes':boxes,'width':w,'height':h,'inference_ms':(perf_counter()-start)*1000}

@router.post('/frame')
async def frame(request:Request,session:uuid.UUID,pipeline:Literal['yolo','yolov8','rfdetr']='rfdetr',refinement:Literal['none','roi','anchored']='none'):
    data=await bounded(request,3*1024*1024)
    # Validate JPEG header before the image decoder and expensive model loading.
    if not data.startswith(b'\xff\xd8\xff'):raise HTTPException(415,'Send a JPEG frame')
    if not inference_lock.acquire(False):raise HTTPException(409,'Inference busy; retry the next frame')
    try:return await run_in_threadpool(infer_frame,data,str(session),pipeline,refinement)
    except ValueError as e:raise HTTPException(422,str(e)) from e
    finally:inference_lock.release()

@router.delete('/sessions/{session}')
def stop_session(session:uuid.UUID):
    if not inference_lock.acquire(False):raise HTTPException(409,'Inference busy')
    try:
        for key in list(sessions):
            if key[0]==str(session):del sessions[key]
        return {'stopped':True}
    finally:inference_lock.release()


def calibrate(data):
    from audio_detector.fast_lif import background_profile
    try:samples=lif_module().read_wav(io.BytesIO(data))
    except Exception as e:raise ValueError('Use a valid 16-bit PCM WAV') from e
    profile=background_profile(samples)
    if len(backgrounds)>=16:del backgrounds[min(backgrounds,key=lambda k:backgrounds[k]['created'])]
    key=str(uuid.uuid4());backgrounds[key]=dict(profile,created=monotonic())
    return {'id':key,'seconds':len(samples)/16000,'rms_dbfs':profile['rms_p95'],
            'message':'Background profile created; no model weights were changed'}

@router.post('/background')
async def background(request:Request):
    data=await bounded(request,400000)
    if not audio_lock.acquire(False):raise HTTPException(409,'Audio inference busy; retry calibration')
    try:return await run_in_threadpool(calibrate,data)
    except ValueError as e:raise HTTPException(422,str(e)) from e
    finally:audio_lock.release()

def warm_model(model):
    import torch
    torch.set_num_threads(2);start=perf_counter()
    if model in ('trigger-v1','trigger250'):
        from audio_detector.trigger_snn import predict
        predict(np.zeros(4000 if model=='trigger250' else 80000,np.float32),model)
    elif model=='lif250':
        from audio_detector.fast_lif import predict
        predict(np.zeros(4000,np.float32))
    elif model=='lif':
        net,_=snn();lif_module().score_audio_windows(net,np.zeros(80000,np.float32))
    else:
        from audio_detector.model_suite import predict_window
        predict_window(model,np.zeros(8000 if model=='eff500' else 80000 if model=='legacy5s' else 32000,np.float32))
    return {'ready':True,'model':model,'warmup_ms':(perf_counter()-start)*1000}

@router.post('/warm-audio')
async def warm_audio(model:AudioModel='lif250'):
    if not audio_lock.acquire(False):raise HTTPException(409,'Audio inference busy')
    try:return await run_in_threadpool(warm_model,model)
    finally:audio_lock.release()


@router.on_event('startup')
async def prime_fast_audio():
    if (ROOT/'audio_detector'/'out'/'drone_lif_250ms.pt').exists():
        try:await run_in_threadpool(warm_model,'lif250')
        except (OSError,RuntimeError,ValueError):
            import logging
            logging.getLogger(__name__).exception('Fast audio warm-up failed')
