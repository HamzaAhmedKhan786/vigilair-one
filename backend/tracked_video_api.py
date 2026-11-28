"""Render bounded uploaded video with verified frame annotations."""
import io,json
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from fastapi import APIRouter,HTTPException,Request,Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartParser,MultiPartException
from scripts.replay_tools import validate
from .recorded_replay_api import analysis_lock

router=APIRouter()

def render(video,replay):
    try:bundle=validate(json.load(replay))
    except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:raise ValueError('Invalid tracked-video annotations') from e
    with TemporaryDirectory(prefix='vigilair-annotated-') as directory:
        path=Path(directory)/'input.mp4'
        with path.open('wb') as target:copyfileobj(video,target)
        with path.open('rb') as source:digest=file_digest(source,'sha256').hexdigest()
        if digest!=bundle['video_sha256']:raise ValueError('Annotations belong to a different video')
        capture=cv2.VideoCapture(str(path))
        try:
            width,height,count=(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT))
            fps=capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not 1<=fps<=60 or not 0<count/fps<=30 or width*height>1920*1080 or max(width,height)>1920:
                raise ValueError('Use a valid MP4 up to 30 seconds at 1080p or smaller')
            if (width,height)!=(bundle['width'],bundle['height']) or abs(fps-bundle['fps'])>1e-4 or bundle['frames'][-1]['index']>=count:
                raise ValueError('Video metadata do not match the annotations')
            import av
            result=io.BytesIO();rate=Fraction(str(fps)).limit_denominator(1001)
            container=av.open(result,mode='w',format='mp4');stream=container.add_stream('libx264',rate=rate)
            stream.width=width+width%2;stream.height=height+height%2;stream.pix_fmt='yuv420p'
            stream.options={'preset':'ultrafast','crf':'23'}
            by_index={f['index']:f for f in bundle['frames']};trails={}
            try:
                for index in range(count):
                    ok,image=capture.read()
                    if not ok:raise ValueError('Video ended before its declared frame count')
                    frame=by_index.get(index,{})
                    for box in frame.get('boxes',[]):
                        l,t,r,b=(int(v) for v in box['xyxy']);identifier=str(box.get('track_id','?'))[:32]
                        color=(90,220,255);cv2.rectangle(image,(l,t),(r,b),color,2)
                        text=f"drone {identifier} {box.get('confidence',0):.0%}"
                        cv2.putText(image,text,(max(0,l),max(18,t-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                        if box.get('track_id'):
                            trail=trails.setdefault(identifier,[]);trail.append(((l+r)//2,(t+b)//2));del trail[:-30]
                            if len(trail)>1:cv2.polylines(image,[np.asarray(trail,dtype=np.int32)],False,color,1)
                    phase=frame.get('camera_phase',frame.get('visual_state','recorded'))
                    cv2.putText(image,f"{index/fps:.2f}s | {phase}",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                    if width%2 or height%2:image=cv2.copyMakeBorder(image,0,height%2,0,width%2,cv2.BORDER_CONSTANT)
                    out=av.VideoFrame.from_ndarray(image,format='bgr24');out.pts=index;out.time_base=1/rate
                    for packet in stream.encode(out):container.mux(packet)
                    if result.tell()>128*1024*1024:raise ValueError('Annotated video exceeds the 128 MiB output limit')
                for packet in stream.encode():container.mux(packet)
            finally:container.close()
            content=result.getvalue()
            if len(content)>128*1024*1024:raise ValueError('Annotated video exceeds the 128 MiB output limit')
            return content
        finally:capture.release()

@router.post('/api/experiments/render-tracked-video')
async def render_tracked_video(request:Request):
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='multipart/form-data':
        raise HTTPException(415,'Send the source MP4 and replay JSON as multipart files')
    if not analysis_lock.acquire(False):raise HTTPException(409,'Another video task is running')
    async def bounded():
        size=0
        async for chunk in request.stream():
            size+=len(chunk)
            if size>120*1024*1024:raise MultiPartException('Export upload exceeds 120 MiB')
            yield chunk
    try:
        try:form=await MultiPartParser(request.headers,bounded(),max_files=2,max_fields=0).parse()
        except MultiPartException as e:raise HTTPException(413,e.message) from e
        try:
            if set(form)!={'video','replay'} or len(form.multi_items())!=2 or any(not isinstance(f,UploadFile) for _,f in form.multi_items()):
                raise HTTPException(422,'Supply one video and its replay JSON')
            video,replay=form['video'],form['replay']
            if video.size>100*1024*1024 or replay.size>16*1024*1024:raise HTTPException(413,'Video or annotation file exceeds its limit')
            content=await run_in_threadpool(render,video.file,replay.file)
            return Response(content,media_type='video/mp4',headers={'Content-Disposition':'attachment; filename="drone-tracked.mp4"'})
        except ValueError as e:raise HTTPException(422,str(e)) from e
        finally:await form.close()
    finally:analysis_lock.release()
