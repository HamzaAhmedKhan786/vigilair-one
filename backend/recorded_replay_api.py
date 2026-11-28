"""Bounded local file uploads for recorded replay analysis."""

from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .config import get_settings
from .model_lab_api import AudioModel
from .recorded_replay import ReplayActivation, ReplayError, ReplayPipeline, analyze_recording


router = APIRouter()
MAX_UPLOAD_BYTES = 130 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_REFERENCE_BYTES = 16 * 1024 * 1024
UPLOAD_LIMIT = "Recording upload exceeds 130 MiB"
analysis_lock = Lock()


@router.post("/api/experiments/recorded-replay")
async def recorded_replay(request: Request, pipeline: ReplayPipeline = "yolo",
                          activation: ReplayActivation = "audio-or-motion", acoustic_model: AudioModel = "lif", refinement: Literal['none','roi','anchored']='none'):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Send an MP4 and its optional matching WAV")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, UPLOAD_LIMIT)
    if not analysis_lock.acquire(blocking=False):
        raise HTTPException(409, "A recording is being analyzed. Try again when it finishes.")

    async def bounded_body():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise MultiPartException(UPLOAD_LIMIT)
            yield chunk

    try:
        parser = MultiPartParser(request.headers, bounded_body(), max_files=3, max_fields=0)
        try:
            form = await parser.parse()
        except MultiPartException as exc:
            status = 413 if exc.message == UPLOAD_LIMIT else 422
            raise HTTPException(status, exc.message) from exc
        except MultipartParseError as exc:
            raise HTTPException(422, "Malformed recording upload") from exc
        try:
            fields = [name for name, _ in form.multi_items()]
            if "video" not in fields or len(fields) != len(set(fields)) or set(fields) - {"video", "audio", "reference"}:
                raise HTTPException(422, "Supply one video and at most one WAV and reference JSON")
            video, audio, reference = (form.get(name) for name in ("video", "audio", "reference"))
            if any(not isinstance(file, UploadFile) for _, file in form.multi_items()):
                raise HTTPException(422, "Select recording files")
            if (video.size > MAX_VIDEO_BYTES or (audio and audio.size > MAX_AUDIO_BYTES)
                    or (reference and reference.size > MAX_REFERENCE_BYTES)):
                raise HTTPException(413, "Use an MP4 up to 100 MiB, WAV up to 12 MiB and JSON up to 16 MiB")
            return await run_in_threadpool(analyze_recording, video.file, audio.file if audio else None,
                                           get_settings().model_copy(update={'rfdetr_refinement_mode':refinement}), pipeline, reference.file if reference else None, activation, acoustic_model)
        except ReplayError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            await form.close()
    finally:
        analysis_lock.release()
