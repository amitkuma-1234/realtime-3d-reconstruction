"""REST API + web viewer.

    uvicorn recon3d.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000  (upload a video from a phone, view the mesh, place it in AR)

    curl -F "video=@room.mp4" -F "hfov=68" http://localhost:8000/reconstruct   -> {"id": ...}
    curl http://localhost:8000/jobs/<id>                                        -> status / progress / result
    curl -O http://localhost:8000/jobs/<id>/mesh.glb

One worker thread owns the GPU and the depth network (loaded once); jobs wait in a queue.
"""
from __future__ import annotations

import os
import queue
import shutil
import tempfile
import threading
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from vslam import PinholeCamera
from vslam.dataset import VideoSource

from .runner import run

app = FastAPI(title="Real-time 3D Reconstruction", version="1.0.0")
WORK = os.environ.get("RECON_WORKDIR", os.path.join(tempfile.gettempdir(), "recon3d_jobs"))
MAX_FRAMES = int(os.environ.get("RECON_MAX_FRAMES", "1800"))
MODEL = os.environ.get("RECON_DEPTH_MODEL", "base")
ARTIFACTS = {"mesh.glb", "mesh.ply", "summary.json", "trajectory_tum.txt", "preview.mp4"}
VIEWER = os.path.join(os.path.dirname(__file__), "..", "viewer")

JOBS: dict[str, dict] = {}
_queue: "queue.Queue[tuple[str, str, float]]" = queue.Queue()
_depth = None
_worker: threading.Thread | None = None
_lock = threading.Lock()


def _get_depth_model():
    global _depth
    if _depth is None:
        from .depth import DepthEstimator

        _depth = DepthEstimator(MODEL)
    return _depth


def _process(job_id: str, video_path: str, hfov: float) -> None:
    job = JOBS[job_id]
    try:
        src = VideoSource(video_path, max_width=640)
        w, h = src.size
        cap_frames = _frame_count(video_path)
        job["total_frames"] = min(cap_frames, MAX_FRAMES) if cap_frames else None
        cam = PinholeCamera.from_video(w, h, hfov)
        job["status"] = "running"
        summary = run(src.frames(0, MAX_FRAMES), cam, os.path.join(WORK, job_id), _get_depth_model(), log_every=0,
                      name=os.path.basename(video_path), progress=lambda n: job.__setitem__("frames_done", n))
        summary.pop("_reconstructor", None)
        if "error" in summary:
            job.update(status="failed", error=summary["error"], result=summary)
        else:
            job.update(status="done", result=summary,
                       artifacts={a: f"/jobs/{job_id}/{a}" for a in ARTIFACTS
                                  if os.path.exists(os.path.join(WORK, job_id, a))})
    except Exception as e:  # reported through the job status
        job.update(status="failed", error=str(e))
    finally:
        try:
            os.remove(video_path)
        except OSError:
            pass


def _frame_count(path: str) -> int:
    import cv2

    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 0)


def _work_loop() -> None:
    while True:
        args = _queue.get()
        try:
            _process(*args)
        finally:
            _queue.task_done()


def _ensure_worker() -> None:
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work_loop, daemon=True)
            _worker.start()


@app.get("/health")
def health() -> dict:
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:  # lets the API (and its tests) start without the ML stack
        cuda = False
    return {"status": "ok", "cuda": cuda, "depth_model": MODEL, "queued": _queue.qsize()}


@app.post("/reconstruct", status_code=202)
async def submit(video: UploadFile = File(...), hfov: float = Form(65.0)) -> dict:
    name = os.path.basename(video.filename or "upload.mp4")
    is_video_name = name.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm"))
    if not (video.content_type or "").startswith("video/") and not is_video_name:
        raise HTTPException(415, "upload a video file")
    if not 20.0 <= hfov <= 150.0:
        raise HTTPException(422, "hfov must be between 20 and 150 degrees")
    os.makedirs(WORK, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    path = os.path.join(WORK, f"{job_id}_{name}")
    with open(path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    JOBS[job_id] = {"id": job_id, "status": "queued", "frames_done": 0}
    _ensure_worker()
    _queue.put((job_id, path, hfov))
    return {"id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]


@app.get("/jobs/{job_id}/{artifact}")
def artifact(job_id: str, artifact: str):
    if job_id not in JOBS or artifact not in ARTIFACTS:
        raise HTTPException(404, "not found")
    path = os.path.join(WORK, job_id, artifact)
    if not os.path.exists(path):
        raise HTTPException(404, "not ready")
    ext = artifact.rsplit(".", 1)[-1]
    media = {"glb": "model/gltf-binary", "mp4": "video/mp4", "json": "application/json"}.get(ext)
    return FileResponse(path, media_type=media, filename=artifact)


if os.path.isdir(VIEWER):
    app.mount("/", StaticFiles(directory=VIEWER, html=True), name="viewer")
