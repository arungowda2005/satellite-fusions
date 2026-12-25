"""Training job control endpoints and real-time WebSocket progress streaming."""

import asyncio

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from backend.app.schemas.api_schemas import TrainStartRequest
from backend.app.services.training_service import training_manager

router = APIRouter(tags=["training"])


@router.post("/api/training/start")
def start_training(req: TrainStartRequest):
    try:
        return training_manager.start_job(req.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/training/{job_id}/stop")
def stop_training(job_id: str):
    try:
        return training_manager.stop_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/training/jobs")
def list_training_jobs():
    return {"jobs": training_manager.list_jobs()}


@router.get("/api/training/{job_id}")
def get_training_status(job_id: str):
    job = training_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    return job


@router.websocket("/ws/training/{job_id}")
async def training_websocket(websocket: WebSocket, job_id: str):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q = training_manager.subscribe(job_id, loop)
    try:
        snapshot = training_manager.get_job(job_id)
        if snapshot:
            await websocket.send_json({"event": "snapshot", "job": snapshot})
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await websocket.send_json(msg)
                if msg.get("event") in ("done", "error"):
                    break
            except asyncio.TimeoutError:
                await websocket.send_json({"event": "heartbeat", "job_id": job_id})
    except WebSocketDisconnect:
        pass
    finally:
        training_manager.unsubscribe(job_id, q)
