"""Background PyTorch training job manager with cooperative cancellation and WebSocket fanout."""

import asyncio
import threading
import time
import uuid
import json
from pathlib import Path
from typing import Optional

from backend.app.core.config import EXPERIMENTS_DIR, PROCESSED_DIR
from backend.app.core.logging import get_logger
from backend.app.database.db import SessionLocal
from backend.app.database.models import TrainingExperiment
from src.train import train_model

log = get_logger(__name__)


class TrainingJobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue):
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, qq) for lp, qq in subs if qq is not q]

    def _broadcast(self, job_id: str, message: dict):
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(lambda _q=q, _m=message: _q.put_nowait(_m) if not _q.full() else None)
            except Exception:
                pass

    def start_job(self, req: dict) -> dict:
        cache_path = PROCESSED_DIR / req["cache_name"]
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Processed cache '{req['cache_name']}' not found in data/processed/. "
                "Download and preprocess the CropHarvest dataset first on the Dataset Management page."
            )

        resume_ckpt = req.get("resume_checkpoint") or ""
        if resume_ckpt:
            resume_path = Path(resume_ckpt)
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: '{resume_ckpt}'.")
            meta_path = resume_path.with_suffix(".json")
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    ckpt_args = meta.get("args", {})
                    ckpt_arch = ckpt_args.get("model") or meta.get("model")
                    ckpt_d = ckpt_args.get("d")
                    if ckpt_arch and ckpt_arch != req["model"]:
                        raise ValueError(
                            f"Incompatible resume checkpoint '{resume_path.name}': "
                            f"checkpoint architecture is '{ckpt_arch}', but selected model is '{req['model']}'. "
                            "Select a matching checkpoint or choose 'Start from scratch'."
                        )
                    if ckpt_d is not None and int(ckpt_d) != int(req["d"]):
                        raise ValueError(
                            f"Incompatible resume checkpoint '{resume_path.name}': "
                            f"checkpoint hidden dim is d={ckpt_d}, but selected hidden dim is d={req['d']}."
                        )
                except ValueError:
                    raise
                except Exception as exc:
                    log.warning("Could not read resume checkpoint metadata %s: %s", meta_path, exc)

        with self._lock:
            for existing in self._jobs.values():
                if existing["status"] in ("queued", "running"):
                    raise RuntimeError(
                        f"Training job '{existing['job_id']}' is already {existing['status']}. "
                        "Stop or wait for it to complete before starting another job."
                    )

        job_id = f"{req['model']}{req.get('variant', '')}_d{req['d']}_s{req['seed']}_{uuid.uuid4().hex[:6]}"
        stop_event = threading.Event()

        state = {
            "job_id": job_id,
            "experiment_id": job_id,
            "status": "queued",
            "model": req["model"],
            "d": req["d"],
            "seed": req["seed"],
            "total_epochs": req["epochs"],
            "epoch": 0,
            "progress_pct": 0.0,
            "best_val_macro_f1": None,
            "best_epoch": -1,
            "device": req.get("device", "auto"),
            "history": [],
            "error": None,
            "checkpoint_path": None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        with self._lock:
            self._jobs[job_id] = state
            self._stop_events[job_id] = stop_event

        db = SessionLocal()
        try:
            db.add(TrainingExperiment(
                id=job_id,
                architecture_id=req["model"],
                dataset_version=req["cache_name"],
                seed=req["seed"],
                status="queued",
                device=req.get("device", "auto"),
                config_json=req,
                is_frozen=False,
            ))
            db.commit()
        finally:
            db.close()

        def _worker():
            with self._lock:
                self._jobs[job_id]["status"] = "running"
            self._broadcast(job_id, {"event": "status", "job_id": job_id, "status": "running"})

            def _cb(ev):
                with self._lock:
                    st = self._jobs[job_id]
                    st["status"] = "running"
                    st["epoch"] = ev["epoch"]
                    st["progress_pct"] = ev["progress_pct"]
                    st["best_val_macro_f1"] = ev["best_val_macro_f1"]
                    st["best_epoch"] = ev["best_epoch"]
                    st["device"] = ev["device"]
                    st["history"].append(ev["metrics"])
                self._broadcast(job_id, ev)

            try:
                res = train_model(
                    model_name=req["model"],
                    cache_path=str(cache_path),
                    out_dir=str(EXPERIMENTS_DIR),
                    experiment_id=job_id,
                    seed=req["seed"],
                    d=req["d"],
                    epochs=req["epochs"],
                    batch_size=req["batch_size"],
                    optimizer_name=req.get("optimizer", "adamw"),
                    lr=req["lr"],
                    weight_decay=req["weight_decay"],
                    max_rate=req["max_rate"],
                    moddrop=req["moddrop"],
                    block_prob=req.get("block_prob", 0.0),
                    patience=req["patience"],
                    val_mask_seed=req["val_mask_seed"],
                    variant=req.get("variant", ""),
                    device_preference=req.get("device", "auto"),
                    resume_checkpoint=req.get("resume_checkpoint") or None,
                    use_class_weights=req.get("use_class_weights", True),
                    stop_event=stop_event,
                    progress_cb=_cb,
                )
                with self._lock:
                    st = self._jobs[job_id]
                    st["status"] = res["status"]
                    st["checkpoint_path"] = res["checkpoint_path"]
                    st["best_val_macro_f1"] = res["best_val_macro_f1"]
                    st["best_epoch"] = res["best_epoch"]
                    st["duration_s"] = res["duration_s"]
                    st["progress_pct"] = 100.0 if res["status"] == "completed" else st["progress_pct"]

                db2 = SessionLocal()
                try:
                    exp = db2.get(TrainingExperiment, job_id)
                    if exp:
                        exp.status = res["status"]
                        exp.mlflow_run_id = res.get("mlflow_run_id")
                        exp.device = res["device"]
                        exp.history_json = res["history"]
                        exp.val_metrics_json = res["val"]
                        exp.best_epoch = res["best_epoch"]
                        exp.best_val_macro_f1 = res["best_val_macro_f1"]
                        exp.duration_s = res["duration_s"]
                        exp.checkpoint_path = res["checkpoint_path"]
                        db2.commit()
                finally:
                    db2.close()

                self._broadcast(job_id, {
                    "event": "done",
                    "job_id": job_id,
                    "status": res["status"],
                    "checkpoint_path": res["checkpoint_path"],
                    "best_val_macro_f1": res["best_val_macro_f1"],
                    "duration_s": res["duration_s"],
                })
            except Exception as exc:
                log.error("Training job %s failed: %s", job_id, exc)
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                db2 = SessionLocal()
                try:
                    exp = db2.get(TrainingExperiment, job_id)
                    if exp:
                        exp.status = "failed"
                        db2.commit()
                finally:
                    db2.close()
                self._broadcast(job_id, {"event": "error", "job_id": job_id, "status": "failed", "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        return state

    def stop_job(self, job_id: str) -> dict:
        with self._lock:
            ev = self._stop_events.get(job_id)
            st = self._jobs.get(job_id)
        if not ev or not st:
            raise KeyError(f"Training job '{job_id}' not found.")
        ev.set()
        return {"job_id": job_id, "status": "stopping", "message": "Cancellation signal sent; finishing current step safely."}

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        db = SessionLocal()
        try:
            exp = db.get(TrainingExperiment, job_id)
            if not exp:
                return None
            return {
                "job_id": exp.id,
                "experiment_id": exp.id,
                "status": exp.status,
                "model": exp.architecture_id,
                "seed": exp.seed,
                "best_val_macro_f1": exp.best_val_macro_f1,
                "best_epoch": exp.best_epoch,
                "duration_s": exp.duration_s,
                "device": exp.device,
                "history": exp.history_json,
                "val": exp.val_metrics_json,
                "checkpoint_path": exp.checkpoint_path,
                "created_at": exp.created_at.isoformat() if exp.created_at else None,
            }
        finally:
            db.close()

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in sorted(self._jobs.values(), key=lambda r: r["created_at"], reverse=True)]


training_manager = TrainingJobManager()
