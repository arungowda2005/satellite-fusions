"""Evaluation summaries, saved results, and on-demand evaluation execution."""

import json

from fastapi import APIRouter, HTTPException

from backend.app.core.config import DEFAULT_CACHE_NPZ, RESULTS_DIR
from backend.app.schemas.api_schemas import EvaluateRequest
from backend.app.services.analytics_service import build_evaluation_summary
from backend.app.services.model_service import discover_checkpoints
from src.eval_suite import evaluate_models

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/summary")
def evaluation_summary():
    summary = build_evaluation_summary()
    saved_runs = []
    if RESULTS_DIR.is_dir():
        for res_json in sorted(RESULTS_DIR.rglob("evaluation_result.json"), reverse=True):
            try:
                data = json.loads(res_json.read_text(encoding="utf-8"))
                saved_runs.append(data)
            except Exception:
                continue
    summary["saved_backend_evaluations"] = saved_runs
    return summary


@router.post("/run")
def run_evaluation(req: EvaluateRequest):
    if not DEFAULT_CACHE_NPZ.is_file():
        raise HTTPException(
            status_code=409,
            detail="Processed cache not available locally. Download and preprocess CropHarvest before running live evaluation.",
        )
    ckpts = [c for c in discover_checkpoints() if c["has_weights"]]
    if req.model_ids:
        ckpts = [c for c in ckpts if c["id"] in req.model_ids]
    if not ckpts:
        raise HTTPException(status_code=404, detail="No matching checkpoints with weights found.")

    specs = [
        {"id": c["id"], "arch": c["arch"], "pt_path": c["pt_path"], "json_path": c["meta_path"]}
        for c in ckpts
    ]
    try:
        return evaluate_models(
            specs,
            cache_path=DEFAULT_CACHE_NPZ,
            split_name=req.split,
            scenarios=req.scenarios,
            mask_seed=req.mask_seed,
            out_dir=RESULTS_DIR,
            allow_test=req.allow_test,
            n_boot=req.n_boot,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
