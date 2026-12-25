"""Interactive missingness scenarios and deterministic mask simulation endpoints."""

import numpy as np
from fastapi import APIRouter, HTTPException

from backend.app.schemas.api_schemas import MissingnessSimRequest
from src.data import BAND_NAMES, S1_BANDS, S2_BANDS, compute_mask_stats, list_scenarios, make_scenario_masks

router = APIRouter(prefix="/api/missingness", tags=["missingness"])


@router.get("/scenarios")
def get_scenarios():
    return {
        "scenarios": list_scenarios(),
        "timesteps": 12,
        "bands": list(BAND_NAMES),
        "s1_bands": list(S1_BANDS),
        "s2_bands": list(S2_BANDS),
    }


@router.post("/simulate")
def simulate_missingness(req: MissingnessSimRequest):
    try:
        custom = np.asarray(req.custom_mask, dtype=bool) if req.custom_mask is not None else None
        masks = make_scenario_masks(req.n_samples, req.scenario, seed=req.seed, custom_mask=custom)
        stats = compute_mask_stats(masks)
        return {
            "scenario": req.scenario,
            "seed": req.seed,
            "stats": stats,
            "sample_mask": masks[0].tolist(),
            "timesteps": [
                {"step": i, "s1": bool(masks[0, i, 0]), "s2": bool(masks[0, i, 1])}
                for i in range(12)
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
