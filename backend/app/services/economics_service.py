"""Agricultural Economic & Cultivation Cost Analysis Service (INR, Indian context).

IMPORTANT TRANSPARENCY NOTE:
- Official Government of India Minimum Support Price (MSP) reference values below are
  from the published 2024–25 Kharif/Rabi CACP/CNEA notifications (NOT live daily mandi rates).
- Cultivation input costs are user-editable templates (NEVER presented as live market quotes).
- All calculations are strictly deterministic arithmetic with zero fabricated profit guarantees.
"""

from typing import Optional

# Published Government of India MSP (INR per quintal = 100 kg) — 2024–25 Marketing Season.
# Source: Directorate of Economics & Statistics / Cabinet Committee on Economic Affairs (CCEA) press releases.
MSP_REFERENCE_2024_25 = {
    "Paddy (Common)": {"msp_inr_qtl": 2300, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Paddy (Grade A)": {"msp_inr_qtl": 2320, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Wheat": {"msp_inr_qtl": 2425, "season": "Rabi 2025–26 RMS", "source": "GoI CCEA Notification (Oct 2024)", "category": "cereals"},
    "Maize": {"msp_inr_qtl": 2225, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Jowar (Sorghum Hybrid)": {"msp_inr_qtl": 3371, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Bajra (Pearl Millet)": {"msp_inr_qtl": 2625, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Ragi (Finger Millet)": {"msp_inr_qtl": 4290, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "cereals"},
    "Soybean (Yellow)": {"msp_inr_qtl": 4892, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "oilseeds"},
    "Groundnut": {"msp_inr_qtl": 6783, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "oilseeds"},
    "Tur / Arhar (Pigeon Pea)": {"msp_inr_qtl": 7550, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "leguminous"},
    "Moong (Green Gram)": {"msp_inr_qtl": 8682, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "leguminous"},
    "Gram (Chickpea)": {"msp_inr_qtl": 5650, "season": "Rabi 2025–26 RMS", "source": "GoI CCEA Notification (Oct 2024)", "category": "leguminous"},
    "Mustard / Rapeseed": {"msp_inr_qtl": 5950, "season": "Rabi 2025–26 RMS", "source": "GoI CCEA Notification (Oct 2024)", "category": "oilseeds"},
    "Cotton (Medium Staple)": {"msp_inr_qtl": 7121, "season": "Kharif 2024–25", "source": "GoI CCEA Notification (June 2024)", "category": "other"},
    "Sugarcane (FRP)": {"msp_inr_qtl": 340, "season": "SS 2024–25", "source": "GoI Fair & Remunerative Price (10.25% recovery)", "category": "sugar"},
}


def get_msp_catalog() -> dict:
    return {
        "currency": "INR",
        "unit": "per quintal (100 kg)",
        "is_live_mandi_price": False,
        "note": (
            "Official published Government of India MSP/FRP reference values (2024–25). "
            "NOT live daily Agmarknet mandi spot prices. Always replace with your local APMC selling price if different."
        ),
        "agmarknet_reference": "https://agmarknet.gov.in/",
        "crops": [
            {"crop": name, **info} for name, info in MSP_REFERENCE_2024_25.items()
        ],
    }


def calculate_crop_economics(
    crop: str,
    region: str,
    area_acres: float,
    seed_cost: float,
    fertilizer_cost: float,
    irrigation_cost: float,
    labour_cost: float,
    pesticide_cost: float,
    machinery_cost: float,
    other_cost: float,
    expected_yield_qtl_per_acre: float,
    selling_price_inr_per_qtl: Optional[float] = None,
) -> dict:
    """Compute exact deterministic cultivation economics from user inputs (and optional official MSP reference)."""
    area = max(float(area_acres), 0.01)
    msp_info = MSP_REFERENCE_2024_25.get(crop)

    price_source = "User-provided selling price"
    price_date = "User input"
    if selling_price_inr_per_qtl is None:
        if msp_info:
            selling_price = float(msp_info["msp_inr_qtl"])
            price_source = msp_info["source"]
            price_date = msp_info["season"]
        else:
            raise ValueError(
                f"No published MSP reference stored for '{crop}'. Please enter your local expected selling price (INR/quintal)."
            )
    else:
        selling_price = float(selling_price_inr_per_qtl)
        if msp_info and abs(selling_price - msp_info["msp_inr_qtl"]) < 0.01:
            price_source = msp_info["source"]
            price_date = msp_info["season"]

    per_acre_components = {
        "seed": round(float(seed_cost), 2),
        "fertilizer": round(float(fertilizer_cost), 2),
        "irrigation": round(float(irrigation_cost), 2),
        "labour": round(float(labour_cost), 2),
        "pesticide": round(float(pesticide_cost), 2),
        "machinery": round(float(machinery_cost), 2),
        "other": round(float(other_cost), 2),
    }
    cost_per_acre = round(sum(per_acre_components.values()), 2)
    total_cost = round(cost_per_acre * area, 2)

    total_production_qtl = round(float(expected_yield_qtl_per_acre) * area, 2)
    gross_revenue = round(total_production_qtl * selling_price, 2)
    net_return = round(gross_revenue - total_cost, 2)
    bc_ratio = round(gross_revenue / total_cost, 3) if total_cost > 0 else 0.0
    breakeven_price = round(total_cost / total_production_qtl, 2) if total_production_qtl > 0 else None
    breakeven_yield = round(cost_per_acre / selling_price, 2) if selling_price > 0 else None

    return {
        "crop": crop,
        "region": region,
        "area_acres": area,
        "currency": "INR",
        "cost_components_per_acre": per_acre_components,
        "cost_components_total": {k: round(v * area, 2) for k, v in per_acre_components.items()},
        "cost_per_acre_inr": cost_per_acre,
        "total_cultivation_cost_inr": total_cost,
        "expected_yield_qtl_per_acre": round(float(expected_yield_qtl_per_acre), 2),
        "total_production_qtl": total_production_qtl,
        "selling_price_inr_per_qtl": round(selling_price, 2),
        "price_source": price_source,
        "price_reference_date": price_date,
        "msp_reference": msp_info,
        "estimated_gross_revenue_inr": gross_revenue,
        "estimated_net_return_inr": net_return,
        "benefit_cost_ratio": bc_ratio,
        "breakeven_price_inr_per_qtl": breakeven_price,
        "breakeven_yield_qtl_per_acre": breakeven_yield,
        "formulas": {
            "total_cost": "Sum(seed, fertilizer, irrigation, labour, pesticide, machinery, other) × area_acres",
            "gross_revenue": "(expected_yield_qtl_per_acre × area_acres) × selling_price_inr_per_qtl",
            "net_return": "estimated_gross_revenue_inr − total_cultivation_cost_inr",
            "bc_ratio": "estimated_gross_revenue_inr / total_cultivation_cost_inr",
        },
        "disclaimer": (
            "Estimates depend entirely on entered local input costs, expected yield, and assumed selling price. "
            "Published MSP values reflect 2024–25 notifications — NOT live mandi rates. Profit is NOT guaranteed."
        ),
    }
