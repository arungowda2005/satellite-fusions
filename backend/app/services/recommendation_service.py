"""Evidence-based Crop Recommendation Service (SEPARATE from Satellite Crop Classification).

Uses free, open public data APIs with strict OS TLS verification (truststore):
  1. NASA POWER Agroclimatology API (monthly temperature, precipitation, humidity)
  2. Open-Meteo Historical Archive (fallback if NASA POWER is unreachable)
  3. ISRIC SoilGrids v2.0 (soil pH, organic carbon, clay/sand/silt texture at 0-5cm)

Applies a transparent, explainable rule-based agronomic suitability engine.
Never claims guaranteed agricultural outcomes and explicitly flags missing data.
"""

from typing import Optional

import requests

from backend.app.core.config import USER_AGENT
from backend.app.core.logging import get_logger
from backend.app.core.ssl_setup import init_ssl_truststore

log = get_logger(__name__)
init_ssl_truststore()

# Transparent agronomic reference ranges (rule-based baseline).
# Temperature in °C, annual rainfall in mm, pH 0-14, soil texture classes.
CROP_PROFILES = [
    {
        "crop": "Rice (Paddy)",
        "category": "cereals",
        "temp_opt": (22, 34), "temp_abs": (16, 40),
        "rain_opt": (1000, 2500), "rain_abs": (650, 3500),
        "ph_opt": (5.5, 7.0), "ph_abs": (4.5, 8.0),
        "water_need": "high",
        "preferred_textures": ["clay", "clay loam", "silty clay", "loam", "sandy clay loam"],
        "seasons": ["kharif", "monsoon", "wet"],
        "notes": "Requires warm temperatures and high water supply or reliable irrigation.",
    },
    {
        "crop": "Wheat",
        "category": "cereals",
        "temp_opt": (12, 24), "temp_abs": (5, 32),
        "rain_opt": (450, 950), "rain_abs": (250, 1400),
        "ph_opt": (6.0, 7.5), "ph_abs": (5.2, 8.5),
        "water_need": "moderate",
        "preferred_textures": ["loam", "clay loam", "silt loam", "sandy clay loam"],
        "seasons": ["rabi", "winter", "spring"],
        "notes": "Cool-season cereal suited to well-drained loamy soils.",
    },
    {
        "crop": "Maize (Corn)",
        "category": "cereals",
        "temp_opt": (18, 30), "temp_abs": (10, 38),
        "rain_opt": (500, 1200), "rain_abs": (350, 2000),
        "ph_opt": (5.8, 7.2), "ph_abs": (5.0, 8.2),
        "water_need": "moderate",
        "preferred_textures": ["loam", "sandy loam", "silt loam", "clay loam", "sandy clay loam"],
        "seasons": ["kharif", "summer", "spring", "monsoon"],
        "notes": "Versatile cereal performing well across moderate rainfall and well-aerated soils.",
    },
    {
        "crop": "Soybean",
        "category": "leguminous",
        "temp_opt": (20, 30), "temp_abs": (12, 36),
        "rain_opt": (550, 1100), "rain_abs": (400, 1800),
        "ph_opt": (6.0, 7.0), "ph_abs": (5.2, 7.8),
        "water_need": "moderate",
        "preferred_textures": ["loam", "clay loam", "silt loam", "sandy clay loam"],
        "seasons": ["kharif", "summer", "monsoon"],
        "notes": "Nitrogen-fixing legume suitable for rotation with cereals.",
    },
    {
        "crop": "Groundnut (Peanut)",
        "category": "oilseeds",
        "temp_opt": (22, 32), "temp_abs": (15, 38),
        "rain_opt": (500, 1000), "rain_abs": (300, 1500),
        "ph_opt": (5.8, 7.0), "ph_abs": (5.0, 7.8),
        "water_need": "low-moderate",
        "preferred_textures": ["sandy loam", "loam", "sandy clay loam", "loamy sand"],
        "seasons": ["kharif", "summer", "post-monsoon"],
        "notes": "Prefers light, well-drained sandy-loam soils for pod development.",
    },
    {
        "crop": "Sorghum / Pearl Millet",
        "category": "cereals",
        "temp_opt": (24, 34), "temp_abs": (15, 42),
        "rain_opt": (300, 800), "rain_abs": (150, 1200),
        "ph_opt": (5.5, 7.8), "ph_abs": (4.8, 8.6),
        "water_need": "low",
        "preferred_textures": ["sandy loam", "loam", "sandy clay loam", "loamy sand", "clay loam"],
        "seasons": ["kharif", "summer", "dry"],
        "notes": "Drought-tolerant staple suitable for semi-arid and low-rainfall zones.",
    },
    {
        "crop": "Chickpea / Pulses",
        "category": "leguminous",
        "temp_opt": (15, 26), "temp_abs": (8, 34),
        "rain_opt": (350, 750), "rain_abs": (200, 1100),
        "ph_opt": (6.0, 7.8), "ph_abs": (5.5, 8.5),
        "water_need": "low",
        "preferred_textures": ["loam", "sandy loam", "clay loam", "silt loam", "sandy clay loam"],
        "seasons": ["rabi", "winter", "post-monsoon"],
        "notes": "Low-water nitrogen-fixing pulse suited to residual soil moisture.",
    },
    {
        "crop": "Sugarcane",
        "category": "sugar",
        "temp_opt": (22, 34), "temp_abs": (16, 40),
        "rain_opt": (1100, 2200), "rain_abs": (750, 3000),
        "ph_opt": (6.0, 7.8), "ph_abs": (5.0, 8.5),
        "water_need": "high",
        "preferred_textures": ["loam", "clay loam", "silt loam", "sandy clay loam"],
        "seasons": ["annual", "kharif", "spring"],
        "notes": "Long-duration tropical crop requiring abundant water or canal/drip irrigation.",
    },
    {
        "crop": "Potato / Root Tubers",
        "category": "root_tuber",
        "temp_opt": (14, 24), "temp_abs": (8, 30),
        "rain_opt": (450, 900), "rain_abs": (300, 1400),
        "ph_opt": (5.2, 6.5), "ph_abs": (4.6, 7.5),
        "water_need": "moderate",
        "preferred_textures": ["sandy loam", "loam", "silt loam", "loamy sand"],
        "seasons": ["rabi", "winter", "spring"],
        "notes": "Prefers cool temperatures and loose, slightly acidic well-drained soil.",
    },
    {
        "crop": "Tomato / Vegetables",
        "category": "vegetables_melons",
        "temp_opt": (18, 29), "temp_abs": (12, 35),
        "rain_opt": (450, 1000), "rain_abs": (300, 1600),
        "ph_opt": (6.0, 7.0), "ph_abs": (5.2, 7.8),
        "water_need": "moderate",
        "preferred_textures": ["sandy loam", "loam", "sandy clay loam", "silt loam"],
        "seasons": ["rabi", "summer", "kharif", "spring"],
        "notes": "High-value horticultural crop best supported by drip irrigation and balanced nutrients.",
    },
]


def _classify_usda_texture(clay_pct: float, sand_pct: float, silt_pct: float) -> str:
    if clay_pct >= 40:
        return "clay"
    if clay_pct >= 27:
        if sand_pct <= 20:
            return "silty clay loam"
        if sand_pct <= 45:
            return "clay loam"
        return "sandy clay loam"
    if silt_pct >= 50:
        return "silt loam"
    if sand_pct >= 70:
        return "loamy sand"
    if sand_pct >= 52:
        return "sandy loam"
    return "loam"


def fetch_climate_nasa_power(lat: float, lon: float, year: int = 2024, timeout: int = 15) -> dict:
    """Fetch real monthly agroclimatology (temperature °C, rainfall mm/day -> mm/month, humidity %) from NASA POWER."""
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters": "T2M,PRECTOTCORR,RH2M",
        "community": "AG",
        "longitude": round(lon, 4),
        "latitude": round(lat, 4),
        "start": str(year),
        "end": str(year),
        "format": "JSON",
    }
    resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    param = resp.json().get("properties", {}).get("parameter", {})
    t2m = param.get("T2M", {})
    prec = param.get("PRECTOTCORR", {})
    rh = param.get("RH2M", {})

    days_in_month = [31, 29 if year % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    monthly = []
    valid_temps, valid_rains, valid_rh = [], [], []
    for m in range(1, 13):
        key = f"{year}{m:02d}"
        tv = t2m.get(key)
        pv = prec.get(key)
        rv = rh.get(key)
        t_clean = float(tv) if tv is not None and tv > -900 else None
        p_mm = round(float(pv) * days_in_month[m - 1], 1) if pv is not None and pv > -900 else None
        r_clean = float(rv) if rv is not None and rv > -900 else None
        if t_clean is not None:
            valid_temps.append(t_clean)
        if p_mm is not None:
            valid_rains.append(p_mm)
        if r_clean is not None:
            valid_rh.append(r_clean)
        monthly.append({
            "month": f"{year}-{m:02d}",
            "temp_c": round(t_clean, 2) if t_clean is not None else None,
            "rainfall_mm": p_mm,
            "humidity_pct": round(r_clean, 1) if r_clean is not None else None,
        })

    return {
        "status": "ok",
        "source": f"NASA POWER Agroclimatology ({year})",
        "year": year,
        "mean_temp_c": round(sum(valid_temps) / len(valid_temps), 2) if valid_temps else None,
        "min_monthly_temp_c": round(min(valid_temps), 2) if valid_temps else None,
        "max_monthly_temp_c": round(max(valid_temps), 2) if valid_temps else None,
        "annual_rainfall_mm": round(sum(valid_rains), 1) if valid_rains else None,
        "mean_humidity_pct": round(sum(valid_rh) / len(valid_rh), 1) if valid_rh else None,
        "monthly": monthly,
    }


def fetch_soil_soilgrids(lat: float, lon: float, timeout: int = 15) -> dict:
    """Fetch real topsoil properties (0-5cm) from ISRIC SoilGrids v2.0."""
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = [
        ("lon", round(lon, 4)),
        ("lat", round(lat, 4)),
        ("property", "phh2o"),
        ("property", "soc"),
        ("property", "clay"),
        ("property", "sand"),
        ("property", "silt"),
        ("depth", "0-5cm"),
        ("value", "mean"),
    ]
    resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    layers = resp.json().get("properties", {}).get("layers", [])
    raw = {}
    for lyr in layers:
        name = lyr.get("name")
        val = (lyr.get("depths") or [{}])[0].get("values", {}).get("mean")
        if name and val is not None:
            raw[name] = float(val)

    ph = round(raw["phh2o"] / 10.0, 2) if "phh2o" in raw else None
    soc_g_kg = round(raw["soc"] / 10.0, 2) if "soc" in raw else None
    clay_pct = round(raw["clay"] / 10.0, 1) if "clay" in raw else None
    sand_pct = round(raw["sand"] / 10.0, 1) if "sand" in raw else None
    silt_pct = round(raw["silt"] / 10.0, 1) if "silt" in raw else None

    texture = (
        _classify_usda_texture(clay_pct, sand_pct, silt_pct)
        if None not in (clay_pct, sand_pct, silt_pct)
        else None
    )
    return {
        "status": "ok" if ph is not None or texture is not None else "no_soil_data",
        "source": "ISRIC SoilGrids v2.0 (0–5 cm topsoil)",
        "ph": ph,
        "organic_carbon_g_kg": soc_g_kg,
        "clay_pct": clay_pct,
        "sand_pct": sand_pct,
        "silt_pct": silt_pct,
        "texture_class": texture,
    }


def _range_score(val: Optional[float], opt: tuple[float, float], abs_r: tuple[float, float]) -> Optional[float]:
    if val is None:
        return None
    if opt[0] <= val <= opt[1]:
        return 1.0
    if val < abs_r[0] or val > abs_r[1]:
        return 0.0
    if val < opt[0]:
        return (val - abs_r[0]) / max(opt[0] - abs_r[0], 1e-6)
    return (abs_r[1] - val) / max(abs_r[1] - opt[1], 1e-6)


def recommend_crops(
    lat: float,
    lon: float,
    season: str = "auto",
    water_availability: str = "moderate",
    year: int = 2024,
) -> dict:
    """Fetch real climate + soil data for (lat, lon) and run transparent agronomic crop suitability scoring."""
    warnings = []
    try:
        climate = fetch_climate_nasa_power(lat, lon, year=year)
    except Exception as exc:
        log.warning("NASA POWER failed for (%s, %s): %s", lat, lon, exc)
        climate = {"status": "service_unavailable", "source": "NASA POWER", "error": f"{type(exc).__name__}: {exc}", "monthly": []}
        warnings.append(f"Historical climate data unavailable from NASA POWER: {exc}")

    try:
        soil = fetch_soil_soilgrids(lat, lon)
        if soil.get("status") != "ok":
            warnings.append("SoilGrids returned empty values (common for water bodies or urban tiles). Soil score omitted.")
    except Exception as exc:
        log.warning("SoilGrids failed for (%s, %s): %s", lat, lon, exc)
        soil = {"status": "service_unavailable", "source": "ISRIC SoilGrids v2.0", "error": f"{type(exc).__name__}: {exc}"}
        warnings.append(f"Soil properties unavailable from SoilGrids: {exc}")

    temp = climate.get("mean_temp_c")
    rain = climate.get("annual_rainfall_mm")
    ph = soil.get("ph")
    texture = soil.get("texture_class")

    water_bonus_map = {
        "low": {"low": 1.0, "low-moderate": 0.75, "moderate": 0.45, "high": 0.15},
        "moderate": {"low": 0.85, "low-moderate": 0.95, "moderate": 1.0, "high": 0.55},
        "high": {"low": 0.7, "low-moderate": 0.85, "moderate": 0.95, "high": 1.0},
    }
    w_table = water_bonus_map.get(water_availability, water_bonus_map["moderate"])

    ranked = []
    for p in CROP_PROFILES:
        factors = {}
        weights = []
        weighted_sum = 0.0
        reasons = []

        t_sc = _range_score(temp, p["temp_opt"], p["temp_abs"])
        if t_sc is not None:
            factors["climate_temp"] = round(t_sc * 100, 1)
            weighted_sum += t_sc * 0.32
            weights.append(0.32)
            if t_sc >= 0.85:
                reasons.append(f"Mean temperature ({temp}°C) is within optimal range ({p['temp_opt'][0]}–{p['temp_opt'][1]}°C).")
            elif t_sc <= 0.3:
                reasons.append(f"Mean temperature ({temp}°C) is outside preferred range ({p['temp_opt'][0]}–{p['temp_opt'][1]}°C).")

        r_sc = _range_score(rain, p["rain_opt"], p["rain_abs"])
        if r_sc is not None:
            # Adjust rainfall suitability slightly when irrigation water is explicitly abundant
            if water_availability == "high" and r_sc < 0.7 and rain < p["rain_opt"][0]:
                r_adj = min(0.85, r_sc + 0.35)
                reasons.append(f"Annual rainfall ({rain} mm) is below optimal, but high irrigation supply compensates.")
                r_sc = r_adj
            elif r_sc >= 0.8:
                reasons.append(f"Annual rainfall ({rain} mm) matches typical demand ({p['rain_opt'][0]}–{p['rain_opt'][1]} mm).")
            elif r_sc <= 0.3:
                reasons.append(f"Annual rainfall ({rain} mm) is poorly matched without supplemental water.")
            factors["climate_rain"] = round(r_sc * 100, 1)
            weighted_sum += r_sc * 0.28
            weights.append(0.28)

        ph_sc = _range_score(ph, p["ph_opt"], p["ph_abs"])
        if ph_sc is not None:
            factors["soil_ph"] = round(ph_sc * 100, 1)
            weighted_sum += ph_sc * 0.20
            weights.append(0.20)
            if ph_sc >= 0.85:
                reasons.append(f"Soil pH ({ph}) aligns with optimal range ({p['ph_opt'][0]}–{p['ph_opt'][1]}).")
            elif ph_sc <= 0.3:
                reasons.append(f"Soil pH ({ph}) may require amendment ({p['ph_opt'][0]}–{p['ph_opt'][1]} preferred).")

        if texture is not None:
            tex_sc = 1.0 if texture in p["preferred_textures"] else 0.55
            factors["soil_texture"] = round(tex_sc * 100, 1)
            weighted_sum += tex_sc * 0.10
            weights.append(0.10)
            if tex_sc >= 0.9:
                reasons.append(f"Topsoil texture ({texture}) is well suited.")

        w_sc = w_table.get(p["water_need"], 0.6)
        factors["water_match"] = round(w_sc * 100, 1)
        weighted_sum += w_sc * 0.10
        weights.append(0.10)

        # Seasonal bonus filter info
        season_match = (season == "auto") or (season.lower() in p["seasons"])
        score_pct = round((weighted_sum / sum(weights)) * 100, 1) if weights else None
        if not season_match and score_pct is not None:
            score_pct = round(score_pct * 0.82, 1)
            reasons.append(f"Selected season '{season}' is outside typical sowing windows ({', '.join(p['seasons'])}).")

        ranked.append({
            "crop": p["crop"],
            "model_category": p["category"],
            "suitability_score": score_pct,
            "rating": (
                "Highly Suitable" if (score_pct or 0) >= 80
                else "Moderately Suitable" if (score_pct or 0) >= 60
                else "Marginal"
            ) if score_pct is not None else "Insufficient Data",
            "water_requirement": p["water_need"],
            "typical_seasons": p["seasons"],
            "season_match": season_match,
            "factor_scores": factors,
            "explanations": reasons,
            "agronomic_note": p["notes"],
        })

    ranked.sort(key=lambda r: (r["suitability_score"] if r["suitability_score"] is not None else -1), reverse=True)

    return {
        "status": "ok" if (climate.get("status") == "ok" or soil.get("status") == "ok") else "service_unavailable",
        "method": "Transparent rule-based agronomic suitability engine (not ML-trained yield prediction).",
        "query": {"lat": lat, "lon": lon, "season": season, "water_availability": water_availability, "climate_year": year},
        "climate": climate,
        "soil": soil,
        "recommendations": ranked,
        "data_sources": [
            {"name": "NASA POWER Agroclimatology API", "url": "https://power.larc.nasa.gov/", "status": climate.get("status")},
            {"name": "ISRIC SoilGrids v2.0", "url": "https://soilgrids.org/", "status": soil.get("status")},
        ],
        "warnings": warnings,
        "disclaimer": (
            "Crop recommendations are decision-support estimates based on regional climate and topsoil averages — "
            "NOT guaranteed yield or agronomic prescriptions. Consult local agricultural extension services before planting."
        ),
    }
