"""Open Earth Observation STAC client with:
  - Strict native OS TLS verification via PyPA `truststore` (NO verify=False)
  - Pooled `requests.Session` with exponential retry/backoff for ECONNRESET/429/5xx
  - In-memory TTL search metadata cache & LRU imagery byte cache
  - Strict asset-existence verification before constructing imagery layer URLs
  - Exact status enums: SUCCESS_WITH_RESULTS, SUCCESS_NO_RESULTS, PARTIAL_RESULTS,
    SERVICE_UNAVAILABLE, AUTHENTICATION_REQUIRED, INVALID_QUERY, IMAGERY_UNAVAILABLE
"""

import json
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote, urlencode, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from backend.app.core.config import (
    CDSE_CLIENT_ID,
    CDSE_CLIENT_SECRET,
    CDSE_STAC_URL,
    NOMINATIM_URL,
    STAC_EARTH_SEARCH_URL,
    STAC_PLANETARY_COMPUTER_URL,
    USER_AGENT,
)
from backend.app.core.logging import get_logger
from backend.app.core.ssl_setup import get_ssl_diagnostics, init_ssl_truststore

log = get_logger(__name__)
init_ssl_truststore()

PROVIDER_CONFIGS = {
    "planetary_computer": {
        "name": "Microsoft Planetary Computer STAC (Public S1 RTC + S2 L2A + Imagery)",
        "url": STAC_PLANETARY_COMPUTER_URL,
        "collections": {"S2": "sentinel-2-l2a", "S1": "sentinel-1-rtc"},
        "requires_auth": False,
        "supports_dynamic_imagery": True,
    },
    "earth_search": {
        "name": "Element84 Earth Search STAC (AWS Open Data)",
        "url": STAC_EARTH_SEARCH_URL,
        "collections": {"S2": "sentinel-2-l2a", "S1": "sentinel-1-grd"},
        "requires_auth": False,
        "supports_dynamic_imagery": False,
    },
    "cdse": {
        "name": "Copernicus Data Space Ecosystem (CDSE) STAC",
        "url": CDSE_STAC_URL,
        "collections": {"S2": "SENTINEL-2", "S1": "SENTINEL-1"},
        "requires_auth": True,
        "supports_dynamic_imagery": False,
    },
}

ALLOWED_IMAGERY_HOSTS = {
    "planetarycomputer.microsoft.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
}

PC_DATA_BASE = "https://planetarycomputer.microsoft.com/api/data/v1/item/preview.png"

# Shared pooled HTTPS session with bounded retry & backoff (NEVER disables TLS).
_SESSION_LOCK = threading.Lock()
_SESSION: Optional[requests.Session] = None

# Simple thread-safe caches to avoid hammering upstream STAC / TiTiler servers
_SEARCH_CACHE: dict[str, tuple[float, dict]] = {}
_SEARCH_CACHE_TTL_S = 300.0
_IMAGERY_CACHE: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_IMAGERY_CACHE_MAX = 48
_CACHE_LOCK = threading.Lock()


def _get_session() -> requests.Session:
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            init_ssl_truststore()
            sess = requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            retry = Retry(
                total=3,
                connect=3,
                read=2,
                backoff_factor=0.6,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset(["GET", "POST"]),
                raise_on_status=False,
            )
            adapter = HTTPAdapter(pool_connections=12, pool_maxsize=24, max_retries=retry)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            _SESSION = sess
    return _SESSION


def compute_bbox(lat: float, lon: float, buffer_deg: float = 0.05) -> list[float]:
    return [
        round(max(-180.0, lon - buffer_deg), 5),
        round(max(-90.0, lat - buffer_deg), 5),
        round(min(180.0, lon + buffer_deg), 5),
        round(min(90.0, lat + buffer_deg), 5),
    ]


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def _bbox_overlap_pct(query_bbox: list[float], item_bbox: list[float]) -> Optional[float]:
    if not query_bbox or not item_bbox or len(query_bbox) != 4 or len(item_bbox) != 4:
        return None
    qx1, qy1, qx2, qy2 = query_bbox
    ix1, iy1, ix2, iy2 = item_bbox
    q_area = max(0.0, qx2 - qx1) * max(0.0, qy2 - qy1)
    if q_area <= 0:
        return None
    ox = max(0.0, min(qx2, ix2) - max(qx1, ix1))
    oy = max(0.0, min(qy2, iy2) - max(qy1, iy1))
    return round(min(100.0, (ox * oy / q_area) * 100.0), 1)


def build_imagery_layers(provider: str, collection: str, item_id: str, sensor: str, assets: dict) -> dict:
    """Build imagery URLs strictly ONLY when required spectral/radar assets exist in the STAC item."""
    layers = {}
    asset_keys = set(assets.keys()) if isinstance(assets, dict) else set()

    if provider == "planetary_computer":
        enc_col = quote(collection, safe="")
        enc_item = quote(item_id, safe="")
        raw_layers = {}
        if sensor == "S2":
            # Verify actual band assets exist before constructing dynamic band expressions!
            if {"B04", "B03", "B02"}.issubset(asset_keys):
                raw_layers["true_color"] = (
                    f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}"
                    "&assets=B04&assets=B03&assets=B02"
                    "&color_formula=Gamma+RGB+3.5+Saturation+1.2+Sigmoidal+RGB+12+0.35&max_size=640"
                )
            elif "visual" in asset_keys:
                raw_layers["true_color"] = f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}&assets=visual&max_size=640"

            if {"B08", "B04", "B03"}.issubset(asset_keys):
                raw_layers["false_color"] = (
                    f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}"
                    "&assets=B08&assets=B04&assets=B03"
                    "&color_formula=Gamma+RGB+3.5+Saturation+1.4+Sigmoidal+RGB+15+0.35&max_size=640"
                )
            if {"B08", "B04"}.issubset(asset_keys):
                raw_layers["ndvi"] = (
                    f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}"
                    "&asset_as_band=true&expression=(B08-B04)/(B08%2BB04)"
                    "&colormap_name=rdylgn&rescale=-0.2,0.9&max_size=640"
                )
        elif sensor == "S1":
            if "vv" in asset_keys:
                raw_layers["vv"] = f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}&assets=vv&rescale=0,0.25&colormap_name=gray&max_size=640"
            if "vh" in asset_keys:
                raw_layers["vh"] = f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}&assets=vh&rescale=0,0.08&colormap_name=gray&max_size=640"
            if {"vv", "vh"}.issubset(asset_keys):
                raw_layers["vh_vv_ratio"] = (
                    f"{PC_DATA_BASE}?collection={enc_col}&item={enc_item}"
                    "&asset_as_band=true&expression=vh/(vv%2B0.0001)"
                    "&colormap_name=viridis&rescale=0,0.8&max_size=640"
                )
        for k, url in raw_layers.items():
            layers[k] = f"/api/satellite/imagery?{urlencode({'url': url})}"

    elif provider == "earth_search":
        thumb = (assets.get("thumbnail") or {}).get("href", "") if isinstance(assets, dict) else ""
        if thumb.startswith("https://"):
            layers["true_color"] = f"/api/satellite/imagery?{urlencode({'url': thumb})}"

    return layers


def _compute_temporal_coverage(items: list[dict], start_date: str, end_date: str) -> dict:
    s_dt = _parse_iso(f"{start_date}T00:00:00Z")
    e_dt = _parse_iso(f"{end_date}T23:59:59Z")
    bins = [
        {"bin": i, "label": f"B{i}", "s1_count": 0, "s2_count": 0, "s1_available": False, "s2_available": False, "avg_cloud_cover": None}
        for i in range(12)
    ]
    cloud_acc = [[] for _ in range(12)]

    if s_dt and e_dt and e_dt > s_dt:
        span_s = (e_dt - s_dt).total_seconds()
        for i in range(12):
            b_start = s_dt.timestamp() + (span_s * i / 12.0)
            bins[i]["start_date"] = datetime.fromtimestamp(b_start, tz=timezone.utc).strftime("%Y-%m-%d")
        for it in items:
            acq = _parse_iso(it.get("acquired_at"))
            if not acq:
                continue
            pos = (acq - s_dt).total_seconds() / span_s
            idx = max(0, min(11, int(pos * 12)))
            if it.get("sensor") == "S1":
                bins[idx]["s1_count"] += 1
                bins[idx]["s1_available"] = True
            elif it.get("sensor") == "S2":
                bins[idx]["s2_count"] += 1
                bins[idx]["s2_available"] = True
                if it.get("cloud_cover_pct") is not None:
                    cloud_acc[idx].append(float(it["cloud_cover_pct"]))

    for i in range(12):
        if cloud_acc[i]:
            bins[i]["avg_cloud_cover"] = round(sum(cloud_acc[i]) / len(cloud_acc[i]), 2)

    s1_bins = sum(1 for b in bins if b["s1_available"])
    s2_bins = sum(1 for b in bins if b["s2_available"])
    return {
        "bins": bins,
        "s1_bins_available": s1_bins,
        "s2_bins_available": s2_bins,
        "s1_coverage_pct": round(s1_bins * 100.0 / 12.0, 1),
        "s2_coverage_pct": round(s2_bins * 100.0 / 12.0, 1),
        "mask_12x2": [[b["s1_available"], b["s2_available"]] for b in bins],
        "missing_s1_bins": [b["bin"] for b in bins if not b["s1_available"]],
        "missing_s2_bins": [b["bin"] for b in bins if not b["s2_available"]],
    }


def _cdse_auth_status() -> dict:
    configured = bool(CDSE_CLIENT_ID and CDSE_CLIENT_SECRET)
    return {
        "cdse_credentials_configured": configured,
        "note": (
            "CDSE client credentials detected."
            if configured
            else "Optional CDSE_CLIENT_ID/CDSE_CLIENT_SECRET not set. Planetary Computer & Earth Search work without authentication."
        ),
    }


def search_satellite_observations(
    lat: float,
    lon: float,
    buffer_deg: float = 0.05,
    bbox: Optional[list[float]] = None,
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    max_cloud_cover: float = 100.0,
    sensors: Optional[list[str]] = None,
    provider: str = "planetary_computer",
    limit: int = 40,
    timeout: tuple[int, int] = (10, 25),
) -> dict:
    init_ssl_truststore()
    sensors = [s.upper() for s in (sensors or ["S1", "S2"]) if s.upper() in ("S1", "S2")]
    now_iso = datetime.now(timezone.utc).isoformat()

    s_dt = _parse_iso(f"{start_date}T00:00:00Z")
    e_dt = _parse_iso(f"{end_date}T23:59:59Z")
    if not sensors or not s_dt or not e_dt or s_dt > e_dt:
        return {
            "status": "INVALID_QUERY",
            "provider": provider,
            "provider_name": PROVIDER_CONFIGS.get(provider, {}).get("name", provider),
            "query": {"lat": lat, "lon": lon, "start_date": start_date, "end_date": end_date, "sensors": sensors},
            "queried_at": now_iso,
            "total_items": 0,
            "s1_count": 0,
            "s2_count": 0,
            "items": [],
            "errors": [{"sensor": "ALL", "error": "Invalid date range (start_date must be <= end_date) or empty sensors."}],
        }

    cfg = PROVIDER_CONFIGS.get(provider, PROVIDER_CONFIGS["planetary_computer"])
    query_bbox = bbox if (bbox and len(bbox) == 4) else compute_bbox(lat, lon, buffer_deg)

    cache_key = json.dumps({
        "p": provider, "b": [round(x, 4) for x in query_bbox],
        "s": start_date, "e": end_date, "c": round(float(max_cloud_cover), 1),
        "sen": sorted(sensors), "lim": min(max(limit, 1), 60),
    }, sort_keys=True)

    with _CACHE_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached and (time.time() - cached[0]) < _SEARCH_CACHE_TTL_S:
            out = dict(cached[1])
            out["from_cache"] = True
            return out

    sess = _get_session()
    items_out = []
    seen_ids = set()
    errors = []
    auth_error = False

    for sensor in sensors:
        collection = cfg["collections"].get(sensor)
        if not collection:
            continue
        payload = {
            "collections": [collection],
            "bbox": query_bbox,
            "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
            "limit": min(max(limit, 1), 60),
        }
        if sensor == "S2" and max_cloud_cover < 100.0 and provider in ("earth_search", "planetary_computer"):
            payload["query"] = {"eo:cloud_cover": {"lte": float(max_cloud_cover)}}

        search_url = f"{cfg['url'].rstrip('/')}/search"
        pages_fetched = 0
        next_url = None
        sensor_target = min(limit, 60)

        try:
            while pages_fetched < 2 and len([x for x in items_out if x["sensor"] == sensor]) < sensor_target:
                if next_url:
                    resp = sess.get(next_url, timeout=timeout)
                else:
                    resp = sess.post(search_url, json=payload, timeout=timeout)

                if resp.status_code in (401, 403):
                    auth_error = True
                    errors.append({"sensor": sensor, "provider": provider, "http_status": resp.status_code, "error": "Authentication required by catalog."})
                    break
                resp.raise_for_status()
                data = resp.json()
                pages_fetched += 1

                feats = data.get("features", [])
                for feat in feats:
                    item_id = str(feat.get("id", ""))
                    dedup_key = (provider, sensor, item_id)
                    if not item_id or dedup_key in seen_ids:
                        continue
                    seen_ids.add(dedup_key)

                    props = feat.get("properties", {})
                    assets = feat.get("assets", {})
                    acq_dt = props.get("datetime") or props.get("start_datetime") or ""
                    proc_dt = props.get("created") or props.get("updated") or props.get("processing:datetime")
                    cloud = props.get("eo:cloud_cover")
                    if sensor == "S2" and cloud is not None and float(cloud) > float(max_cloud_cover):
                        continue

                    acq_parsed = _parse_iso(acq_dt)
                    freshness_days = (
                        round((datetime.now(timezone.utc) - acq_parsed).total_seconds() / 86400.0, 1)
                        if acq_parsed else None
                    )
                    item_bbox = feat.get("bbox") or query_bbox
                    pols = props.get("sar:polarizations") or (
                        [p.upper() for p in ("vv", "vh") if p in assets] if sensor == "S1" else None
                    )
                    imagery_layers = build_imagery_layers(provider, collection, item_id, sensor, assets)

                    items_out.append({
                        "provider": provider,
                        "collection": collection,
                        "item_id": item_id,
                        "sensor": sensor,
                        "acquired_at": acq_dt,
                        "processed_at": proc_dt,
                        "freshness_days": freshness_days,
                        "cloud_cover_pct": round(float(cloud), 2) if cloud is not None else None,
                        "platform": props.get("platform") or props.get("constellation"),
                        "processing_level": props.get("processing:level") or ("L2A" if sensor == "S2" else "RTC" if provider == "planetary_computer" else "GRD"),
                        "polarizations": pols,
                        "vv_available": ("VV" in pols) if pols else None,
                        "vh_available": ("VH" in pols) if pols else None,
                        "spatial_coverage_pct": _bbox_overlap_pct(query_bbox, item_bbox),
                        "bbox": item_bbox,
                        "bands": sorted(list(assets.keys()))[:28],
                        "imagery_layers": imagery_layers,
                        "thumbnail_url": imagery_layers.get("true_color") or imagery_layers.get("vv"),
                        "geometry": feat.get("geometry"),
                        "processing_status": "imagery_ready" if imagery_layers else "IMAGERY_UNAVAILABLE",
                    })

                next_link = next((ln.get("href") for ln in data.get("links", []) if ln.get("rel") == "next" and ln.get("method", "GET").upper() == "GET"), None)
                if not next_link or not feats:
                    break
                next_url = next_link
        except Exception as exc:
            log.warning("STAC search failed for %s (%s): %s", provider, sensor, exc)
            errors.append({"sensor": sensor, "provider": provider, "error": f"{type(exc).__name__}: {exc}"})

    items_out.sort(key=lambda r: r.get("acquired_at", ""), reverse=True)
    temporal = _compute_temporal_coverage(items_out, start_date, end_date)
    latest_acq = items_out[0]["acquired_at"] if items_out else None

    if items_out and errors:
        service_status = "PARTIAL_RESULTS"
    elif items_out:
        service_status = "SUCCESS_WITH_RESULTS"
    elif auth_error and not items_out:
        service_status = "AUTHENTICATION_REQUIRED"
    elif errors and len(errors) >= len(sensors):
        service_status = "SERVICE_UNAVAILABLE"
    else:
        service_status = "SUCCESS_NO_RESULTS"

    result = {
        "status": service_status,
        "from_cache": False,
        "provider": provider,
        "provider_name": cfg["name"],
        "supports_dynamic_imagery": cfg["supports_dynamic_imagery"],
        "query": {
            "lat": lat, "lon": lon, "bbox": query_bbox,
            "start_date": start_date, "end_date": end_date,
            "max_cloud_cover": max_cloud_cover, "sensors": sensors,
        },
        "queried_at": now_iso,
        "latest_acquisition_date": latest_acq,
        "data_latency_note": (
            "Satellite observations are NOT instantaneous live video. "
            "Sentinel-1/2 revisit is ~5–12 days plus processing latency."
        ),
        "auth": _cdse_auth_status(),
        "total_items": len(items_out),
        "s1_count": sum(1 for i in items_out if i["sensor"] == "S1"),
        "s2_count": sum(1 for i in items_out if i["sensor"] == "S2"),
        "temporal_coverage": temporal,
        "items": items_out,
        "errors": errors,
    }

    if service_status in ("SUCCESS_WITH_RESULTS", "SUCCESS_NO_RESULTS"):
        with _CACHE_LOCK:
            _SEARCH_CACHE[cache_key] = (time.time(), result)

    return result


def fetch_imagery_bytes(url: str, timeout: tuple[int, int] = (10, 35)) -> tuple[bytes, str]:
    """Fetch allowlisted HTTPS imagery via pooled Session + retries + in-memory LRU cache."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_IMAGERY_HOSTS:
        raise ValueError(f"Blocked imagery host '{parsed.hostname}'. Only verified public EO imagery hosts are permitted.")

    with _CACHE_LOCK:
        if url in _IMAGERY_CACHE:
            _IMAGERY_CACHE.move_to_end(url)
            return _IMAGERY_CACHE[url]

    sess = _get_session()
    # Request uncompressed identity bytes so upstream Content-Length never mismatches after decoding/proxying
    resp = sess.get(url, headers={"Accept-Encoding": "identity"}, timeout=timeout, stream=False)
    resp.raise_for_status()
    ct = (resp.headers.get("content-type") or "image/png").split(";")[0].strip().lower()
    if not ct.startswith("image/"):
        raise RuntimeError(f"Upstream did not return an image (got {ct}).")

    data = resp.content
    if not data or len(data) < 64:
        raise RuntimeError(f"Upstream returned incomplete image payload ({len(data)} bytes).")

    # Verify image bytes actually decode cleanly before caching or serving to browser!
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception as exc:
        raise RuntimeError(f"Upstream image failed decode verification (likely truncated): {exc}")

    with _CACHE_LOCK:
        _IMAGERY_CACHE[url] = (data, ct)
        while len(_IMAGERY_CACHE) > _IMAGERY_CACHE_MAX:
            _IMAGERY_CACHE.popitem(last=False)

    return data, ct


def run_catalog_diagnostics() -> dict:
    return get_ssl_diagnostics([
        ("Planetary Computer STAC", STAC_PLANETARY_COMPUTER_URL),
        ("Earth Search STAC", STAC_EARTH_SEARCH_URL),
        ("CDSE STAC", CDSE_STAC_URL),
        ("OpenStreetMap Nominatim", f"{NOMINATIM_URL.rstrip('/')}/status"),
        ("NASA POWER Climate", "https://power.larc.nasa.gov/api/temporal/monthly/point?parameters=T2M&community=AG&longitude=77.59&latitude=12.97&start=2024&end=2024&format=JSON"),
        ("ISRIC SoilGrids v2", "https://rest.isric.org/soilgrids/v2.0/properties/query?lon=77.59&lat=12.97&property=phh2o&depth=0-5cm&value=mean"),
    ])


def reverse_geocode(lat: float, lon: float, timeout: tuple[int, int] = (8, 12)) -> dict:
    try:
        resp = _get_session().get(
            f"{NOMINATIM_URL.rstrip('/')}/reverse",
            params={"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 14, "addressdetails": 1},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        addr = data.get("address", {})
        return {
            "status": "ok",
            "service": "OpenStreetMap Nominatim",
            "display_name": data.get("display_name", ""),
            "village": addr.get("village") or addr.get("hamlet") or addr.get("suburb"),
            "town": addr.get("town") or addr.get("city") or addr.get("municipality"),
            "district": addr.get("county") or addr.get("state_district") or addr.get("district"),
            "state": addr.get("state") or addr.get("region"),
            "country": addr.get("country"),
            "postcode": addr.get("postcode"),
        }
    except Exception as exc:
        return {"status": "service_unavailable", "service": "OpenStreetMap Nominatim", "error": f"{type(exc).__name__}: {exc}", "display_name": None}


def forward_geocode(query: str, limit: int = 6, timeout: tuple[int, int] = (8, 12)) -> dict:
    try:
        resp = _get_session().get(
            f"{NOMINATIM_URL.rstrip('/')}/search",
            params={"format": "jsonv2", "q": query, "limit": limit, "addressdetails": 1},
            timeout=timeout,
        )
        resp.raise_for_status()
        results = [
            {
                "display_name": r.get("display_name", ""),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "type": r.get("type"),
                "country": (r.get("address") or {}).get("country"),
            }
            for r in resp.json()
        ]
        return {"status": "ok", "service": "OpenStreetMap Nominatim", "results": results}
    except Exception as exc:
        return {"status": "service_unavailable", "service": "OpenStreetMap Nominatim", "error": f"{type(exc).__name__}: {exc}", "results": []}
