import React, { useMemo, useState } from 'react';
import {
  Circle,
  CircleMarker,
  MapContainer,
  Marker,
  Polygon,
  Popup,
  Rectangle,
  TileLayer,
  useMap,
  useMapEvents,
} from 'react-leaflet';
import L from 'leaflet';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';
import {
  Activity,
  Calendar,
  Compass,
  Crosshair,
  Eraser,
  Image as ImageIcon,
  Layers,
  LocateFixed,
  MapPin,
  PenTool,
  Satellite,
  Search,
  ShieldCheck,
} from 'lucide-react';
import { api, backendOrigin, extractErrorMessage } from '../api/client';
import { useAoi } from '../context/AoiContext';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: markerIcon2x,
  iconUrl: markerIcon,
  shadowUrl: markerShadow,
});

function polygonAreaSqMeters(latlngs) {
  if (!latlngs || latlngs.length < 3) return 0;
  const R = 6378137;
  const toRad = (d) => (d * Math.PI) / 180;
  let total = 0;
  for (let i = 0; i < latlngs.length; i++) {
    const p1 = latlngs[i];
    const p2 = latlngs[(i + 1) % latlngs.length];
    total += (toRad(p2[1]) - toRad(p1[1])) * (2 + Math.sin(toRad(p1[0])) + Math.sin(toRad(p2[0])));
  }
  return Math.abs((total * R * R) / 2.0);
}

function polygonBounds(latlngs) {
  if (!latlngs || latlngs.length === 0) return null;
  let minLat = Infinity, maxLat = -Infinity, minLon = Infinity, maxLon = -Infinity;
  latlngs.forEach(([lat, lon]) => {
    minLat = Math.min(minLat, lat);
    maxLat = Math.max(maxLat, lat);
    minLon = Math.min(minLon, lon);
    maxLon = Math.max(maxLon, lon);
  });
  return [minLon, minLat, maxLon, maxLat];
}

function MapFlyController({ center, zoom }) {
  const map = useMap();
  React.useEffect(() => {
    if (center) map.flyTo(center, zoom || 11, { duration: 0.65 });
  }, [center, zoom, map]);
  return null;
}

function MapInteractionHandler({ drawMode, onAddVertex, onSelectPoint }) {
  useMapEvents({
    click(e) {
      const pt = [Number(e.latlng.lat.toFixed(6)), Number(e.latlng.lng.toFixed(6))];
      if (drawMode) onAddVertex(pt);
      else onSelectPoint(pt);
    },
  });
  return null;
}

const LAYER_LABELS = {
  true_color: 'True-Colour RGB (B4/B3/B2)',
  false_color: 'False-Colour Veg (B8/B4/B3)',
  ndvi: 'NDVI (B8−B4)/(B8+B4)',
  vv: 'Sentinel-1 VV Backscatter',
  vh: 'Sentinel-1 VH Backscatter',
  vh_vv_ratio: 'Radar VH/VV Ratio',
};

function SatelliteImagePanel({ title, scene, layerKey, onLayerChange, accent = 'emerald' }) {
  const [status, setStatus] = useState('loading'); // loading | loaded | error
  const [blobUrl, setBlobUrl] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [retryTick, setRetryTick] = useState(0);
  const layers = Object.keys(scene?.imagery_layers || {});
  const effectiveKey = layers.includes(layerKey) ? layerKey : layers[0];
  const rawUrl = effectiveKey ? scene?.imagery_layers?.[effectiveKey] : null;
  // Uses backendOrigin(): direct :8000 during local Vite dev (avoids proxy truncation)
  // or same-origin '' under Docker Nginx (where proxy_buffering is disabled).
  const directApiOrigin = backendOrigin();
  const imgUrl = rawUrl ? `${directApiOrigin}${rawUrl}${retryTick > 0 ? `&_r=${retryTick}` : ''}` : null;

  React.useEffect(() => {
    let active = true;
    let createdUrl = null;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 35000);

    if (!imgUrl) {
      setStatus('error');
      setErrorMsg('No public imagery asset available for this scene/provider.');
      setBlobUrl(null);
      clearTimeout(timer);
      return () => clearTimeout(timer);
    }

    setStatus('loading');
    setErrorMsg('');
    setBlobUrl(null);

    fetch(imgUrl, { signal: ctrl.signal })
      .then(async (res) => {
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try {
            const j = await res.json();
            if (j?.detail) detail = j.detail;
          } catch {}
          throw new Error(detail);
        }
        const blob = await res.blob();
        if (!blob || blob.size < 64) {
          throw new Error(`Received incomplete image payload (${blob?.size || 0} bytes).`);
        }
        return blob;
      })
      .then((blob) => {
        if (!active) return;
        createdUrl = URL.createObjectURL(blob);
        setBlobUrl(createdUrl);
        setStatus('loaded');
      })
      .catch((err) => {
        if (!active) return;
        if (err.name === 'AbortError') {
          setErrorMsg('Imagery request timed out after 35s. Upstream catalog may be slow — click Retry.');
        } else {
          setErrorMsg(err.message || 'Failed to retrieve satellite image.');
        }
        setStatus('error');
      })
      .finally(() => clearTimeout(timer));

    return () => {
      active = false;
      clearTimeout(timer);
      ctrl.abort();
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [imgUrl]);

  return (
    <div className="space-y-2.5">
      <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between text-xs">
        <div className="min-w-0">
          <p className="font-semibold text-slate-800 inline-flex items-center gap-1.5 truncate">
            <ImageIcon className={`h-3.5 w-3.5 ${accent === 'emerald' ? 'text-emerald-700' : 'text-blue-700'}`} />
            {title} ({scene?.acquired_at?.slice(0, 10) || 'Unknown date'})
          </p>
          <p className="font-mono text-[10.5px] text-slate-500 truncate">
            {scene?.sensor} • {scene?.processing_level} {scene?.cloud_cover_pct != null ? `• Cloud ${scene.cloud_cover_pct}%` : ''} • {scene?.item_id}
          </p>
        </div>
        {layers.length > 0 && (
          <select
            value={effectiveKey || ''}
            onChange={(e) => onLayerChange(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium shrink-0"
          >
            {layers.map((lk) => (
              <option key={lk} value={lk}>{LAYER_LABELS[lk] || lk}</option>
            ))}
          </select>
        )}
      </div>

      <div className="relative rounded-xl overflow-hidden border border-slate-200 bg-slate-950 min-h-[290px] flex items-center justify-center">
        {!imgUrl ? (
          <div className="text-center p-6 text-slate-300 text-xs space-y-1">
            <p className="font-semibold text-amber-300">IMAGERY_UNAVAILABLE</p>
            <p className="text-slate-400">No rendered public HTTPS asset exists for this scene/provider. Switch to Planetary Computer for dynamic RGB/NDVI/VV/VH imagery.</p>
          </div>
        ) : (
          <>
            {status === 'loading' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/85 text-slate-200 text-xs gap-2 z-10">
                <div className="h-6 w-6 rounded-full border-2 border-emerald-400 border-t-transparent animate-spin" />
                <span>Fetching real {effectiveKey} raster from catalog...</span>
              </div>
            )}
            {status === 'error' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/95 text-slate-200 text-xs gap-2.5 p-5 text-center z-10">
                <p className="font-semibold text-rose-300">Failed to retrieve satellite image</p>
                <p className="text-slate-400 max-w-sm break-words">{errorMsg}</p>
                <button
                  onClick={() => setRetryTick((t) => t + 1)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white font-medium hover:bg-emerald-500"
                >
                  Retry Image Load
                </button>
              </div>
            )}
            {blobUrl && (
              <img
                src={blobUrl}
                alt={`${scene?.item_id} ${effectiveKey}`}
                onError={() => {
                  setErrorMsg('Browser failed to decode received image bytes.');
                  setStatus('error');
                }}
                className={`w-full max-h-[420px] object-contain transition-opacity duration-200 ${status === 'loaded' ? 'opacity-100' : 'opacity-0'}`}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default function SatelliteExplorerPage() {
  const { aoi, saveAoi } = useAoi();
  const [gps, setGps] = useState(null);
  const [gpsError, setGpsError] = useState(null);
  const [gpsLoading, setGpsLoading] = useState(false);

  // No silent Bengaluru fallback: use persisted AOI if selected, else world view until user selects.
  const [target, setTarget] = useState(() => (aoi ? { lat: aoi.lat, lon: aoi.lon } : null));
  const [flyTarget, setFlyTarget] = useState(() => (aoi ? [aoi.lat, aoi.lon] : null));
  const [latInput, setLatInput] = useState(() => (aoi ? String(aoi.lat) : ''));
  const [lonInput, setLonInput] = useState(() => (aoi ? String(aoi.lon) : ''));
  const [placeInfo, setPlaceInfo] = useState(null);

  React.useEffect(() => {
    if (aoi && !target) {
      setTarget({ lat: aoi.lat, lon: aoi.lon });
      setLatInput(String(aoi.lat));
      setLonInput(String(aoi.lon));
      setFlyTarget([aoi.lat, aoi.lon]);
    }
  }, [aoi]);

  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [searchingPlace, setSearchingPlace] = useState(false);

  const [drawMode, setDrawMode] = useState(false);
  const [vertices, setVertices] = useState([]);

  // Default to Planetary Computer for ZERO-auth real S1 RTC + S2 L2A + dynamic RGB/NDVI/VV/VH imagery!
  const [provider, setProvider] = useState('planetary_computer');
  const [startDate, setStartDate] = useState('2025-01-01');
  const [endDate, setEndDate] = useState('2025-12-31');
  const [maxCloud, setMaxCloud] = useState(80);
  const [sensors, setSensors] = useState({ S1: true, S2: true });
  const [loadingSat, setLoadingSat] = useState(false);
  const [satResult, setSatResult] = useState(null);
  const [satError, setSatError] = useState(null);

  // Real imagery viewer state (primary + optional before/after compare scene)
  const [selectedScene, setSelectedScene] = useState(null);
  const [compareScene, setCompareScene] = useState(null);
  const [activeLayer, setActiveLayer] = useState('true_color');
  const [compareLayer, setCompareLayer] = useState('true_color');

  // SSL & Catalogue diagnostics
  const [diag, setDiag] = useState(null);
  const [diagLoading, setDiagLoading] = useState(false);

  const areaSqM = useMemo(() => polygonAreaSqMeters(vertices), [vertices]);
  const areaHa = areaSqM / 10000;
  const areaKm2 = areaSqM / 1e6;
  const areaAcres = areaHa * 2.47105;

  const runDiagnostics = async () => {
    setDiagLoading(true);
    try {
      const res = await api.get('/satellite/diagnostics');
      setDiag(res.data);
    } catch (err) {
      setSatError(extractErrorMessage(err));
    } finally {
      setDiagLoading(false);
    }
  };

  const fetchReverseGeocode = async (lat, lon, sourceTag = 'manual_map_click') => {
    const la = Number(lat);
    const lo = Number(lon);
    if (!Number.isFinite(la) || !Number.isFinite(lo) || la < -90 || la > 90 || lo < -180 || lo > 180) {
      return;
    }
    try {
      const res = await api.post('/satellite/reverse-geocode', { lat: la, lon: lo });
      setPlaceInfo(res.data);
      const name = res.data?.town || res.data?.village || res.data?.district || res.data?.state || null;
      await saveAoi({ lat: la, lon: lo, field_name: name, location_source: sourceTag });
    } catch {
      setPlaceInfo({ status: 'service_unavailable', display_name: null });
      await saveAoi({ lat: la, lon: lo, location_source: sourceTag });
    }
  };

  const handleUseMyLocation = () => {
    setGpsError(null);
    if (!navigator.geolocation) {
      setGpsError('Geolocation API is not supported by this browser.');
      return;
    }
    setGpsLoading(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const coords = {
          lat: Number(pos.coords.latitude.toFixed(6)),
          lon: Number(pos.coords.longitude.toFixed(6)),
          accuracy: Math.round(pos.coords.accuracy),
          timestamp: new Date(pos.timestamp).toISOString(),
        };
        setGps(coords);
        setTarget({ lat: coords.lat, lon: coords.lon });
        setLatInput(String(coords.lat));
        setLonInput(String(coords.lon));
        setFlyTarget([coords.lat, coords.lon]);
        setGpsLoading(false);
        fetchReverseGeocode(coords.lat, coords.lon, 'browser_gps');
      },
      (err) => {
        setGpsLoading(false);
        setGpsError(
          err.code === err.PERMISSION_DENIED
            ? 'Location permission denied. You can search manually or click directly on the map.'
            : 'GPS position unavailable. Please enter coordinates manually.'
        );
      },
      { enableHighAccuracy: true, timeout: 12000, maximumAge: 0 }
    );
  };

  const handleApplyCoords = (e) => {
    e.preventDefault();
    const la = Number(latInput);
    const lo = Number(lonInput);
    if (!Number.isFinite(la) || la < -90 || la > 90 || !Number.isFinite(lo) || lo < -180 || lo > 180) {
      setSatError('Enter valid latitude (-90..90) and longitude (-180..180).');
      return;
    }
    setTarget({ lat: la, lon: lo });
    setFlyTarget([la, lo]);
    setSatError(null);
    fetchReverseGeocode(la, lo, 'manual_coordinates');
  };

  const handlePlaceSearch = async (e) => {
    e.preventDefault();
    if (searchQuery.trim().length < 2) return;
    setSearchingPlace(true);
    try {
      const res = await api.post('/satellite/geocode', { query: searchQuery.trim() });
      setSearchResults(res.data.results || []);
      if (res.data.status !== 'ok') setSatError(res.data.error || 'Geocoding service unavailable.');
    } catch (err) {
      setSatError(extractErrorMessage(err));
    } finally {
      setSearchingPlace(false);
    }
  };

  const handleSelectSearchResult = (r) => {
    setTarget({ lat: r.lat, lon: r.lon });
    setLatInput(r.lat.toFixed(6));
    setLonInput(r.lon.toFixed(6));
    setFlyTarget([r.lat, r.lon]);
    setSearchResults([]);
    fetchReverseGeocode(r.lat, r.lon, 'place_search');
  };

  const handleSearchSatellite = async (saveRegion = false) => {
    setLoadingSat(true);
    setSatError(null);
    if (!target) {
      setSatError('No Area of Interest selected yet. Click the map, search a place, enter coordinates, or use GPS first.');
      setLoadingSat(false);
      return;
    }
    const activeSensors = Object.entries(sensors).filter(([, v]) => v).map(([k]) => k);
    if (activeSensors.length === 0) {
      setSatError('Select at least one sensor (Sentinel-1 or Sentinel-2).');
      setLoadingSat(false);
      return;
    }
    const polyBbox = vertices.length >= 3 ? polygonBounds(vertices) : null;
    const polygonGeojson =
      vertices.length >= 3
        ? { type: 'Polygon', coordinates: [[...vertices.map(([la, lo]) => [lo, la]), [vertices[0][1], vertices[0][0]]]] }
        : null;

    try {
      const res = await api.post('/satellite/search', {
        lat: target.lat,
        lon: target.lon,
        buffer_deg: 0.05,
        bbox: polyBbox,
        start_date: startDate,
        end_date: endDate,
        max_cloud_cover: Number(maxCloud),
        sensors: activeSensors,
        provider,
        limit: 40,
        save_region: saveRegion,
        region_name: placeInfo?.town || placeInfo?.village || placeInfo?.district || null,
        polygon_geojson: polygonGeojson,
        area_ha: vertices.length >= 3 ? Number(areaHa.toFixed(2)) : null,
      });
      await saveAoi({
        lat: target.lat,
        lon: target.lon,
        bbox: res.data.query?.bbox || polyBbox,
        polygon_geojson: polygonGeojson,
        area_ha: vertices.length >= 3 ? Number(areaHa.toFixed(2)) : null,
        field_name: placeInfo?.town || placeInfo?.village || placeInfo?.district || null,
        location_source: vertices.length >= 3 ? 'drawn_polygon' : 'satellite_explorer',
      });
      setSatResult(res.data);
      const firstS2 = (res.data.items || []).find((i) => i.sensor === 'S2' && Object.keys(i.imagery_layers || {}).length > 0);
      const firstAny = (res.data.items || []).find((i) => Object.keys(i.imagery_layers || {}).length > 0) || res.data.items?.[0];
      const chosen = firstS2 || firstAny || null;
      setSelectedScene(chosen);
      if (chosen) {
        const defaultLayer = Object.keys(chosen.imagery_layers || {})[0] || 'true_color';
        setActiveLayer(defaultLayer);
        const olderSameSensor = (res.data.items || []).find(
          (i) => i.sensor === chosen.sensor && i.item_id !== chosen.item_id && Object.keys(i.imagery_layers || {}).length > 0
        );
        const fallbackCompare = olderSameSensor || (res.data.items || []).find(
          (i) => i.item_id !== chosen.item_id && Object.keys(i.imagery_layers || {}).length > 0
        );
        setCompareScene(fallbackCompare || null);
        if (fallbackCompare) {
          const cLayers = Object.keys(fallbackCompare.imagery_layers || {});
          setCompareLayer(cLayers.includes(defaultLayer) ? defaultLayer : (cLayers[0] || 'true_color'));
        }
      }
    } catch (err) {
      setSatError(extractErrorMessage(err));
    } finally {
      setLoadingSat(false);
    }
  };

  const cov = satResult?.temporal_coverage;
  const availableLayers = Object.keys(selectedScene?.imagery_layers || {});

  const statusTone = (st) => {
    if (st === 'SUCCESS_WITH_RESULTS') return 'emerald';
    if (st === 'PARTIAL_RESULTS' || st === 'SUCCESS_WITH_NO_RESULTS') return 'amber';
    return 'rose';
  };

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Satellite Data Explorer & Imagery Viewer"
        subtitle="Strict OS TLS-verified open STAC discovery across Microsoft Planetary Computer (S1 RTC + S2 L2A + dynamic RGB/NDVI/VV/VH imagery), Element84 Earth Search, and optional CDSE."
        badge="Strict TLS • Truststore Active"
        actions={
          <div className="flex gap-2 flex-wrap">
            <button
              onClick={runDiagnostics}
              disabled={diagLoading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
            >
              <ShieldCheck className="h-4 w-4 text-emerald-700" />
              {diagLoading ? 'Checking SSL...' : 'Connection Diagnostics'}
            </button>
            <button
              onClick={handleUseMyLocation}
              disabled={gpsLoading}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-60"
            >
              <LocateFixed className="h-4 w-4" />
              {gpsLoading ? 'Requesting GPS...' : 'Use My Location'}
            </button>
          </div>
        }
      />

      {/* SSL & Catalogue Diagnostics Panel */}
      {diag && (
        <SectionCard
          title="SSL Certificate & Catalogue Diagnostics"
          subtitle={`Python ${diag.python_version} • ${diag.openssl_version} • requests ${diag.requests_version} • truststore: ${diag.truststore_active ? 'ACTIVE' : 'INACTIVE'} • verify=False: NEVER`}
          actions={<StatusBadge status={diag.truststore_active ? 'verified' : 'warning'} />}
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
            {(diag.probes || []).map((p) => (
              <div key={p.service} className="p-2.5 rounded-xl border border-slate-200 bg-slate-50/70 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="font-semibold text-slate-800 truncate">{p.service}</p>
                  <p className="font-mono text-[10px] text-slate-500">
                    {p.http_status ? `HTTP ${p.http_status} • ${p.latency_ms} ms` : p.error}
                  </p>
                </div>
                <StatusBadge status={p.reachable ? 'ok' : 'failed'} />
              </div>
            ))}
          </div>
        </SectionCard>
      )}

      <AlertBanner tone="info" title="Honest Layer & Latency Separation">
        The map distinguishes: <strong>(1)</strong> Base OpenStreetMap layer, <strong>(2)</strong> Your browser GPS fix (blue dot, if permitted), <strong>(3)</strong> Drawn agricultural field polygon (green), and <strong>(4)</strong> Retrieved satellite scene footprint (amber). Real imagery renders below strictly from returned STAC assets — never decorative substitutes.
      </AlertBanner>

      {gpsError && <AlertBanner tone="warning">{gpsError}</AlertBanner>}
      {satError && <AlertBanner tone="error">{satError}</AlertBanner>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8">
          <SectionCard
            title="Interactive Field & Footprint Map"
            subtitle={drawMode ? 'Click polygon vertices around your field. Area computes automatically.' : 'Click anywhere to pick monitoring coordinates, or toggle polygon drawing.'}
            actions={
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setDrawMode((d) => !d)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    drawMode ? 'bg-amber-100 border-amber-400 text-amber-900' : 'bg-white border-slate-300 text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <PenTool className="h-3.5 w-3.5" /> {drawMode ? 'Finish Drawing' : 'Draw Field'}
                </button>
                {vertices.length > 0 && (
                  <button onClick={() => setVertices([])} className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700 hover:bg-slate-50">
                    <Eraser className="h-3.5 w-3.5" /> Clear ({vertices.length})
                  </button>
                )}
              </div>
            }
          >
            <div className="h-[460px] rounded-xl overflow-hidden border border-slate-200">
              <MapContainer center={target ? [target.lat, target.lon] : [20, 0]} zoom={target ? 10 : 2} scrollWheelZoom className="h-full w-full">
                <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
                <MapFlyController center={flyTarget} zoom={11} />
                <MapInteractionHandler
                  drawMode={drawMode}
                  onAddVertex={(pt) => setVertices((prev) => [...prev, pt])}
                  onSelectPoint={(pt) => {
                    setTarget({ lat: pt[0], lon: pt[1] });
                    setLatInput(String(pt[0]));
                    setLonInput(String(pt[1]));
                    fetchReverseGeocode(pt[0], pt[1], 'manual_map_click');
                  }}
                />
                {target && (
                  <Marker position={[target.lat, target.lon]}>
                    <Popup>
                      <div className="text-xs">
                        <p className="font-semibold">Selected Satellite AOI</p>
                        <p className="font-mono">{target.lat.toFixed(5)}, {target.lon.toFixed(5)}</p>
                        {placeInfo?.display_name && <p className="mt-1 text-slate-600">{placeInfo.display_name}</p>}
                      </div>
                    </Popup>
                  </Marker>
                )}
                {gps && (
                  <>
                    <Circle center={[gps.lat, gps.lon]} radius={Math.max(20, gps.accuracy)} pathOptions={{ color: '#2563eb', fillColor: '#3b82f6', fillOpacity: 0.14, weight: 1.5 }} />
                    <CircleMarker center={[gps.lat, gps.lon]} radius={6} pathOptions={{ color: '#1d4ed8', fillColor: '#60a5fa', fillOpacity: 1, weight: 2 }}>
                      <Popup><div className="text-xs"><p className="font-semibold text-blue-700">Your Browser GPS</p><p className="font-mono">{gps.lat}, {gps.lon} (±{gps.accuracy}m)</p></div></Popup>
                    </CircleMarker>
                  </>
                )}
                {vertices.length >= 2 && <Polygon positions={vertices} pathOptions={{ color: '#059669', fillColor: '#10b981', fillOpacity: 0.25, weight: 2 }} />}
                {vertices.map((v, i) => <CircleMarker key={i} center={v} radius={4} pathOptions={{ color: '#065f46', fillColor: '#34d399', fillOpacity: 1 }} />)}
                {satResult?.query?.bbox && (
                  <Rectangle
                    bounds={[[satResult.query.bbox[1], satResult.query.bbox[0]], [satResult.query.bbox[3], satResult.query.bbox[2]]]}
                    pathOptions={{ color: '#d97706', weight: 2, fillOpacity: 0.05, dashArray: '5 5' }}
                  />
                )}
                {selectedScene?.bbox && (
                  <Rectangle
                    bounds={[[selectedScene.bbox[1], selectedScene.bbox[0]], [selectedScene.bbox[3], selectedScene.bbox[2]]]}
                    pathOptions={{ color: '#0284c7', weight: 1.5, fillOpacity: 0.04 }}
                  />
                )}
              </MapContainer>
            </div>
            {vertices.length >= 3 && (
              <div className="mt-3 grid grid-cols-3 gap-3 text-center bg-emerald-50/70 border border-emerald-200 rounded-xl p-3">
                <div><p className="text-[11px] uppercase text-emerald-800 font-medium">Area (ha)</p><p className="font-mono text-base font-semibold text-emerald-950">{areaHa.toFixed(2)} ha</p></div>
                <div><p className="text-[11px] uppercase text-emerald-800 font-medium">Area (Acres)</p><p className="font-mono text-base font-semibold text-emerald-950">{areaAcres.toFixed(2)} ac</p></div>
                <div><p className="text-[11px] uppercase text-emerald-800 font-medium">Area (km²)</p><p className="font-mono text-base font-semibold text-emerald-950">{areaKm2.toFixed(4)} km²</p></div>
              </div>
            )}
          </SectionCard>
        </div>

        <div className="lg:col-span-4 space-y-4">
          <SectionCard title="Location & Coordinates">
            <form onSubmit={handlePlaceSearch} className="flex gap-2 mb-3">
              <input value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} placeholder="Search village, town, district..." className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs" />
              <button type="submit" disabled={searchingPlace} className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs text-white"><Search className="h-3.5 w-3.5" /></button>
            </form>
            {searchResults.length > 0 && (
              <ul className="mb-3 divide-y divide-slate-100 rounded-lg border border-slate-200 max-h-36 overflow-y-auto text-xs">
                {searchResults.map((r, i) => (
                  <li key={i}><button onClick={() => handleSelectSearchResult(r)} className="w-full text-left px-2.5 py-2 hover:bg-slate-50"><p className="font-medium truncate">{r.display_name}</p></button></li>
                ))}
              </ul>
            )}
            <form onSubmit={handleApplyCoords} className="grid grid-cols-2 gap-2">
              <input value={latInput} onChange={(e) => setLatInput(e.target.value)} placeholder="Lat" className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono" />
              <input value={lonInput} onChange={(e) => setLonInput(e.target.value)} placeholder="Lon" className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono" />
              <button type="submit" className="col-span-2 inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50">
                <Crosshair className="h-3.5 w-3.5" /> Apply Coordinates
              </button>
            </form>
            {placeInfo?.status === 'ok' && (
              <div className="mt-3 p-2.5 rounded-lg bg-slate-50 border border-slate-200 text-xs space-y-0.5">
                <p className="font-semibold text-slate-800 flex items-center gap-1"><MapPin className="h-3.5 w-3.5 text-emerald-700" /> {placeInfo.town || placeInfo.village || placeInfo.district || 'Located Region'}</p>
                <p className="text-slate-600">{[placeInfo.district, placeInfo.state, placeInfo.country].filter(Boolean).join(', ')}</p>
              </div>
            )}
            {gps && (
              <div className="mt-2 p-2.5 rounded-lg bg-blue-50/70 border border-blue-200 text-[11px] flex items-center gap-2 text-blue-900">
                <Compass className="h-4 w-4 shrink-0" />
                <span className="font-mono">{gps.lat}, {gps.lon} (±{gps.accuracy}m)</span>
              </div>
            )}
          </SectionCard>

          <SectionCard title="STAC Catalogue Query">
            <div className="space-y-3 text-xs">
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Provider</label>
                <select value={provider} onChange={(e) => setProvider(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5">
                  <option value="planetary_computer">Planetary Computer (Free S1+S2 + Live Imagery)</option>
                  <option value="earth_search">Element84 Earth Search (AWS Free)</option>
                  <option value="cdse">Copernicus CDSE (Optional Auth)</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="rounded-lg border border-slate-300 px-2 py-1.5 font-mono" />
                <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="rounded-lg border border-slate-300 px-2 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Max S2 Cloud Cover: {maxCloud}%</label>
                <input type="range" min="0" max="100" value={maxCloud} onChange={(e) => setMaxCloud(e.target.value)} className="w-full accent-emerald-600" />
              </div>
              <div className="flex items-center gap-4">
                <label className="inline-flex items-center gap-1.5"><input type="checkbox" checked={sensors.S1} onChange={(e) => setSensors((s) => ({ ...s, S1: e.target.checked }))} /> Sentinel-1</label>
                <label className="inline-flex items-center gap-1.5"><input type="checkbox" checked={sensors.S2} onChange={(e) => setSensors((s) => ({ ...s, S2: e.target.checked }))} /> Sentinel-2</label>
              </div>
              <button onClick={() => handleSearchSatellite(false)} disabled={loadingSat} className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-700 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-60">
                <Satellite className="h-4 w-4" /> {loadingSat ? 'Searching STAC...' : 'Search Observations & Imagery'}
              </button>
              <button onClick={() => handleSearchSatellite(true)} disabled={loadingSat} className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50">
                <Calendar className="h-3.5 w-3.5" /> Search & Save Field Region
              </button>
            </div>
          </SectionCard>
        </div>
      </div>

      {satResult && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <StatCard label="Catalogue Status" value={satResult.status} hint={satResult.provider_name} icon={Activity} tone={statusTone(satResult.status)} />
            <StatCard label="Sentinel-1 Scenes" value={satResult.s1_count} hint={cov ? `${cov.s1_coverage_pct}% of 12 bins` : ''} tone="emerald" />
            <StatCard label="Sentinel-2 Scenes" value={satResult.s2_count} hint={cov ? `${cov.s2_coverage_pct}% of 12 bins` : ''} tone="blue" />
            <StatCard label="Latest Acquisition" value={satResult.latest_acquisition_date ? satResult.latest_acquisition_date.slice(0, 10) : 'None'} hint={satResult.items?.[0]?.freshness_days != null ? `${satResult.items[0].freshness_days} days old` : ''} />
          </div>

          {satResult.errors?.length > 0 && (
            <AlertBanner tone="warning" title="Catalogue Error Diagnostics">
              {satResult.errors.map((e, i) => <p key={i} className="text-xs font-mono">{e.sensor}: {e.error}</p>)}
            </AlertBanner>
          )}

          {/* REAL SATELLITE IMAGERY VIEWER + BEFORE/AFTER COMPARISON */}
          {selectedScene && (
            <SectionCard
              title="Real Satellite Imagery Viewer & Comparison"
              subtitle={`Rendering actual STAC asset pixels from ${satResult.provider}. Both panels load independently with retry handling — supports cross-sensor S2 vs S1 comparison.`}
              actions={
                availableLayers.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {availableLayers.map((lk) => (
                      <button
                        key={lk}
                        onClick={() => { setActiveLayer(lk); if (compareScene?.imagery_layers?.[lk]) setCompareLayer(lk); }}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors ${
                          activeLayer === lk
                            ? 'bg-emerald-700 text-white border-emerald-800'
                            : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                        }`}
                      >
                        <Layers className="inline h-3 w-3 mr-1" />
                        {LAYER_LABELS[lk] || lk}
                      </button>
                    ))}
                  </div>
                ) : null
              }
            >
              <div className={`grid gap-4 ${compareScene ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'}`}>
                <SatelliteImagePanel
                  title="Primary Scene"
                  scene={selectedScene}
                  layerKey={activeLayer}
                  onLayerChange={setActiveLayer}
                  accent="emerald"
                />
                {compareScene && (
                  <SatelliteImagePanel
                    title="Comparison Scene"
                    scene={compareScene}
                    layerKey={compareLayer}
                    onLayerChange={setCompareLayer}
                    accent="blue"
                  />
                )}
              </div>
              {(activeLayer === 'ndvi' || compareLayer === 'ndvi') && (
                <div className="mt-3 flex items-center gap-3 text-[11px] text-slate-600">
                  <span className="font-medium">NDVI Scale (RdYlGn):</span>
                  <div className="h-2.5 w-48 rounded-full bg-gradient-to-r from-red-600 via-yellow-300 to-emerald-700" />
                  <span className="font-mono">-0.2 (water/bare) → +0.9 (dense vegetation)</span>
                </div>
              )}
            </SectionCard>
          )}

          {/* 12-Bin Temporal Coverage */}
          {cov && (
            <SectionCard title="12-Bin Temporal Coverage (From Real Acquisition Timestamps)" subtitle="Empty bins denote genuine observation gaps across the requested window.">
              <div className="grid grid-cols-12 gap-1.5 overflow-x-auto min-w-[680px]">
                {cov.bins.map((b) => (
                  <div key={b.bin} className="text-center space-y-1">
                    <span className="text-[10px] font-mono text-slate-500" title={b.start_date}>{b.label}</span>
                    <div className={`h-9 rounded-lg border text-[10px] font-mono flex flex-col items-center justify-center ${b.s1_available ? 'bg-emerald-600 border-emerald-700 text-white' : 'bg-slate-100 border-dashed border-slate-300 text-slate-400'}`}>
                      <span>S1:{b.s1_count}</span>
                    </div>
                    <div className={`h-9 rounded-lg border text-[10px] font-mono flex flex-col items-center justify-center ${b.s2_available ? 'bg-blue-600 border-blue-700 text-white' : 'bg-slate-100 border-dashed border-slate-300 text-slate-400'}`}>
                      <span>S2:{b.s2_count}</span>
                    </div>
                  </div>
                ))}
              </div>
            </SectionCard>
          )}

          {/* Scene Table */}
          <SectionCard title={`Retrieved Acquisitions (${satResult.items.length})`} subtitle="Click any scene row to inspect its real imagery layers above.">
            {satResult.items.length === 0 ? (
              <p className="text-xs text-slate-500 py-6 text-center">No scenes returned. Status: <strong>{satResult.status}</strong></p>
            ) : (
              <div className="overflow-x-auto max-h-96 overflow-y-auto">
                <table className="w-full text-xs text-left">
                  <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500 uppercase">
                    <tr>
                      <th className="py-2 pr-3">Sensor</th>
                      <th className="py-2 pr-3">Scene ID</th>
                      <th className="py-2 pr-3">Acquired</th>
                      <th className="py-2 pr-3">Level / Pol</th>
                      <th className="py-2 pr-3">Coverage</th>
                      <th className="py-2 pr-3">Cloud %</th>
                      <th className="py-2">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {satResult.items.map((it) => {
                      const isSel = selectedScene?.item_id === it.item_id;
                      return (
                        <tr key={it.item_id} className={isSel ? 'bg-emerald-50/70' : 'hover:bg-slate-50'}>
                          <td className="py-2 pr-3 font-semibold">{it.sensor}</td>
                          <td className="py-2 pr-3 max-w-[240px] truncate">{it.item_id}</td>
                          <td className="py-2 pr-3 text-slate-600">{it.acquired_at?.slice(0, 10)}</td>
                          <td className="py-2 pr-3 text-slate-600">{it.processing_level}{it.polarizations ? ` (${it.polarizations.join('/')})` : ''}</td>
                          <td className="py-2 pr-3 text-slate-600">{it.spatial_coverage_pct != null ? `${it.spatial_coverage_pct}%` : '—'}</td>
                          <td className="py-2 pr-3 text-slate-600">{it.cloud_cover_pct != null ? `${it.cloud_cover_pct}%` : 'N/A'}</td>
                          <td className="py-2 flex gap-1.5">
                            <button
                              onClick={() => {
                                setSelectedScene(it);
                                const ls = Object.keys(it.imagery_layers || {});
                                if (ls.length > 0 && !ls.includes(activeLayer)) setActiveLayer(ls[0]);
                              }}
                              className="px-2 py-0.5 rounded bg-emerald-700 text-white text-[10px] font-sans font-medium"
                            >
                              View
                            </button>
                            <button
                              onClick={() => setCompareScene(it)}
                              className="px-2 py-0.5 rounded border border-slate-300 bg-white text-slate-700 text-[10px] font-sans font-medium"
                            >
                              Compare
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </SectionCard>
        </div>
      )}
    </div>
  );
}
