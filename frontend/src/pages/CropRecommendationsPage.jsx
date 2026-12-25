import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Link } from 'react-router-dom';
import { CloudRain, Droplets, Globe2, LocateFixed, Sprout, Thermometer } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import { useAoi } from '../context/AoiContext';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function CropRecommendationsPage() {
  const { aoi, saveAoi } = useAoi();
  const [lat, setLat] = useState(() => (aoi ? String(aoi.lat) : ''));
  const [lon, setLon] = useState(() => (aoi ? String(aoi.lon) : ''));
  const [season, setSeason] = useState('auto');
  const [water, setWater] = useState('moderate');
  const [year, setYear] = useState(2024);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Sync automatically whenever the shared Satellite Explorer AOI updates!
  React.useEffect(() => {
    if (aoi) {
      setLat(String(aoi.lat));
      setLon(String(aoi.lon));
    }
  }, [aoi?.lat, aoi?.lon, aoi?.selected_at]);

  const handleUseGps = () => {
    if (!navigator.geolocation) {
      setError('Geolocation is not supported in this browser.');
      return;
    }
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        const la = Number(pos.coords.latitude.toFixed(6));
        const lo = Number(pos.coords.longitude.toFixed(6));
        setLat(String(la));
        setLon(String(lo));
        setError(null);
        await saveAoi({ lat: la, lon: lo, location_source: 'browser_gps' });
      },
      () => setError('Location permission denied or unavailable. Enter coordinates manually or select in Satellite Explorer.')
    );
  };

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (lat === '' || lon === '' || !Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
      setError('No Area of Interest selected. Select a field in Satellite Explorer, click Use GPS Coords, or enter valid latitude/longitude.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const la = Number(lat);
      const lo = Number(lon);
      const res = await api.post('/recommendations/analyze', {
        lat: la,
        lon: lo,
        season,
        water_availability: water,
        year: Number(year),
        save_record: true,
      });
      setResult(res.data);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const climate = result?.climate;
  const soil = result?.soil;

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Crop Recommendation System"
        subtitle="Answers: “What crops could be suitable to cultivate in this geographical area?” — completely separate from Satellite Crop Classification. Powered by real NASA POWER climate averages, ISRIC SoilGrids v2.0 topsoil data, and a transparent rule-based agronomic engine."
        badge="Rule-Based • Open Data"
        actions={
          <button
            onClick={handleUseGps}
            type="button"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <LocateFixed className="h-3.5 w-3.5 text-emerald-700" /> Use GPS Coords
          </button>
        }
      />

      <AlertBanner tone="info" title="Classification vs. Recommendation">
        <strong>Crop Classification</strong> identifies what crop category is already growing from Sentinel-1/2 observations. <strong>Crop Recommendation</strong> evaluates regional climate (temperature, rainfall) and topsoil (pH, texture, organic carbon) to suggest potentially suitable crops. Recommendations are decision-support estimates, not guaranteed yields.
      </AlertBanner>

      {aoi ? (
        <AlertBanner tone="success" title="Synced with Shared Area of Interest (AOI)">
          Coordinates <span className="font-mono font-semibold">{aoi.lat.toFixed(5)}, {aoi.lon.toFixed(5)}</span> ({aoi.crs})
          {aoi.field_name ? ` — ${aoi.field_name}` : ''}
          {aoi.area_ha ? ` • Field area: ${aoi.area_ha} ha` : ''}
          {' '}• Source: <span className="font-mono">{aoi.location_source}</span>
          {aoi.selected_at ? ` • Updated: ${new Date(aoi.selected_at).toLocaleString()}` : ''}.
        </AlertBanner>
      ) : (
        <AlertBanner tone="warning" title="No Area of Interest Selected Yet">
          No silent default location is assumed. Please{' '}
          <Link to="/satellite" className="underline font-semibold inline-flex items-center gap-1"><Globe2 className="h-3.5 w-3.5" /> select a location in Satellite Explorer</Link>, click <strong>Use GPS Coords</strong>, or enter coordinates manually below.
        </AlertBanner>
      )}

      {error && <AlertBanner tone="error">{error}</AlertBanner>}

      <SectionCard title="Location & Field Parameters">
        <form onSubmit={handleAnalyze} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 text-xs items-end">
          <div>
            <label className="block text-[11px] font-medium text-slate-500 mb-1">Latitude</label>
            <input value={lat} onChange={(e) => setLat(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-2 font-mono" required />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-500 mb-1">Longitude</label>
            <input value={lon} onChange={(e) => setLon(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-2 font-mono" required />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-500 mb-1">Target Season</label>
            <select value={season} onChange={(e) => setSeason(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2">
              <option value="auto">Auto (All Seasons)</option>
              <option value="kharif">Kharif / Monsoon</option>
              <option value="rabi">Rabi / Winter</option>
              <option value="summer">Summer / Dry</option>
              <option value="spring">Spring</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-500 mb-1">Water / Irrigation</label>
            <select value={water} onChange={(e) => setWater(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2">
              <option value="low">Low (Rainfed / Arid)</option>
              <option value="moderate">Moderate</option>
              <option value="high">High (Irrigated)</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-500 mb-1">Climate Year</label>
            <input type="number" min="2015" max="2025" value={year} onChange={(e) => setYear(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-2 font-mono" />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-700 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-60 h-[34px]"
          >
            <Sprout className="h-4 w-4" /> {loading ? 'Fetching Data...' : 'Analyze Suitability'}
          </button>
        </form>
      </SectionCard>

      {result && (
        <div className="space-y-6">
          {result.warnings?.length > 0 && (
            <AlertBanner tone="warning" title="Missing Data / Advisory Warnings">
              <ul className="list-disc pl-4 space-y-0.5 text-xs">
                {result.warnings.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            </AlertBanner>
          )}

          {/* Climate & Soil KPI Row */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <StatCard
              label="Mean Temperature"
              value={climate?.mean_temp_c != null ? `${climate.mean_temp_c} °C` : '—'}
              hint={climate?.min_monthly_temp_c != null ? `Range: ${climate.min_monthly_temp_c}–${climate.max_monthly_temp_c} °C` : climate?.status}
              icon={Thermometer}
              tone="amber"
            />
            <StatCard
              label="Annual Rainfall"
              value={climate?.annual_rainfall_mm != null ? `${climate.annual_rainfall_mm} mm` : '—'}
              hint={climate?.mean_humidity_pct != null ? `Mean RH: ${climate.mean_humidity_pct}%` : climate?.source}
              icon={CloudRain}
              tone="blue"
            />
            <StatCard
              label="Topsoil pH (0–5 cm)"
              value={soil?.ph != null ? `${soil.ph}` : '—'}
              hint={soil?.organic_carbon_g_kg != null ? `SOC: ${soil.organic_carbon_g_kg} g/kg` : soil?.status}
              icon={Droplets}
              tone="emerald"
            />
            <StatCard
              label="Soil Texture (USDA)"
              value={soil?.texture_class || 'Unavailable'}
              hint={soil?.clay_pct != null ? `Clay ${soil.clay_pct}% • Sand ${soil.sand_pct}% • Silt ${soil.silt_pct}%` : soil?.source}
              tone="slate"
            />
          </div>

          {/* Monthly Climate Chart + Soil Breakdown */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <SectionCard
              title={`Monthly Climate Profile (${climate?.source || 'NASA POWER'})`}
              subtitle="Actual retrieved monthly temperature (°C) and precipitation (mm)."
              className="lg:col-span-8"
            >
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={climate?.monthly || []} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="month" tick={{ fontSize: 10 }} />
                    <YAxis yAxisId="rain" tick={{ fontSize: 11 }} />
                    <YAxis yAxisId="temp" orientation="right" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ borderRadius: 12, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar isAnimationActive={false} yAxisId="rain" dataKey="rainfall_mm" name="Rainfall (mm)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                    <Line isAnimationActive={false} yAxisId="temp" type="monotone" dataKey="temp_c" name="Mean Temp (°C)" stroke="#ea580c" strokeWidth={2.3} dot={{ r: 3 }} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>

            <SectionCard title="Verified Data Sources" className="lg:col-span-4 space-y-3">
              {(result.data_sources || []).map((ds) => (
                <div key={ds.name} className="p-3 rounded-xl border border-slate-200 bg-slate-50/60 flex items-center justify-between gap-2 text-xs">
                  <div>
                    <p className="font-semibold text-slate-800">{ds.name}</p>
                    <a href={ds.url} target="_blank" rel="noreferrer" className="text-[11px] text-emerald-700 hover:underline">{ds.url}</a>
                  </div>
                  <StatusBadge status={ds.status} />
                </div>
              ))}
              <p className="text-[11px] text-slate-500 leading-relaxed pt-2">{result.disclaimer}</p>
            </SectionCard>
          </div>

          {/* Ranked Crop Suitability Cards */}
          <SectionCard
            title="Ranked Crop Suitability Estimates"
            subtitle={result.method}
          >
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {result.recommendations.map((rec) => (
                <div key={rec.crop} className="p-4 rounded-xl border border-slate-200 bg-white hover:border-emerald-300 transition-colors space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">{rec.crop}</h3>
                      <p className="text-[11px] text-slate-500 font-mono">
                        Model class: {rec.model_category} • Water: {rec.water_requirement} • Seasons: {rec.typical_seasons.join(', ')}
                      </p>
                    </div>
                    <div className="text-right shrink-0">
                      <span className="font-mono text-lg font-bold text-emerald-700">
                        {rec.suitability_score != null ? `${rec.suitability_score}%` : '—'}
                      </span>
                      <div className="mt-0.5"><StatusBadge status={rec.rating === 'Highly Suitable' ? 'ok' : rec.rating === 'Moderately Suitable' ? 'active' : 'warning'} /></div>
                    </div>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-slate-100 overflow-hidden">
                    <div className="h-full bg-emerald-500" style={{ width: `${Math.min(100, rec.suitability_score || 0)}%` }} />
                  </div>
                  <ul className="text-xs text-slate-600 space-y-1 list-disc pl-4">
                    {rec.explanations.map((ex, idx) => <li key={idx}>{ex}</li>)}
                  </ul>
                  <p className="text-[11px] text-slate-500 italic">{rec.agronomic_note}</p>
                </div>
              ))}
            </div>
          </SectionCard>
        </div>
      )}
    </div>
  );
}
