import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CircleMarker, MapContainer, Popup, Rectangle, TileLayer } from 'react-leaflet';
import { Globe2, Grid3X3, MapPin, Satellite } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  PageHeader,
  SectionCard,
  StatCard,
} from '../components/UiPrimitives';

const SPLIT_COLORS = {
  train: '#059669',
  val: '#2563eb',
  test: '#e11d48',
};

export default function GeographicDistributionPage() {
  const [quality, setQuality] = useState(null);
  const [regions, setRegions] = useState([]);
  const [acquisitions, setAcquisitions] = useState([]);
  const [activeLayer, setActiveLayer] = useState('dataset_countries'); // dataset_countries | spatial_splits | user_fields | footprints
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      api.get('/datasets/quality', { params: { split_file: 'optimized_spatial_seed42_cell1.csv' } }),
      api.get('/satellite/regions'),
      api.get('/satellite/acquisitions?limit=40'),
    ])
      .then(([qRes, rRes, aRes]) => {
        setQuality(qRes.data);
        setRegions(rRes.data.regions || []);
        setAcquisitions(aRes.data.acquisitions || []);
      })
      .catch((err) => setError(extractErrorMessage(err)));
  }, []);

  if (error) return <AlertBanner tone="error">{error}</AlertBanner>;
  if (!quality) return <LoadingState message="Loading verified EPSG:4326 spatial metadata..." />;

  const tabs = [
    { id: 'dataset_countries', label: 'Dataset Country Distribution', icon: Globe2 },
    { id: 'spatial_splits', label: 'Spatial Train/Val/Test Grid', icon: Grid3X3 },
    { id: 'user_fields', label: `Saved User Fields (${regions.length})`, icon: MapPin },
    { id: 'footprints', label: `STAC Footprints (${acquisitions.length})`, icon: Satellite },
  ];

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Geographic Distribution & Spatial Analytics"
        subtitle={`CRS: ${quality.crs} • ${quality.coordinate_source} Each geographic layer is separated so unrelated datasets are never mixed on one misleading map.`}
        badge="Exact Split Coordinates"
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard label="Regions / Countries" value={quality.n_countries} hint={`${quality.n_datasets} CropHarvest subsets`} icon={Globe2} tone="emerald" />
        <StatCard label="1° Spatial Grid Cells" value={quality.n_cells} hint={`Shared across splits: ${quality.shared_cells}`} icon={Grid3X3} tone="blue" />
        <StatCard label="Saved Field Regions" value={regions.length} hint="User-saved monitoring polygons" icon={MapPin} tone="amber" />
        <StatCard label="Stored STAC Scenes" value={acquisitions.length} hint="Metadata records persisted in DB" icon={Satellite} tone="slate" />
      </div>

      {/* Layer Selector */}
      <div className="flex flex-wrap gap-2">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActiveLayer(id)}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold border transition-colors ${
              activeLayer === id
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
            }`}
          >
            <Icon className="h-3.5 w-3.5" /> {label}
          </button>
        ))}
      </div>

      {activeLayer === 'dataset_countries' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <SectionCard title="Sample Counts by Country / Region" subtitle="Multi-country `croplands` cells are categorized by their exact cell coordinates." className="lg:col-span-6">
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={(quality.country_distribution || []).slice(0, 12)} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="country" width={150} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                  <Legend verticalAlign="top" height={26} />
                  <Bar isAnimationActive={false} dataKey="train" stackId="a" fill="#059669" />
                  <Bar isAnimationActive={false} dataKey="val" stackId="a" fill="#2563eb" />
                  <Bar isAnimationActive={false} dataKey="test" stackId="a" fill="#e11d48" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </SectionCard>
          <SectionCard title="Country / Region Breakdown Table" className="lg:col-span-6">
            <div className="overflow-y-auto max-h-80">
              <table className="w-full text-xs text-left">
                <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500 uppercase">
                  <tr>
                    <th className="py-2 pr-2">Country / Region</th>
                    <th className="py-2 pr-2 text-right">Total</th>
                    <th className="py-2 pr-2 text-right">Share %</th>
                    <th className="py-2 text-right">Test %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {(quality.country_distribution || []).map((c) => (
                    <tr key={c.country} className={c.test_share_pct > 25 ? 'bg-amber-50/70' : ''}>
                      <td className="py-1.5 pr-2 font-sans font-medium text-slate-800">{c.country}</td>
                      <td className="py-1.5 pr-2 text-right font-semibold">{c.total.toLocaleString()}</td>
                      <td className="py-1.5 pr-2 text-right text-slate-600">{c.share_pct}%</td>
                      <td className="py-1.5 text-right text-slate-900">{c.test_share_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </div>
      )}

      {activeLayer === 'spatial_splits' && (
        <SectionCard title="1° × 1° Spatial Grid Cell Split (EPSG:4326)" subtitle="Green: Train • Blue: Validation • Red: Test — Zero shared cells verified.">
          <div className="h-[480px] rounded-xl overflow-hidden border border-slate-200">
            <MapContainer center={[16, 10]} zoom={2} scrollWheelZoom className="h-full w-full">
              <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
              {(quality.spatial_cells || []).map((cell) => (
                <Rectangle
                  key={cell.cell}
                  bounds={cell.bounds}
                  pathOptions={{
                    color: SPLIT_COLORS[cell.split] || '#475569',
                    fillColor: SPLIT_COLORS[cell.split] || '#475569',
                    fillOpacity: 0.55,
                    weight: 1.5,
                  }}
                >
                  <Popup>
                    <div className="text-xs space-y-0.5">
                      <p className="font-semibold">{cell.country_region}</p>
                      <p>Cell: <strong className="font-mono">{cell.cell}</strong> ({cell.split.toUpperCase()})</p>
                      <p>Samples: <strong>{cell.count.toLocaleString()}</strong></p>
                      <p>Dataset: {cell.top_dataset}</p>
                    </div>
                  </Popup>
                </Rectangle>
              ))}
            </MapContainer>
          </div>
        </SectionCard>
      )}

      {activeLayer === 'user_fields' && (
        <SectionCard title="Saved User Agricultural Fields" subtitle="Locations explicitly saved via Satellite Explorer (never auto-stored without consent).">
          {regions.length === 0 ? (
            <p className="text-xs text-slate-500 py-8 text-center">No saved user field regions yet. Use “Search & Save Field Region” on Satellite Explorer.</p>
          ) : (
            <div className="h-[400px] rounded-xl overflow-hidden border border-slate-200">
              <MapContainer center={[regions[0].lat, regions[0].lon]} zoom={6} scrollWheelZoom className="h-full w-full">
                <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
                {regions.map((r) => (
                  <CircleMarker key={r.id} center={[r.lat, r.lon]} radius={8} pathOptions={{ color: '#059669', fillColor: '#10b981', fillOpacity: 0.8 }}>
                    <Popup>
                      <div className="text-xs">
                        <p className="font-semibold">{r.name}</p>
                        <p className="font-mono">{r.lat.toFixed(4)}, {r.lon.toFixed(4)}</p>
                        {r.area_ha && <p>Area: {r.area_ha} ha</p>}
                      </div>
                    </Popup>
                  </CircleMarker>
                ))}
              </MapContainer>
            </div>
          )}
        </SectionCard>
      )}

      {activeLayer === 'footprints' && (
        <SectionCard title="Retrieved Satellite Acquisition History" subtitle="Persisted STAC metadata from real catalog searches.">
          {acquisitions.length === 0 ? (
            <p className="text-xs text-slate-500 py-8 text-center">No acquisitions retrieved yet. Search a location in Satellite Explorer.</p>
          ) : (
            <div className="overflow-x-auto max-h-96 overflow-y-auto">
              <table className="w-full text-xs text-left">
                <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500 uppercase">
                  <tr>
                    <th className="py-2 pr-3">Sensor</th>
                    <th className="py-2 pr-3">Scene ID</th>
                    <th className="py-2 pr-3">Provider</th>
                    <th className="py-2 pr-3">Acquired</th>
                    <th className="py-2">Cloud %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {acquisitions.map((a) => (
                    <tr key={a.id}>
                      <td className="py-1.5 pr-3 font-semibold">{a.sensor}</td>
                      <td className="py-1.5 pr-3 max-w-[260px] truncate">{a.item_id}</td>
                      <td className="py-1.5 pr-3 text-slate-600">{a.provider}</td>
                      <td className="py-1.5 pr-3 text-slate-600">{a.acquired_at?.slice(0, 10)}</td>
                      <td className="py-1.5 text-slate-600">{a.cloud_cover_pct != null ? `${a.cloud_cover_pct}%` : 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </SectionCard>
      )}
    </div>
  );
}
