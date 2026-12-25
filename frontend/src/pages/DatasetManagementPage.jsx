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
import { MapContainer, Popup, Rectangle, TileLayer } from 'react-leaflet';
import { Download, Globe2, Grid3X3, Play, RefreshCw, ShieldCheck } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  PageHeader,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

const SPLIT_COLORS = {
  train: '#059669',
  val: '#2563eb',
  test: '#e11d48',
};

export default function DatasetManagementPage() {
  const [overview, setOverview] = useState(null);
  const [quality, setQuality] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [selectedSplit, setSelectedSplit] = useState('optimized_spatial_seed42_cell1.csv');
  const [mapTab, setMapTab] = useState('spatial_splits'); // spatial_splits | countries
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [error, setError] = useState(null);

  const loadAll = async (splitName = selectedSplit) => {
    try {
      const [ovRes, qRes, jRes] = await Promise.all([
        api.get('/datasets/overview'),
        api.get('/datasets/quality', { params: { split_file: splitName } }),
        api.get('/datasets/jobs'),
      ]);
      setOverview(ovRes.data);
      setQuality(qRes.data);
      setJobs(jRes.data.jobs || []);
      setError(null);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    loadAll(selectedSplit);
  }, [selectedSplit]);

  useEffect(() => {
    const active = jobs.some((j) => ['queued', 'running', 'verifying'].includes(j.status));
    if (!active) return;
    const t = setInterval(() => loadAll(selectedSplit), 3500);
    return () => clearInterval(t);
  }, [jobs, selectedSplit]);

  const startDownload = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const res = await api.post('/datasets/download', {
        files: ['labels.geojson', 'features.tar.gz'],
        extract: true,
        force: false,
      });
      setMessage(`Started download job ${res.data.job_id}. Monitoring progress below.`);
      await loadAll(selectedSplit);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const startExtract = async () => {
    setBusy(true);
    setMessage(null);
    setError(null);
    try {
      const res = await api.post('/datasets/extract');
      setMessage(`Started safe extraction job ${res.data.job_id}. Monitoring progress below.`);
      await loadAll(selectedSplit);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const startPreprocess = async (forceVersioned = false) => {
    setBusy(true);
    setMessage(null);
    setError(null);
    const cacheExists = overview?.raw_status?.ready_for_training;
    const stamp = new Date()
      .toISOString()
      .replaceAll('-', '')
      .replaceAll(':', '')
      .replaceAll('T', '')
      .replaceAll('.', '')
      .replaceAll('Z', '')
      .slice(0, 14);
    const outputName = cacheExists || forceVersioned
      ? `cache_${stamp}_seed42.npz`
      : 'cache_seed42_cell1.npz';
    try {
      const res = await api.post('/datasets/preprocess', {
        split_file: selectedSplit,
        output_name: outputName,
        allow_nan_zero_fill: false,
        overwrite: false,
      });
      setMessage(`Started versioned cache job ${res.data.job_id} → data/processed/${outputName}`);
      await loadAll(selectedSplit);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  if (!overview || !quality) {
    return error
      ? <AlertBanner tone="error" title="Dataset error">{error}</AlertBanner>
      : <LoadingState message="Analyzing spatial split CSV and exact sample coordinates..." />;
  }

  const rawFiles = Object.entries(overview.raw_status?.raw_files || {});
  const leak = quality.leakage_distances || {};

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Dataset Management & Geographic Analytics"
        subtitle={`CRS: ${quality.crs || 'EPSG:4326'} • ${quality.coordinate_source || 'Exact sample coordinates from spatial split CSV'}`}
        badge={quality.leakage_free_cells ? '0 Shared Cells Verified' : 'Cell Overlap Detected'}
        actions={
          <div className="flex items-center gap-2">
            <select
              value={selectedSplit}
              onChange={(e) => setSelectedSplit(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-mono text-slate-800"
            >
              {(overview.available_splits || []).map((s) => (
                <option key={s.name} value={s.name}>
                  {s.name}{s.is_frozen ? ' (frozen)' : ''}
                </option>
              ))}
            </select>
            <button onClick={() => loadAll(selectedSplit)} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50">
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          </div>
        }
      />

      {error && <AlertBanner tone="error">{error}</AlertBanner>}
      {message && <AlertBanner tone="success">{message}</AlertBanner>}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard label="Total Samples" value={quality.total_samples.toLocaleString()} hint={`${quality.n_countries || quality.n_datasets} regions • ${quality.n_datasets} datasets`} />
        <StatCard
          label="Train / Val / Test"
          value={`${quality.split_pcts.train}/${quality.split_pcts.val}/${quality.split_pcts.test}%`}
          hint={`${quality.split_counts.train.toLocaleString()} / ${quality.split_counts.val.toLocaleString()} / ${quality.split_counts.test.toLocaleString()}`}
        />
        <StatCard
          label={`Spatial Grid (${quality.cell_deg || 1}°)`}
          value={`${quality.n_cells} cells`}
          hint={`Shared cells across splits: ${quality.shared_cells}`}
          icon={ShieldCheck}
          tone="emerald"
        />
        <StatCard
          label="Median Nearest-Train Dist."
          value={leak.spatial_median_km ? `${leak.spatial_median_km} km` : '—'}
          hint={leak.random_median_km ? `vs ${leak.random_median_km} km (random split)` : ''}
          tone="blue"
        />
      </div>

      {/* Separated Geographic Visualization Views */}
      <SectionCard
        title="Geographic Distribution & Spatial Split Verification"
        subtitle="Strict separation between spatial grid-cell splits (true 1°×1° EPSG:4326 rectangles) and country/region sample distribution."
        actions={
          <div className="flex rounded-lg border border-slate-200 overflow-hidden text-xs font-medium">
            <button
              onClick={() => setMapTab('spatial_splits')}
              className={`px-3 py-1.5 inline-flex items-center gap-1.5 ${mapTab === 'spatial_splits' ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}
            >
              <Grid3X3 className="h-3.5 w-3.5" /> Spatial Split Grid
            </button>
            <button
              onClick={() => setMapTab('countries')}
              className={`px-3 py-1.5 inline-flex items-center gap-1.5 ${mapTab === 'countries' ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}
            >
              <Globe2 className="h-3.5 w-3.5" /> Country Distribution
            </button>
          </div>
        }
      >
        {mapTab === 'spatial_splits' ? (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-4 text-xs text-slate-600">
              <span className="inline-flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm bg-emerald-600/70 border border-emerald-700" /> Train ({quality.split_counts.train.toLocaleString()})</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm bg-blue-600/70 border border-blue-700" /> Validation ({quality.split_counts.val.toLocaleString()})</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm bg-rose-600/70 border border-rose-700" /> Test ({quality.split_counts.test.toLocaleString()})</span>
              <span className="text-slate-400">• Note: multi-country `croplands` cells are plotted at their exact cell coordinates, never averaged globally.</span>
            </div>
            <div className="h-[420px] rounded-xl overflow-hidden border border-slate-200">
              <MapContainer center={[16, 10]} zoom={2} scrollWheelZoom className="h-full w-full">
                <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
                {(quality.spatial_cells || []).map((cell) => (
                  <Rectangle
                    key={cell.cell}
                    bounds={cell.bounds}
                    pathOptions={{
                      color: SPLIT_COLORS[cell.split] || '#475569',
                      fillColor: SPLIT_COLORS[cell.split] || '#475569',
                      fillOpacity: 0.52,
                      weight: 1.5,
                    }}
                  >
                    <Popup>
                      <div className="text-xs space-y-0.5">
                        <p className="font-semibold text-slate-900">{cell.country_region}</p>
                        <p>Grid Cell: <strong className="font-mono">{cell.cell}</strong> ({cell.split.toUpperCase()})</p>
                        <p>Samples: <strong>{cell.count.toLocaleString()}</strong></p>
                        <p>Source dataset: <span className="font-mono">{cell.top_dataset}</span></p>
                        <p>Dominant class: {cell.top_class}</p>
                        <p className="font-mono text-[10px] text-slate-500">Mean center: {cell.lat}, {cell.lon}</p>
                      </div>
                    </Popup>
                  </Rectangle>
                ))}
              </MapContainer>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-6 h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={(quality.country_distribution || []).slice(0, 12)} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="country" width={145} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                  <Legend verticalAlign="top" height={26} />
                  <Bar isAnimationActive={false} dataKey="train" stackId="a" fill="#059669" />
                  <Bar isAnimationActive={false} dataKey="val" stackId="a" fill="#2563eb" />
                  <Bar isAnimationActive={false} dataKey="test" stackId="a" fill="#e11d48" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="lg:col-span-6 overflow-y-auto max-h-80">
              <table className="w-full text-xs text-left">
                <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500 uppercase">
                  <tr>
                    <th className="py-2 pr-2">Country / Region</th>
                    <th className="py-2 pr-2 text-right">Train</th>
                    <th className="py-2 pr-2 text-right">Val</th>
                    <th className="py-2 pr-2 text-right">Test</th>
                    <th className="py-2 text-right">Test %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {(quality.country_distribution || []).map((c) => (
                    <tr key={c.country} className={c.test_share_pct > 25 ? 'bg-amber-50/70' : ''}>
                      <td className="py-1.5 pr-2 font-sans font-medium text-slate-800">{c.country}</td>
                      <td className="py-1.5 pr-2 text-right text-slate-600">{c.train.toLocaleString()}</td>
                      <td className="py-1.5 pr-2 text-right text-slate-600">{c.val.toLocaleString()}</td>
                      <td className="py-1.5 pr-2 text-right text-slate-900 font-semibold">{c.test.toLocaleString()}</td>
                      <td className="py-1.5 text-right">{c.test_share_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </SectionCard>

      {/* Pipeline Controls & Jobs */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard
          title="Acquisition & Preprocessing Pipeline"
          subtitle="Downloads real CropHarvest data directly from Zenodo record 7257688 with MD5/SHA-256 verification and safe tar extraction."
          className="lg:col-span-7"
          actions={
            <div className="flex flex-wrap gap-2">
              <button onClick={startDownload} disabled={busy} className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-800 disabled:opacity-60">
                <Download className="h-3.5 w-3.5" /> Download & Extract
              </button>
              <button
                onClick={startExtract}
                disabled={busy || !overview.raw_status.raw_files?.['features.tar.gz']?.exists}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-40"
              >
                Extract Archive
              </button>
              <button
                onClick={() => startPreprocess(false)}
                disabled={busy || !overview.build_cache_eligibility?.eligible}
                title={overview.build_cache_eligibility?.blocking_message || 'Build verified NPZ cache'}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" /> Build Cache NPZ
              </button>
            </div>
          }
        >
          {overview.build_cache_eligibility && !overview.build_cache_eligibility.eligible && (
            <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <strong>Build Cache Disabled:</strong> {overview.build_cache_eligibility.blocking_message}
            </div>
          )}
          {overview.raw_status.ready_for_training && (
            <div className="mb-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-900">
              <strong>Verified Cache Ready:</strong>{' '}
              <span className="font-mono">{overview.raw_status.processed_caches.join(', ')}</span>
              {overview.cache_quality?.n_samples ? ` — ${overview.cache_quality.n_samples.toLocaleString()} samples (${overview.cache_quality.shape?.join('×')})` : ''}. Clicking <strong>Build Cache NPZ</strong> creates a new versioned copy without overwriting the frozen cache.
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase">
                  <th className="py-2 pr-3">Artifact</th>
                  <th className="py-2 pr-3">Size / Count</th>
                  <th className="py-2 pr-3">Expected MD5</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {rawFiles.map(([name, info]) => (
                  <tr key={name}>
                    <td className="py-2.5 pr-3 font-mono font-medium text-slate-800">{name}</td>
                    <td className="py-2.5 pr-3 text-slate-600">{info.approx_size_mb} MB</td>
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-500">{info.expected_md5}</td>
                    <td className="py-2.5"><StatusBadge status={info.exists ? 'verified' : 'missing'} /></td>
                  </tr>
                ))}
                <tr>
                  <td className="py-2.5 pr-3 font-mono font-medium text-slate-800">features/arrays/*.h5</td>
                  <td className="py-2.5 pr-3 text-slate-600">{overview.raw_status.h5_file_count.toLocaleString()} files</td>
                  <td className="py-2.5 pr-3 text-slate-400">Extracted from tar.gz</td>
                  <td className="py-2.5"><StatusBadge status={overview.raw_status.h5_file_count > 0 ? 'ready' : 'missing'} /></td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-3 font-mono font-medium text-slate-800">data/processed/*.npz</td>
                  <td className="py-2.5 pr-3 text-slate-600">{overview.raw_status.processed_caches.length} cache(s)</td>
                  <td className="py-2.5 pr-3 text-slate-400">Train-only mean/std</td>
                  <td className="py-2.5"><StatusBadge status={overview.raw_status.ready_for_training ? 'ready' : 'missing'} /></td>
                </tr>
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard title="Background Data Jobs" className="lg:col-span-5">
          {jobs.length === 0 ? (
            <p className="text-xs text-slate-500 py-8 text-center">No download or preprocessing jobs executed yet.</p>
          ) : (
            <div className="space-y-3 max-h-60 overflow-y-auto pr-1">
              {jobs.map((j) => (
                <div key={j.id} className="p-3 rounded-lg border border-slate-200 bg-slate-50/70 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono font-medium text-slate-800">{j.id}</span>
                    <StatusBadge status={j.status} />
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-slate-200 overflow-hidden">
                    <div className="h-full bg-emerald-600 transition-all" style={{ width: `${Math.min(100, j.progress_pct || 0)}%` }} />
                  </div>
                  <p className="text-[11px] text-slate-600 break-words">{j.error || j.message}</p>
                  <p className="text-[10px] font-mono text-slate-400">
                    {j.job_type} • {j.progress_pct}% {j.created_at ? `• ${new Date(j.created_at).toLocaleTimeString()}` : ''}
                  </p>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>

      {/* Class Distribution */}
      <SectionCard title="Class Split Distribution" subtitle="Train / Val / Test sample counts per crop category.">
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={quality.class_distribution} margin={{ top: 8, right: 12, left: -12, bottom: 40 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="class_name" angle={-28} textAnchor="end" interval={0} tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
              <Legend verticalAlign="top" height={28} />
              <Bar isAnimationActive={false} dataKey="train" stackId="a" fill="#059669" />
              <Bar isAnimationActive={false} dataKey="val" stackId="a" fill="#2563eb" />
              <Bar isAnimationActive={false} dataKey="test" stackId="a" fill="#e11d48" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>
    </div>
  );
}
