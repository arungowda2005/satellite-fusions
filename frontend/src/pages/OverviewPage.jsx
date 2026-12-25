import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowRight,
  Cpu,
  Database,
  Globe2,
  Grid3X3,
  Layers,
  Radio,
  ShieldCheck,
  Sparkles,
  Sun,
} from 'lucide-react';
import { api, CLASS_COLORS, MODEL_COLORS, extractErrorMessage, modelDisplayName } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function OverviewPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.get('/analytics/overview')
      .then((res) => setData(res.data))
      .catch((err) => setError(extractErrorMessage(err)));
  }, []);

  if (error) return <AlertBanner tone="error" title="Failed to load overview">{error}</AlertBanner>;
  if (!data) return <LoadingState message="Initializing Earth-Observation command dashboard..." />;

  const ds = data.dataset_summary || {};
  const ms = data.models_summary || {};
  const classData = (ds.class_distribution || []).map((c) => ({
    name: c.class_name.replace('_', ' '),
    raw: c.class_name,
    total: c.total,
  }));

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Sleek Orbital Research Hero Banner */}
      <div className="relative overflow-hidden rounded-2xl bg-[#0b1120] border border-slate-800 text-white p-6 sm:p-8 shadow-lg">
        {/* Subtle geometric orbital SVG grid */}
        <svg
          className="pointer-events-none absolute right-0 top-0 h-full w-2/3 opacity-[0.18]"
          viewBox="0 0 600 280"
          fill="none"
          aria-hidden="true"
        >
          <circle cx="490" cy="140" r="95" stroke="#10b981" strokeWidth="1" strokeDasharray="4 6" />
          <circle cx="490" cy="140" r="165" stroke="#38bdf8" strokeWidth="0.9" strokeDasharray="6 8" />
          <circle cx="490" cy="140" r="240" stroke="#64748b" strokeWidth="0.7" />
          <circle cx="405" cy="96" r="5" fill="#10b981" />
          <circle cx="350" cy="212" r="4" fill="#38bdf8" />
          <path d="M 180 260 Q 340 40 580 120" stroke="#10b981" strokeWidth="1.2" opacity="0.7" />
        </svg>
        <div className="pointer-events-none absolute -top-24 right-20 h-72 w-72 rounded-full bg-emerald-500/15 blur-3xl" />

        <div className="relative max-w-3xl space-y-4">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 border border-emerald-400/30 px-3 py-0.5 text-[11px] font-semibold text-emerald-300">
              <span className="relative h-1.5 w-1.5 rounded-full bg-emerald-400 text-emerald-400 live-dot-ring" />
              Research Freeze v1 Preserved
            </span>
            <span className="inline-flex items-center rounded-full bg-slate-800/90 border border-slate-700 px-3 py-0.5 text-[11px] font-mono text-slate-300">
              12 steps × 13 bands • S1 + S2
            </span>
          </div>

          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight leading-tight">
            Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series
          </h1>
          <p className="text-sm text-slate-300/90 leading-relaxed max-w-2xl">
            End-to-end Earth-observation deep learning platform fusing cloud-penetrating <strong className="text-emerald-300 font-medium">Sentinel-1 SAR</strong> with <strong className="text-sky-300 font-medium">Sentinel-2 Optical</strong> reflectance for 10-class crop classification under sensor outages and temporal gaps.
          </p>

          <div className="flex flex-wrap gap-2.5 pt-1">
            <Link
              to="/satellite"
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 transition-colors shadow-sm"
            >
              <Globe2 className="h-4 w-4" /> Explore Live Coordinates
            </Link>
            <Link
              to="/missingness"
              className="inline-flex items-center gap-2 rounded-xl bg-slate-800/90 border border-slate-700 px-4 py-2.5 text-sm font-medium text-slate-100 hover:bg-slate-700/80 transition-colors"
            >
              <Grid3X3 className="h-4 w-4" /> Missingness Lab
            </Link>
            <Link
              to="/classification"
              className="inline-flex items-center gap-2 rounded-xl bg-white/10 border border-white/15 px-4 py-2.5 text-sm font-medium text-white hover:bg-white/15 transition-colors"
            >
              <Sparkles className="h-4 w-4" /> Run Inference
            </Link>
          </div>
        </div>
      </div>

      {!data.cache_available && (
        <AlertBanner tone="warning" title="Processed CropHarvest feature cache not yet downloaded locally">
          Real spatial split metadata ({ds.total_samples?.toLocaleString()} samples, {ds.n_cells} cells) and all {ms.total_checkpoints} verified PyTorch checkpoints are loaded. Download and preprocess CropHarvest in{' '}
          <Link to="/datasets" className="underline font-semibold">Dataset Management</Link> to enable local training and validation-sample inspection.
        </AlertBanner>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          label="CropHarvest Samples"
          value={ds.total_samples?.toLocaleString() || '0'}
          hint={`${ds.n_datasets || 0} global datasets • ${ds.n_cells || 0} spatial cells`}
          icon={Database}
          tone="emerald"
        />
        <StatCard
          label="Spatial Integrity"
          value={`${ds.shared_cells ?? 0} overlap`}
          hint={`${ds.n_classes || 0} crop classes • 1° grid holdout`}
          icon={Layers}
          tone="blue"
        />
        <StatCard
          label="Verified Checkpoints"
          value={ms.total_checkpoints || 0}
          hint={`${ms.frozen_checkpoints || 0} frozen v1 • ${ms.total_records || 0} eval records`}
          icon={ShieldCheck}
          tone="emerald"
        />
        <StatCard
          label="Best Val Macro-F1"
          value={ms.best_val_model ? ms.best_val_model.best_val_macro_f1.toFixed(4) : '—'}
          hint={ms.best_val_model ? `${ms.best_val_model.id} (random_0.3)` : `Device: ${data.device}`}
          icon={Cpu}
          tone="amber"
        />
      </div>

      {/* Fusion Architecture Visual Pipeline Strip */}
      <SectionCard
        title="Multi-Sensor Missing-Aware Fusion Pipeline"
        subtitle="Explicit observation masks prevent missing values from masquerading as genuine zero-valued satellite readings."
      >
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-stretch text-xs">
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3.5 flex flex-col justify-between">
            <div className="flex items-center gap-2 font-semibold text-emerald-900">
              <Radio className="h-4 w-4 text-emerald-600" /> Sentinel-1 SAR
            </div>
            <p className="font-mono text-[11px] text-emerald-800/80 mt-2">VV, VH • 2 bands × 12 steps</p>
            <p className="text-[11px] text-slate-600 mt-1">All-weather radar penetrates cloud cover.</p>
          </div>

          <div className="rounded-xl border border-sky-200 bg-sky-50/60 p-3.5 flex flex-col justify-between">
            <div className="flex items-center gap-2 font-semibold text-sky-900">
              <Sun className="h-4 w-4 text-sky-600" /> Sentinel-2 Optical
            </div>
            <p className="font-mono text-[11px] text-sky-800/80 mt-2">B2–B12 • 11 bands × 12 steps</p>
            <p className="text-[11px] text-slate-600 mt-1">Rich spectral signature for vegetation health.</p>
          </div>

          <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-3.5 flex flex-col justify-between">
            <div className="flex items-center gap-2 font-semibold text-indigo-900">
              <Layers className="h-4 w-4 text-indigo-600" /> Cross-Attn Fusion
            </div>
            <p className="font-mono text-[11px] text-indigo-800/80 mt-2">Learned missing tokens + null key</p>
            <p className="text-[11px] text-slate-600 mt-1">NaN-free under complete sensor loss.</p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex flex-col justify-between">
            <div className="flex items-center gap-2 font-semibold text-slate-900">
              <Sparkles className="h-4 w-4 text-amber-600" /> 10-Class Head
            </div>
            <p className="font-mono text-[11px] text-slate-700 mt-2">Calibrated softmax + entropy</p>
            <p className="text-[11px] text-slate-600 mt-1">Crop class prediction + uncertainty score.</p>
          </div>
        </div>
      </SectionCard>

      {/* Main Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard
          title="Missingness Robustness (Validation Macro-F1)"
          subtitle="Live curves parsed directly from checkpoints/*.json."
          className="lg:col-span-7"
          actions={
            <Link to="/evaluation" className="whitespace-nowrap shrink-0 text-xs font-semibold text-emerald-700 hover:text-emerald-800 inline-flex items-center gap-1">
              Full Benchmark <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          }
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.robustness_preview || []} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <defs>
                  <linearGradient id="maGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#059669" stopOpacity={0.22} />
                    <stop offset="95%" stopColor="#059669" stopOpacity={0.01} />
                  </linearGradient>
                  <linearGradient id="ccGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#2563eb" stopOpacity={0.14} />
                    <stop offset="95%" stopColor="#2563eb" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="condition" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis domain={[0, 0.55]} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip
                  contentStyle={{ borderRadius: 12, borderColor: '#e2e8f0', boxShadow: '0 8px 24px rgba(15,23,42,0.08)', fontSize: 12 }}
                  formatter={(val, name) => [Number(val).toFixed(4), modelDisplayName(name)]}
                />
                <Area isAnimationActive={false} type="monotone" dataKey="ma_seed42" stroke="#059669" strokeWidth={2.4} fill="url(#maGrad)" dot={{ r: 3.5 }} />
                <Area isAnimationActive={false} type="monotone" dataKey="concat_seed42" stroke="#2563eb" strokeWidth={2.2} fill="url(#ccGrad)" dot={{ r: 3.5 }} />
                <Area isAnimationActive={false} type="monotone" dataKey="s2only_seed42" stroke="#d97706" strokeWidth={2} fill="none" strokeDasharray="4 3" dot={{ r: 3 }} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 flex flex-wrap gap-4 text-xs text-slate-600">
            {['ma_seed42', 'concat_seed42', 's2only_seed42'].map((k) => (
              <span key={k} className="inline-flex items-center gap-1.5 font-medium">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: MODEL_COLORS[k] }} />
                {modelDisplayName(k)}
              </span>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="10-Class Crop Distribution"
          subtitle="Verified counts from optimized_spatial_seed42_cell1.csv"
          className="lg:col-span-5"
          actions={
            <Link to="/datasets" className="whitespace-nowrap shrink-0 text-xs font-semibold text-emerald-700 hover:text-emerald-800 inline-flex items-center gap-1">
              Spatial Map <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          }
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classData} layout="vertical" margin={{ top: 4, right: 16, left: 24, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis type="category" dataKey="name" width={108} tick={{ fontSize: 11, fill: '#334155' }} />
                <Tooltip contentStyle={{ borderRadius: 12, borderColor: '#e2e8f0', fontSize: 12 }} />
                <Bar isAnimationActive={false} dataKey="total" radius={[0, 6, 6, 0]}>
                  {classData.map((entry) => (
                    <Cell key={entry.raw} fill={CLASS_COLORS[entry.raw] || '#059669'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      {/* Bottom Activity Feed */}
      <SectionCard
        title="Recent Platform Activity"
        subtitle="Live database log of preprocessing jobs and classification inferences."
      >
        {(!data.recent_activities || data.recent_activities.length === 0) ? (
          <p className="text-xs text-slate-500 py-5 text-center">
            No inferences or background jobs recorded yet. Run a prediction or dataset action to populate the live audit log.
          </p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {data.recent_activities.map((a, idx) => (
              <div key={idx} className="p-3 rounded-xl border border-slate-200/80 bg-slate-50/60 flex items-center justify-between gap-2 text-xs">
                <div className="min-w-0">
                  <p className="font-medium text-slate-800 truncate">{a.label}</p>
                  <p className="text-slate-400 text-[11px]">{a.timestamp ? new Date(a.timestamp).toLocaleString() : ''}</p>
                </div>
                <StatusBadge status={a.status} />
              </div>
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  );
}
