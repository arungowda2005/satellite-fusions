import React, { useEffect, useState } from 'react';
import { RotateCcw, Shuffle } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

const S1_BANDS = ['VV', 'VH'];
const S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12'];

export default function MissingnessLabPage() {
  const [scenarios, setScenarios] = useState([]);
  const [selected, setSelected] = useState('block_0.5');
  const [seed, setSeed] = useState(1234);
  const [mask, setMask] = useState(Array.from({ length: 12 }, () => [true, true]));
  const [stats, setStats] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.get('/missingness/scenarios')
      .then((res) => setScenarios(res.data.scenarios || []))
      .catch((err) => setError(extractErrorMessage(err)));
  }, []);

  const simulate = async (scenarioId = selected, nextSeed = seed, customMask = null) => {
    try {
      const payload = {
        scenario: scenarioId,
        seed: Number(nextSeed),
        n_samples: 1,
      };
      if (scenarioId === 'custom' && customMask) {
        payload.custom_mask = customMask;
      }
      const res = await api.post('/missingness/simulate', payload);
      setMask(res.data.sample_mask);
      setStats(res.data.stats);
      setError(null);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    if (selected !== 'custom') simulate(selected, seed);
  }, [selected, seed]);

  const toggleCell = (step, sensorIdx) => {
    const next = mask.map((row, i) =>
      i === step ? [sensorIdx === 0 ? !row[0] : row[0], sensorIdx === 1 ? !row[1] : row[1]] : row
    );
    setSelected('custom');
    setMask(next);
    simulate('custom', seed, next);
  };

  const setAllSensor = (sensorIdx, value) => {
    const next = mask.map((row) => [
      sensorIdx === 0 ? value : row[0],
      sensorIdx === 1 ? value : row[1],
    ]);
    setSelected('custom');
    setMask(next);
    simulate('custom', seed, next);
  };

  const activeMeta = scenarios.find((s) => s.id === selected);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Missingness Analysis Lab"
        subtitle="Interactively inspect and construct 12-timestep availability masks for Sentinel-1 SAR (VV, VH) and Sentinel-2 optical (B2–B12) observations. Distinguishes synthetic gaps from complete baselines."
        badge={activeMeta?.synthetic ? 'Synthetic Missingness Mask' : 'Baseline Availability'}
        actions={
          <div className="flex items-center gap-2">
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="w-24 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono"
              title="Mask seed"
            />
            <button
              onClick={() => setSeed((s) => s + 1)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Shuffle className="h-3.5 w-3.5" /> New Seed
            </button>
            <button
              onClick={() => setSelected('complete')}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset Full
            </button>
          </div>
        }
      />

      {error && <AlertBanner tone="error">{error}</AlertBanner>}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          label="Sentinel-1 Available"
          value={stats ? `${stats.s1_observed_pct}%` : '—'}
          hint={`Longest gap: ${stats?.s1_longest_gap ?? 0} step(s)`}
          tone="emerald"
        />
        <StatCard
          label="Sentinel-2 Available"
          value={stats ? `${stats.s2_observed_pct}%` : '—'}
          hint={`Longest gap: ${stats?.s2_longest_gap ?? 0} step(s)`}
          tone="blue"
        />
        <StatCard
          label="Overall Observed"
          value={stats ? `${stats.overall_observed_pct}%` : '—'}
          hint={`Missing: ${stats?.overall_missing_pct ?? 0}%`}
        />
        <StatCard
          label="Simultaneous Dual Gaps"
          value={stats ? `${stats.dual_missing_pct}%` : '—'}
          hint={`Both observed: ${stats?.dual_observed_pct ?? 0}%`}
          tone="amber"
        />
      </div>

      {/* Scenario Selector Grid */}
      <SectionCard title="Missingness Scenarios" subtitle="Select any preset experiment condition or click directly inside the timeline grid below for a custom mask.">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
          {scenarios.map((s) => {
            const active = selected === s.id;
            return (
              <button
                key={s.id}
                onClick={() => setSelected(s.id)}
                className={`text-left p-3 rounded-lg border transition-colors ${
                  active
                    ? 'border-emerald-600 bg-emerald-50/80 text-emerald-950'
                    : 'border-slate-200 bg-white hover:bg-slate-50 text-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold truncate">{s.label}</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-500 line-clamp-2">{s.description}</p>
              </button>
            );
          })}
        </div>
      </SectionCard>

      {/* Interactive 12-Step Dual Sensor Availability Matrix */}
      <SectionCard
        title="Interactive 12-Timestep Sensor Availability Matrix"
        subtitle="Click any timestep cell to toggle observation availability. Missing observations are masked to zero and replaced by learned missing tokens in MA-v1/MA-v2."
      >
        <div className="space-y-5 overflow-x-auto">
          {/* Sentinel-1 Row */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold text-slate-900">Sentinel-1 SAR</span>
                <span className="text-xs font-mono text-slate-500">({S1_BANDS.join(', ')})</span>
                <StatusBadge status={stats?.s1_observed_pct === 0 ? 'missing' : 'ok'} />
              </div>
              <div className="flex gap-1.5 text-xs">
                <button onClick={() => setAllSensor(0, true)} className="px-2 py-0.5 rounded border border-slate-200 hover:bg-slate-50">All On</button>
                <button onClick={() => setAllSensor(0, false)} className="px-2 py-0.5 rounded border border-slate-200 hover:bg-slate-50">Drop All S1</button>
              </div>
            </div>
            <div className="grid grid-cols-12 gap-2 min-w-[680px]">
              {mask.map((row, idx) => {
                const on = row[0];
                return (
                  <button
                    key={`s1-${idx}`}
                    onClick={() => toggleCell(idx, 0)}
                    className={`h-16 rounded-lg border text-xs font-mono flex flex-col items-center justify-center transition-all ${
                      on
                        ? 'bg-emerald-600 border-emerald-700 text-white shadow-sm hover:bg-emerald-700'
                        : 'bg-slate-100 border-dashed border-slate-300 text-slate-400 hover:bg-slate-200'
                    }`}
                  >
                    <span className="font-semibold">T{idx}</span>
                    <span className="text-[10px] mt-0.5">{on ? 'OBS' : 'MISS'}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Sentinel-2 Row */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold text-slate-900">Sentinel-2 Optical</span>
                <span className="text-xs font-mono text-slate-500">({S2_BANDS[0]}–{S2_BANDS[S2_BANDS.length - 1]})</span>
                <StatusBadge status={stats?.s2_observed_pct === 0 ? 'missing' : 'ok'} />
              </div>
              <div className="flex gap-1.5 text-xs">
                <button onClick={() => setAllSensor(1, true)} className="px-2 py-0.5 rounded border border-slate-200 hover:bg-slate-50">All On</button>
                <button onClick={() => setAllSensor(1, false)} className="px-2 py-0.5 rounded border border-slate-200 hover:bg-slate-50">Drop All S2</button>
              </div>
            </div>
            <div className="grid grid-cols-12 gap-2 min-w-[680px]">
              {mask.map((row, idx) => {
                const on = row[1];
                return (
                  <button
                    key={`s2-${idx}`}
                    onClick={() => toggleCell(idx, 1)}
                    className={`h-16 rounded-lg border text-xs font-mono flex flex-col items-center justify-center transition-all ${
                      on
                        ? 'bg-blue-600 border-blue-700 text-white shadow-sm hover:bg-blue-700'
                        : 'bg-slate-100 border-dashed border-slate-300 text-slate-400 hover:bg-slate-200'
                    }`}
                  >
                    <span className="font-semibold">T{idx}</span>
                    <span className="text-[10px] mt-0.5">{on ? 'OBS' : 'CLOUD'}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </SectionCard>
    </div>
  );
}
