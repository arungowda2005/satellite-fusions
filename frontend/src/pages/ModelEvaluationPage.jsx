import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play } from 'lucide-react';
import { api, MODEL_COLORS, extractErrorMessage, modelDisplayName } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '../components/UiPrimitives';

function ConfidenceIntervalBar({ low, high, point, min = -0.04, max = 0.025 }) {
  const pct = (v) => `${Math.max(0, Math.min(100, ((v - min) / (max - min)) * 100))}%`;
  const excl = low > 0 || high < 0;
  return (
    <div className="relative h-5 w-36 bg-slate-100 rounded-full overflow-hidden border border-slate-200/70">
      {/* Zero line */}
      <div className="absolute top-0 bottom-0 w-[1.5px] bg-slate-500/70" style={{ left: pct(0) }} />
      {/* Interval */}
      <div
        className={`absolute top-1.5 h-2 rounded-full ${excl ? 'bg-rose-500' : 'bg-slate-400'}`}
        style={{
          left: pct(low),
          width: `calc(${pct(high)} - ${pct(low)})`,
        }}
      />
      {/* Point estimate */}
      <div
        className={`absolute top-1 h-3 w-1.5 -ml-[3px] rounded-sm ${excl ? 'bg-rose-800' : 'bg-slate-800'}`}
        style={{ left: pct(point) }}
      />
    </div>
  );
}

export default function ModelEvaluationPage({ health }) {
  const [data, setData] = useState(null);
  const [metric, setMetric] = useState('macro_f1');
  const [running, setRunning] = useState(false);
  const [msg, setMsg] = useState(null);
  const [error, setError] = useState(null);

  const load = () => {
    api.get('/evaluation/summary')
      .then((res) => setData(res.data))
      .catch((err) => setError(extractErrorMessage(err)));
  };

  useEffect(() => {
    load();
  }, []);

  const triggerValEval = async () => {
    setRunning(true);
    setMsg(null);
    setError(null);
    try {
      const res = await api.post('/evaluation/run', { split: 'val', allow_test: false, mask_seed: 1234, n_boot: 500 });
      setMsg(`Completed live validation evaluation ${res.data.eval_id} across ${res.data.scenarios.length} scenarios.`);
      load();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setRunning(false);
    }
  };

  if (!data) {
    return error
      ? <AlertBanner tone="error">{error}</AlertBanner>
      : <LoadingState message="Loading saved model evaluations..." />;
  }

  const conditions = data.conditions || [];
  const barData = conditions.map((c) => {
    const row = { condition: c };
    (data.validation_models || []).forEach((m) => {
      if (m[c]?.[metric] !== undefined) row[m.id] = m[c][metric];
    });
    return row;
  });

  const phaseB = data.frozen_test_reference?.rows || [];

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Model Evaluation & Benchmark Comparison"
        subtitle="Strict separation between live validation checkpoints (checkpoints/*.json) and locked Phase B historical test results (README.md, 5 paired seeds 42–46)."
        badge="Paired Bootstrap CIs"
        actions={
          <div className="flex items-center gap-2">
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value)}
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700"
            >
              <option value="macro_f1">Macro-F1</option>
              <option value="bal_acc">Balanced Accuracy</option>
              <option value="acc">Accuracy</option>
            </select>
            <button
              onClick={triggerValEval}
              disabled={running || !health?.cache_available}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-40"
              title={!health?.cache_available ? 'Requires processed NPZ cache' : 'Run 14-scenario validation evaluation'}
            >
              <Play className="h-3.5 w-3.5" /> {running ? 'Running...' : 'Run Val Suite'}
            </button>
          </div>
        }
      />

      {error && <AlertBanner tone="error">{error}</AlertBanner>}
      {msg && <AlertBanner tone="success">{msg}</AlertBanner>}

      <SectionCard
        title={`Validation Comparison — ${metric.replace('_', ' ').toUpperCase()}`}
        subtitle={data.validation_source}
      >
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={barData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="condition" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 0.7]} tick={{ fontSize: 11 }} />
              <Tooltip
                contentStyle={{ borderRadius: 12, borderColor: '#e2e8f0', fontSize: 12 }}
                formatter={(v, name) => [Number(v).toFixed(4), modelDisplayName(name)]}
              />
              <Legend formatter={(v) => modelDisplayName(v)} wrapperStyle={{ fontSize: 11 }} />
              {['ma_seed42', 'concat_seed42', 'concat_d76_seed42', 's2only_seed42'].map((id) => (
                <Bar key={id} dataKey={id} fill={MODEL_COLORS[id]} radius={[4, 4, 0, 0]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>

      <SectionCard
        title="Missingness Robustness Curves (Validation Macro-F1)"
        subtitle="Includes modality-dropout ablations and linear baselines."
      >
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.validation_robustness_curves} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="condition" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 0.55]} tick={{ fontSize: 11 }} />
              <Tooltip
                contentStyle={{ borderRadius: 12, borderColor: '#e2e8f0', fontSize: 12 }}
                formatter={(v, name) => [Number(v).toFixed(4), modelDisplayName(name)]}
              />
              <Legend formatter={(v) => modelDisplayName(v)} wrapperStyle={{ fontSize: 11 }} />
              {Object.keys(MODEL_COLORS).map((id) => (
                <Line
                  key={id}
                  type="monotone"
                  dataKey={id}
                  stroke={MODEL_COLORS[id]}
                  strokeWidth={id.endsWith('_nomoddrop_seed42') || id.startsWith('lr') ? 1.6 : 2.5}
                  strokeDasharray={id.startsWith('lr') ? '5 4' : id.includes('nomoddrop') ? '3 3' : undefined}
                  dot={{ r: 3 }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>

      {/* Locked Phase B Historical Test Reference with Visual CI Bars */}
      <SectionCard
        title="Locked Test Results — Phase B Historical Reference"
        subtitle={`${data.frozen_test_reference?.source}. Vertical line indicates Δ = 0; red bars exclude zero favoring Concat.`}
        actions={<StatusBadge status="frozen" />}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 uppercase">
                <th className="py-2.5 pr-3">Condition</th>
                <th className="py-2.5 pr-3 text-right">Concat Macro-F1</th>
                <th className="py-2.5 pr-3 text-right">MA Macro-F1</th>
                <th className="py-2.5 pr-3 text-right">Δ (MA − Concat)</th>
                <th className="py-2.5 pr-3">46-Cell Spatial CI</th>
                <th className="py-2.5">95% Interval</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {phaseB.map((r) => (
                <tr key={r.condition} className="hover:bg-slate-50/70">
                  <td className="py-2.5 pr-3 font-semibold text-slate-900">{r.condition}</td>
                  <td className="py-2.5 pr-3 text-right">{r.concat_mean.toFixed(4)} ± {r.concat_std.toFixed(4)}</td>
                  <td className="py-2.5 pr-3 text-right">{r.ma_mean.toFixed(4)} ± {r.ma_std.toFixed(4)}</td>
                  <td className="py-2.5 pr-3 text-right">
                    <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${r.diff >= 0 ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'}`}>
                      {r.diff >= 0 ? '+' : ''}{r.diff.toFixed(4)}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3">
                    <ConfidenceIntervalBar low={r.cell_ci[0]} high={r.cell_ci[1]} point={r.diff} />
                  </td>
                  <td className="py-2.5 text-slate-700">
                    [{r.cell_ci[0].toFixed(4)}, {r.cell_ci[1].toFixed(4)}]{' '}
                    {r.cell_excl_zero && <span className="text-[10px] font-sans font-semibold text-rose-700">(excl. 0)</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
