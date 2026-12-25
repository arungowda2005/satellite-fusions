import React, { useEffect, useState } from 'react';
import { api, extractErrorMessage, modelDisplayName } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function ExperimentTrackerPage() {
  const [data, setData] = useState(null);
  const [filterArch, setFilterArch] = useState('all');
  const [error, setError] = useState(null);

  useEffect(() => {
    api.get('/experiments')
      .then((res) => setData(res.data))
      .catch((err) => setError(extractErrorMessage(err)));
  }, []);

  if (error) return <AlertBanner tone="error">{error}</AlertBanner>;
  if (!data) return <LoadingState message="Loading experiment history..." />;

  const combined = [
    ...(data.frozen_and_checkpoint_experiments || []),
    ...(data.training_runs || []).filter(
      (r) => !(data.frozen_and_checkpoint_experiments || []).some((f) => f.id.includes(r.id))
    ),
  ].filter((e) => filterArch === 'all' || e.arch === filterArch);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Experiment Tracker"
        subtitle="Unified registry combining frozen v1 checkpoint metadata and new versioned database-backed training runs."
        badge={data.mlflow_installed ? 'Local MLflow Active' : 'Local JSON + DB Registry'}
        actions={
          <select
            value={filterArch}
            onChange={(e) => setFilterArch(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium"
          >
            <option value="all">All Architectures</option>
            <option value="ma">MA-v1</option>
            <option value="ma_v2">MA-v2</option>
            <option value="concat">Concat</option>
            <option value="s2only">S2-Only</option>
            <option value="lr">Logistic Regression</option>
            <option value="lr_ind">LR + Indicators</option>
          </select>
        }
      />

      <SectionCard title={`Tracked Experiments (${combined.length})`}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 uppercase">
                <th className="py-2 pr-3">Experiment ID</th>
                <th className="py-2 pr-3">Arch</th>
                <th className="py-2 pr-3 text-right">d</th>
                <th className="py-2 pr-3 text-right">Seed</th>
                <th className="py-2 pr-3 text-right">Params</th>
                <th className="py-2 pr-3 text-right">Best Ep</th>
                <th className="py-2 pr-3 text-right">Val r0.0 F1</th>
                <th className="py-2 pr-3 text-right">Val r0.3 F1</th>
                <th className="py-2 pr-3">Weights</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {combined.map((e) => (
                <tr key={e.id} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-3">
                    <p className="font-sans font-medium text-slate-900">{modelDisplayName(e.id)}</p>
                    <p className="text-[10px] text-slate-400">{e.id}</p>
                    {e.provenance_note && <p className="font-sans text-[10px] text-amber-700 mt-0.5">{e.provenance_note}</p>}
                  </td>
                  <td className="py-2.5 pr-3">{e.arch}</td>
                  <td className="py-2.5 pr-3 text-right">{e.d ?? '—'}</td>
                  <td className="py-2.5 pr-3 text-right">{e.seed}</td>
                  <td className="py-2.5 pr-3 text-right">{e.params ? e.params.toLocaleString() : '—'}</td>
                  <td className="py-2.5 pr-3 text-right">{e.best_epoch ?? '—'}</td>
                  <td className="py-2.5 pr-3 text-right">{e.val?.['random_0.0']?.macro_f1 != null ? e.val['random_0.0'].macro_f1.toFixed(4) : '—'}</td>
                  <td className="py-2.5 pr-3 text-right font-semibold text-emerald-800">
                    {e.val?.['random_0.3']?.macro_f1 != null ? e.val['random_0.3'].macro_f1.toFixed(4) : '—'}
                  </td>
                  <td className="py-2.5 pr-3">
                    <StatusBadge status={e.has_weights ? 'ready' : 'missing'} />
                  </td>
                  <td className="py-2.5">
                    <StatusBadge status={e.is_frozen ? 'frozen' : (e.status || 'completed')} />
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
