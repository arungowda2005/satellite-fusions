import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Sparkles, Upload } from 'lucide-react';
import { api, CLASS_COLORS, extractErrorMessage, modelDisplayName } from '../api/client';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function CropClassificationPage({ health }) {
  const [valInfo, setValInfo] = useState(null);
  const [checkpoints, setCheckpoints] = useState([]);
  const [selectedModels, setSelectedModels] = useState(['s2only_seed42', 'concat_seed42', 'concat_d76_seed42', 'ma_seed42']);
  const [mode, setMode] = useState('upload');
  const [valIndex, setValIndex] = useState(0);
  const [file, setFile] = useState(null);
  const [scenario, setScenario] = useState('complete');
  const [normalizeInput, setNormalizeInput] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.get('/models/val-samples?limit=40').then((res) => {
      setValInfo(res.data);
      if (res.data.cache_available) setMode('val');
    }).catch(() => {});
    api.get('/models/checkpoints').then((res) => {
      setCheckpoints((res.data.checkpoints || []).filter((c) => c.has_weights));
    }).catch(() => {});
  }, []);

  const toggleModel = (id) => {
    setSelectedModels((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const runPredict = async () => {
    setLoading(true);
    setError(null);
    try {
      if (mode === 'val') {
        const res = await api.post('/inference/predict', {
          val_sample_index: Number(valIndex),
          scenario,
          model_ids: selectedModels,
          source_type: 'val_sample',
        });
        setResult(res.data);
      } else {
        if (!file) {
          setError('Select a model-compatible .npz, .npy, .csv, or .json feature file of shape (12, 13).');
          setLoading(false);
          return;
        }
        const fd = new FormData();
        fd.append('file', file);
        fd.append('scenario', scenario);
        fd.append('model_ids_json', JSON.stringify(selectedModels));
        fd.append('normalize_input', String(normalizeInput));
        const res = await api.post('/inference/predict-file', fd, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        setResult(res.data);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const firstPred = result?.predictions?.find((p) => p.arch.startsWith('ma')) || result?.predictions?.[0];
  const probData = firstPred
    ? Object.entries(firstPred.probabilities).map(([k, v]) => ({ name: k, prob: Number((v * 100).toFixed(2)) }))
        .sort((a, b) => b.prob - a.prob)
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Crop Classification Inference Studio"
        subtitle="Runs real PyTorch forward passes across all selected trained checkpoints with proper train-only normalization and explicit availability masking before forwarding."
        badge="Real Checkpoint Inference"
      />

      {error && <AlertBanner tone="error">{error}</AlertBanner>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard title="Input & Mask Configuration" className="lg:col-span-5 space-y-4">
          <div className="flex rounded-lg border border-slate-200 overflow-hidden text-xs font-medium">
            <button
              onClick={() => setMode('val')}
              className={`flex-1 py-2 ${mode === 'val' ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}
            >
              Validation Sample
            </button>
            <button
              onClick={() => setMode('upload')}
              className={`flex-1 py-2 ${mode === 'upload' ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}
            >
              Upload Feature File
            </button>
          </div>

          {mode === 'val' ? (
            valInfo?.cache_available ? (
              <div className="text-xs space-y-1.5">
                <label className="block font-medium text-slate-600">Select Validation Sample (Demonstration)</label>
                <select
                  value={valIndex}
                  onChange={(e) => setValIndex(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono"
                >
                  {(valInfo.samples || []).map((s) => (
                    <option key={s.val_index} value={s.val_index}>
                      #{s.val_index} — {s.true_class} ({s.fname})
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <AlertBanner tone="warning" title="Processed cache missing locally">
                Switch to <strong>Upload Feature File</strong> or download CropHarvest in Dataset Management to inspect validation samples.
              </AlertBanner>
            )
          ) : (
            <div className="space-y-3 text-xs">
              <label className="block border-2 border-dashed border-slate-300 rounded-xl p-5 text-center cursor-pointer hover:bg-slate-50">
                <Upload className="h-5 w-5 mx-auto text-slate-400 mb-1.5" />
                <span className="font-medium text-slate-700">
                  {file ? file.name : 'Upload .npz, .npy, .csv, or .json (12 × 13)'}
                </span>
                <p className="text-[11px] text-slate-400 mt-1">12 timesteps × [VV, VH, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12]</p>
                <input
                  type="file"
                  accept=".npz,.npy,.csv,.json,.h5,.hdf5"
                  className="hidden"
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                />
              </label>
              <a
                href="/api/inference/template.csv"
                download="satellite_fusion_12x13_template.csv"
                className="block text-center text-[11px] font-medium text-emerald-700 hover:underline"
              >
                Download (12 × 13) CSV Header Template
              </a>
              <label className="inline-flex items-center gap-2 text-slate-600">
                <input type="checkbox" checked={normalizeInput} onChange={(e) => setNormalizeInput(e.target.checked)} />
                Normalize using training cache mean/std (when available)
              </label>
            </div>
          )}

          <div className="text-xs space-y-1.5">
            <label className="block font-medium text-slate-600">Missingness Scenario Applied Before Inference</label>
            <select
              value={scenario}
              onChange={(e) => setScenario(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value="complete">Complete Observations (100% S1 & S2)</option>
              <option value="random_0.3">Random Missing 30%</option>
              <option value="random_0.5">Random Missing 50%</option>
              <option value="random_0.7">Random Missing 70%</option>
              <option value="block_0.5">Consecutive S2 Block (6 steps)</option>
              <option value="no_s1_0.0">No Sentinel-1 (S2 Only)</option>
              <option value="no_s2_0.0">No Sentinel-2 (S1 Only)</option>
              <option value="dual_burst_3">Dual-Sensor Burst (3 steps)</option>
            </select>
          </div>

          <div className="text-xs space-y-1.5">
            <label className="block font-medium text-slate-600">Models to Compare</label>
            <div className="space-y-1.5">
              {checkpoints.map((c) => (
                <label key={c.id} className="flex items-center justify-between p-2 rounded-lg border border-slate-200 cursor-pointer hover:bg-slate-50">
                  <span className="inline-flex items-center gap-2">
                    <input type="checkbox" checked={selectedModels.includes(c.id)} onChange={() => toggleModel(c.id)} />
                    <span className="font-medium text-slate-800">{modelDisplayName(c.id)}</span>
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">d={c.d}</span>
                </label>
              ))}
            </div>
          </div>

          <button
            onClick={runPredict}
            disabled={loading || selectedModels.length === 0}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-700 px-4 py-2.5 text-sm font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" /> {loading ? 'Running Inference...' : 'Classify Observations'}
          </button>
        </SectionCard>

        {/* Results */}
        <div className="lg:col-span-7 space-y-5">
          {!result ? (
            <SectionCard className="h-full flex items-center justify-center py-20 text-center">
              <div className="max-w-sm">
                <Sparkles className="h-8 w-8 mx-auto text-slate-300 mb-2" />
                <p className="text-sm font-semibold text-slate-700">No inference executed yet</p>
                <p className="text-xs text-slate-500 mt-1">
                  Select a validation sample (or upload a compatible 12×13 feature file) and click <strong>Classify Observations</strong> to run real PyTorch predictions across all chosen checkpoints.
                </p>
              </div>
            </SectionCard>
          ) : (
            <>
              {(result.mask_stats.overall_observed_pct < 30) && (
                <AlertBanner tone="warning" title="Insufficient Observation Warning">
                  Only <strong>{result.mask_stats.overall_observed_pct}%</strong> of sensor-timesteps are available (S1: {result.mask_stats.s1_observed_pct}%, S2: {result.mask_stats.s2_observed_pct}%). Predictions may have elevated uncertainty.
                </AlertBanner>
              )}
              <SectionCard
                title="Cross-Model Prediction Comparison"
                subtitle={`Source: ${result.source_type} • Scenario: ${result.scenario} • S1: ${result.mask_stats.s1_observed_pct}% • S2: ${result.mask_stats.s2_observed_pct}%`}
                actions={result.true_class ? <StatusBadge status={`True: ${result.true_class}`} /> : <StatusBadge status="Unlabeled Input" />}
              >
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500 uppercase">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 pr-3">Predicted Class</th>
                        <th className="py-2 pr-3 text-right">Confidence</th>
                        <th className="py-2 pr-3 text-right">Entropy Uncert.</th>
                        <th className="py-2">Top-3 Probabilities</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {result.predictions.map((p) => (
                        <tr key={p.model_id}>
                          <td className="py-2.5 pr-3 font-medium text-slate-900">{modelDisplayName(p.model_id)}</td>
                          <td className="py-2.5 pr-3 font-mono font-semibold text-emerald-800">{p.predicted_class}</td>
                          <td className="py-2.5 pr-3 text-right font-mono">{(p.confidence * 100).toFixed(2)}%</td>
                          <td className="py-2.5 pr-3 text-right font-mono text-slate-600">{p.uncertainty_entropy.toFixed(3)}</td>
                          <td className="py-2.5 text-[11px] font-mono text-slate-500">
                            {p.top_3.map((t) => `${t.class_name}:${(t.probability * 100).toFixed(1)}%`).join(' • ')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </SectionCard>

              {firstPred && (
                <SectionCard
                  title={`Class Probability Distribution — ${modelDisplayName(firstPred.model_id)}`}
                  subtitle="Computed via softmax over real model logits."
                >
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={probData} layout="vertical" margin={{ top: 4, right: 20, left: 28, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                        <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                        <YAxis type="category" dataKey="name" width={115} tick={{ fontSize: 11 }} />
                        <Tooltip formatter={(v) => [`${v}%`, 'Probability']} contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                        <Bar dataKey="prob" radius={[0, 4, 4, 0]}>
                          {probData.map((entry) => (
                            <Cell key={entry.name} fill={CLASS_COLORS[entry.name] || '#059669'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
