import React, { useEffect, useRef, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play, Square } from 'lucide-react';
import { api, extractErrorMessage, wsUrl } from '../api/client';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function ModelTrainingPage({ health }) {
  const [archs, setArchs] = useState([]);
  const [checkpoints, setCheckpoints] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [activeJob, setActiveJob] = useState(null);
  const [wsState, setWsState] = useState('idle');
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState(null);
  const wsRef = useRef(null);
  const mountedRef = useRef(true);
  const activeWsJobRef = useRef(null);

  const [form, setForm] = useState({
    model: 'ma_v2',
    d: 64,
    seed: 42,
    epochs: 40,
    batch_size: 256,
    optimizer: 'adamw',
    lr: 0.001,
    weight_decay: 0.01,
    max_rate: 0.5,
    moddrop: 0.1,
    block_prob: 0.0,
    patience: 8,
    val_mask_seed: 1234,
    cache_name: 'cache_seed42_cell1.npz',
    resume_checkpoint: '',
    device: 'auto',
    use_class_weights: true,
    variant: '',
  });

  const closeSocketSafely = (socket) => {
    if (!socket) return;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
    if (socket.readyState === WebSocket.OPEN) {
      socket.close(1000, 'Switching or unmounting');
    } else if (socket.readyState === WebSocket.CONNECTING) {
      // Avoid browser warning: "WebSocket is closed before the connection is established."
      socket.onopen = () => {
        try { socket.close(1000, 'Closed after connect'); } catch { /* ignore */ }
      };
    }
  };

  const refreshCheckpoints = () => {
    api.get('/models/checkpoints')
      .then((res) => {
        if (!mountedRef.current) return;
        setCheckpoints((res.data.checkpoints || []).filter((c) => c.has_weights));
      })
      .catch(() => {});
  };

  const refreshJobs = (autoAttach = false) => {
    api.get('/training/jobs').then((res) => {
      if (!mountedRef.current) return;
      const list = res.data.jobs || [];
      setJobs(list);
      if (autoAttach) {
        const running = list.find((j) => j.status === 'running' || j.status === 'queued');
        if (running) {
          setActiveJob(running);
          connectWs(running.job_id);
        }
      }
    }).catch(() => {});
  };

  useEffect(() => {
    mountedRef.current = true;
    api.get('/models/architectures')
      .then((res) => { if (mountedRef.current) setArchs(res.data.architectures || []); })
      .catch(() => {});
    refreshCheckpoints();
    refreshJobs(true);
    return () => {
      mountedRef.current = false;
      activeWsJobRef.current = null;
      closeSocketSafely(wsRef.current);
      wsRef.current = null;
    };
  }, []);

  // Resilient HTTP polling fallback while a training job is active
  useEffect(() => {
    const jobId = activeJob?.job_id;
    const status = activeJob?.status;
    if (!jobId || (status !== 'running' && status !== 'queued')) return undefined;
    const timer = setInterval(() => {
      api.get(`/training/${jobId}`).then((res) => {
        if (!mountedRef.current) return;
        const fresh = res.data;
        setActiveJob(fresh);
        if (fresh.status !== 'running' && fresh.status !== 'queued') {
          setStopping(false);
          refreshJobs();
          refreshCheckpoints();
        }
      }).catch(() => {});
    }, 4000);
    return () => clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  const connectWs = (jobId) => {
    if (!mountedRef.current || !jobId) return;
    if (
      activeWsJobRef.current === jobId &&
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    closeSocketSafely(wsRef.current);
    activeWsJobRef.current = jobId;
    setWsState('connecting');
    const socket = new WebSocket(wsUrl(`/ws/training/${jobId}`));
    wsRef.current = socket;

    socket.onopen = () => {
      if (mountedRef.current && wsRef.current === socket) setWsState('connected');
    };
    socket.onclose = () => {
      if (mountedRef.current && wsRef.current === socket) {
        activeWsJobRef.current = null;
        setWsState('closed');
      }
    };
    socket.onerror = () => {
      if (mountedRef.current && wsRef.current === socket) setWsState('error');
    };
    socket.onmessage = (evt) => {
      if (!mountedRef.current) return;
      const msg = JSON.parse(evt.data);
      if (msg.event === 'snapshot' && msg.job) {
        setActiveJob(msg.job);
      } else if (msg.event === 'epoch') {
        setActiveJob((prev) => {
          const prevHist = prev?.history || [];
          const exists = prevHist.some((h) => h.epoch === msg.metrics?.epoch);
          return {
            ...(prev || { job_id: msg.experiment_id }),
            status: 'running',
            epoch: msg.epoch,
            total_epochs: msg.total_epochs,
            progress_pct: msg.progress_pct,
            best_val_macro_f1: msg.best_val_macro_f1,
            best_epoch: msg.best_epoch,
            device: msg.device,
            history: exists ? prevHist : [...prevHist, msg.metrics],
          };
        });
      } else if (msg.event === 'done') {
        setStopping(false);
        setActiveJob((prev) => ({
          ...(prev || {}),
          status: msg.status,
          checkpoint_path: msg.checkpoint_path,
          best_val_macro_f1: msg.best_val_macro_f1,
          duration_s: msg.duration_s,
          progress_pct: msg.status === 'completed' ? 100 : prev?.progress_pct,
        }));
        refreshJobs();
        refreshCheckpoints();
      } else if (msg.event === 'error') {
        setStopping(false);
        setError(msg.error || 'Training failed');
        refreshJobs();
      }
    };
  };

  const handleStart = async (e) => {
    e.preventDefault();
    setError(null);
    setStopping(false);
    try {
      const res = await api.post('/training/start', form);
      setActiveJob(res.data);
      connectWs(res.data.job_id);
      refreshJobs();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleStop = async () => {
    if (!activeJob?.job_id || stopping) return;
    setStopping(true);
    setError(null);
    try {
      await api.post(`/training/${activeJob.job_id}/stop`);
    } catch (err) {
      setStopping(false);
      setError(extractErrorMessage(err));
    }
  };

  const isCheckpointCompatible = (c) => c.arch === form.model && Number(c.d) === Number(form.d);
  const compatibleCheckpoints = checkpoints.filter(isCheckpointCompatible);
  const updateModelOrDim = (patch) => {
    setForm((prev) => {
      const next = { ...prev, ...patch };
      if (next.resume_checkpoint) {
        const ck = checkpoints.find((c) => c.pt_path === next.resume_checkpoint);
        if (!ck || ck.arch !== next.model || Number(ck.d) !== Number(next.d)) {
          next.resume_checkpoint = '';
        }
      }
      return next;
    });
  };

  const history = activeJob?.history || [];
  const latestMetrics = history.length > 0 ? history[history.length - 1] : null;
  const isJobActive = activeJob?.status === 'running' || activeJob?.status === 'queued';

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Training Console"
        subtitle="Real PyTorch background training orchestrated by FastAPI with WebSocket telemetry, AdamW, cosine LR scheduling, class-weighted cross-entropy, early stopping, and versioned checkpoint saving (never overwrites frozen checkpoints)."
        badge={`WebSocket: ${wsState}`}
      />

      {!health?.cache_available && (
        <AlertBanner tone="warning" title="Training requires processed CropHarvest cache">
          <code>data/processed/cache_seed42_cell1.npz</code> is not downloaded locally yet. Real training cannot run without real data — no synthetic arrays are substituted. Download and build the cache in <strong>Dataset Management</strong> first.
        </AlertBanner>
      )}
      {error && <AlertBanner tone="error">{error}</AlertBanner>}
      {!error && activeJob?.error && (
        <AlertBanner tone="error" title={`Job ${activeJob.job_id} failed`}>
          {activeJob.error}
        </AlertBanner>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Config Form */}
        <SectionCard title="Training Configuration" className="lg:col-span-4">
          <form onSubmit={handleStart} className="space-y-3 text-xs">
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Model Architecture</label>
              <select
                value={form.model}
                onChange={(e) => updateModelOrDim({ model: e.target.value })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
              >
                {archs.map((a) => (
                  <option key={a.id} value={a.id}>{a.short_name} — {a.name}</option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Hidden Dim (d)</label>
                <input type="number" min="16" max="256" value={form.d} onChange={(e) => updateModelOrDim({ d: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Random Seed</label>
                <input type="number" value={form.seed} onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Epochs</label>
                <input type="number" min="1" max="200" value={form.epochs} onChange={(e) => setForm({ ...form, epochs: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Batch Size</label>
                <input type="number" min="8" max="1024" value={form.batch_size} onChange={(e) => setForm({ ...form, batch_size: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Learning Rate</label>
                <input type="number" step="0.0001" value={form.lr} onChange={(e) => setForm({ ...form, lr: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Early Stop Patience</label>
                <input type="number" min="1" max="100" value={form.patience} onChange={(e) => setForm({ ...form, patience: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Max Missing Rate</label>
                <input type="number" step="0.05" min="0" max="1" value={form.max_rate} onChange={(e) => setForm({ ...form, max_rate: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Modality Dropout</label>
                <input type="number" step="0.05" min="0" max="0.5" value={form.moddrop} onChange={(e) => setForm({ ...form, moddrop: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">S2 Block Aug Prob</label>
                <input type="number" step="0.05" min="0" max="1" value={form.block_prob} onChange={(e) => setForm({ ...form, block_prob: Number(e.target.value) })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Optimizer</label>
                <select value={form.optimizer} onChange={(e) => setForm({ ...form, optimizer: e.target.value })} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5">
                  <option value="adamw">AdamW</option>
                  <option value="adam">Adam</option>
                  <option value="sgd">SGD (Momentum)</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-500 mb-1">Device</label>
                <select value={form.device} onChange={(e) => setForm({ ...form, device: e.target.value })} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5">
                  <option value="auto">Auto</option>
                  <option value="cpu">CPU</option>
                  <option value="cuda">CUDA GPU</option>
                </select>
              </div>
              <div className="col-span-2">
                <label className="block text-[11px] font-medium text-slate-500 mb-1">
                  Resume from Checkpoint (Optional)
                  <span className="ml-1 font-normal text-slate-400">
                    ({compatibleCheckpoints.length} matching {form.model} d={form.d})
                  </span>
                </label>
                <select value={form.resume_checkpoint} onChange={(e) => setForm({ ...form, resume_checkpoint: e.target.value })} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-[11px]">
                  <option value="">Start from scratch (random init)</option>
                  {checkpoints.map((c) => {
                    const ok = isCheckpointCompatible(c);
                    return (
                      <option key={c.id} value={c.pt_path} disabled={!ok}>
                        {c.id} ({c.arch}, d={c.d}){ok ? '' : ' — mismatch'}
                      </option>
                    );
                  })}
                </select>
              </div>
            </div>

            <div className="flex gap-2 pt-2">
              <button
                type="submit"
                disabled={!health?.cache_available || isJobActive}
                className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-800 disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" /> Start Training
              </button>
              <button
                type="button"
                onClick={handleStop}
                disabled={!isJobActive || stopping}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-40"
              >
                <Square className="h-3.5 w-3.5" /> {stopping ? 'Stopping…' : 'Stop'}
              </button>
            </div>
          </form>
        </SectionCard>

        {/* Live Telemetry */}
        <div className="lg:col-span-8 space-y-5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <StatCard
              label="Job Status"
              value={stopping && isJobActive ? 'stopping' : (activeJob?.status || 'idle')}
              hint={latestMetrics?.eta_s != null && isJobActive ? `ETA ~${Math.round(latestMetrics.eta_s / 60)}m ${Math.round(latestMetrics.eta_s % 60)}s` : ''}
            />
            <StatCard
              label="Progress"
              value={activeJob ? `${activeJob.progress_pct || 0}%` : '0%'}
              hint={activeJob ? `Epoch ${activeJob.epoch || 0}/${activeJob.total_epochs || form.epochs}` : ''}
            />
            <StatCard
              label="Best Val F1"
              value={activeJob?.best_val_macro_f1 != null ? Number(activeJob.best_val_macro_f1).toFixed(4) : '—'}
              hint={activeJob?.best_epoch >= 0 ? `Epoch ${activeJob.best_epoch}` : ''}
              tone="emerald"
            />
            <StatCard
              label="Device / Train Acc"
              value={String(activeJob?.device || health?.device || 'cpu').toUpperCase()}
              hint={latestMetrics?.train_acc != null ? `Train Acc ${(latestMetrics.train_acc * 100).toFixed(1)}%` : ''}
            />
          </div>

          <SectionCard title="Live Training & Validation Curves" subtitle="Streamed per epoch over WebSocket with 4s HTTP polling fallback.">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history} margin={{ top: 6, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 10 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line isAnimationActive={false} type="monotone" dataKey="train_loss" stroke="#2563eb" dot={false} strokeWidth={2} name="Train Loss" />
                  <Line isAnimationActive={false} type="monotone" dataKey="val_loss" stroke="#e11d48" dot={false} strokeWidth={2} name="Val Loss" />
                </LineChart>
              </ResponsiveContainer>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history} margin={{ top: 6, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 10 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line isAnimationActive={false} type="monotone" dataKey="val_macro_f1" stroke="#059669" dot={false} strokeWidth={2} name="Val Macro-F1" />
                  <Line isAnimationActive={false} type="monotone" dataKey="val_bal_acc" stroke="#d97706" dot={false} strokeWidth={2} name="Val Bal Acc" />
                  <Line isAnimationActive={false} type="monotone" dataKey="train_acc" stroke="#6366f1" dot={false} strokeWidth={1.5} strokeDasharray="4 2" name="Train Acc" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </SectionCard>
        </div>
      </div>

      <SectionCard title="Active & Session Training Jobs">
        {jobs.length === 0 ? (
          <p className="text-xs text-slate-500 py-4 text-center">No new training jobs started in this session. Historical frozen checkpoints are listed in Experiment Tracker.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase">
                  <th className="py-2 pr-3">Job ID</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Epoch</th>
                  <th className="py-2 pr-3">Best Val F1</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {jobs.map((j) => (
                  <tr
                    key={j.job_id}
                    onClick={() => {
                      setError(null);
                      setActiveJob(j);
                      if (j.status === 'running' || j.status === 'queued') {
                        connectWs(j.job_id);
                      } else {
                        closeSocketSafely(wsRef.current);
                        wsRef.current = null;
                        activeWsJobRef.current = null;
                        setWsState('idle');
                      }
                    }}
                    className="cursor-pointer hover:bg-slate-50"
                  >
                    <td className="py-2 pr-3 font-medium">{j.job_id}</td>
                    <td className="py-2 pr-3">{j.model} (d={j.d})</td>
                    <td className="py-2 pr-3">{j.epoch}/{j.total_epochs}</td>
                    <td className="py-2 pr-3">{j.best_val_macro_f1 != null ? Number(j.best_val_macro_f1).toFixed(4) : '—'}</td>
                    <td className="py-2"><StatusBadge status={j.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
