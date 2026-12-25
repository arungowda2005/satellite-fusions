import React from 'react';
import { AlertCircle, CheckCircle2, Info, Loader2 } from 'lucide-react';

export function PageHeader({ title, subtitle, badge, actions }) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between mb-6 animate-fade-up">
      <div>
        <div className="flex items-center gap-2.5 flex-wrap">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">{title}</h1>
          {badge && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50/90 px-2.5 py-0.5 text-[11px] font-semibold tracking-wide text-emerald-800">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              {badge}
            </span>
          )}
        </div>
        {subtitle && <p className="mt-1.5 text-sm text-slate-600 max-w-3xl leading-relaxed">{subtitle}</p>}
      </div>
      {actions && <div className="flex items-center gap-2 flex-wrap shrink-0">{actions}</div>}
    </div>
  );
}

export function StatCard({ label, value, hint, icon: Icon, tone = 'slate' }) {
  const tones = {
    slate: { icon: 'bg-slate-100 text-slate-700 ring-slate-200/70', bar: 'bg-slate-400' },
    emerald: { icon: 'bg-emerald-50 text-emerald-700 ring-emerald-200/70', bar: 'bg-emerald-500' },
    blue: { icon: 'bg-blue-50 text-blue-700 ring-blue-200/70', bar: 'bg-blue-500' },
    amber: { icon: 'bg-amber-50 text-amber-700 ring-amber-200/70', bar: 'bg-amber-500' },
    rose: { icon: 'bg-rose-50 text-rose-700 ring-rose-200/70', bar: 'bg-rose-500' },
  };
  const t = tones[tone] || tones.slate;
  return (
    <div className="scientific-card relative overflow-hidden p-4 group">
      <div className={`absolute inset-x-0 top-0 h-[3px] ${t.bar} opacity-75 group-hover:opacity-100 transition-opacity`} />
      <div className="flex items-start justify-between gap-2 pt-0.5">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{label}</p>
          <p className="mt-1.5 text-[26px] leading-tight font-semibold text-slate-900 font-mono tabular-nums tracking-tight truncate">
            {value}
          </p>
          {hint && <p className="mt-1 text-xs text-slate-500 truncate">{hint}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-xl ring-1 ${t.icon} shrink-0`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
    </div>
  );
}

export function StatusBadge({ status }) {
  const s = String(status || 'unknown').toLowerCase();
  let cls = 'bg-slate-100 text-slate-700 border-slate-200';
  let dot = 'bg-slate-400';
  if (['ok', 'completed', 'verified', 'frozen', 'ready', 'finished', 'true', 'leakage-free'].includes(s)) {
    cls = 'bg-emerald-50 text-emerald-800 border-emerald-200';
    dot = 'bg-emerald-500';
  } else if (['running', 'downloading', 'extracting', 'queued', 'active'].includes(s)) {
    cls = 'bg-blue-50 text-blue-800 border-blue-200';
    dot = 'bg-blue-500';
  } else if (['missing', 'warning', 'unavailable', 'service_unavailable', 'stopped', 'no_observations_found', 'limitation'].includes(s)) {
    cls = 'bg-amber-50 text-amber-800 border-amber-200';
    dot = 'bg-amber-500';
  } else if (['failed', 'error'].includes(s)) {
    cls = 'bg-rose-50 text-rose-800 border-rose-200';
    dot = 'bg-rose-500';
  }
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border whitespace-nowrap ${cls}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {status}
    </span>
  );
}

export function AlertBanner({ tone = 'info', title, children }) {
  const styles = {
    info: { wrap: 'bg-blue-50/80 border-blue-200/90 text-blue-950', Icon: Info, iconCls: 'text-blue-600' },
    warning: { wrap: 'bg-amber-50/85 border-amber-200/90 text-amber-950', Icon: AlertCircle, iconCls: 'text-amber-600' },
    error: { wrap: 'bg-rose-50/85 border-rose-200/90 text-rose-950', Icon: AlertCircle, iconCls: 'text-rose-600' },
    success: { wrap: 'bg-emerald-50/85 border-emerald-200/90 text-emerald-950', Icon: CheckCircle2, iconCls: 'text-emerald-600' },
  };
  const { wrap, Icon, iconCls } = styles[tone] || styles.info;
  return (
    <div className={`flex gap-3 rounded-xl border p-3.5 text-sm shadow-sm ${wrap}`}>
      <Icon className={`h-4 w-4 shrink-0 mt-0.5 ${iconCls}`} />
      <div className="leading-relaxed">
        {title && <p className="font-semibold text-[13px]">{title}</p>}
        <div className={`${title ? 'mt-0.5 text-[13px] opacity-90' : ''}`}>{children}</div>
      </div>
    </div>
  );
}

export function LoadingState({ message = 'Loading data from backend...' }) {
  return (
    <div className="scientific-card p-14 flex flex-col items-center justify-center text-slate-500">
      <div className="p-3 rounded-2xl bg-emerald-50 border border-emerald-100 mb-3">
        <Loader2 className="h-6 w-6 animate-spin text-emerald-600" />
      </div>
      <p className="text-sm font-medium text-slate-700">{message}</p>
    </div>
  );
}

export function EmptyState({ title, description, action }) {
  return (
    <div className="scientific-card p-10 text-center">
      <p className="text-sm font-semibold text-slate-800">{title}</p>
      {description && <p className="mt-1 text-xs text-slate-500 max-w-md mx-auto">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function SectionCard({ title, subtitle, actions, children, className = '' }) {
  return (
    <section className={`scientific-card p-5 animate-fade-up ${className}`}>
      {(title || actions) && (
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between mb-4">
          <div>
            {title && <h2 className="text-[15px] font-semibold text-slate-900 tracking-tight">{title}</h2>}
            {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}
