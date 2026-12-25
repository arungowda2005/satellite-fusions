import React, { useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  ExternalLink,
  FlaskConical,
  Globe2,
  Grid3X3,
  IndianRupee,
  LayoutDashboard,
  Map,
  Menu,
  Satellite,
  Sparkles,
  Sprout,
  X,
} from 'lucide-react';
import { backendOrigin } from '../api/client';

const NAV_GROUPS = [
  {
    label: 'Intelligence',
    items: [
      { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
      { to: '/satellite', label: 'Satellite Explorer', icon: Globe2 },
      { to: '/datasets', label: 'Dataset Management', icon: Database },
      { to: '/geography', label: 'Geographic Distribution', icon: Map },
      { to: '/missingness', label: 'Missingness Lab', icon: Grid3X3 },
    ],
  },
  {
    label: 'ML & Advisory',
    items: [
      { to: '/training', label: 'Model Training', icon: Cpu },
      { to: '/evaluation', label: 'Model Evaluation', icon: BarChart3 },
      { to: '/classification', label: 'Crop Classification', icon: Sparkles },
      { to: '/recommendations', label: 'Crop Recommendations', icon: Sprout },
      { to: '/cost-analysis', label: 'Crop Cost Analysis', icon: IndianRupee },
    ],
  },
  {
    label: 'Research',
    items: [
      { to: '/experiments', label: 'Experiment Tracker', icon: FlaskConical },
      { to: '/insights', label: 'Research Insights', icon: BookOpen },
    ],
  },
];

const ROUTE_TITLES = {
  '/': 'Command Overview',
  '/satellite': 'Geolocation & Satellite Explorer',
  '/datasets': 'Dataset & Spatial Split Manager',
  '/geography': 'Geographic Distribution & Footprints',
  '/missingness': 'Interactive Missingness Lab',
  '/training': 'Model Training Console',
  '/evaluation': 'Benchmark Evaluation & CIs',
  '/classification': 'Crop Classification Studio',
  '/recommendations': 'Crop Recommendation Engine',
  '/cost-analysis': 'Crop Cost & Economic Analysis',
  '/experiments': 'Experiment Registry',
  '/insights': 'Empirical Research Insights',
};

export default function Layout({ health }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const pageTitle = ROUTE_TITLES[location.pathname] || 'AgriSat Fusion';

  const sidebarContent = (
    <div className="flex flex-col h-full bg-[#0b1120] text-slate-200 border-r border-slate-800/80 relative overflow-hidden">
      {/* Subtle orbital glow in sidebar corner */}
      <div className="pointer-events-none absolute -top-20 -left-20 h-56 w-56 rounded-full bg-emerald-500/10 blur-3xl" />

      <div className="relative px-5 py-5 border-b border-slate-800/80 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-emerald-500/25 to-teal-500/10 border border-emerald-400/30 flex items-center justify-center text-emerald-400 shadow-[0_0_20px_rgba(16,185,129,0.18)]">
            <Satellite className="h-5 w-5" />
          </div>
          <div>
            <p className="text-[15px] font-semibold text-white tracking-tight">AgriSat Fusion</p>
            <p className="text-[11px] text-emerald-400/90 font-medium tracking-wide">EO AI PLATFORM v2</p>
          </div>
        </div>
        <button
          onClick={() => setMobileOpen(false)}
          className="lg:hidden p-1 text-slate-400 hover:text-white"
          aria-label="Close menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="relative flex-1 px-3 py-4 space-y-5 overflow-y-auto">
        {NAV_GROUPS.map((group) => (
          <div key={group.label}>
            <p className="px-3 mb-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
              {group.label}
            </p>
            <div className="space-y-0.5">
              {group.items.map(({ to, label, icon: Icon, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `group flex items-center gap-3 px-3 py-2.5 rounded-xl text-[13px] font-medium transition-all ${
                      isActive
                        ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-400/25 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]'
                        : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
                    }`
                  }
                >
                  <Icon className="h-4 w-4 shrink-0 transition-transform group-hover:scale-105" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom Telemetry Widget */}
      <div className="relative p-3.5 m-3 rounded-xl bg-slate-900/90 border border-slate-800 text-xs space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-slate-400 flex items-center gap-1.5 font-medium">
            <Activity className="h-3.5 w-3.5 text-slate-500" /> FastAPI Core
          </span>
          <span
            className={`inline-flex items-center gap-1.5 font-semibold text-[11px] ${
              health?.status === 'ok' ? 'text-emerald-400' : 'text-amber-400'
            }`}
          >
            <span
              className={`relative h-2 w-2 rounded-full ${
                health?.status === 'ok' ? 'bg-emerald-400 text-emerald-400 live-dot-ring' : 'bg-amber-400'
              }`}
            />
            {health?.status === 'ok' ? 'Online' : 'Offline'}
          </span>
        </div>
        {health && (
          <div className="grid grid-cols-2 gap-1.5 text-[10.5px] font-mono">
            <div className="rounded-lg bg-slate-800/70 px-2 py-1 text-slate-300">
              <span className="text-slate-500 block text-[9px] uppercase">Device</span>
              {String(health.device).toUpperCase()}
            </div>
            <div className="rounded-lg bg-slate-800/70 px-2 py-1 text-slate-300">
              <span className="text-slate-500 block text-[9px] uppercase">Weights</span>
              {health.checkpoints_with_weights} .pt
            </div>
            <div className="col-span-2 rounded-lg bg-slate-800/70 px-2 py-1 text-slate-300 truncate">
              <span className="text-slate-500 mr-1 uppercase text-[9px]">DB</span>
              {health.database?.dialect}{health.database?.is_sqlite_fallback ? ' (local dev)' : ' + PostGIS'}
            </div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex eo-canvas-bg">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block lg:w-64 lg:shrink-0 lg:sticky lg:top-0 lg:h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 h-full shadow-2xl">{sidebarContent}</div>
          <div className="flex-1 bg-slate-900/60 backdrop-blur-xs" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Sticky Sleek Command Topbar */}
        <header className="sticky top-0 z-40 h-14 bg-white/95 backdrop-blur-md border-b border-slate-200/90 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-1.5 rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-50"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-500 truncate">
              <span className="font-semibold text-slate-900">AgriSat</span>
              <span className="text-slate-300">/</span>
              <span className="font-medium text-slate-700 truncate">{pageTitle}</span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {health?.status === 'ok' && (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-100 border border-slate-200/80 text-[11px] font-mono text-slate-700">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                PyTorch {String(health.torch_version || '').split('+')[0]}
              </span>
            )}
            <a
              href={`${backendOrigin()}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 bg-white text-[11px] font-medium text-slate-700 hover:bg-slate-50 transition-colors"
            >
              API Docs <ExternalLink className="h-3 w-3 text-slate-400" />
            </a>
          </div>
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-[1440px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
