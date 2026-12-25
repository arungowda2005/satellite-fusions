import React, { useEffect, useState } from 'react';
import { AlertTriangle, BookOpen, Compass, Layers } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import {
  AlertBanner,
  LoadingState,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '../components/UiPrimitives';

export default function ResearchInsightsPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.get('/analytics/insights')
      .then((res) => setData(res.data))
      .catch((err) => setError(extractErrorMessage(err)));
  }, []);

  if (error) return <AlertBanner tone="error">{error}</AlertBanner>;
  if (!data) return <LoadingState message="Computing empirical insights from saved evidence..." />;

  const iconFor = (cat) => {
    if (cat === 'limitation') return AlertTriangle;
    if (cat === 'sensor_contribution') return Compass;
    if (cat === 'architecture') return Layers;
    return BookOpen;
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Insights & Honest Empirical Findings"
        subtitle="All findings below are computed directly from actual saved checkpoint JSONs, verified spatial split CSVs, and the frozen Phase B test evaluation documented in README.md."
        badge="Evidence-Backed Only"
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {(data.findings || []).map((f) => {
          const Icon = iconFor(f.category);
          return (
            <SectionCard key={f.id}>
              <div className="flex items-start justify-between gap-3 mb-2">
                <div className="flex items-center gap-2">
                  <div className="p-2 rounded-lg bg-emerald-50 text-emerald-700">
                    <Icon className="h-4 w-4" />
                  </div>
                  <h3 className="text-sm font-semibold text-slate-900">{f.title}</h3>
                </div>
                <StatusBadge status={f.category} />
              </div>
              <p className="text-sm text-slate-700 leading-relaxed mt-2">{f.evidence}</p>
              <p className="text-[11px] font-mono text-slate-400 mt-3">Source: {f.source}</p>
            </SectionCard>
          );
        })}
      </div>

      <SectionCard
        title="Documented Scientific Limitations & Disclosures"
        subtitle="Critical caveats required for academic rigor and transparent reporting."
      >
        <ul className="space-y-2.5 text-sm text-slate-700 list-disc pl-5">
          {(data.limitations || []).map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </SectionCard>
    </div>
  );
}
