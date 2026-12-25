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
import { Calculator, IndianRupee } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import {
  AlertBanner,
  PageHeader,
  SectionCard,
  StatCard,
} from '../components/UiPrimitives';

const fmtINR = (val) =>
  val != null ? `₹${Number(val).toLocaleString('en-IN', { maximumFractionDigits: 2 })}` : '—';

const COST_COLORS = ['#059669', '#2563eb', '#0284c7', '#d97706', '#e11d48', '#7c3aed', '#64748b'];

export default function CropCostAnalysisPage() {
  const [mspCatalog, setMspCatalog] = useState(null);
  const [history, setHistory] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const [form, setForm] = useState({
    crop: 'Paddy (Common)',
    region: 'Karnataka / India',
    area_acres: 1.0,
    seed_cost: 0,
    fertilizer_cost: 0,
    irrigation_cost: 0,
    labour_cost: 0,
    pesticide_cost: 0,
    machinery_cost: 0,
    other_cost: 0,
    expected_yield_qtl_per_acre: 18,
    selling_price_inr_per_qtl: '',
  });

  const loadMeta = () => {
    api.get('/economics/msp-reference').then((res) => setMspCatalog(res.data)).catch(() => {});
    api.get('/economics/history').then((res) => setHistory(res.data.records || [])).catch(() => {});
  };

  useEffect(() => {
    loadMeta();
  }, []);

  const selectedMsp = mspCatalog?.crops?.find((c) => c.crop === form.crop);

  const handleCalculate = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const payload = {
        ...form,
        area_acres: Number(form.area_acres),
        seed_cost: Number(form.seed_cost),
        fertilizer_cost: Number(form.fertilizer_cost),
        irrigation_cost: Number(form.irrigation_cost),
        labour_cost: Number(form.labour_cost),
        pesticide_cost: Number(form.pesticide_cost),
        machinery_cost: Number(form.machinery_cost),
        other_cost: Number(form.other_cost),
        expected_yield_qtl_per_acre: Number(form.expected_yield_qtl_per_acre),
        selling_price_inr_per_qtl:
          form.selling_price_inr_per_qtl !== '' ? Number(form.selling_price_inr_per_qtl) : null,
        save_record: true,
      };
      const res = await api.post('/economics/calculate', payload);
      setResult(res.data);
      loadMeta();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const costData = result
    ? Object.entries(result.cost_components_total).map(([k, v]) => ({ name: k, value: v }))
    : [];

  return (
    <div className="space-y-6 animate-fade-up">
      <PageHeader
        title="Crop Cost & Economic Analysis (INR)"
        subtitle="Transparent cultivation budgeting for Indian agriculture using user-entered local input costs and published Government of India MSP/FRP reference notifications (never fabricated live mandi quotes)."
        badge="INR • Deterministic Formula"
      />

      <AlertBanner tone="info" title="Data Source & Assumption Disclosure">
        {mspCatalog?.note || 'Enter your own local input costs (seed, fertilizer, irrigation, labour, pesticide, machinery). Published GoI MSP values (2024–25) are reference benchmarks only, NOT live daily APMC mandi prices. Leave Selling Price blank to use the published MSP for the selected crop.'}
      </AlertBanner>

      {error && <AlertBanner tone="error">{error}</AlertBanner>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard title="Enter Local Cultivation Costs (INR / Acre)" className="lg:col-span-5">
          <form onSubmit={handleCalculate} className="space-y-3 text-xs">
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Crop (with GoI MSP Reference)</label>
              <select
                value={form.crop}
                onChange={(e) => setForm({ ...form, crop: e.target.value })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
              >
                {(mspCatalog?.crops || []).map((c) => (
                  <option key={c.crop} value={c.crop}>
                    {c.crop} — MSP ₹{c.msp_inr_qtl}/qtl ({c.season})
                  </option>
                ))}
              </select>
              {selectedMsp && (
                <p className="mt-1 text-[10.5px] text-emerald-700 font-mono">
                  Ref: ₹{selectedMsp.msp_inr_qtl}/qtl • {selectedMsp.source}
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Region / State</label>
                <input value={form.region} onChange={(e) => setForm({ ...form, region: e.target.value })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5" />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Area (Acres)</label>
                <input type="number" step="0.1" min="0.1" value={form.area_acres} onChange={(e) => setForm({ ...form, area_acres: e.target.value })} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono" />
              </div>
              {[
                ['seed_cost', 'Seed Cost (₹/ac)'],
                ['fertilizer_cost', 'Fertilizer (₹/ac)'],
                ['irrigation_cost', 'Irrigation (₹/ac)'],
                ['labour_cost', 'Labour (₹/ac)'],
                ['pesticide_cost', 'Pesticide (₹/ac)'],
                ['machinery_cost', 'Machinery (₹/ac)'],
                ['other_cost', 'Other Costs (₹/ac)'],
                ['expected_yield_qtl_per_acre', 'Expected Yield (qtl/ac)'],
              ].map(([key, label]) => (
                <div key={key}>
                  <label className="block text-[11px] text-slate-500 mb-1">{label}</label>
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={form[key]}
                    onChange={(e) => setForm({ ...form, [key]: e.target.value })}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono"
                  />
                </div>
              ))}
              <div className="col-span-2">
                <label className="block text-[11px] text-slate-500 mb-1">Local Selling Price (₹/qtl, leave blank to use published MSP)</label>
                <input
                  type="number"
                  min="0"
                  step="any"
                  placeholder={selectedMsp ? `Default MSP: ₹${selectedMsp.msp_inr_qtl}` : 'Enter ₹/qtl'}
                  value={form.selling_price_inr_per_qtl}
                  onChange={(e) => setForm({ ...form, selling_price_inr_per_qtl: e.target.value })}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={busy}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-800 disabled:opacity-50"
            >
              <Calculator className="h-4 w-4" /> Calculate Economics
            </button>
          </form>
        </SectionCard>

        <div className="lg:col-span-7 space-y-5">
          {!result ? (
            <SectionCard className="py-16 text-center">
              <IndianRupee className="h-8 w-8 mx-auto text-slate-300 mb-2" />
              <p className="text-sm font-semibold text-slate-700">No economic estimate computed yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-md mx-auto">
                Enter your actual local seed, fertilizer, irrigation, labour, pesticide, and machinery costs per acre to calculate exact total cost, gross revenue, net return, B:C ratio, and break-even price.
              </p>
            </SectionCard>
          ) : (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <StatCard label="Total Cultivation Cost" value={fmtINR(result.total_cultivation_cost_inr)} hint={`${fmtINR(result.cost_per_acre_inr)} / acre`} tone="amber" />
                <StatCard label="Estimated Gross Revenue" value={fmtINR(result.estimated_gross_revenue_inr)} hint={`${result.total_production_qtl} qtl @ ${fmtINR(result.selling_price_inr_per_qtl)}/qtl`} tone="blue" />
                <StatCard
                  label="Estimated Net Return"
                  value={fmtINR(result.estimated_net_return_inr)}
                  hint={`Break-even price: ${fmtINR(result.breakeven_price_inr_per_qtl)}/qtl`}
                  tone={result.estimated_net_return_inr >= 0 ? 'emerald' : 'rose'}
                />
                <StatCard label="Benefit-Cost Ratio (B:C)" value={result.benefit_cost_ratio.toFixed(2)} hint={`Price source: ${result.price_reference_date}`} />
              </div>

              <SectionCard title="Cost Breakdown by Component (INR)" subtitle={result.price_source}>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={costData} margin={{ top: 6, right: 16, left: -4, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v) => fmtINR(v)} contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                      <Bar isAnimationActive={false} dataKey="value" radius={[4, 4, 0, 0]}>
                        {costData.map((_, i) => <Cell key={i} fill={COST_COLORS[i % COST_COLORS.length]} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[11px] text-slate-500 mt-3">{result.disclaimer}</p>
              </SectionCard>
            </>
          )}
        </div>
      </div>

      {history.length > 0 && (
        <SectionCard title="Saved Economic Analyses">
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase font-sans">
                  <th className="py-2 pr-3">Crop</th>
                  <th className="py-2 pr-3">Region</th>
                  <th className="py-2 pr-3 text-right">Acres</th>
                  <th className="py-2 pr-3 text-right">Total Cost</th>
                  <th className="py-2 pr-3 text-right">Gross Revenue</th>
                  <th className="py-2 pr-3 text-right">Net Return</th>
                  <th className="py-2 text-right">B:C</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="py-1.5 pr-3 font-sans font-medium">{h.crop}</td>
                    <td className="py-1.5 pr-3 font-sans text-slate-600">{h.region}</td>
                    <td className="py-1.5 pr-3 text-right">{h.area_acres}</td>
                    <td className="py-1.5 pr-3 text-right">{fmtINR(h.total_cost_inr)}</td>
                    <td className="py-1.5 pr-3 text-right">{fmtINR(h.gross_revenue_inr)}</td>
                    <td className={`py-1.5 pr-3 text-right font-semibold ${h.net_return_inr >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>{fmtINR(h.net_return_inr)}</td>
                    <td className="py-1.5 text-right">{h.bc_ratio.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}
    </div>
  );
}
