import axios from 'axios';

export const apiBaseUrl = import.meta.env.VITE_API_BASE_URL || '/api';

export const api = axios.create({
  baseURL: apiBaseUrl,
  timeout: 60000,
});

/**
 * Resolve backend origin for direct binary PNG fetches, WebSockets, and API docs link.
 * - Uses VITE_BACKEND_URL when explicitly set.
 * - During local Vite dev/preview (:5173 / :4173), connects directly to :8000 to avoid
 *   Windows Vite proxy binary-stream truncation (ERR_CONTENT_LENGTH_MISMATCH).
 * - Under Docker Nginx or any reverse proxy, uses same-origin ('').
 */
export function backendOrigin() {
  const configured = import.meta.env.VITE_BACKEND_URL;
  if (configured) return configured.replace(/\/$/, '');
  const { hostname, port } = window.location;
  if ((hostname === 'localhost' || hostname === '127.0.0.1') && (port === '5173' || port === '4173')) {
    return 'http://127.0.0.1:8000';
  }
  return '';
}

export function wsUrl(path) {
  const origin = backendOrigin();
  if (origin) {
    return `${origin.replace(/^http/, 'ws')}${path}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

export function extractErrorMessage(err, fallback = 'Request failed') {
  if (!err) return fallback;
  const detail = err.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || String(d)).join('; ');
  if (err.message) return err.message;
  return fallback;
}

export const CLASS_COLORS = {
  beverage_spice: '#7c3aed',
  cereals: '#d97706',
  fruits_nuts: '#e11d48',
  leguminous: '#16a34a',
  non_crop: '#64748b',
  oilseeds: '#ca8a04',
  other: '#0284c7',
  root_tuber: '#ea580c',
  sugar: '#db2777',
  vegetables_melons: '#059669',
};

export const MODEL_COLORS = {
  ma_seed42: '#059669',
  ma_nomoddrop_seed42: '#34d399',
  concat_seed42: '#2563eb',
  concat_d76_seed42: '#4f46e5',
  concat_nomoddrop_seed42: '#60a5fa',
  s2only_seed42: '#d97706',
  lr_seed42: '#94a3b8',
  lr_ind_seed42: '#64748b',
};

export function modelDisplayName(id) {
  const map = {
    ma_seed42: 'MA-v1 (d=64, moddrop=0.1)',
    ma_nomoddrop_seed42: 'MA-v1 (no moddrop)',
    concat_seed42: 'Concat (d=64, moddrop=0.1)',
    concat_d76_seed42: 'Concat (d=76, suppl.)',
    concat_nomoddrop_seed42: 'Concat (no moddrop)',
    s2only_seed42: 'S2-Only (d=64)',
    lr_seed42: 'Logistic Regression',
    lr_ind_seed42: 'LR + Availability',
  };
  return map[id] || id;
}
