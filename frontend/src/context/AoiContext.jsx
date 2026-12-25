import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { api } from '../api/client';

const STORAGE_KEY = 'agrisat_active_aoi_v1';
const AoiContext = createContext(null);

export function AoiProvider({ children }) {
  const [aoi, setAoiState] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });
  const [loading, setLoading] = useState(true);

  // Sync from backend persistent DB on startup (backend is source of truth if present)
  useEffect(() => {
    let mounted = true;
    api.get('/aoi')
      .then((res) => {
        if (!mounted) return;
        if (res.data?.has_aoi && res.data?.aoi) {
          setAoiState(res.data.aoi);
          try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(res.data.aoi));
          } catch {}
        }
      })
      .catch(() => {})
      .finally(() => {
        if (mounted) setLoading(false);
      });
    return () => { mounted = false; };
  }, []);

  const saveAoi = useCallback(async (next) => {
    if (!next || !Number.isFinite(Number(next.lat)) || !Number.isFinite(Number(next.lon))) return null;
    const payload = {
      lat: Number(next.lat),
      lon: Number(next.lon),
      bbox: next.bbox || null,
      polygon_geojson: next.polygon_geojson || null,
      area_ha: next.area_ha != null ? Number(next.area_ha) : null,
      crs: next.crs || 'EPSG:4326',
      field_name: next.field_name || null,
      location_source: next.location_source || 'manual_map_click',
    };
    const optimistic = { ...payload, selected_at: new Date().toISOString() };
    setAoiState(optimistic);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(optimistic));
    } catch {}

    try {
      const res = await api.put('/aoi', payload);
      if (res.data?.aoi) {
        setAoiState(res.data.aoi);
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(res.data.aoi));
        } catch {}
        return res.data.aoi;
      }
    } catch {
      // Keep local optimistic state if backend briefly unreachable
    }
    return optimistic;
  }, []);

  const clearAoi = useCallback(async () => {
    setAoiState(null);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {}
    try {
      await api.delete('/aoi');
    } catch {}
  }, []);

  return (
    <AoiContext.Provider value={{ aoi, loading, saveAoi, clearAoi }}>
      {children}
    </AoiContext.Provider>
  );
}

export function useAoi() {
  const ctx = useContext(AoiContext);
  if (!ctx) throw new Error('useAoi must be used inside <AoiProvider>');
  return ctx;
}
