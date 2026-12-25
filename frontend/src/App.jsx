import React, { useEffect, useState } from 'react';
import { Route, Routes } from 'react-router-dom';
import { api } from './api/client';
import { AoiProvider } from './context/AoiContext';
import Layout from './components/Layout';
import OverviewPage from './pages/OverviewPage';
import SatelliteExplorerPage from './pages/SatelliteExplorerPage';
import DatasetManagementPage from './pages/DatasetManagementPage';
import GeographicDistributionPage from './pages/GeographicDistributionPage';
import MissingnessLabPage from './pages/MissingnessLabPage';
import ModelTrainingPage from './pages/ModelTrainingPage';
import ModelEvaluationPage from './pages/ModelEvaluationPage';
import CropClassificationPage from './pages/CropClassificationPage';
import CropRecommendationsPage from './pages/CropRecommendationsPage';
import CropCostAnalysisPage from './pages/CropCostAnalysisPage';
import ExperimentTrackerPage from './pages/ExperimentTrackerPage';
import ResearchInsightsPage from './pages/ResearchInsightsPage';

export default function App() {
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let mounted = true;
    const fetchHealth = () => {
      api.get('/health')
        .then((res) => { if (mounted) setHealth(res.data); })
        .catch(() => { if (mounted) setHealth({ status: 'offline' }); });
    };
    fetchHealth();
    const timer = setInterval(fetchHealth, 25000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  return (
    <AoiProvider>
      <Routes>
        <Route element={<Layout health={health} />}>
          <Route path="/" element={<OverviewPage health={health} />} />
          <Route path="/satellite" element={<SatelliteExplorerPage />} />
          <Route path="/datasets" element={<DatasetManagementPage />} />
          <Route path="/geography" element={<GeographicDistributionPage />} />
          <Route path="/missingness" element={<MissingnessLabPage />} />
          <Route path="/training" element={<ModelTrainingPage health={health} />} />
          <Route path="/evaluation" element={<ModelEvaluationPage health={health} />} />
          <Route path="/classification" element={<CropClassificationPage health={health} />} />
          <Route path="/recommendations" element={<CropRecommendationsPage />} />
          <Route path="/cost-analysis" element={<CropCostAnalysisPage />} />
          <Route path="/experiments" element={<ExperimentTrackerPage />} />
          <Route path="/insights" element={<ResearchInsightsPage />} />
        </Route>
      </Routes>
    </AoiProvider>
  );
}
