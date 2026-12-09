import React, { useCallback, useEffect, useState } from 'react';
import {
  getDatasetSummary,
  getHealth,
  getMetricsOverview,
  getUnsupervisedOverview,
} from './api/client';
import AudioDetector from './detector/AudioDetector';
import DatasetExplorer from './graficas/DatasetExplorer';
import ModelComparison from './graficas/ModelComparison';
import ModelMetrics from './graficas/ModelMetrics';
import UnsupervisedExplorer from './graficas/UnsupervisedExplorer';
import Header from './layout/Header';
import TrainingModal from './layout/TrainingModal';

function getInitialTheme() {
  try {
    const saved = localStorage.getItem('aves-bolivia-theme');
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // Ignorar si localStorage no está disponible
  }
  return 'light';
}

export default function App() {
  const [activeTab, setActiveTab] = useState('detector');
  const [theme, setTheme] = useState(getInitialTheme);

  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState('');

  const [summary, setSummary] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(true);
  const [summaryError, setSummaryError] = useState('');

  const [metricsData, setMetricsData] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState('');

  const [unsupervisedData, setUnsupervisedData] = useState(null);
  const [unsupervisedLoading, setUnsupervisedLoading] = useState(true);
  const [unsupervisedError, setUnsupervisedError] = useState('');

  const [trainingModalOpen, setTrainingModalOpen] = useState(false);
  const [isPipelineRunning, setIsPipelineRunning] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('aves-bolivia-theme', theme);
    } catch {
      // Ignorar
    }
  }, [theme]);

  const refreshAllData = useCallback(async () => {
    setSummaryLoading(true);
    setMetricsLoading(true);
    setUnsupervisedLoading(true);

    const pHealth = getHealth()
      .then((data) => {
        setHealth(data);
        setHealthError('');
      })
      .catch((err) => setHealthError(err.message));

    const pSummary = getDatasetSummary()
      .then((data) => {
        setSummary(data);
        setSummaryError('');
      })
      .catch((err) => setSummaryError(err.message))
      .finally(() => setSummaryLoading(false));

    const pMetrics = getMetricsOverview()
      .then((data) => {
        setMetricsData(data);
        setMetricsError('');
      })
      .catch((err) => setMetricsError(err.message))
      .finally(() => setMetricsLoading(false));

    const pUnsup = getUnsupervisedOverview()
      .then((data) => {
        setUnsupervisedData(data);
        setUnsupervisedError('');
      })
      .catch((err) => setUnsupervisedError(err.message))
      .finally(() => setUnsupervisedLoading(false));

    await Promise.allSettled([pHealth, pSummary, pMetrics, pUnsup]);
    setRefreshKey((k) => k + 1);
  }, []);

  useEffect(() => {
    refreshAllData();
  }, [refreshAllData]);

  function toggleTheme() {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  }

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        healthError={healthError}
        theme={theme}
        onToggleTheme={toggleTheme}
        onOpenTraining={() => setTrainingModalOpen(true)}
        isPipelineRunning={isPipelineRunning}
      />

      <main className="main-content">
        {activeTab === 'detector' && (
          <AudioDetector theme={theme} refreshKey={refreshKey} />
        )}

        {activeTab === 'dataset' && (
          <DatasetExplorer
            summary={summary}
            loading={summaryLoading}
            error={summaryError}
            theme={theme}
          />
        )}

        {activeTab === 'metrics' && (
          <ModelMetrics
            metricsData={metricsData}
            loading={metricsLoading}
            error={metricsError}
            theme={theme}
          />
        )}

        {activeTab === 'unsupervised' && (
          <UnsupervisedExplorer
            data={unsupervisedData}
            loading={unsupervisedLoading}
            error={unsupervisedError}
            theme={theme}
          />
        )}

        {activeTab === 'comparison' && (
          <ModelComparison
            metricsData={metricsData}
            unsupervisedData={unsupervisedData}
            loading={metricsLoading || unsupervisedLoading}
            error={metricsError || unsupervisedError}
            theme={theme}
          />
        )}
      </main>

      <TrainingModal
        open={trainingModalOpen}
        onClose={() => setTrainingModalOpen(false)}
        onDataUpdated={refreshAllData}
        onRunningChange={setIsPipelineRunning}
      />

      <footer className="app-footer">
        Práctica del Segundo Parcial · Reconocimiento de Vocalizaciones de Aves de Bolivia · Modelo Supervisado (CNN 2D) + Modelo No Supervisado (PCA / Clustering)
      </footer>
    </div>
  );
}
