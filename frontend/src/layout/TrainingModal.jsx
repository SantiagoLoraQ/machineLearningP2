import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  FolderSync,
  Play,
  RefreshCw,
  Terminal,
  X,
  XCircle,
} from 'lucide-react';
import { getPipelineStatus, reloadModels, runPipeline } from '../api/client';

const MODE_OPTIONS = [
  {
    value: 'full',
    label: 'Flujo Completo (Limpieza → Espectrogramas → CNN 2D → No Supervisado)',
  },
  {
    value: 'clean_and_extract',
    label: 'Solo Limpieza + Extracción de Espectrogramas Mel',
  },
  {
    value: 'supervised',
    label: 'Solo Entrenamiento y Evaluación CNN 2D (Supervisado)',
  },
  {
    value: 'unsupervised',
    label: 'Solo Extracción 74 Rasgos + Clustering (No Supervisado)',
  },
];

const EPOCH_OPTIONS = [5, 10, 12, 15, 20, 30];

export default function TrainingModal({
  open,
  onClose,
  onDataUpdated,
  onRunningChange,
}) {
  const [mode, setMode] = useState('full');
  const [epochs, setEpochs] = useState(12);
  const [job, setJob] = useState(null);
  const [loadingStatus, setLoadingStatus] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [reloadingOnly, setReloadingOnly] = useState(false);
  const [actionError, setActionError] = useState('');
  const [reloadBanner, setReloadBanner] = useState('');

  const logEndRef = useRef(null);
  const wasRunningRef = useRef(false);

  const fetchStatus = useCallback(async () => {
    try {
      const data = await getPipelineStatus();
      setJob(data);
      setActionError('');
      onRunningChange?.(Boolean(data.running));

      if (wasRunningRef.current && !data.running && data.status === 'completed') {
        await onDataUpdated?.();
        setReloadBanner('Modelos, métricas y gráficas actualizados en la interfaz.');
      }
      wasRunningRef.current = Boolean(data.running);
    } catch (err) {
      setActionError(err.message);
    }
  }, [onDataUpdated, onRunningChange]);

  useEffect(() => {
    if (!open) return;
    setLoadingStatus(true);
    fetchStatus().finally(() => setLoadingStatus(false));
  }, [open, fetchStatus]);

  useEffect(() => {
    if (!open || !job?.running) return undefined;
    const timer = setInterval(() => {
      fetchStatus();
    }, 1000);
    return () => clearInterval(timer);
  }, [open, job?.running, fetchStatus]);

  useEffect(() => {
    if (logEndRef.current) {
      logEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [job?.logs?.length]);

  if (!open) return null;

  async function handleStart() {
    setActionError('');
    setReloadBanner('');
    setSubmitting(true);
    try {
      const started = await runPipeline({ mode, epochs: Number(epochs) });
      wasRunningRef.current = Boolean(started.running);
      setJob(started);
      onRunningChange?.(Boolean(started.running));
    } catch (err) {
      setActionError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleReloadOnly() {
    setActionError('');
    setReloadBanner('');
    setReloadingOnly(true);
    try {
      await reloadModels();
      await onDataUpdated?.();
      await fetchStatus();
      setReloadBanner('Datos, métricas y modelos recargados desde disco.');
    } catch (err) {
      setActionError(err.message);
    } finally {
      setReloadingOnly(false);
    }
  }

  const isRunning = Boolean(job?.running);
  const diskAudios = job?.disk_audios || { audio_files: 0, species_folders: 0 };
  const progressPct = Number(job?.progress_pct || 0);
  const logs = job?.logs || [];
  const showEpochs = mode === 'full' || mode === 'supervised';

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="training-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-dialog window-card">
        <div className="window-bar">
          <div>
            <h2 id="training-modal-title" className="window-title">
              <Terminal size={16} color="var(--green-primary)" />
              Entrenamiento en Vivo y Recarga del Sistema
            </h2>
            <p className="window-subtitle">
              Ejecuta limpieza, entrenamiento real desde los audios en disco y actualiza todas las gráficas al instante
            </p>
          </div>
          <button
            type="button"
            className="btn btn-neutral"
            onClick={onClose}
            aria-label="Cerrar ventana"
          >
            <X size={15} />
            Cerrar
          </button>
        </div>

        <div className="window-body section-stack">
          <div className="audit-banner">
            <div>
              <strong>
                Audios detectados en <code>Audios/</code>:{' '}
                {loadingStatus && !job
                  ? 'escaneando...'
                  : `${diskAudios.audio_files} archivos en ${diskAudios.species_folders} especies`}
              </strong>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                Si dejaste ~3 audios por ave para la defensa, haz clic en &ldquo;Reescanear carpeta&rdquo; y luego inicia el flujo completo.
              </div>
            </div>
            <button
              type="button"
              className="btn btn-neutral"
              onClick={fetchStatus}
              disabled={isRunning}
            >
              <FolderSync size={14} />
              Reescanear carpeta
            </button>
          </div>

          <div className="controls-row" style={{ alignItems: 'flex-end' }}>
            <div style={{ flex: 1, minWidth: 260, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <label htmlFor="pipeline-mode" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                Etapa a ejecutar
              </label>
              <select
                id="pipeline-mode"
                className="select"
                value={mode}
                onChange={(e) => setMode(e.target.value)}
                disabled={isRunning || submitting}
              >
                {MODE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {showEpochs && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <label htmlFor="pipeline-epochs" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                  Épocas CNN
                </label>
                <select
                  id="pipeline-epochs"
                  className="select"
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  disabled={isRunning || submitting}
                >
                  {EPOCH_OPTIONS.map((ep) => (
                    <option key={ep} value={ep}>
                      {ep} épocas
                    </option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="button"
              className="btn btn-primary"
              onClick={handleStart}
              disabled={isRunning || submitting || reloadingOnly}
            >
              {isRunning ? <RefreshCw size={14} className="spin-icon" /> : <Play size={14} />}
              {isRunning ? 'Entrenando...' : 'Iniciar Entrenamiento en Vivo'}
            </button>

            <button
              type="button"
              className="btn"
              onClick={handleReloadOnly}
              disabled={isRunning || submitting || reloadingOnly}
              title="Recarga los modelos y archivos JSON actuales desde disco sin reentrenar"
            >
              <RefreshCw size={14} className={reloadingOnly ? 'spin-icon' : ''} />
              Solo Recargar Datos
            </button>
          </div>

          {actionError && <div className="error-banner">{actionError}</div>}

          {job?.status === 'error' && job?.error && (
            <div className="error-banner">
              <XCircle size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              {job.error}
            </div>
          )}

          {reloadBanner && (
            <div className="audit-banner">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 600, color: 'var(--green-primary)' }}>
                <CheckCircle2 size={16} />
                {reloadBanner}
              </span>
              {job?.summary && (
                <div className="pill-list">
                  {job.summary.clean_records !== undefined && (
                    <span className="badge badge-neutral">
                      {job.summary.clean_records} audios · {job.summary.num_species} especies
                    </span>
                  )}
                  {job.summary.test_accuracy_pct !== undefined && (
                    <span className="badge badge-green">
                      Test CNN: {job.summary.test_accuracy_pct}%
                    </span>
                  )}
                  {job.summary.optimal_k !== undefined && (
                    <span className="badge badge-green">
                      Clustering K={job.summary.optimal_k} · Sil={job.summary.silhouette}
                    </span>
                  )}
                </div>
              )}
            </div>
          )}

          <div>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                gap: 8,
                fontSize: '0.82rem',
                marginBottom: 6,
                color: 'var(--text-secondary)',
              }}
            >
              <strong>{job?.step_label || 'En espera'}</strong>
              <span>
                {progressPct.toFixed(1)}% · {job?.elapsed_sec ?? 0}s
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }}
              />
            </div>
          </div>

          <div className="log-console" aria-label="Consola de logs en vivo">
            {logs.length === 0 ? (
              <span style={{ color: 'var(--text-muted)' }}>
                Aquí aparecerá el progreso en vivo paso a paso (limpieza, espectrogramas, épocas CNN y clustering)...
              </span>
            ) : (
              logs.map((line, i) => <div key={i}>{line}</div>)
            )}
            <div ref={logEndRef} />
          </div>
        </div>
      </div>
    </div>
  );
}
