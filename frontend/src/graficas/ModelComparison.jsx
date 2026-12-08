import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Scale,
  Search,
  Sparkles,
  Table2,
  XCircle,
} from 'lucide-react';
import { getAudioUrl } from '../api/client';
import AnalysisWorkbench from '../layout/AnalysisWorkbench';

const LIGHT_CLUSTER_COLORS = ['#2d6a4f', '#9e7425', '#35687a', '#7a8c3c'];
const DARK_CLUSTER_COLORS = ['#4ea578', '#cfa250', '#63a0b5', '#a1b55b'];

export default function ModelComparison({
  metricsData,
  unsupervisedData,
  loading,
  error,
  theme = 'light',
}) {
  const [activeView, setActiveView] = useState('matrix');
  const [projection, setProjection] = useState('tsne');
  const [crossColorBy, setCrossColorBy] = useState('correctness');
  const [clusterFilter, setClusterFilter] = useState('all');
  const [selectedTestPoint, setSelectedTestPoint] = useState(null);

  const [speciesClusterFilter, setSpeciesClusterFilter] = useState('all');
  const [speciesSearch, setSpeciesSearch] = useState('');
  const [speciesSortField, setSpeciesSortField] = useState('f1_score');
  const [speciesSortAsc, setSpeciesSortAsc] = useState(true);

  const overview = unsupervisedData?.overview;
  const points = unsupervisedData?.points || [];
  const testMetrics = metricsData?.test_metrics;
  const testPredictions = metricsData?.quality_error_analysis?.test_predictions || [];
  const clsReport = metricsData?.classification_report || [];
  const topConfusions = metricsData?.confusion_matrix?.top_confusions || [];

  const joinedTest = useMemo(() => {
    if (!testPredictions.length || !points.length) return [];
    const pointMap = new Map(points.map((p) => [String(p.id), p]));
    const rows = [];
    for (const pred of testPredictions) {
      const pt = pointMap.get(String(pred.id));
      if (!pt) continue;
      rows.push({
        ...pt,
        true_species: pred.true_species,
        predicted_species: pred.predicted_species,
        confidence: Number(pred.confidence || 0),
        confidence_pct: Number(((pred.confidence || 0) * 100).toFixed(1)),
        correct: Boolean(pred.correct),
        windows_used: pred.windows_used,
      });
    }
    return rows;
  }, [testPredictions, points]);

  const speciesStatsMap = useMemo(() => {
    const acc = new Map();
    for (const pt of points) {
      if (!acc.has(pt.especie)) {
        acc.set(pt.especie, {
          count: 0,
          clusterCounts: new Map(),
          centroidSum: 0,
          syllableSum: 0,
        });
      }
      const st = acc.get(pt.especie);
      st.count += 1;
      st.clusterCounts.set(
        pt.cluster_kmeans,
        (st.clusterCounts.get(pt.cluster_kmeans) || 0) + 1
      );
      st.centroidSum += Number(pt.centroid_khz || 0);
      st.syllableSum += Number(pt.syllable_rate_hz || 0);
    }

    const result = new Map();
    for (const [especie, st] of acc.entries()) {
      let domCluster = 0;
      let domCount = -1;
      for (const [cid, cnt] of st.clusterCounts.entries()) {
        if (cnt > domCount) {
          domCount = cnt;
          domCluster = cid;
        }
      }
      result.set(especie, {
        dominant_cluster: domCluster,
        concentration_pct: Number(((domCount / Math.max(1, st.count)) * 100).toFixed(1)),
        mean_centroid_khz: Number((st.centroidSum / Math.max(1, st.count)).toFixed(2)),
        mean_syllable_hz: Number((st.syllableSum / Math.max(1, st.count)).toFixed(2)),
      });
    }
    return result;
  }, [points]);

  const clusterPerfRows = useMemo(() => {
    const profiles = overview?.cluster_profiles || [];
    const byCluster = new Map();
    for (const row of joinedTest) {
      if (!byCluster.has(row.cluster_kmeans)) byCluster.set(row.cluster_kmeans, []);
      byCluster.get(row.cluster_kmeans).push(row);
    }

    const clusterIds = profiles.length
      ? profiles.map((p) => p.cluster_id)
      : Array.from(byCluster.keys()).sort((a, b) => a - b);

    return clusterIds.map((cid) => {
      const items = byCluster.get(cid) || [];
      const nTest = items.length;
      const correctCount = items.filter((i) => i.correct).length;
      const confSum = items.reduce((s, i) => s + i.confidence, 0);
      const qualCCount = items.filter((i) => i.calidad === 'C').length;
      const prof = profiles.find((p) => p.cluster_id === cid);
      return {
        cluster_id: cid,
        name: `Clúster ${cid}`,
        label: prof?.label || `Clúster ${cid}`,
        n_test: nTest,
        aciertos: correctCount,
        cnn_acc_pct: nTest ? Number(((correctCount / nTest) * 100).toFixed(2)) : 0,
        cnn_conf_pct: nTest ? Number(((confSum / nTest) * 100).toFixed(2)) : 0,
        quality_c_pct: nTest ? Number(((qualCCount / nTest) * 100).toFixed(1)) : 0,
      };
    });
  }, [joinedTest, overview]);

  const crossMapSeries = useMemo(() => {
    const filtered = joinedTest.filter((pt) =>
      clusterFilter === 'all' ? true : String(pt.cluster_kmeans) === clusterFilter
    );

    const groups = new Map();
    for (const pt of filtered) {
      let key = '';
      if (crossColorBy === 'correctness') {
        key = pt.correct ? 'Acierto CNN' : 'Error CNN';
      } else if (crossColorBy === 'confidence') {
        if (pt.confidence >= 0.75) key = 'Confianza alta (≥75%)';
        else if (pt.confidence >= 0.45) key = 'Confianza media (45–75%)';
        else key = 'Confianza baja (<45%)';
      } else {
        key = `Clúster ${pt.cluster_kmeans}`;
      }

      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push({
        ...pt,
        x: projection === 'tsne' ? pt.tsne1 : pt.pc1,
        y: projection === 'tsne' ? pt.tsne2 : pt.pc2,
      });
    }

    return Array.from(groups.entries())
      .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
      .map(([name, items]) => ({ name, items }));
  }, [joinedTest, clusterFilter, crossColorBy, projection]);

  const distanceConfidenceData = useMemo(() => {
    const correctPts = [];
    const errorPts = [];
    let sumCorr = 0;
    let sumErr = 0;

    for (const pt of joinedTest) {
      const point = {
        ...pt,
        x: Number(pt.distance_to_centroid || 0),
        y: pt.confidence_pct,
      };
      if (pt.correct) {
        correctPts.push(point);
        sumCorr += point.x;
      } else {
        errorPts.push(point);
        sumErr += point.x;
      }
    }

    return {
      correctPts,
      errorPts,
      meanDistCorrect: correctPts.length ? (sumCorr / correctPts.length).toFixed(2) : '-',
      meanDistError: errorPts.length ? (sumErr / errorPts.length).toFixed(2) : '-',
    };
  }, [joinedTest]);

  const speciesCrossRows = useMemo(() => {
    const q = speciesSearch.trim().toLowerCase();
    const rows = clsReport
      .map((r) => {
        const st = speciesStatsMap.get(r.especie) || {
          dominant_cluster: -1,
          concentration_pct: 0,
          mean_centroid_khz: 0,
          mean_syllable_hz: 0,
        };
        return {
          especie: r.especie,
          f1_score: r.f1_score,
          recall: r.recall,
          support: r.support,
          dominant_cluster: st.dominant_cluster,
          concentration_pct: st.concentration_pct,
          mean_centroid_khz: st.mean_centroid_khz,
          mean_syllable_hz: st.mean_syllable_hz,
        };
      })
      .filter((row) => {
        if (speciesClusterFilter !== 'all' && String(row.dominant_cluster) !== speciesClusterFilter) {
          return false;
        }
        if (q && !row.especie.toLowerCase().includes(q)) return false;
        return true;
      });

    rows.sort((a, b) => {
      const av = a[speciesSortField];
      const bv = b[speciesSortField];
      if (typeof av === 'string') {
        return speciesSortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return speciesSortAsc ? av - bv : bv - av;
    });
    return rows;
  }, [clsReport, speciesStatsMap, speciesClusterFilter, speciesSearch, speciesSortField, speciesSortAsc]);

  const enrichedConfusions = useMemo(() => {
    return topConfusions.map((item) => {
      const trueSt = speciesStatsMap.get(item.true_species);
      const predSt = speciesStatsMap.get(item.predicted_species);
      const trueCluster = trueSt?.dominant_cluster ?? null;
      const predCluster = predSt?.dominant_cluster ?? null;
      const sameCluster =
        trueCluster !== null && predCluster !== null && trueCluster === predCluster;
      return {
        ...item,
        true_cluster: trueCluster,
        pred_cluster: predCluster,
        true_centroid: trueSt?.mean_centroid_khz ?? '-',
        pred_centroid: predSt?.mean_centroid_khz ?? '-',
        same_cluster: sameCluster,
      };
    });
  }, [topConfusions, speciesStatsMap]);

  if (loading) {
    return <div className="empty-state">Cargando datos para comparación de modelos...</div>;
  }
  if (error) {
    return (
      <div className="error-banner">
        No se pudo cargar la comparativa de modelos: {error}
      </div>
    );
  }
  if (!testMetrics || !overview) {
    return (
      <div className="empty-state">
        Se requieren las métricas de ambos modelos (supervisado y no supervisado) para comparar.
      </div>
    );
  }

  const isDark = theme === 'dark';
  const clusterColors = isDark ? DARK_CLUSTER_COLORS : LIGHT_CLUSTER_COLORS;
  const gridStroke = isDark ? '#28392e' : '#d5e2d7';
  const axisStroke = isDark ? '#a4b8aa' : '#4a5e50';
  const greenMain = isDark ? '#3d8b63' : '#2d6a4f';
  const greenSec = isDark ? '#89bfa1' : '#74a988';
  const amberColor = isDark ? '#c79a49' : '#9e7425';
  const dangerColor = isDark ? '#cf6666' : '#b54848';
  const tooltipStyle = {
    backgroundColor: isDark ? '#1a231d' : '#ffffff',
    borderColor: isDark ? '#2f4236' : '#cddbce',
    color: isDark ? '#e7efe9' : '#1c2a21',
    borderRadius: 4,
  };

  const pm = overview.primary_metrics || {};
  const kmeans39 = (overview.algorithm_comparison || []).find((a) => a.id === 'kmeans_39');
  const byQuality = metricsData?.quality_error_analysis?.by_quality || [];
  const qualA = byQuality.find((q) => q.calidad === 'A');
  const qualC = byQuality.find((q) => q.calidad === 'C');
  const sameGuildCount = enrichedConfusions.filter((c) => c.same_cluster).length;

  function toggleSpeciesSort(field) {
    if (speciesSortField === field) {
      setSpeciesSortAsc(!speciesSortAsc);
    } else {
      setSpeciesSortField(field);
      setSpeciesSortAsc(field === 'especie');
    }
  }

  function getCrossSeriesColor(name, idx) {
    if (crossColorBy === 'correctness') {
      return name === 'Acierto CNN' ? greenMain : dangerColor;
    }
    if (crossColorBy === 'confidence') {
      if (name.startsWith('Confianza alta')) return greenMain;
      if (name.startsWith('Confianza media')) return amberColor;
      return dangerColor;
    }
    return clusterColors[idx % clusterColors.length];
  }

  const menuItems = [
    { id: 'matrix', label: 'Cuadro Comparativo', group: 'Enfoque', icon: Scale },
    {
      id: 'accuracy_by_cluster',
      label: 'Rendimiento CNN por Clúster',
      group: 'Cruce en Prueba',
      icon: BarChart3,
    },
    {
      id: 'cross_map',
      label: 'Mapa 2D: Aciertos vs Clústeres',
      group: 'Cruce en Prueba',
      icon: Sparkles,
      badge: `${joinedTest.length} test`,
    },
    {
      id: 'distance_vs_confidence',
      label: 'Distancia vs Confianza',
      group: 'Cruce en Prueba',
      icon: Activity,
    },
    {
      id: 'species_cross',
      label: 'Cruce por Especie',
      group: 'Especies y Errores',
      icon: Table2,
      badge: speciesCrossRows.length,
    },
    {
      id: 'confusions_vs_clusters',
      label: 'Confusiones CNN vs Gremios',
      group: 'Especies y Errores',
      icon: AlertTriangle,
    },
  ];

  const comparisonRows = [
    {
      dimension: 'Objetivo principal',
      supervised: 'Clasificar taxonómicamente cada vocalización en una de 39 especies.',
      unsupervised: 'Descubrir morfotipos o gremios acústicos sin usar etiquetas previas.',
    },
    {
      dimension: 'Representación de entrada',
      supervised: 'Espectrogramas de Mel 2D (1 × 64 × 173 por ventana de 4 s).',
      unsupervised: `${overview.num_features} descriptores espectrales, cepstrales y rítmicos → PCA (${overview.n_pca_components}D, ${overview.pca_cumulative_variance_pct}% var.).`,
    },
    {
      dimension: 'Uso de etiquetas',
      supervised: `Entrenamiento supervisado con partición estratificada (${testMetrics.split_counts?.train ?? 680} / ${testMetrics.split_counts?.val ?? 146} / ${testMetrics.split_counts?.test ?? 146}).`,
      unsupervised: `Sin etiquetas durante ajuste (${overview.total_recordings} audios); especies consultadas solo post-hoc.`,
    },
    {
      dimension: 'Granularidad de salida',
      supervised: `${testMetrics.num_classes} especies discretas + distribución Softmax Top-k.`,
      unsupervised: `${overview.optimal_k} gremios acústicos (K-Means) + distancia al centroide.`,
    },
    {
      dimension: 'Métricas principales',
      supervised: `Accuracy: ${(testMetrics.accuracy * 100).toFixed(2)}% · Top-5: ${(testMetrics.top5_accuracy * 100).toFixed(2)}% · F1 Macro: ${(testMetrics.f1_macro * 100).toFixed(2)}%.`,
      unsupervised: `Silhouette: ${pm.silhouette} · Davies-Bouldin: ${pm.davies_bouldin} · Calinski-Harabasz: ${pm.calinski_harabasz}.`,
    },
    {
      dimension: 'Alineación taxonómica',
      supervised: `Supera en ${((testMetrics.accuracy * 100) / (100 / testMetrics.num_classes)).toFixed(1)}× al azar uniforme (${(100 / testMetrics.num_classes).toFixed(2)}%).`,
      unsupervised: `NMI vs especie: ${pm.nmi_species} (K=4)${kmeans39 ? ` / ${kmeans39.nmi_species} (K=39)` : ''} — agrupa por física del canto, no por taxonomía pura.`,
    },
    {
      dimension: 'Sensibilidad a Calidad C',
      supervised: `Accuracy baja de ${qualA ? (qualA.accuracy * 100).toFixed(1) : '-'}% (Cal. A) a ${qualC ? (qualC.accuracy * 100).toFixed(1) : '-'}% (Cal. C).`,
      unsupervised: 'Las grabaciones de Calidad C se concentran en el Clúster 2 (mayor ruido ambiental).',
    },
    {
      dimension: 'Rol en la inferencia en vivo',
      supervised: 'Identifica la especie probable y su ranking Top-5.',
      unsupervised: 'Contexto físico del sonido (centroide kHz, ancho de banda, tasa silábica y gremio).',
    },
  ];

  return (
    <AnalysisWorkbench
      title="Análisis Comparativo"
      subtitle="CNN 2D vs PCA / K-Means"
      items={menuItems}
      activeId={activeView}
      onSelect={setActiveView}
    >
      {activeView === 'matrix' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                <Scale size={16} color="var(--green-primary)" />
                Cuadro Comparativo: Modelo Supervisado vs No Supervisado
              </h3>
              <p className="window-subtitle">
                Contraste metodológico y cuantitativo con las métricas reales del proyecto
              </p>
            </div>
            <div className="pill-list">
              <span className="badge badge-green">
                CNN Test: {(testMetrics.accuracy * 100).toFixed(2)}%
              </span>
              <span className="badge badge-neutral">
                K-Means K={overview.optimal_k} · Sil={pm.silhouette}
              </span>
            </div>
          </div>
          <div className="table-wrap-tall">
            <table>
              <thead>
                <tr>
                  <th style={{ width: '22%' }}>Dimensión</th>
                  <th style={{ width: '39%' }}>Modelo Supervisado (CNN 2D)</th>
                  <th style={{ width: '39%' }}>Modelo No Supervisado (PCA + K-Means)</th>
                </tr>
              </thead>
              <tbody>
                {comparisonRows.map((row) => (
                  <tr key={row.dimension}>
                    <td>
                      <strong>{row.dimension}</strong>
                    </td>
                    <td>{row.supervised}</td>
                    <td>{row.unsupervised}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeView === 'accuracy_by_cluster' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Rendimiento de la CNN 2D dentro de cada Clúster No Supervisado (Test)
              </h3>
              <p className="window-subtitle">
                Cruce de {joinedTest.length} grabaciones de prueba evaluadas por la CNN y asignadas a los {clusterPerfRows.length} clústeres K-Means
              </p>
            </div>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 350 }}>
              <ResponsiveContainer>
                <BarChart
                  data={clusterPerfRows}
                  margin={{ top: 10, right: 20, left: 0, bottom: 10 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="name" stroke={axisStroke} fontSize={12} />
                  <YAxis domain={[0, 100]} unit="%" stroke={axisStroke} fontSize={12} />
                  <Tooltip formatter={(v) => `${v}%`} contentStyle={tooltipStyle} />
                  <Legend />
                  <Bar
                    dataKey="cnn_acc_pct"
                    name="Accuracy CNN (%)"
                    fill={greenMain}
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="cnn_conf_pct"
                    name="Confianza Media CNN (%)"
                    fill={greenSec}
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="table-wrap" style={{ marginTop: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>Clúster</th>
                    <th>Descripción Acústica</th>
                    <th>Grabaciones Test</th>
                    <th>Aciertos CNN</th>
                    <th>Accuracy CNN</th>
                    <th>Confianza Media</th>
                    <th>% Calidad C (Test)</th>
                  </tr>
                </thead>
                <tbody>
                  {clusterPerfRows.map((r) => (
                    <tr key={r.cluster_id}>
                      <td>
                        <strong>{r.name}</strong>
                      </td>
                      <td>{r.label}</td>
                      <td>{r.n_test}</td>
                      <td>{r.aciertos}</td>
                      <td>
                        <span
                          className={`badge ${
                            r.cnn_acc_pct >= 66 ? 'badge-green' : 'badge-amber'
                          }`}
                        >
                          {r.cnn_acc_pct}%
                        </span>
                      </td>
                      <td>{r.cnn_conf_pct}%</td>
                      <td>{r.quality_c_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {activeView === 'cross_map' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Mapa 2D de Prueba: Aciertos y Errores CNN sobre el Espacio No Supervisado
              </h3>
              <p className="window-subtitle">
                Haz clic en cualquier grabación de prueba para comparar la predicción supervisada y su perfil acústico
              </p>
            </div>
            <div className="controls-row">
              <select
                className="select"
                value={projection}
                onChange={(e) => setProjection(e.target.value)}
              >
                <option value="tsne">Proyección: t-SNE 2D</option>
                <option value="pca">Proyección: PCA (PC1 vs PC2)</option>
              </select>

              <select
                className="select"
                value={crossColorBy}
                onChange={(e) => setCrossColorBy(e.target.value)}
              >
                <option value="correctness">Color: Acierto vs Error CNN</option>
                <option value="confidence">Color: Confianza Softmax</option>
                <option value="cluster">Color: Clúster K-Means</option>
              </select>

              <select
                className="select"
                value={clusterFilter}
                onChange={(e) => setClusterFilter(e.target.value)}
              >
                <option value="all">Todos los clústeres</option>
                {clusterPerfRows.map((c) => (
                  <option key={c.cluster_id} value={String(c.cluster_id)}>
                    Solo {c.name} ({c.n_test})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="window-body">
            <div style={{ width: '100%', height: 450 }}>
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 10, right: 20, bottom: 16, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis
                    type="number"
                    dataKey="x"
                    name={projection === 'tsne' ? 't-SNE 1' : 'PC 1'}
                    stroke={axisStroke}
                    fontSize={12}
                  />
                  <YAxis
                    type="number"
                    dataKey="y"
                    name={projection === 'tsne' ? 't-SNE 2' : 'PC 2'}
                    stroke={axisStroke}
                    fontSize={12}
                  />
                  <ZAxis range={[48, 48]} />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const p = payload[0].payload;
                      return (
                        <div
                          style={{
                            ...tooltipStyle,
                            padding: '8px 10px',
                            border: `1px solid ${tooltipStyle.borderColor}`,
                            fontSize: '0.8rem',
                          }}
                        >
                          <div style={{ fontWeight: 700 }}>
                            {p.correct ? '✓ Acierto CNN' : '✗ Error CNN'} (XC{p.id})
                          </div>
                          <div>
                            Real: <span className="italic-species">{p.true_species}</span>
                          </div>
                          <div>
                            CNN predijo: <span className="italic-species">{p.predicted_species}</span> ({p.confidence_pct}%)
                          </div>
                          <div>
                            Clúster {p.cluster_kmeans} · Dist. centroide: {p.distance_to_centroid}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Legend />
                  {crossMapSeries.map((grp, idx) => (
                    <Scatter
                      key={grp.name}
                      name={`${grp.name} (${grp.items.length})`}
                      data={grp.items}
                      fill={getCrossSeriesColor(grp.name, idx)}
                      onClick={(node) => {
                        const pt = node?.payload || node;
                        if (pt?.id) setSelectedTestPoint(pt);
                      }}
                      style={{ cursor: 'pointer' }}
                    />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            {selectedTestPoint && (
              <div className="inspector-card">
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: 8,
                    alignItems: 'center',
                  }}
                >
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      {selectedTestPoint.correct ? (
                        <span className="badge badge-green">
                          <CheckCircle2 size={13} />
                          Acierto CNN ({selectedTestPoint.confidence_pct}%)
                        </span>
                      ) : (
                        <span className="badge badge-danger">
                          <XCircle size={13} />
                          Error CNN ({selectedTestPoint.confidence_pct}%)
                        </span>
                      )}
                      <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                        XC{selectedTestPoint.id} · Calidad {selectedTestPoint.calidad} · {selectedTestPoint.duracion_seg} s
                      </span>
                    </div>
                    <div style={{ marginTop: 4, fontSize: '0.88rem' }}>
                      Real: <strong className="italic-species">{selectedTestPoint.true_species}</strong>
                      {' → '}
                      Predicha CNN:{' '}
                      <strong className="italic-species">{selectedTestPoint.predicted_species}</strong>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--green-primary)', marginTop: 2 }}>
                      {selectedTestPoint.cluster_label}
                    </div>
                  </div>
                  <div className="pill-list">
                    <span className="badge badge-neutral">
                      Centroide: {selectedTestPoint.centroid_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ritmo: {selectedTestPoint.syllable_rate_hz} ev/s
                    </span>
                    <span className="badge badge-neutral">
                      Dist. centroide: {selectedTestPoint.distance_to_centroid}
                    </span>
                  </div>
                </div>
                <audio
                  key={selectedTestPoint.id}
                  controls
                  src={getAudioUrl(selectedTestPoint.id)}
                  style={{ width: '100%' }}
                />
              </div>
            )}
          </div>
        </div>
      )}

      {activeView === 'distance_vs_confidence' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Distancia al Centroide (No Supervisado) vs Confianza Softmax (CNN)
              </h3>
              <p className="window-subtitle">
                Evalúa si los audios atípicos en el espacio PCA pierden certeza en el clasificador supervisado
              </p>
            </div>
            <div className="pill-list">
              <span className="badge badge-green">
                Dist. media aciertos: {distanceConfidenceData.meanDistCorrect}
              </span>
              <span className="badge badge-danger">
                Dist. media errores: {distanceConfidenceData.meanDistError}
              </span>
            </div>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 420 }}>
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 12, right: 20, bottom: 18, left: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis
                    type="number"
                    dataKey="x"
                    name="Distancia al centroide"
                    stroke={axisStroke}
                    fontSize={12}
                  />
                  <YAxis
                    type="number"
                    dataKey="y"
                    domain={[0, 100]}
                    unit="%"
                    name="Confianza Softmax"
                    stroke={axisStroke}
                    fontSize={12}
                  />
                  <ZAxis range={[44, 44]} />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const p = payload[0].payload;
                      return (
                        <div
                          style={{
                            ...tooltipStyle,
                            padding: '8px 10px',
                            border: `1px solid ${tooltipStyle.borderColor}`,
                            fontSize: '0.8rem',
                          }}
                        >
                          <div style={{ fontWeight: 700 }}>
                            {p.correct ? '✓ Acierto' : '✗ Error'} · XC{p.id}
                          </div>
                          <div className="italic-species">{p.true_species}</div>
                          {!p.correct && (
                            <div>
                              Predijo: <span className="italic-species">{p.predicted_species}</span>
                            </div>
                          )}
                          <div>
                            Confianza CNN: {p.confidence_pct}% · Dist. centroide: {p.x}
                          </div>
                          <div>Clúster {p.cluster_kmeans} · Calidad {p.calidad}</div>
                        </div>
                      );
                    }}
                  />
                  <Legend />
                  <Scatter
                    name={`Aciertos CNN (${distanceConfidenceData.correctPts.length})`}
                    data={distanceConfidenceData.correctPts}
                    fill={greenMain}
                  />
                  <Scatter
                    name={`Errores CNN (${distanceConfidenceData.errorPts.length})`}
                    data={distanceConfidenceData.errorPts}
                    fill={dangerColor}
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeView === 'species_cross' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Cruce por Especie: Desempeño CNN vs Perfil No Supervisado
              </h3>
              <p className="window-subtitle">
                Haz clic en los encabezados para ordenar ({speciesCrossRows.length} especies mostradas)
              </p>
            </div>
            <div className="controls-row">
              <select
                className="select"
                value={speciesClusterFilter}
                onChange={(e) => setSpeciesClusterFilter(e.target.value)}
              >
                <option value="all">Todos los clústeres</option>
                {clusterPerfRows.map((c) => (
                  <option key={c.cluster_id} value={String(c.cluster_id)}>
                    Clúster dom.: {c.cluster_id}
                  </option>
                ))}
              </select>
              <Search size={14} color="var(--text-muted)" />
              <input
                type="text"
                className="input"
                placeholder="Buscar especie..."
                value={speciesSearch}
                onChange={(e) => setSpeciesSearch(e.target.value)}
              />
            </div>
          </div>
          <div className="table-wrap-tall">
            <table>
              <thead>
                <tr>
                  <th className="sortable" onClick={() => toggleSpeciesSort('especie')}>
                    Especie
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('f1_score')}>
                    F1 CNN
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('recall')}>
                    Recall CNN
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('dominant_cluster')}>
                    Clúster Dom.
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('concentration_pct')}>
                    Concentración
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('mean_centroid_khz')}>
                    Centroide (kHz)
                  </th>
                  <th className="sortable" onClick={() => toggleSpeciesSort('mean_syllable_hz')}>
                    Ritmo (ev/s)
                  </th>
                </tr>
              </thead>
              <tbody>
                {speciesCrossRows.map((row) => (
                  <tr key={row.especie}>
                    <td className="italic-species">{row.especie}</td>
                    <td>
                      <span
                        className={`badge ${
                          row.f1_score >= 0.75
                            ? 'badge-green'
                            : row.f1_score >= 0.45
                            ? 'badge-amber'
                            : 'badge-danger'
                        }`}
                      >
                        {(row.f1_score * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td>{(row.recall * 100).toFixed(1)}%</td>
                    <td>
                      <span className="badge badge-neutral">Clúster {row.dominant_cluster}</span>
                    </td>
                    <td>{row.concentration_pct}%</td>
                    <td>{row.mean_centroid_khz}</td>
                    <td>{row.mean_syllable_hz}</td>
                  </tr>
                ))}
                {speciesCrossRows.length === 0 && (
                  <tr>
                    <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                      No hay especies que coincidan con el filtro aplicado.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeView === 'confusions_vs_clusters' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                <AlertTriangle size={16} color="var(--amber)" />
                Confusiones de la CNN frente a Gremios Acústicos No Supervisados
              </h3>
              <p className="window-subtitle">
                Comprueba si los pares más confundidos por la CNN comparten el mismo clúster dominante y registro frecuencial
              </p>
            </div>
            <span className="badge badge-amber">
              {sameGuildCount} de {enrichedConfusions.length} pares comparten gremio
            </span>
          </div>
          <div className="table-wrap-tall">
            <table>
              <thead>
                <tr>
                  <th>Especie Real</th>
                  <th>Gremio Real (kHz)</th>
                  <th>Especie Predicha</th>
                  <th>Gremio Predicho (kHz)</th>
                  <th>Confusiones</th>
                  <th>Coincidencia</th>
                </tr>
              </thead>
              <tbody>
                {enrichedConfusions.map((item, idx) => (
                  <tr key={idx}>
                    <td className="italic-species">{item.true_species}</td>
                    <td>
                      Clúster {item.true_cluster ?? '-'} ({item.true_centroid} kHz)
                    </td>
                    <td className="italic-species">{item.predicted_species}</td>
                    <td>
                      Clúster {item.pred_cluster ?? '-'} ({item.pred_centroid} kHz)
                    </td>
                    <td>
                      <span className="badge badge-danger">{item.count}</span>
                    </td>
                    <td>
                      {item.same_cluster ? (
                        <span className="badge badge-amber">Mismo gremio</span>
                      ) : (
                        <span className="badge badge-neutral">Gremio distinto</span>
                      )}
                    </td>
                  </tr>
                ))}
                {enrichedConfusions.length === 0 && (
                  <tr>
                    <td colSpan={6} style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                      No se registraron confusiones para analizar.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </AnalysisWorkbench>
  );
}
