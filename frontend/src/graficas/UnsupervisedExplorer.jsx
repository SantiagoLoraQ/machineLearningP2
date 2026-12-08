import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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
  BarChart3,
  Compass,
  GitBranch,
  Layers,
  LayoutDashboard,
  Play,
  Sliders,
  Sparkles,
  Table2,
  TrendingUp,
} from 'lucide-react';
import { getAudioUrl } from '../api/client';
import AnalysisWorkbench from '../layout/AnalysisWorkbench';

const LIGHT_GROUP_COLORS = [
  '#2d6a4f',
  '#9e7425',
  '#35687a',
  '#7a8c3c',
  '#b54848',
  '#52796f',
  '#6c584c',
  '#4f6d7a',
];

const DARK_GROUP_COLORS = [
  '#4ea578',
  '#cfa250',
  '#63a0b5',
  '#a1b55b',
  '#d16d6d',
  '#7eb09f',
  '#a68f7f',
  '#7ba0b0',
];

export default function UnsupervisedExplorer({
  data,
  loading,
  error,
  theme = 'light',
}) {
  const [activeView, setActiveView] = useState('overview');
  const [projection, setProjection] = useState('tsne');
  const [colorBy, setColorBy] = useState('cluster_kmeans');
  const [selectedPoint, setSelectedPoint] = useState(null);
  const [selectedPrototype, setSelectedPrototype] = useState(null);

  const overview = data?.overview;
  const points = data?.points || [];

  const groupedSeries = useMemo(() => {
    if (!points.length) return [];
    const groups = new Map();

    for (const pt of points) {
      let groupKey = '';
      if (colorBy === 'cluster_kmeans') {
        groupKey = `Clúster ${pt.cluster_kmeans}`;
      } else if (colorBy === 'cluster_ward') {
        groupKey = `Ward ${pt.cluster_ward}`;
      } else if (colorBy === 'cluster_hdbscan') {
        groupKey = pt.cluster_hdbscan === -1 ? 'Ruido (-1)' : `HDBSCAN ${pt.cluster_hdbscan}`;
      } else if (colorBy === 'tipo_vocalizacion') {
        const voc = pt.tipo_vocalizacion || 'otro';
        groupKey = ['song', 'call', 'duet', 'subsong'].includes(voc) ? voc : 'otros';
      } else {
        groupKey = `Calidad ${pt.calidad}`;
      }

      if (!groups.has(groupKey)) groups.set(groupKey, []);
      groups.get(groupKey).push({
        ...pt,
        x: projection === 'tsne' ? pt.tsne1 : pt.pc1,
        y: projection === 'tsne' ? pt.tsne2 : pt.pc2,
      });
    }

    return Array.from(groups.entries())
      .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
      .map(([name, items]) => ({ name, items }));
  }, [points, projection, colorBy]);

  const clusterAcousticChartData = useMemo(() => {
    const profs = overview?.cluster_profiles || [];
    return profs.map((p) => ({
      name: `Clúster ${p.cluster_id}`,
      centroid: p.acoustic_means?.centroid_khz ?? 0,
      rolloff: p.acoustic_means?.rolloff85_khz ?? 0,
      bandwidth: p.acoustic_means?.bandwidth_khz ?? 0,
      syllableRate: p.acoustic_means?.syllable_rate_hz ?? 0,
    }));
  }, [overview]);

  const clusterQualityChartData = useMemo(() => {
    const profs = overview?.cluster_profiles || [];
    return profs.map((p) => ({
      name: `Clúster ${p.cluster_id} (n=${p.size})`,
      A: p.quality_distribution?.A ?? 0,
      B: p.quality_distribution?.B ?? 0,
      C: p.quality_distribution?.C ?? 0,
    }));
  }, [overview]);

  if (loading) {
    return <div className="empty-state">Cargando resultados del modelo no supervisado...</div>;
  }
  if (error) {
    return (
      <div className="error-banner">
        No se pudo cargar el análisis no supervisado: {error}
      </div>
    );
  }
  if (!overview) {
    return <div className="empty-state">Sin datos no supervisados disponibles.</div>;
  }

  const isDark = theme === 'dark';
  const palette = isDark ? DARK_GROUP_COLORS : LIGHT_GROUP_COLORS;
  const gridStroke = isDark ? '#28392e' : '#d5e2d7';
  const axisStroke = isDark ? '#a4b8aa' : '#4a5e50';
  const greenMain = isDark ? '#3d8b63' : '#2d6a4f';
  const greenSec = isDark ? '#89bfa1' : '#74a988';
  const amberColor = isDark ? '#c79a49' : '#9e7425';
  const tooltipStyle = {
    backgroundColor: isDark ? '#1a231d' : '#ffffff',
    borderColor: isDark ? '#2f4236' : '#cddbce',
    color: isDark ? '#e7efe9' : '#1c2a21',
    borderRadius: 4,
  };

  const pm = overview.primary_metrics || {};
  const kSweep = overview.k_sweep || [];
  const pcaCurve = overview.pca_variance_curve || [];
  const algos = overview.algorithm_comparison || [];
  const profiles = overview.cluster_profiles || [];

  function handleSelectPrototype(proto, prof) {
    const found = points.find((p) => p.id === proto.id);
    if (found) {
      setSelectedPrototype(found);
    } else {
      setSelectedPrototype({
        id: proto.id,
        especie: proto.especie,
        tipo_vocalizacion: proto.tipo_vocalizacion,
        calidad: proto.calidad,
        duracion_seg: proto.duracion_seg,
        cluster_label: prof?.label || `Prototipo XC${proto.id}`,
        centroid_khz: prof?.acoustic_means?.centroid_khz ?? '-',
        bandwidth_khz: prof?.acoustic_means?.bandwidth_khz ?? '-',
        syllable_rate_hz: prof?.acoustic_means?.syllable_rate_hz ?? '-',
      });
    }
  }

  const menuItems = [
    { id: 'overview', label: 'Resumen No Supervisado', group: 'General', icon: LayoutDashboard },
    { id: 'scatter', label: 'Mapa Acústico 2D', group: 'Espacio Latente', icon: Sparkles },
    { id: 'pca', label: 'Varianza Explicada (PCA)', group: 'Espacio Latente', icon: BarChart3 },
    { id: 'k_sweep', label: 'Selección de K (Codo)', group: 'Clustering', icon: TrendingUp },
    { id: 'algorithms', label: 'Comparación de Algoritmos', group: 'Clustering', icon: Table2 },
    { id: 'acoustic_footprint', label: 'Huella Física por Clúster', group: 'Morfotipos', icon: Activity },
    { id: 'quality_cluster', label: 'Calidad por Clúster', group: 'Morfotipos', icon: Layers },
    {
      id: 'profiles',
      label: 'Perfiles y Prototipos',
      group: 'Morfotipos',
      icon: Compass,
      badge: `K=${overview.optimal_k}`,
    },
  ];

  return (
    <AnalysisWorkbench
      title="Modelo No Supervisado"
      subtitle={`${overview.primary_algorithm} · PCA ${overview.n_pca_components}D`}
      items={menuItems}
      activeId={activeView}
      onSelect={setActiveView}
    >
      {activeView === 'overview' && (
        <div className="section-stack">
          <div className="audit-banner">
            <div>
              <strong style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <GitBranch size={17} color="var(--green-primary)" />
                Aprendizaje No Supervisado: Descubrimiento de Gremios Acústicos sin Etiquetas
              </strong>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                Entrenado exclusivamente sobre {overview.num_features} descriptores espectrales, cepstrales y rítmicos de {overview.total_recordings} grabaciones. Las etiquetas de especie solo se consultan <em>post-hoc</em> para interpretación biológica.
              </div>
            </div>
            <div className="pill-list">
              <span className="badge badge-green">{overview.primary_algorithm}</span>
              <span className="badge badge-neutral">
                PCA: {overview.n_pca_components} comp. ({overview.pca_cumulative_variance_pct}%)
              </span>
            </div>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">
                <span>Matriz sin Etiquetas</span>
                <Layers size={15} color="var(--green-primary)" />
              </div>
              <div className="kpi-value">
                {overview.total_recordings} × {overview.num_features}
              </div>
              <div className="kpi-sub">Grabaciones × rasgos acústicos extraídos</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <span>Clústeres Óptimos (K*)</span>
                <Compass size={15} color="var(--green-primary)" />
              </div>
              <div className="kpi-value">{overview.optimal_k} grupos</div>
              <div className="kpi-sub">Seleccionado en rango interpretable [4–8]</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <span>Silhouette / Davies-Bouldin</span>
                <Activity size={15} color="var(--green-primary)" />
              </div>
              <div className="kpi-value">
                {pm.silhouette} / {pm.davies_bouldin}
              </div>
              <div className="kpi-sub">Calinski-Harabasz: {pm.calinski_harabasz}</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <span>Alineación Post-Hoc (NMI)</span>
                <Sliders size={15} color="var(--green-primary)" />
              </div>
              <div className="kpi-value">{pm.nmi_species}</div>
              <div className="kpi-sub">
                ARI vs especie: {pm.ari_species} · NMI vocaliz.: {pm.nmi_vocalization}
              </div>
            </div>
          </div>
        </div>
      )}

      {activeView === 'scatter' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Mapa Acústico 2D de Vocalizaciones ({points.length} grabaciones)
              </h3>
              <p className="window-subtitle">
                Haz clic en cualquier punto del mapa para inspeccionar su perfil físico y escuchar el audio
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
                value={colorBy}
                onChange={(e) => setColorBy(e.target.value)}
              >
                <option value="cluster_kmeans">Colorear: Clústeres K-Means</option>
                <option value="cluster_ward">Colorear: Jerárquico Ward</option>
                <option value="cluster_hdbscan">Colorear: Densidad HDBSCAN</option>
                <option value="tipo_vocalizacion">Colorear: Vocalización (post-hoc)</option>
                <option value="calidad">Colorear: Calidad A/B/C (post-hoc)</option>
              </select>
            </div>
          </div>

          <div className="window-body">
            <div style={{ width: '100%', height: 460 }}>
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
                  <ZAxis range={[40, 40]} />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    contentStyle={tooltipStyle}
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
                          <div className="italic-species" style={{ fontWeight: 700 }}>
                            {p.especie} (XC{p.id})
                          </div>
                          <div>{p.cluster_label}</div>
                          <div>
                            Centroide: {p.centroid_khz} kHz · Ritmo: {p.syllable_rate_hz} ev/s
                          </div>
                          <div>
                            Vocalización: {p.tipo_vocalizacion} · Calidad {p.calidad}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Legend />
                  {groupedSeries.map((grp, idx) => (
                    <Scatter
                      key={grp.name}
                      name={`${grp.name} (${grp.items.length})`}
                      data={grp.items}
                      fill={
                        grp.name.startsWith('Ruido')
                          ? '#8b8f8c'
                          : palette[idx % palette.length]
                      }
                      onClick={(node) => {
                        const pt = node?.payload || node;
                        if (pt?.id) setSelectedPoint(pt);
                      }}
                      style={{ cursor: 'pointer' }}
                    />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            {selectedPoint && (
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
                    <strong className="italic-species">{selectedPoint.especie}</strong>{' '}
                    <span style={{ color: 'var(--text-secondary)' }}>
                      (XC{selectedPoint.id} · {selectedPoint.duracion_seg} s)
                    </span>
                    <div style={{ fontSize: '0.82rem', color: 'var(--green-primary)' }}>
                      {selectedPoint.cluster_label}
                    </div>
                  </div>
                  <div className="pill-list">
                    <span className="badge badge-green">
                      {selectedPoint.centroid_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ancho: {selectedPoint.bandwidth_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ritmo: {selectedPoint.syllable_rate_hz} ev/s
                    </span>
                    <span className="badge badge-neutral">
                      {selectedPoint.tipo_vocalizacion} · Calidad {selectedPoint.calidad}
                    </span>
                  </div>
                </div>
                <audio
                  key={selectedPoint.id}
                  controls
                  src={getAudioUrl(selectedPoint.id)}
                  style={{ width: '100%' }}
                />
              </div>
            )}
          </div>
        </div>
      )}

      {activeView === 'pca' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">Varianza Explicada por PCA</h3>
              <p className="window-subtitle">
                {overview.n_pca_components} componentes retienen {overview.pca_cumulative_variance_pct}% de la varianza
              </p>
            </div>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 420 }}>
              <ResponsiveContainer>
                <BarChart data={pcaCurve} margin={{ top: 12, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="component" stroke={axisStroke} fontSize={11} />
                  <YAxis domain={[0, 100]} unit="%" stroke={axisStroke} fontSize={12} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />
                  <Bar
                    dataKey="explained_pct"
                    name="Varianza individual (%)"
                    fill={greenMain}
                    radius={[3, 3, 0, 0]}
                  />
                  <Bar
                    dataKey="cumulative_pct"
                    name="Varianza acumulada (%)"
                    fill={greenSec}
                    radius={[3, 3, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeView === 'k_sweep' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">Selección de K: Codo (Inercia) y Silhouette</h3>
              <p className="window-subtitle">
                Evaluación de K = 2 hasta K = 39 sobre el espacio PCA ({overview.n_pca_components}D)
              </p>
            </div>
            <span className="badge badge-green">Óptimo seleccionado: K = {overview.optimal_k}</span>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 420 }}>
              <ResponsiveContainer>
                <LineChart data={kSweep} margin={{ top: 12, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="k" stroke={axisStroke} fontSize={12} />
                  <YAxis yAxisId="left" stroke={greenMain} fontSize={12} />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    stroke={amberColor}
                    fontSize={12}
                  />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="silhouette"
                    name="Silhouette Score"
                    stroke={greenMain}
                    strokeWidth={2.5}
                    dot={{ r: 3.5 }}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="inertia"
                    name="Inercia (Codo / WCSS)"
                    stroke={amberColor}
                    strokeWidth={2}
                    dot={{ r: 2.5 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeView === 'algorithms' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">Comparación de Algoritmos No Supervisados</h3>
              <p className="window-subtitle">
                Métricas internas (sin etiquetas) y métricas externas post-hoc frente a especie y vocalización
              </p>
            </div>
          </div>
          <div className="table-wrap-tall">
            <table>
              <thead>
                <tr>
                  <th>Algoritmo</th>
                  <th>Familia</th>
                  <th>Clústeres</th>
                  <th>Ruido</th>
                  <th>Silhouette (↑)</th>
                  <th>Davies-Bouldin (↓)</th>
                  <th>Calinski-H. (↑)</th>
                  <th>NMI Especie</th>
                  <th>ARI Especie</th>
                  <th>NMI Vocaliz.</th>
                </tr>
              </thead>
              <tbody>
                {algos.map((row) => (
                  <tr key={row.id}>
                    <td>
                      <strong>{row.name}</strong>{' '}
                      {row.is_primary && <span className="badge badge-green">Principal</span>}
                    </td>
                    <td>{row.family}</td>
                    <td>{row.clusters_found}</td>
                    <td>{row.noise_points}</td>
                    <td>{row.silhouette ?? '—'}</td>
                    <td>{row.davies_bouldin ?? '—'}</td>
                    <td>{row.calinski_harabasz ?? '—'}</td>
                    <td>{row.nmi_species}</td>
                    <td>{row.ari_species}</td>
                    <td>{row.nmi_vocalization}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeView === 'acoustic_footprint' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">Huella Física Promedio por Clúster (K = {overview.optimal_k})</h3>
              <p className="window-subtitle">
                Contraste frecuencial (kHz) y cadencia silábica (ev/s) entre los morfotipos descubiertos
              </p>
            </div>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 420 }}>
              <ResponsiveContainer>
                <BarChart
                  data={clusterAcousticChartData}
                  margin={{ top: 12, right: 20, left: 0, bottom: 10 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="name" stroke={axisStroke} fontSize={12} />
                  <YAxis stroke={axisStroke} fontSize={12} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />
                  <Bar
                    dataKey="centroid"
                    name="Centroide (kHz)"
                    fill={greenMain}
                    radius={[3, 3, 0, 0]}
                  />
                  <Bar
                    dataKey="rolloff"
                    name="Rolloff 85% (kHz)"
                    fill={greenSec}
                    radius={[3, 3, 0, 0]}
                  />
                  <Bar
                    dataKey="bandwidth"
                    name="Ancho Banda (kHz)"
                    fill="#35687a"
                    radius={[3, 3, 0, 0]}
                  />
                  <Bar
                    dataKey="syllableRate"
                    name="Tasa Silábica (ev/s)"
                    fill={amberColor}
                    radius={[3, 3, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeView === 'quality_cluster' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">Composición Post-Hoc de Calidad (A / B / C) por Clúster</h3>
              <p className="window-subtitle">
                Evaluación externa de cómo se distribuyen grabaciones limpias frente a campo ruidoso
              </p>
            </div>
          </div>
          <div className="window-body">
            <div style={{ width: '100%', height: 420 }}>
              <ResponsiveContainer>
                <BarChart
                  data={clusterQualityChartData}
                  margin={{ top: 12, right: 20, left: 0, bottom: 10 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="name" stroke={axisStroke} fontSize={12} />
                  <YAxis stroke={axisStroke} fontSize={12} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />
                  <Bar
                    dataKey="A"
                    stackId="qual"
                    name="Calidad A"
                    fill={greenMain}
                    radius={[0, 0, 0, 0]}
                  />
                  <Bar
                    dataKey="B"
                    stackId="qual"
                    name="Calidad B"
                    fill={greenSec}
                    radius={[0, 0, 0, 0]}
                  />
                  <Bar
                    dataKey="C"
                    stackId="qual"
                    name="Calidad C"
                    fill={amberColor}
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeView === 'profiles' && (
        <div className="window-card">
          <div className="window-bar">
            <div>
              <h3 className="window-title">
                Perfiles Bioacústicos Descubiertos ({profiles.length} clústeres)
              </h3>
              <p className="window-subtitle">
                Promedios acústicos de cada grupo y grabaciones prototipo más cercanas al centroide
              </p>
            </div>
          </div>
          <div className="window-body">
            <div className="grid-2">
              {profiles.map((prof) => (
                <div
                  key={prof.cluster_id}
                  style={{
                    border: '1px solid var(--border-color)',
                    borderRadius: 6,
                    padding: 14,
                    backgroundColor: 'var(--bg-subtle)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 8,
                      alignItems: 'flex-start',
                    }}
                  >
                    <strong style={{ color: 'var(--green-primary)' }}>{prof.label}</strong>
                    <span className="badge badge-green">
                      {prof.size} audios ({prof.percentage}%)
                    </span>
                  </div>

                  <div className="pill-list">
                    <span className="badge badge-neutral">
                      Centroide: {prof.acoustic_means.centroid_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ancho: {prof.acoustic_means.bandwidth_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Rolloff 85%: {prof.acoustic_means.rolloff85_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ritmo: {prof.acoustic_means.syllable_rate_hz} ev/s
                    </span>
                    <span className="badge badge-neutral">
                      Duración med.: {prof.acoustic_means.duration_sec} s
                    </span>
                  </div>

                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <strong>Especies frecuentes (post-hoc):</strong>{' '}
                    {prof.top_species_posthoc
                      .slice(0, 3)
                      .map((s) => `${s.especie} (${s.count})`)
                      .join(', ')}
                  </div>

                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <strong>Grabaciones prototipo (escuchar):</strong>
                    <div className="pill-list" style={{ marginTop: 6 }}>
                      {prof.prototypes.map((proto) => (
                        <button
                          key={proto.id}
                          type="button"
                          className={`btn ${
                            selectedPrototype?.id === proto.id ? 'btn-primary' : 'btn-neutral'
                          }`}
                          style={{ padding: '4px 8px', fontSize: '0.77rem' }}
                          onClick={() => handleSelectPrototype(proto, prof)}
                        >
                          <Play size={12} />
                          <span className="italic-species">{proto.especie}</span> (XC{proto.id})
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ))}
            </div>

            {selectedPrototype && (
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
                    <strong className="italic-species">{selectedPrototype.especie}</strong>{' '}
                    <span style={{ color: 'var(--text-secondary)' }}>
                      (XC{selectedPrototype.id} · {selectedPrototype.duracion_seg} s)
                    </span>
                    <div style={{ fontSize: '0.82rem', color: 'var(--green-primary)' }}>
                      {selectedPrototype.cluster_label}
                    </div>
                  </div>
                  <div className="pill-list">
                    <span className="badge badge-green">
                      {selectedPrototype.centroid_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ancho: {selectedPrototype.bandwidth_khz} kHz
                    </span>
                    <span className="badge badge-neutral">
                      Ritmo: {selectedPrototype.syllable_rate_hz} ev/s
                    </span>
                    <span className="badge badge-neutral">
                      {selectedPrototype.tipo_vocalizacion} · Calidad {selectedPrototype.calidad}
                    </span>
                  </div>
                </div>
                <audio
                  key={selectedPrototype.id}
                  controls
                  src={getAudioUrl(selectedPrototype.id)}
                  style={{ width: '100%' }}
                />
              </div>
            )}
          </div>
        </div>
      )}
    </AnalysisWorkbench>
  );
}
