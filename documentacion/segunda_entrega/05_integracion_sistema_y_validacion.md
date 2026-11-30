# V. Integración Full-Stack (FastAPI + React) y Validación Técnica

## 1. Integración en el Backend (`backend/`)

Se amplió `backend/audio_inference.py` y `backend/main.py` sin alterar ninguno de los contratos previos de la Primera Entrega:

- **Carga dual de artefactos:** Al iniciar el servidor (`uvicorn backend.main:app`), `BirdAudioInferenceEngine` carga el modelo supervisado `best_bird_cnn.pt` (`248,911` parámetros, PyTorch) y el pipeline no supervisado `artifacts/models/unsupervised_clustering.joblib` (`StandardScaler` + `PCA` 16D + `KMeans K=4`).
- **Nuevos / actualizados endpoints REST:**
  - `GET /api/health`: ahora reporta `"model_loaded": true` y `"unsupervised_loaded": true`.
  - `GET /api/unsupervised/status`: pasa de `placeholder` a `"status": "ready"`, `"implemented": true`, `"delivery": "Segunda Entrega"`.
  - `GET /api/unsupervised/overview`: devuelve `unsupervised_overview.json` + los `968` puntos 2D (`tsne1`, `tsne2`, `pc1`, `pc2`, clúster K-Means, Ward, HDBSCAN y metadatos para reproducción auditiva).
  - `POST /api/predict` y `POST /api/predict/sample/{sample_id}`: en una sola llamada calculan la clasificación supervisada Top-K **y proyectan la nueva grabación en el espacio PCA 16D**, devolviendo dentro del bloque `"unsupervised"` el `cluster_id`, `cluster_label`, `distance_to_centroid`, `pc1`, `pc2`, `centroid_khz`, `bandwidth_khz` y `syllable_rate_hz`.

## 2. Integración en el Frontend React (`frontend/`)

Manteniendo íntegramente el diseño clásico verde Claro/Oscuro (`App.jsx` y `styles.css`), se habilitaron dos puntos de interacción:

1. **Pestaña `Modelo No Supervisado` (`frontend/src/components/UnsupervisedExplorer.jsx`):**
   - Tarjetas KPI (968 grabaciones, 74 rasgos, 16 PCs / 86.27% varianza, K-Means $K=4$, Silhouette `0.1365`, NMI Especie `0.1454`).
   - **Mapa Acústico 2D interactivo** con selector de proyección (**t-SNE 2D** o **PCA PC1 vs PC2**) y selector de coloración (K-Means, Jerárquico Ward, HDBSCAN, vocalización *post-hoc*, calidad A/B/C). Al hacer clic en cualquier punto se abre el inspector con reproductor `<audio controls>` directo desde `/api/audio/{id}`.
   - Gráficos de diagnóstico: **Método del Codo + Silhouette vs $K$**, **Varianza explicada por PCA**, **Tabla comparativa de algoritmos** y **Tarjetas de Perfiles Bioacústicos** con 3 prototipos reproducibles por clúster.
2. **Bloque en vivo dentro de `Identificar Ave` (`frontend/src/components/AudioDetector.jsx`):**
   - Al predecir un audio (subido o de muestra), junto al Top-5 supervisado aparece la tarjeta **"Perfil Acústico No Supervisado (Segunda Entrega)"** con el clúster asignado, centroide espectral, ritmo silábico y distancia al centroide.

## 3. Verificación Ejecutada tras la Última Edición

| Verificación Ejecutada | Resultado Real Observado |
|---|---|
| `.\.venv\Scripts\python.exe -m src.data.clean_csv` | Código 0 (`1,000` → `972` limpios, `39` especies, `27` *Mystery*, `1` ausente). |
| `.\.venv\Scripts\python.exe -u -m src.data.extract_spectrograms` | Código 0 (`968` grabaciones, `2,813` ventanas `64×173`, `4` errores MP3). |
| `.\.venv\Scripts\python.exe -u -m src.unsupervised.train_clustering` | Código 0 (`968×74`, 16 PCs `86.27%`, $K^*=4$, Silhouette `0.1365`, DB `2.1105`, CH `139.75`). |
| `TestClient(app)` sobre `/api/health`, `/api/metrics/overview`, `/api/unsupervised/status`, `/api/unsupervised/overview`, `/api/predict/sample/47585`, `/api/predict` | Todos HTTP **200** (`SAMPLE_PREDICT` y `UPLOAD_PREDICT` devolvieron *Asthenes dorbignyi* + `cluster_id: 2`). |
| `npm run build` en `frontend/` | Código 0 (`✓ 2000 modules transformed`, `✓ built in 19.61s`). |
