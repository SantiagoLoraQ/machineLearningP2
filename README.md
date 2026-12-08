# Reconocimiento Acústico de Vocalizaciones de Aves de Bolivia (Entregas 1 y 2)

Sistema académico full-stack (**PyTorch + scikit-learn + FastAPI + React JS**) para la **Práctica del Segundo Parcial** de Machine Learning (UMSS — FCyT — Ingeniería de Sistemas).

Combina en una sola plataforma interactiva:
1. **Primera Entrega (Aprendizaje Profundo Supervisado):** Clasificación de **39 especies de aves de Bolivia** mediante la red **BirdCNN2D** (248,911 parámetros) entrenada sobre **2,813 espectrogramas de Mel (64×173 dB)**. Resultados verificados en prueba independiente (`145` grabaciones): **65.52% Accuracy**, **81.38% Top-3**, **87.59% Top-5** y **0.6332 F1-Macro**.
2. **Segunda Entrega (Aprendizaje No Supervisado):** Descubrimiento de **morfotipos bioacústicos** sin etiquetas mediante **74 descriptores físicos** (`968 × 74`), reducción **PCA (16 componentes, 86.27% varianza)**, proyección **t-SNE 2D** y comparativa **K-Means (K = 4, Silhouette = 0.1365)** vs. **Jerárquico Ward** vs. **HDBSCAN**, integrado en vivo a FastAPI y React.
3. **Interfaz de Análisis Enfocada y Comparativa:** Vistas independientes (una gráfica o tabla a la vez mediante menú lateral) para Dataset, Supervisado, No Supervisado y **Comparativa Supervisado vs. No Supervisado**.

> Para ubicar rápidamente cualquier archivo (limpieza, modelos, entrenamiento, gráficas o frontend), consulta [MAPA_DEL_PROYECTO.md](MAPA_DEL_PROYECTO.md).

---

## Estructura del Repositorio

```text
Sonidos de Aves/
├── MAPA_DEL_PROYECTO.md                    # Índice directo: ¿dónde está cada cosa?
├── LEEME_GUIA_EJECUCION.txt                # Guía rápida de ejecución para revisión
├── Audios/                                 # 972 audios originales por especie (preservado)
├── CSV/manifest_verificado.csv             # Manifiesto base (1,000 filas, preservado)
├── notebooks/
│   ├── 01_Limpieza_y_Espectrogramas_Paso_a_Paso.ipynb
│   └── 02_Modelo_No_Supervisado_Clustering.ipynb
├── data/
│   ├── processed/                          # dataset_limpio.csv, audit_limpieza.json, splits.csv, unsupervised_features.csv
│   └── spectrograms/                       # 2,813 archivos *.npy (64x173), extraction_errors.json
├── artifacts/
│   ├── models/                             # best_bird_cnn.pt, unsupervised_clustering.joblib, class_mapping.json
│   └── metrics/                            # test_metrics.json, unsupervised_overview.json, unsupervised_points.json
├── src/
│   ├── config.py                           # Única fuente de rutas portables (pathlib)
│   ├── limpieza/                           # limpiar_dataset.py, extraer_espectrogramas.py, extraer_rasgos_acusticos.py
│   ├── modelos/                            # cnn_supervisado.py, dataset_pytorch.py, clustering_no_supervisado.py
│   ├── entrenamiento/                      # entrenar_supervisado.py, evaluar_supervisado.py, entrenar_no_supervisado.py
│   └── graficas/                           # estilos.py, graficas_*.py, generar_todas.py (stat01..stat12)
├── backend/                                # API FastAPI (inferencia dual supervisada + no supervisada)
├── frontend/src/
│   ├── layout/                             # Header.jsx, AnalysisWorkbench.jsx
│   ├── detector/                           # AudioDetector.jsx
│   ├── graficas/                           # DatasetExplorer.jsx, ModelMetrics.jsx, UnsupervisedExplorer.jsx, ModelComparison.jsx
│   ├── api/                                # client.js
│   └── utils/                              # audioRecorder.js
└── documentacion/
    ├── Machine_Learning_P2.pdf             # Informe final Primera Entrega
    ├── primera_entrega/                    # Documentación Markdown Entrega 1
    ├── segunda_entrega/                    # Documentación Markdown Entrega 2 y LaTeX APA 7
    └── figuras_overleaf/                   # Figuras PNG (300 DPI) e Informe Consolidado
```

---

## Ejecución Rápida (Entorno Local Windows)

### 1. Instalar dependencias (si no existe `.venv` o `frontend/node_modules`)
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. Iniciar la Plataforma Web Completa
**Terminal 1 — Backend FastAPI:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
**Terminal 2 — Frontend React:**
```powershell
cd frontend
npm run dev
```
Abrir en el navegador: **http://127.0.0.1:5173**

### 3. Reproducir Etapas por Consola (Opcional)
Los modelos ya están entrenados y listos (`best_bird_cnn.pt` y `unsupervised_clustering.joblib`). Si se desea re-ejecutar alguna etapa paso a paso:
```powershell
.\.venv\Scripts\python.exe -m src.limpieza.limpiar_dataset
.\.venv\Scripts\python.exe -u -m src.limpieza.extraer_espectrogramas
.\.venv\Scripts\python.exe -u -m src.limpieza.extraer_rasgos_acusticos
.\.venv\Scripts\python.exe -u -m src.entrenamiento.entrenar_no_supervisado
.\.venv\Scripts\python.exe -u -m src.graficas.generar_todas
```
*(No es necesario reentrenar `src.entrenamiento.entrenar_supervisado`, pues `best_bird_cnn.pt` de la Primera Entrega ya está optimizado y validado).*
