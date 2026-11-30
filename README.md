# Reconocimiento Acústico de Vocalizaciones de Aves de Bolivia (Entregas 1 y 2)

Sistema académico full-stack (**PyTorch + scikit-learn + FastAPI + React JS**) para la **Práctica del Segundo Parcial** de Machine Learning (UMSS — FCyT — Ingeniería de Sistemas).

Combina en una sola plataforma interactiva:
1. **Primera Entrega (Aprendizaje Profundo Supervisado):** Clasificación de **39 especies de aves de Bolivia** mediante la red **BirdCNN2D** (248,911 parámetros) entrenada sobre **2,813 espectrogramas de Mel (64×173 dB)**. Resultados verificados en prueba independiente (`145` grabaciones): **65.52% Accuracy**, **81.38% Top-3**, **87.59% Top-5** y **0.6332 F1-Macro**.
2. **Segunda Entrega (Aprendizaje No Supervisado):** Descubrimiento de **morfotipos bioacústicos** sin etiquetas mediante **74 descriptores físicos** (`968 × 74`), reducción **PCA (16 componentes, 86.27% varianza)**, proyección **t-SNE 2D** y comparativa **K-Means (K = 4, Silhouette = 0.1365)** vs. **Jerárquico Ward** vs. **HDBSCAN**, integrado en vivo a FastAPI y React.
3. **Flujo Seccionado Estilo Google Colab:** Scripts de limpieza (`src/data/clean_csv.py`), extracción espectral (`src/data/extract_spectrograms.py`) y modelado no supervisado (`src/unsupervised/`) organizados en bloques `# %% [SECCIÓN ...]` junto con **dos notebooks Jupyter ejecutables** en `notebooks/`.

---

## Estructura del Repositorio

```text
Sonidos de Aves/
├── Audios/                                 # 972 audios originales por especie (preservado)
├── CSV/manifest_verificado.csv             # Manifiesto base (1,000 filas, preservado)
├── LEEME_GUIA_EJECUCION.txt                # Guía rápida de ejecución para revisión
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
│   ├── data/
│   │   ├── clean_csv.py                    # [SECCIÓN 1..5] Auditoría y limpieza 1,000 -> 972
│   │   └── extract_spectrograms.py         # [SECCIÓN 1..6] Mel 64x173 y split sin fuga 972 -> 968
│   ├── model/                              # BirdCNN2D, entrenamiento y evaluación supervisada
│   └── unsupervised/                       # [SECCIÓN 1..6] 74 descriptores, PCA, t-SNE, K-Means/Ward/HDBSCAN
├── backend/                                # API FastAPI (inferencia dual supervisada + no supervisada)
├── frontend/                               # Aplicación React + Vite (tema clásico verde Claro/Oscuro)
└── documentacion/
    ├── Machine_Learning_P2.pdf             # Informe final Primera Entrega
    ├── primera_entrega/                    # Documentación Markdown Entrega 1
    └── segunda_entrega/                    # Documentación Markdown Entrega 2, LaTeX APA 7 y Guía de Defensa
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

### 3. Reproducir Flujo Seccionado por Consola (Opcional)
Los modelos ya están entrenados y listos (`best_bird_cnn.pt` y `unsupervised_clustering.joblib`). Si se desea re-ejecutar limpieza, espectrogramas o clustering no supervisado paso a paso:
```powershell
.\.venv\Scripts\python.exe -m src.data.clean_csv
.\.venv\Scripts\python.exe -u -m src.data.extract_spectrograms
.\.venv\Scripts\python.exe -u -m src.unsupervised.train_clustering
```
*(No es necesario reentrenar `src.model.train`, pues `best_bird_cnn.pt` de la Primera Entrega ya está optimizado y validado).*
