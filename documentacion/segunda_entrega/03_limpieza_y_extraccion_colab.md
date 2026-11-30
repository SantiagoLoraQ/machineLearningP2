# III. Reorganización Estilo Google Colab: Limpieza y Extracción de Espectrogramas

Uno de los requisitos centrales de la Segunda Entrega fue presentar el flujo de **limpieza del dataset** y **extracción de espectrogramas de Mel** de forma transparente, modular y visualmente seccionada como un cuaderno de **Google Colab**, facilitando su explicación paso a paso ante el tribunal.

## 1. Seccionamiento en `src/data/clean_csv.py`

El script incorpora bloques explícitos `# %% [SECCIÓN 1]` a `# %% [SECCIÓN 5]` ejecutables tanto como módulo CLI (`python -m src.data.clean_csv`) como por celdas en VS Code / Colab:

| Sección | Propósito y Operaciones Clave | Resultado Observable |
|---|---|---|
| **SECCIÓN 1** | Configuración portable con `pathlib` (`RAW_CSV_PATH`, `AUDIOS_DIR`) e importación de dependencias. | Cero rutas fijas `/content/...`; funciona igual en Windows, Linux o Colab. |
| **SECCIÓN 2** | Normalización de textos (`especie`, `calidad`, `tipo_vocalizacion`), conversión de duraciones `MM:SS` a segundos (`duracion_seg`) y cálculo de rutas portables `Audios/<Especie>/XC<id>.<ext>`. | Se corrigen y recalculan `duracion_seg` frente a los formatos heterogéneos del manifiesto (6 ajustes). |
| **SECCIÓN 3** | Carga de `manifest_verificado.csv` (1,000 filas), exclusión de registros indeterminados `Mystery mystery`, deduplicación por `id` y verificación física de existencia de cada audio en disco. | 1,000 originales → `-27` `Mystery mystery` → `-0` duplicados → `-1` ausente (`XC1630.mp3`, *Patagioenas plumbea*) → **972 grabaciones válidas** (39 especies). |
| **SECCIÓN 4** | Eliminación de 12 columnas crudas irrelevantes o con rutas locales heredadas, exportación de `dataset_limpio.csv`, `audit_limpieza.json` y `dataset_stats.json`. | Distribución exacta por calidad: Calidad A = **423**, Calidad B = **444**, Calidad C = **105** (`total = 972`). |
| **SECCIÓN 5** | Bloque principal `if __name__ == "__main__":` con reporte resumido tipo embudo en consola para verificación inmediata. | Traza limpia en consola lista para demostración. |

## 2. Seccionamiento en `src/data/extract_spectrograms.py`

Dividido en `# %% [SECCIÓN 1]` a `# %% [SECCIÓN 6]`:

- **SECCIÓN 1:** Parámetros bioacústicos fijos (`22,050 Hz` mono, ventanas de `4.0 s`, `N_MELS=64`, `N_FFT=1024`, `HOP_LENGTH=512`, banda `300 Hz – 11,025 Hz`, matriz resultante `64 × 173`).
- **SECCIÓN 2:** Carga y estandarización de audio con `soundfile` + remuestreo `scipy.signal.resample_poly`, recorte de silencios extremos y aislamiento seguro de errores de decodificación.
- **SECCIÓN 3:** Banco de filtros Mel triangular (`64` bandas) y conversión a potencia en decibelios (`spectrogram_db`) manteniendo coherencia espectral con el entrenamiento supervisado.
- **SECCIÓN 4:** Selección energética multi-ventana (`MAX_WINDOWS_PER_AUDIO = 3`) y partición estratificada **70% / 15% / 15% por grabación** (`RANDOM_SEED = 42`), previniendo toda fuga de ventanas entre entrenamiento, validación y prueba.
- **SECCIÓN 5:** Extracción en lote a `data/spectrograms/*.npy`, generando **2,813 espectrogramas** (`train: 1,956`, `val: 428`, `test: 429`) sobre **968 grabaciones decodificables** y aislando **4 audios MP3 corruptos** (`XC1702.mp3`, `XC2540.mp3`, `XC2541.mp3`, `XC1837.mp3`) en `data/spectrograms/extraction_errors.json`.
- **SECCIÓN 6:** Resumen tabular de salida.

## 3. Notebooks Interactivos Generados (`notebooks/`)

Para presentar sin fricción durante la defensa (con gráficos reales pre-renderizados), se generaron dos cuadernos compatibles con Colab/Jupyter:
- `notebooks/01_Limpieza_y_Espectrogramas_Paso_a_Paso.ipynb` (10 celdas, embudo visual de auditoría, distribución de calidad A/B/C, espectrogramas de Mel reales y balance de particiones).
- `notebooks/02_Modelo_No_Supervisado_Clustering.ipynb` (10 celdas, varianza acumulada PCA, método del codo y silueta, comparativa K-Means vs Ward vs HDBSCAN, mapa 2D t-SNE y perfiles físicos de clúster).
