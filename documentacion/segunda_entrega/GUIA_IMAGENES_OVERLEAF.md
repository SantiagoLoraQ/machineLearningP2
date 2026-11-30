# Guía Completa de Figuras e Imágenes para Overleaf (Informe Consolidado Final)

Este documento detalla las **22 imágenes** referenciadas mediante `\imagenopcional{...}` en [`Informe_Consolidado_Final_UMSS.tex`](Informe_Consolidado_Final_UMSS.tex), divididas claramente entre:
1. **12 gráficas estadísticas y de análisis empírico (`stat01`–`stat12`)**, ya generadas automáticamente en `documentacion/figuras_overleaf/` a 300 DPI.
2. **10 capturas de pantalla del sistema y terminales (`fig1`–`fig10`)** que usted toma o reutiliza y sube a la raíz del proyecto en Overleaf.

---

## Parte 1: 12 Figuras Estadísticas y de Análisis Empírico (YA GENERADAS)

Todas fueron generadas directamente a partir de los archivos de auditoría, audios reales, pesos entrenados (`best_bird_cnn.pt`) y artefactos de clustering (`unsupervised_clustering.joblib`) ejecutando:

```powershell
.\.venv\Scripts\python.exe -u -m src.analysis.generate_report_figures
```

Ubicación local lista para subir a Overleaf: **`documentacion/figuras_overleaf/`**

| Archivo exacto para Overleaf (`\imagenopcional`) | Etapa / Momento | Cómo se obtuvo (Datos / Código) | Qué demuestra empíricamente en el informe |
|---|---|---|---|
| `stat01_auditoria_y_desbalance_pre_limpieza.png` | **Pre-limpieza y Pre-entrenamiento** | `audit_limpieza.json`, `dataset_stats.json`, `extraction_errors.json` | Muestra el embudo de auditoría (`1,000` $\to$ `-27` *Mystery* $\to$ `-1` `XC1630.mp3` $\to$ `972` limpios $\to$ `-4` corruptos $\to$ `968` válidos / `2,813` ventanas) y las barras apiladas A (`423`), B (`444`), C (`105`) en las 39 especies, justificando `WeightedRandomSampler`. |
| `stat02_distribucion_duraciones_y_vocalizaciones.png` | **EDA Pre-entrenamiento** | `dataset_limpio.csv` (`duracion_seg`, `tipo_vocalizacion_principal`, `sample_rate`, formatos) | Histograma logarítmico (`2.48 s` a `710.46 s`, mediana `35.91 s`, marca en ventana `4.0 s` y tope `60.0 s`), distribución de repertorio (`song=615`, `call=319`, otros `38`) y heterogeneidad de muestreo (`44.1 kHz=667`, `48 kHz=276` $\to$ `22,050 Hz`). |
| `stat03_cadena_procesamiento_senal_y_seleccion_energetica.png` | **Preprocesamiento de Señal 1D$\to$2D** | Audio real `XC1642` (*Asthenes dorbignyi*) mediante `load_and_standardize_audio`, pre-énfasis $0.95$, STFT lineal y `compute_mel_spectrogram_db` | Ilustra paso a paso: forma de onda 1D, selección energética Top-3 de ventanas de `4.0 s` ignorando silencios, espectrograma STFT lineal y tensor final **Mel-dB `(64 × 173)`** (`300–11,025 Hz`). |
| `stat04_mosaico_comparativo_especies_y_specaugment.png` | **Preprocesamiento + Regularización** | 4 tensores reales `.npy` (*Patagioenas plumbea*, *Stigmatura budytoides*, *Saltator aurantiirostris* Cal. A y *Asthenes dorbignyi* Cal. C) + transformaciones de `src/model/dataset.py` | Contrasta diferencias físicas armónicas entre especies graves, trinos, agudos y pistas ruidosas, junto con la secuencia real de aumento de datos (*Time Roll*, ganancia+ruido y **SpecAugment**). |
| `stat05_dinamica_convergencia_y_brecha_generalizacion.png` | **Post-entrenamiento Supervisado** | `artifacts/metrics/training_history.json` (30 épocas) | Evolución de `Train Loss`, `Val Window Loss`, `Val Recording Loss` y exactitudes hasta `*BEST*` en la época `28` (`val_loss = 1.4707`, `val_acc = 60.27%`), probando la ganancia de agregación multi-ventana y ausencia de sobreajuste severo. |
| `stat06_matriz_confusion_39x39_y_pares_criticos.png` | **Post-entrenamiento Supervisado** | `artifacts/metrics/confusion_matrix.json` (145 grabaciones de prueba) | Mapa de calor completo `39 × 39` con etiquetas taxonómicas y ranking de los pares más confundidos (*Cantorchilus guarayanus* $\to$ *Henicorhina leucophrys*, etc.). |
| `stat07_f1_por_especie_calibracion_y_topk.png` | **Post-entrenamiento Supervisado** | `classification_report.json`, `quality_error_analysis.json` + inferencia `best_bird_cnn.pt` sobre 429 ventanas de prueba | F1-Score ranqueado en las 39 especies (`F1 Macro = 0.6332`), curva exacta **Top-$k$ ($k=1\dots 10$: 65.52% a 92.41%)** frente al azar uniforme, y calibración Softmax (`67.18%` aciertos vs `38.13%` errores por calidad). |
| `stat08_correlacion_74_descriptores_y_cargas_pca.png` | **Pre-clustering No Supervisado** | `data/processed/unsupervised_features.csv` (`968 × 74` sin etiquetas) + `PCA` | Matriz de correlación de Pearson entre descriptores (probando colinealidad), Scree Plot (**16 PCs = 86.27% varianza**) y cargas absolutas dominantes de `PC1` (`22.91%`). |
| `stat09_experimentacion_empirica_k_y_sensibilidad_hdbscan.png` | **Prueba/Error e Hiperparámetros No Sup.** | `k_sweep` (`K=2..39`), rejilla empírica `HDBSCAN` (`PCA 16D/6D/4D` y `t-SNE 2D` × `mcs=6..20`) y `scipy.cluster.hierarchy.linkage('ward')` | Justifica empíricamente **$K^* = 4$** (Codo, Silueta `0.1365`, DB, CH), muestra el dendrograma Ward y prueba en grilla por qué `HDBSCAN` colapsa a `94.6%–100%` ruido en PCA 16D continuo. |
| `stat10_proyeccion_comparativa_pca_tsne_algoritmos.png` | **Post-entrenamiento No Supervisado** | `unsupervised_points.json` + `silhouette_samples` sobre PCA 16D | Compara visualmente PCA 2D (centroides), t-SNE 2D K-Means (con prototipos anotados `XC...`), t-SNE 2D Jerárquico Ward y diagrama de Silueta individual por clúster. |
| `stat11_distribuciones_fisicas_y_radar_morfotipos.png` | **Perfilamiento Bioacústico** | `unsupervised_features.csv` agrupado por `cluster_kmeans` + `unsupervised_overview.json` | Boxplots comparativos (`centroide kHz`, `planitud`, `tasa silábica Hz`, `rango dinámico dB`) y gráfico **Radar normalizado** mostrando la separación acústica de los 4 morfotipos (especialmente Clúster 3 tonal rápido). |
| `stat12_auditoria_cruzada_clusters_especies_calidad_cnn.png` | **Síntesis Cruzada (Entregas 1 × 2)** | `unsupervised_points.json` cruzado con `quality_error_analysis.json` (`145` muestras test) | Matriz de contingencia Top-15 especies $\times$ 4 clústeres (`NMI = 0.1454`), calidad A/B/C por clúster y **Accuracy de `BirdCNN2D` por morfotipo** (Clúster 2 ruidoso = `59.52%` vs Clúster 3 tonal = `67.29%` de confianza). |

---

## Parte 2: 10 Capturas de Pantalla del Sistema (Para Tomar / Reutilizar y Subir a Overleaf)

> **Nota:** Las capturas `fig1` a `fig5` son exactamente las mismas de la Primera Entrega (ya las tiene). La antigua `fig7_no_supervisado.png` ("Próximamente") se reemplaza por las capturas reales de la Segunda Entrega (`fig6`–`fig10`).

| Nombre exacto en LaTeX (`\imagenopcional`) | Dónde tomarla | Qué debe verse en la captura |
|---|---|---|
| `fig1_explorador_dataset.png` | *(Reutilizar Entrega 1)* Pestaña **Dataset** en React | Banner `1,000 → 972`, tarjetas KPI, gráficos de calidad A/B/C, vocalizaciones e histograma. |
| `fig2_terminal_clean_csv.png` | *(Reutilizar Entrega 1)* Terminal PowerShell (`clean_csv`) | Salida resumida de limpieza en consola. *(Puede actualizarse con la nueva salida seccionada si se desea).* |
| `fig3_terminal_spectrograms.png` | *(Reutilizar Entrega 1)* Terminal PowerShell (`extract_spectrograms`) | Conteo de `2,813` ventanas (`968` grabaciones) y `4` errores aislados. |
| `fig4_terminal_train.png` | *(Reutilizar Entrega 1)* Terminal PowerShell (`src.model.train`) | Épocas de entrenamiento y guardado de `*BEST*` en época `28`. |
| `fig5_metricas_modelo.png` | *(Actualizada con nuevos gráficos)* Pestaña **Modelo Supervisado (CNN)** | KPIs (`65.52%`, `81.38%`), curvas Loss/Acc, calidad A/B/C, los nuevos gráficos **Top-k / Calibración** y Matriz de Confusión `39×39`. |
| `fig6_identificar_ave.png` | *(Actualizar captura)* Pestaña **Identificar Ave** tras analizar un audio | Botones de archivo/micrófono, espectrograma Mel en dB, Top-5 Softmax **y la nueva tarjeta inferior «Perfil Acústico No Supervisado»**. |
| `fig7_colab_limpieza_notebooks.png` | *(Nueva)* VS Code / Jupyter abriendo `notebooks/01_Limpieza_y_Espectrogramas_Paso_a_Paso.ipynb` (o `clean_csv.py` con celdas `# %% [SECCIÓN ...]`) | Celdas ordenadas estilo Google Colab con salida del embudo de auditoría y gráfico incrustado. |
| `fig8_terminal_unsupervised.png` | *(Nueva)* Terminal PowerShell tras ejecutar `.\.venv\Scripts\python.exe -u -m src.unsupervised.train_clustering` | Consola mostrando `968 x 74`, PCA `16 (86.27%)`, `K-Means (K = 4)`, `Silhouette = 0.1365` y resumen de los 4 clústeres. |
| `fig9_unsupervised_mapa_tsne.png` | *(Nueva)* Pestaña **Modelo No Supervisado** (mitad superior) | KPIs no supervisados + **Mapa Acústico 2D t-SNE** con un punto seleccionado y su reproductor de audio activo abajo. |
| `fig10_unsupervised_perfiles.png` | *(Nueva)* Pestaña **Modelo No Supervisado** (mitad inferior) | Gráficos Codo/Silueta, PCA, tabla comparativa (K-Means vs Ward vs HDBSCAN vs K=39), los nuevos gráficos de **Huella Física / Calidad A-B-C** y tarjetas de prototipos con botón ▶. |
