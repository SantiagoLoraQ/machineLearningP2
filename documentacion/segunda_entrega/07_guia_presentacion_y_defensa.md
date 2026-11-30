# VII. Plan de Presentación y Guía de Defensa (Segunda Entrega)

Esta guía organiza de manera limpia la exposición oral y la demostración en vivo de la **Segunda Entrega (Aprendizaje No Supervisado)** ante la docente (Ing. Rodriguez Bilbao Erika Patricia), garantizando dominio tanto de la **limpieza de datos estilo Google Colab** como del **modelo no supervisado**.

---

## 1. Estructura y Distribución del Tiempo (Exposición de 10–12 minutos)

| Bloque | Tiempo | Enfoque Principal | Material de Apoyo en Vivo |
|---|---|---|---|
| **1. Contexto y Objetivos** | 1.5 min | Recordar brevemente la Entrega 1 (`BirdCNN2D`, 39 especies, 65.52%) y explicar el **porqué** del Aprendizaje No Supervisado (*morfotipos sin etiquetas*). | Diapositiva Objetivos + `02_objetivos_segunda_entrega.md` |
| **2. Limpieza y Espectrogramas (Estilo Colab)** | 3.0 min | Mostrar cómo `src/data/clean_csv.py` y `extract_spectrograms.py` están organizados en secciones `# %% [SECCIÓN 1..5]` igual que Colab: rutas portables, exclusión de `27` *Mystery*, `1` ausente (`XC1630.mp3`) → **972 limpios** → **968 extraídos / 2,813 ventanas** (`4` corruptos aislados). | Notebook `01_Limpieza_y_Espectrogramas_Paso_a_Paso.ipynb` (o secciones de `clean_csv.py`) |
| **3. Ingeniería de Rasgos y PCA / K óptimo** | 2.5 min | Explicar el vector de **74 rasgos sin etiquetas** (*Zero Label Leakage*), **PCA = 16 componentes (86.27%)**, Método del Codo y Silueta eligiendo **$K^* = 4$** (`0.1365`), y por qué **HDBSCAN** marca ruido continuo en 16D. | Notebook `02_Modelo_No_Supervisado_Clustering.ipynb` + pestaña web **Modelo No Supervisado** |
| **4. Resultados Bioacústicos y Demo Web en Vivo** | 3.5 min | Navegar el **Mapa t-SNE 2D** en la app React: hacer clic en prototipos de Clúster 0 (agudos 3.35 kHz) y Clúster 3 (silbidos tonales rápidos 3.70 Hz), **reproducir el audio** y probar **Identificar Ave** viendo predicción supervisada + asignación no supervisada simultánea. | `http://localhost:5173` (pestañas *Modelo No Supervisado* e *Identificar Ave*) |
| **5. Conclusiones y Preguntas** | 1.5 min | Diferencia entre 39 clases taxonómicas (Supervisado) vs. 4 regímenes físicos de sonido (No Supervisado). | `06_conclusiones_y_recomendaciones.md` |

---

## 2. Guion Paso a Paso de lo que se Muestra en la Defensa

### Paso A — Mostrar la Limpieza Seccionada (para demostrar dominio de datos)
1. Abrir `notebooks/01_Limpieza_y_Espectrogramas_Paso_a_Paso.ipynb` (o `src/data/clean_csv.py` en VS Code con sus celdas `# %% [SECCIÓN 1..5]`).
2. Destacar estas 4 ideas clave:
   - *“En la Sección 1 reemplazamos `/content/aves_bolivia_1000/...` de Colab por `pathlib` relativo, haciendo el proyecto ejecutable en cualquier máquina.”*
   - *“En la Sección 2 estandarizamos nombres de especies y convertimos las duraciones `MM:SS` a segundos.”*
   - *“En la Sección 3 aplicamos el filtro estricto: de **1,000** filas originales descartamos **27** `Mystery mystery` y **1** audio inexistente (`XC1630.mp3`), logrando **972 grabaciones** y eliminando 12 columnas crudas.”*
   - *“En la Sección 4 de extracción (`extract_spectrograms.py`), convertimos cada audio a 22,050 Hz mono y 3 ventanas de 4.0s en dB (`64×173`), aislando **4 archivos corruptos** y conservando **968 grabaciones** (2,813 espectrogramas) en partición 70/15/15 sin fuga.”*

### Paso B — Mostrar el Entrenamiento No Supervisado
1. Abrir `notebooks/02_Modelo_No_Supervisado_Clustering.ipynb` o ejecutar en terminal:
   ```powershell
   .\.venv\Scripts\python.exe -u -m src.unsupervised.train_clustering
   ```
2. Recalcar en voz alta:
   - **Cero fuga de etiquetas:** *“Las columnas `especie`, `calidad` y `tipo_vocalizacion` nunca entran a `StandardScaler`, `PCA`, `t-SNE` ni `K-Means`. Solo las usamos al final para calcular NMI y ARI post-hoc.”*
   - **PCA (16 componentes = 86.27%):** Comprime de 74 a 16 dimensiones reteniendo más del 85% de la información acústica.
   - **Comparativa real:** Mostrar en tabla cómo `K-Means (K=4)` obtiene Silhouette `0.1365`, mejor que `Jerárquico Ward (0.0857)`, mientras `HDBSCAN` confirma la naturaleza continua del paisaje sonoro.

### Paso C — Demo en Vivo en la Aplicación Web
1. Iniciar backend (`uvicorn backend.main:app --port 8000`) y frontend (`npm run dev` en `frontend/`).
2. Entrar a la pestaña **Modelo No Supervisado**:
   - En el **Mapa 2D t-SNE**, filtrar o hacer clic en puntos del **Clúster 3** (color violeta/naranja según paleta) y reproducir el audio (ej. *Stigmatura budytoides* o *Taraba major*) para que la docente escuche el **trino rápido tonal (3.70 Hz)**.
   - Comparar haciendo clic en un prototipo del **Clúster 0** (ej. *Troglodytes aedon* o *Saltator aurantiirostris*, agudo `3.35 kHz`) o **Clúster 1** (canto pausado).
3. Cambiar el selector **Colorear por** a `Calidad A/B/C (post-hoc)` para mostrar cómo el **Clúster 2** concentra mayor proporción de grabaciones B/C de campo con ruido ambiental sin que el modelo supiera la calidad.
4. Ir a **Identificar Ave**, seleccionar un audio del dataset (o subir uno), presionar **Analizar** y mostrar la integración completa: arriba la especie CNN 2D supervisada y abajo la tarjeta **Perfil Acústico No Supervisado**.

---

## 3. Banco de Preguntas Frecuentes del Tribunal (Q&A)

1. **¿Por qué eligieron $K = 4$ clústeres si tienen 39 especies?**
   > Porque en aprendizaje no supervisado los datos se agrupan por *similitud física de la señal* (frecuencia, ancho de banda, tonalidad y ritmo), no por nombre taxonómico. Con $K=4$ maximizamos el Silhouette Score (`0.1365`) en el rango interpretable de macro-gremios, obteniendo 4 regímenes acústicos claros. Además evaluamos explícitamente `K=39` en la tabla comparativa (`NMI = 0.4105`), demostrando por qué la clasificación fina a 39 especies requiere el modelo supervisado (`BirdCNN2D`).
2. **¿Cómo garantizan que el modelo no supervisado no hizo trampa usando la etiqueta `especie`?**
   > En `src/unsupervised/features.py` la matriz de entrada se construye exclusivamente con las 74 columnas numéricas definidas en `FEATURE_COLUMNS` (derivadas del espectrograma en decibelios `64×173`: 32 sub-bandas Mel, 10 estadísticos espectrales, 26 MFCC/Δ-MFCC y 6 métricas de ritmo). `StandardScaler`, `PCA`, `TSNE`, `KMeans`, `AgglomerativeClustering` y `HDBSCAN` solo reciben `df[FEATURE_COLUMNS]`. Las columnas taxonómicas solo se cruzan al final para reportes *post-hoc* (`NMI = 0.1454`, `ARI = 0.0229`).
3. **¿Por qué HDBSCAN reportó 0 clústeres (968 puntos como ruido) en la tabla comparativa?**
   > Porque HDBSCAN busca regiones densas separadas por vacíos casi absolutos de densidad en el espacio PCA de 16 dimensiones. Las vocalizaciones de campo reales presentan variación continua de timbre y ruido de fondo, generando un continuo topológico sin islas vacías estrictas; incluir ese resultado empírico valida por qué los algoritmos particionales (`K-Means`) son los adecuados para este corpus.
4. **¿Qué representa un valor de Silhouette de 0.1365?**
   > En bioacústica de grabaciones de campo (*Xeno-canto*), es normal que los límites entre morfotipos no sean esferas disjuntas como en datasets sintéticos (`0.7+`), debido a la superposición de bandas de frecuencia entre aves y ruido ambiental. Un Silhouette positivo con Calinski-Harabasz de `139.75` y perfiles físicos estadísticamente diferenciados (ej. tasa silábica `3.70 Hz` vs `1.52 Hz`, planitud `0.1103` vs `0.2351`) confirma estructura acústica real.
5. **¿El modelo supervisado de la Primera Entrega se vio afectado?**
   > En absoluto. Se preservó íntegramente `artifacts/models/best_bird_cnn.pt` (`65.52%` Test Accuracy, `81.38%` Top-3, `87.59%` Top-5, `0.6332` F1-Macro) y la partición determinista con `RANDOM_SEED = 42`. Ahora ambos paradigmas conviven en un mismo sistema de inferencia dual.
