# IV. Ingeniería del Modelo No Supervisado

## 1. Vectorización Bioacústica sin Etiquetas (`src/unsupervised/features.py`)

El módulo `src/unsupervised/features.py` lee exclusivamente los espectrogramas en decibelios (`64 × 173`) ya extraídos para cada una de las **968 grabaciones válidas** (`2,813` ventanas promediadas por grabación), agregando sus ventanas sin acceder jamás a `especie`, `calidad` ni `tipo_vocalizacion`. Se calculan **74 atributos físicos continuos**:

| Grupo de Descriptores | Dimensión | Qué Mide Físicamente |
|---|---|---|
| **Perfil Mel en 16 sub-bandas** (media y desviación) | **32** | Distribución energética de graves (`~300 Hz`) a agudos (`~11 kHz`) |
| **Estadísticos espectrales globales** (media y desv.) | **10** | Centroide espectral (kHz), ancho de banda (kHz), *rolloff* 85% (kHz), planitud (*flatness*) y flujo espectral (*flux*) |
| **Timbre cepstral (MFCC 1–13 y Δ-MFCC)** | **26** | Envolvente espectral del tracto/siringe aviar y su variabilidad temporal |
| **Dinámica energética y ritmo temporal** | **6** | Energía dB media/desv., rango dinámico (dB), proporción de frames activos, tasa silábica estimada (`Hz`) y entropía temporal |
| **Total vectorizado (`unsupervised_features.csv`)** | **74** | Matriz limpia `968 × 74` con **0 valores nulos** |

## 2. Reducción Dimensional: PCA y t-SNE (`src/unsupervised/train_clustering.py`)

1. **Escalado Z (`StandardScaler`):** Nivelación de media 0 y varianza unitaria sobre los 74 rasgos para evitar que descriptores en Hertz/dB dominen por escala.
2. **Análisis de Componentes Principales (PCA):** Retención automática del umbral de varianza acumulada $\ge 85\%$, dando lugar a **16 componentes principales que conservan exactamente el 86.27% de la varianza total** (PC1 = `22.91%`, PC2 = `14.65%`, PC3 = `9.66%`, PC4 = `7.44%`).
3. **Proyección t-SNE 2D (`perplexity=30`, `init='pca'`, `random_state=42`):** Mapas bidimensionales no lineales exclusivos para visualización e inspección auditiva en la interfaz web; el entrenamiento de los clústeres ocurre en el espacio **PCA 16D** para no distorsionar distancias métricas.

## 3. Selección de $K$ Óptimo y Comparativa de Algoritmos

El barrido sistemático de $K \in \{2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 39\}$ mostró que dentro del rango interpretable de macro-gremios bioacústicos ($K \in [4, 8]$), **$K^* = 4$** maximiza el Coeficiente de Silueta (**0.1365**), con Inercia **43,065.75**, Índice de Davies-Bouldin **2.1105** y Calinski-Harabasz **139.75**.

| Algoritmo Evaluado | Clústeres | Ruido | Silhouette ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-H. ($\uparrow$) | NMI Especie | ARI Especie | NMI Vocaliz. |
|---|---|---|---|---|---|---|---|---|
| **K-Means ($K = 4$, Principal)** | 4 | 0 | **0.1365** | **2.1105** | **139.75** | 0.1454 | 0.0229 | 0.0385 |
| Jerárquico Ward ($K = 4$) | 4 | 0 | 0.0857 | 2.6031 | 108.47 | 0.1512 | 0.0281 | 0.0415 |
| HDBSCAN (`min_cluster_size=12`) | 0 | 968 | — | — | — | 0.0000 | 0.0000 | 0.0000 |
| K-Means ($K = 39$ especies) | 39 | 0 | 0.1012 | 1.7505 | 41.66 | 0.4105 | 0.0953 | 0.0822 |

**Interpretación científica clave:**
- **¿Por qué HDBSCAN marca 968 puntos como ruido en 16D?** En un espacio bioacústico continuo de 16 dimensiones, las vocalizaciones reales forman un continuo acústico sin islas vacías estrictamente separadas, sufriendo la maldición de la dimensionalidad euclidiana para métodos basados exclusivamente en densidad. Por ello, los métodos particionales (**K-Means**) y aglomerativos (**Ward**) son sustancialmente más efectivos.
- **¿Por qué `NMI vs Especie` es `0.1454` con $K=4$ y sube a `0.4105` con $K=39$?** Porque con 4 grandes regímenes no se busca clasificar 39 nombres taxonómicos (tarea del modelo supervisado), sino descubrir **4 familias físicas de sonido**: dos especies taxonómicamente lejanas pueden emitir silbidos tonales rápidos similares y converger en el mismo morfotipo.

## 4. Perfiles Bioacústicos Descubiertos (`K = 4`)

| Clúster | Tamaño | Centroide | Ancho Banda | Planitud | Tasa Silábica | Rango Dinám. | Interpretación y Especies Frecuentes (Post-Hoc) |
|---|---|---|---|---|---|---|---|
| **Clúster 0** | 184 (19.01%) | **3.35 kHz** | 1.32 kHz | 0.2351 | 1.82 Hz | **15.29 dB** | **Registro agudo, estructura armónica mixta (emisión pausada).** Alto rango dinámico (60.3% calidad A). Ej.: *Saltator aurantiirostris*, *Myrmophylax atrothorax*, *Pyrrhura molinae*. |
| **Clúster 1** | 309 (31.92%) | **2.43 kHz** | 1.16 kHz | 0.2261 | 1.52 Hz | 8.18 dB | **Registro medio, estructura armónica mixta (emisión pausada).** Predominan cantos pausados de sotobosque/monte. Ej.: *Grallaria erythrotis*, *Sciaphylax hemimelaena*, *Patagioenas plumbea*. |
| **Clúster 2** | 335 (34.61%) | 2.57 kHz | 1.31 kHz | 0.2308 | 2.31 Hz | **6.99 dB** | **Registro medio, estructura armónica mixta (cadencia moderada).** Agrupa grabaciones de campo con mayor ruido/banda ancha (197 B, 67 C). Ej.: *Asthenes dorbignyi*, *Sittasomus griseicapillus*, *Scytalopus zimmeri*. |
| **Clúster 3** | 140 (14.46%) | 2.60 kHz | **0.89 kHz** | **0.1103** | **3.70 Hz** | 11.43 dB | **Registro medio, silbidos tonales (ritmo rápido).** Banda muy estrecha, bajísima planitud (tonos puros) y altísima cadencia silábica (112 `song`). Ej.: *Taraba major*, *Stigmatura budytoides*, *Campylorhynchus turdinus*. |
