# VI. Conclusiones y Trabajo Futuro

## Conclusiones

1. **Descubrimiento genuino sin fuga de etiquetas:** Al extraer 74 descriptores físicos (Mel sub-bandas, espectrales globales, MFCC y ritmo temporal) excluyendo por completo taxonomía, calidad y tipo de vocalización, el pipeline no supervisado redujo la dimensionalidad de 74 a **16 componentes principales (86.27% de varianza)** y descubrió **4 morfotipos bioacústicos interpretables** (`Silhouette = 0.1365`, `Davies-Bouldin = 2.1105`, `Calinski-Harabasz = 139.75`).
2. **Complementariedad entre paradigma supervisado y no supervisado:** Mientras la CNN 2D supervisada (`BirdCNN2D`) distingue identidades específicas de **39 especies** (`65.52%` Top-1 / `87.59%` Top-5), el clustering no supervisado revela agrupaciones físicas transversales a la taxonomía: destaca nítidamente un grupo de **silbidos tonales de ritmo rápido** (`Clúster 3`, $n=140$, planitud `0.1103`, tasa silábica `3.70 Hz`), un grupo de **emisiones agudas de alto rango dinámico** (`Clúster 0`, $n=184$, centroide `3.35 kHz`, `15.29 dB`) y la separación entre registros medios de canto pausado (`Clúster 1`, $n=309$) y grabaciones de campo con mayor componente ambiental (`Clúster 2`, $n=335$).
3. **Superioridad empírica de algoritmos particionales frente a densidad en espacio continuo:** En el subespacio PCA 16D, `HDBSCAN` clasifica los 968 registros como ruido continuo al no existir huecos de baja densidad absolutos entre especies próximas, demostrando por qué `K-Means (K = 4)` (`Silhouette = 0.1365`) y `Jerárquico Ward (K = 4)` (`Silhouette = 0.0857`) constituyen opciones adecuadas para segmentar paisajes sonoros continuos.
4. **Arquitectura modular y explicable estilo Colab:** La reorganización seccionada (`# %% [SECCIÓN ...]`) en limpieza, extracción y modelado, respaldada por dos notebooks con gráficos reales y la interfaz web unificada (`Identificar Ave` + `Modelo No Supervisado`), permite auditar, defender y ejecutar el sistema de principio a fin sin dependencias externas complejas ni rutas fijas heredadas.

## Recomendaciones Futuras

1. Explorar **autoencoders convolucionales** o *embeddings* no supervisados preentrenados (ej. representaciones latentes de la propia CNN sin capa densa final) como vector alternativo a los 74 descriptores manuales, buscando elevar el Silhouette Score en espacios no lineales.
2. Evaluar métricas híbridas (clustering semi-supervisado / etiquetado activo) sobre registros inicialmente descartados como *Mystery mystery* para descubrir posibles especies no catalogadas en reservas bolivianas.
3. Aplicar reducción de dimensionalidad no lineal **UMAP** en entornos Linux/Docker con compilación nativa, comparando la separación topológica frente a PCA 16D + t-SNE.
