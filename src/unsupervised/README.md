# Módulo de Aprendizaje No Supervisado (Segunda Entrega)

> **Estado:** Implementado — **Segunda Entrega**.

Este paquete complementa al clasificador supervisado `BirdCNN2D` (Primera Entrega) mediante un flujo completo de **Aprendizaje No Supervisado** sobre las vocalizaciones depuradas de aves de Bolivia.

## Módulos
- `features.py`: Extrae **74 descriptores bioacústicos sin etiquetas** (32 sub-bandas Mel, 10 rasgos espectrales globales, 26 MFCC/ΔMFCC y 6 métricas de ritmo y energía) a partir de los espectrogramas `(64, 173)` en `data/spectrograms/`.
- `train_clustering.py`: Estandariza los rasgos (`StandardScaler`), aplica reducción dimensional (`PCA` reteniendo $\ge 85\%$ de varianza y `t-SNE` 2D), realiza un barrido de $K \in \{2,\dots,39\}$ (Método del Codo y *Silhouette Score*) y compara **K-Means**, **Agrupamiento Jerárquico (Ward)** y **HDBSCAN**.

## Ejecución
```powershell
.\.venv\Scripts\python.exe -u -m src.unsupervised.features
.\.venv\Scripts\python.exe -u -m src.unsupervised.train_clustering
```
