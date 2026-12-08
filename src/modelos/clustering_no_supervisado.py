"""Definición del modelo y métricas de Aprendizaje No Supervisado.

Agrupa los constructores de reducción dimensional (PCA y t-SNE),
los algoritmos de clustering (K-Means, Jerárquico Ward y HDBSCAN),
las métricas de validación interna y post-hoc, y la caracterización
bioacústica de los clústeres descubiertos.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from src.config import RANDOM_SEED

K_CANDIDATES: list[int] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 39]

UNSUPERVISED_STATUS: dict[str, Any] = {
    "status": "ready",
    "implemented": True,
    "delivery": "Segunda Entrega",
    "title": "Aprendizaje No Supervisado: Descubrimiento de Perfiles Bioacústicos",
    "description": (
        "Módulo implementado para la Segunda Entrega: extrae 74 descriptores "
        "espectrales, cepstrales y rítmicos sin utilizar etiquetas, aplica PCA y "
        "t-SNE, y compara K-Means, Agrupamiento Jerárquico (Ward) y HDBSCAN "
        "para descubrir gremios acústicos en la avifauna de Bolivia."
    ),
    "module_directory": "src/modelos/clustering_no_supervisado.py",
    "implemented_components": [
        "Extracción de 74 descriptores acústicos sin etiquetas (src/limpieza/extraer_rasgos_acusticos.py)",
        "Definición de PCA, t-SNE, K-Means, Ward y HDBSCAN (src/modelos/clustering_no_supervisado.py)",
        "Barrido de K y entrenamiento no supervisado (src/entrenamiento/entrenar_no_supervisado.py)",
        "Mapa 2D interactivo, perfiles bioacústicos y comparativa en React/FastAPI",
    ],
}


def build_pca_reducer(n_components: int | None = None, random_state: int = RANDOM_SEED) -> PCA:
    """Construye el reductor lineal PCA reproducible."""
    return PCA(n_components=n_components, random_state=random_state)


def build_tsne_projector(
    perplexity: float = 30.0,
    random_state: int = RANDOM_SEED,
) -> TSNE:
    """Construye el proyector no lineal t-SNE 2D."""
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )


def build_kmeans_model(
    n_clusters: int,
    n_init: int = 20,
    random_state: int = RANDOM_SEED,
) -> KMeans:
    """Construye el modelo particional K-Means."""
    return KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)


def build_ward_model(n_clusters: int) -> AgglomerativeClustering:
    """Construye el modelo aglomerativo jerárquico con enlace Ward."""
    return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")


def build_hdbscan_model(
    min_cluster_size: int = 12,
    min_samples: int = 5,
) -> HDBSCAN:
    """Construye el modelo basado en densidad HDBSCAN."""
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)


def compute_internal_metrics(
    x_space: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float | None]:
    """Calcula Silhouette, Davies-Bouldin y Calinski-Harabasz ignorando ruido (-1)."""
    mask = labels != -1
    valid_x = x_space[mask]
    valid_labels = labels[mask]
    unique_clusters = np.unique(valid_labels)
    if len(unique_clusters) < 2 or len(valid_x) <= len(unique_clusters):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {
        "silhouette": round(float(silhouette_score(valid_x, valid_labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(valid_x, valid_labels)), 4),
        "calinski_harabasz": round(
            float(calinski_harabasz_score(valid_x, valid_labels)), 2
        ),
    }


def compute_posthoc_external_metrics(
    labels: np.ndarray,
    df: pd.DataFrame,
) -> dict[str, float]:
    """Evalúa alineación post-hoc frente a especie y vocalización (solo análisis)."""
    sp_true = df["especie"].tolist()
    voc_true = df["tipo_vocalizacion_principal"].tolist()
    return {
        "nmi_species": round(float(normalized_mutual_info_score(sp_true, labels)), 4),
        "ari_species": round(float(adjusted_rand_score(sp_true, labels)), 4),
        "homogeneity_species": round(float(homogeneity_score(sp_true, labels)), 4),
        "completeness_species": round(float(completeness_score(sp_true, labels)), 4),
        "nmi_vocalization": round(
            float(normalized_mutual_info_score(voc_true, labels)), 4
        ),
    }


def describe_cluster_bioacoustics(
    cid: int,
    sub_df: pd.DataFrame,
    global_means: dict[str, float],
) -> str:
    """Genera una etiqueta bioacústica interpretable a partir de promedios físicos."""
    c_khz = float(sub_df["centroid_khz_mean"].mean())
    flat = float(sub_df["flatness_mean"].mean())
    syl = float(sub_df["syllable_rate_hz"].mean())

    if c_khz >= global_means["centroid_khz_mean"] + 0.35:
        pitch_desc = "Registro agudo"
    elif c_khz <= global_means["centroid_khz_mean"] - 0.35:
        pitch_desc = "Registro grave"
    else:
        pitch_desc = "Registro medio"

    if flat <= global_means["flatness_mean"] * 0.88:
        tone_desc = "silbidos tonales"
    elif flat >= global_means["flatness_mean"] * 1.12:
        tone_desc = "banda ancha / trinos densos"
    else:
        tone_desc = "estructura armónica mixta"

    if syl >= global_means["syllable_rate_hz"] * 1.15:
        rhythm_desc = "ritmo rápido"
    elif syl <= global_means["syllable_rate_hz"] * 0.85:
        rhythm_desc = "emisión pausada"
    else:
        rhythm_desc = "cadencia moderada"

    return f"Clúster {cid}: {pitch_desc}, {tone_desc} ({rhythm_desc})"
