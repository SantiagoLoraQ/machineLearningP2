"""Entrenamiento y evaluación del modelo de Aprendizaje No Supervisado (estilo Colab).

Aplica escalado estándar, reducción dimensional (PCA y t-SNE), selección de K
mediante Método del Codo y Silhouette Score, y compara K-Means, Agrupamiento
Jerárquico (Ward) y HDBSCAN sobre 74 descriptores bioacústicos sin etiquetas.

Uso:
    python -u -m src.unsupervised.train_clustering
"""

from __future__ import annotations

# %% [SECCIÓN 1] Importaciones, carga de descriptores y estandarización sin etiquetas
# Separa estrictamente los 74 rasgos numéricos de las columnas de metadatos.
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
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
from sklearn.preprocessing import StandardScaler

from src.config import (
    RANDOM_SEED,
    UNSUPERVISED_FEATURES_PATH,
    UNSUPERVISED_MODEL_PATH,
    UNSUPERVISED_OVERVIEW_PATH,
    UNSUPERVISED_POINTS_PATH,
    ensure_directories,
    to_project_relative_posix,
)
from src.unsupervised.features import FEATURE_COLUMNS, extract_all_unsupervised_features

K_CANDIDATES = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 39]


def _safe_internal_metrics(
    x_space: np.ndarray, labels: np.ndarray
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


def _posthoc_external_metrics(
    labels: np.ndarray, df: pd.DataFrame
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


def _describe_cluster_bioacoustics(
    cid: int,
    sub_df: pd.DataFrame,
    global_means: dict[str, float],
) -> str:
    """Genera una etiqueta bioacústica interpretable a partir de promedios físicos."""
    c_khz = float(sub_df["centroid_khz_mean"].mean())
    flat = float(sub_df["flatness_mean"].mean())
    syl = float(sub_df["syllable_rate_hz"].mean())

    # Clasificar altura tonal relativa al promedio del corpus
    if c_khz >= global_means["centroid_khz_mean"] + 0.35:
        pitch_desc = "Registro agudo"
    elif c_khz <= global_means["centroid_khz_mean"] - 0.35:
        pitch_desc = "Registro grave"
    else:
        pitch_desc = "Registro medio"

    # Clasificar pureza tonal vs banda ancha / ruido armónico
    if flat <= global_means["flatness_mean"] * 0.88:
        tone_desc = "silbidos tonales"
    elif flat >= global_means["flatness_mean"] * 1.12:
        tone_desc = "banda ancha / trinos densos"
    else:
        tone_desc = "estructura armónica mixta"

    # Clasificar ritmo temporal
    if syl >= global_means["syllable_rate_hz"] * 1.15:
        rhythm_desc = "ritmo rápido"
    elif syl <= global_means["syllable_rate_hz"] * 0.85:
        rhythm_desc = "emisión pausada"
    else:
        rhythm_desc = "cadencia moderada"

    return f"Clúster {cid}: {pitch_desc}, {tone_desc} ({rhythm_desc})"


def train_unsupervised_pipeline(
    features_path: Path = UNSUPERVISED_FEATURES_PATH,
    model_path: Path = UNSUPERVISED_MODEL_PATH,
    overview_path: Path = UNSUPERVISED_OVERVIEW_PATH,
    points_path: Path = UNSUPERVISED_POINTS_PATH,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de reducción dimensional y clustering."""
    ensure_directories()
    if not features_path.exists():
        df = extract_all_unsupervised_features(output_path=features_path)
    else:
        df = pd.read_csv(features_path, dtype={"id": str})

    # Matriz pura de rasgos sin etiquetas (968 x 74)
    x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    # %% [SECCIÓN 2] Reducción dimensional con PCA y proyección 2D con t-SNE
    # Retiene >= 85% de varianza (entre 8 y 20 componentes) y genera mapa 2D para inspección.
    pca_full = PCA(random_state=RANDOM_SEED)
    pca_full.fit(x_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    idx_85 = int(np.argmax(cum_var >= 0.85)) + 1
    n_pca = int(np.clip(idx_85, 8, 20))

    pca = PCA(n_components=n_pca, random_state=RANDOM_SEED)
    x_pca = pca.fit_transform(x_scaled)

    pca_variance_curve = [
        {
            "component": f"PC{i + 1}",
            "component_idx": i + 1,
            "explained_pct": round(float(pca_full.explained_variance_ratio_[i] * 100.0), 2),
            "cumulative_pct": round(float(cum_var[i] * 100.0), 2),
        }
        for i in range(min(15, len(cum_var)))
    ]

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_SEED,
    )
    x_tsne = tsne.fit_transform(x_pca)

    # %% [SECCIÓN 3] Barrido de K: Método del Codo (Inercia) y Silhouette Score
    # Evalúa particiones de K=2 a K=39 y elige el K* óptimo en gremios acústicos [4..8].
    k_sweep: list[dict[str, Any]] = []
    for k in K_CANDIDATES:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
        lbls = km.fit_predict(x_pca)
        metrics = _safe_internal_metrics(x_pca, lbls)
        k_sweep.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette": metrics["silhouette"],
                "davies_bouldin": metrics["davies_bouldin"],
                "calinski_harabasz": metrics["calinski_harabasz"],
            }
        )

    interpretable_candidates = [
        item for item in k_sweep if 4 <= item["k"] <= 8 and item["silhouette"] is not None
    ]
    best_k_entry = max(interpretable_candidates, key=lambda item: float(item["silhouette"]))
    optimal_k = int(best_k_entry["k"])

    # %% [SECCIÓN 4] Comparación de algoritmos: K-Means, Ward (Jerárquico), HDBSCAN y K=39
    # Ajusta cada algoritmo en el espacio PCA y compara métricas internas y post-hoc.
    kmeans_opt = KMeans(n_clusters=optimal_k, n_init=20, random_state=RANDOM_SEED)
    labels_kmeans_opt = kmeans_opt.fit_predict(x_pca)

    ward_opt = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    labels_ward_opt = ward_opt.fit_predict(x_pca)

    hdbscan_model = HDBSCAN(min_cluster_size=12, min_samples=5)
    labels_hdbscan = hdbscan_model.fit_predict(x_pca)

    kmeans_39 = KMeans(n_clusters=39, n_init=20, random_state=RANDOM_SEED)
    labels_kmeans_39 = kmeans_39.fit_predict(x_pca)

    hdb_clusters = len([c for c in set(labels_hdbscan.tolist()) if c != -1])
    hdb_noise = int(np.sum(labels_hdbscan == -1))

    algorithm_comparison = [
        {
            "id": "kmeans_opt",
            "name": f"K-Means (K = {optimal_k})",
            "family": "Particional (Centroides)",
            "clusters_found": optimal_k,
            "noise_points": 0,
            **_safe_internal_metrics(x_pca, labels_kmeans_opt),
            **_posthoc_external_metrics(labels_kmeans_opt, df),
            "is_primary": True,
        },
        {
            "id": "ward_opt",
            "name": f"Jerárquico Ward (K = {optimal_k})",
            "family": "Aglomerativo Jerárquico",
            "clusters_found": optimal_k,
            "noise_points": 0,
            **_safe_internal_metrics(x_pca, labels_ward_opt),
            **_posthoc_external_metrics(labels_ward_opt, df),
            "is_primary": False,
        },
        {
            "id": "hdbscan",
            "name": "HDBSCAN (Basado en Densidad)",
            "family": "Densidad Automática",
            "clusters_found": hdb_clusters,
            "noise_points": hdb_noise,
            **_safe_internal_metrics(x_pca, labels_hdbscan),
            **_posthoc_external_metrics(labels_hdbscan, df),
            "is_primary": False,
        },
        {
            "id": "kmeans_39",
            "name": "K-Means (K = 39 especies)",
            "family": "Comparativa Taxonómica",
            "clusters_found": 39,
            "noise_points": 0,
            **_safe_internal_metrics(x_pca, labels_kmeans_39),
            **_posthoc_external_metrics(labels_kmeans_39, df),
            "is_primary": False,
        },
    ]

    # %% [SECCIÓN 5] Caracterización bioacústica y prototipos por clúster (K-Means óptimo)
    # Calcula promedios físicos, especies predominantes post-hoc y 3 grabaciones centrales.
    df_work = df.copy()
    df_work["cluster_kmeans"] = labels_kmeans_opt
    df_work["cluster_ward"] = labels_ward_opt
    df_work["cluster_hdbscan"] = labels_hdbscan
    df_work["pc1"] = np.round(x_pca[:, 0], 4)
    df_work["pc2"] = np.round(x_pca[:, 1], 4)
    df_work["tsne1"] = np.round(x_tsne[:, 0], 4)
    df_work["tsne2"] = np.round(x_tsne[:, 1], 4)

    centroids = kmeans_opt.cluster_centers_
    dists_to_own = np.linalg.norm(x_pca - centroids[labels_kmeans_opt], axis=1)
    df_work["distance_to_centroid"] = np.round(dists_to_own, 4)

    global_means = {
        "centroid_khz_mean": float(df_work["centroid_khz_mean"].mean()),
        "flatness_mean": float(df_work["flatness_mean"].mean()),
        "syllable_rate_hz": float(df_work["syllable_rate_hz"].mean()),
    }

    cluster_profiles: list[dict[str, Any]] = []
    cluster_labels_map: dict[int, str] = {}

    for cid in range(optimal_k):
        sub = df_work[df_work["cluster_kmeans"] == cid].copy()
        label = _describe_cluster_bioacoustics(cid, sub, global_means)
        cluster_labels_map[cid] = label

        top_species_counts = Counter(sub["especie"].tolist()).most_common(5)
        voc_dist = dict(Counter(sub["tipo_vocalizacion_principal"].tolist()))
        qual_dist = {k: int((sub["calidad"] == k).sum()) for k in ("A", "B", "C")}

        prototypes_df = sub.sort_values("distance_to_centroid", ascending=True).head(3)
        prototypes = [
            {
                "id": str(r["id"]),
                "especie": str(r["especie"]),
                "tipo_vocalizacion": str(r["tipo_vocalizacion_principal"]),
                "calidad": str(r["calidad"]),
                "duracion_seg": float(r["duracion_seg"]),
                "distance": round(float(r["distance_to_centroid"]), 4),
            }
            for _, r in prototypes_df.iterrows()
        ]

        cluster_profiles.append(
            {
                "cluster_id": cid,
                "label": label,
                "size": int(len(sub)),
                "percentage": round(float(len(sub) * 100.0 / len(df_work)), 2),
                "acoustic_means": {
                    "centroid_khz": round(float(sub["centroid_khz_mean"].mean()), 2),
                    "bandwidth_khz": round(float(sub["bandwidth_khz_mean"].mean()), 2),
                    "rolloff85_khz": round(float(sub["rolloff85_khz_mean"].mean()), 2),
                    "flatness": round(float(sub["flatness_mean"].mean()), 4),
                    "syllable_rate_hz": round(float(sub["syllable_rate_hz"].mean()), 2),
                    "dynamic_range_db": round(float(sub["dynamic_range_db"].mean()), 2),
                    "duration_sec": round(float(sub["duracion_seg"].mean()), 2),
                },
                "quality_distribution": qual_dist,
                "vocalization_distribution": voc_dist,
                "top_species_posthoc": [
                    {"especie": sp, "count": int(cnt)} for sp, cnt in top_species_counts
                ],
                "prototypes": prototypes,
            }
        )

    # %% [SECCIÓN 6] Exportación del modelo serializado y métricas JSON para FastAPI/React
    # Guarda el bundle .joblib y las coordenadas/resúmenes sin modificar la Primera Entrega.
    bundle = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans_opt,
        "feature_columns": FEATURE_COLUMNS,
        "optimal_k": optimal_k,
        "n_pca_components": n_pca,
        "pca_variance_explained": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "cluster_labels_map": cluster_labels_map,
    }
    joblib.dump(bundle, model_path)

    primary_metrics = algorithm_comparison[0]
    overview_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_recordings": int(len(df_work)),
        "num_features": len(FEATURE_COLUMNS),
        "n_pca_components": n_pca,
        "pca_cumulative_variance_pct": round(
            float(np.sum(pca.explained_variance_ratio_) * 100.0), 2
        ),
        "optimal_k": optimal_k,
        "primary_algorithm": primary_metrics["name"],
        "primary_metrics": {
            "silhouette": primary_metrics["silhouette"],
            "davies_bouldin": primary_metrics["davies_bouldin"],
            "calinski_harabasz": primary_metrics["calinski_harabasz"],
            "nmi_species": primary_metrics["nmi_species"],
            "ari_species": primary_metrics["ari_species"],
            "nmi_vocalization": primary_metrics["nmi_vocalization"],
        },
        "pca_variance_curve": pca_variance_curve,
        "k_sweep": k_sweep,
        "algorithm_comparison": algorithm_comparison,
        "cluster_profiles": cluster_profiles,
        "model_artifact": to_project_relative_posix(model_path),
    }
    with overview_path.open("w", encoding="utf-8") as f:
        json.dump(overview_payload, f, ensure_ascii=False, indent=2)

    points_payload = [
        {
            "id": str(r["id"]),
            "especie": str(r["especie"]),
            "calidad": str(r["calidad"]),
            "tipo_vocalizacion": str(r["tipo_vocalizacion_principal"]),
            "split": str(r["split"]),
            "duracion_seg": float(r["duracion_seg"]),
            "cluster_kmeans": int(r["cluster_kmeans"]),
            "cluster_label": cluster_labels_map[int(r["cluster_kmeans"])],
            "cluster_ward": int(r["cluster_ward"]),
            "cluster_hdbscan": int(r["cluster_hdbscan"]),
            "pc1": float(r["pc1"]),
            "pc2": float(r["pc2"]),
            "tsne1": float(r["tsne1"]),
            "tsne2": float(r["tsne2"]),
            "distance_to_centroid": float(r["distance_to_centroid"]),
            "centroid_khz": round(float(r["centroid_khz_mean"]), 2),
            "bandwidth_khz": round(float(r["bandwidth_khz_mean"]), 2),
            "syllable_rate_hz": round(float(r["syllable_rate_hz"]), 2),
        }
        for _, r in df_work.iterrows()
    ]
    with points_path.open("w", encoding="utf-8") as f:
        json.dump(points_payload, f, ensure_ascii=False)

    return overview_payload


def main() -> None:
    overview = train_unsupervised_pipeline()
    pm = overview["primary_metrics"]
    print("=" * 64)
    print("  ENTRENAMIENTO NO SUPERVISADO COMPLETADO (SEGUNDA ENTREGA)")
    print("=" * 64)
    print(f"  Grabaciones / Rasgos   : {overview['total_recordings']} x {overview['num_features']}")
    print(f"  Componentes PCA (>=85%): {overview['n_pca_components']} ({overview['pca_cumulative_variance_pct']}%)")
    print(f"  Modelo principal       : {overview['primary_algorithm']}")
    print(f"  Silhouette Score       : {pm['silhouette']}")
    print(f"  Davies-Bouldin         : {pm['davies_bouldin']}")
    print(f"  Calinski-Harabasz      : {pm['calinski_harabasz']}")
    print(f"  NMI vs Especie (post)  : {pm['nmi_species']} | NMI Vocalizacion: {pm['nmi_vocalization']}")
    print("-" * 64)
    for prof in overview["cluster_profiles"]:
        print(
            f"  [{prof['cluster_id']}] n={prof['size']:>3} ({prof['percentage']:>5.1f}%) | "
            f"{prof['acoustic_means']['centroid_khz']:.2f} kHz | "
            f"{prof['label']}"
        )
    print("=" * 64)


if __name__ == "__main__":
    main()
