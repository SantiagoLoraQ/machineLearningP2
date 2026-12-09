"""Entrenamiento y evaluación del modelo de Aprendizaje No Supervisado (estilo Colab).

Aplica escalado estándar, reducción dimensional (PCA y t-SNE), selección de K
mediante Método del Codo y Silhouette Score, y compara K-Means, Agrupamiento
Jerárquico (Ward) y HDBSCAN sobre 74 descriptores bioacústicos sin etiquetas.

Uso:
    python -u -m src.entrenamiento.entrenar_no_supervisado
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
from sklearn.preprocessing import StandardScaler

from src.config import (
    UNSUPERVISED_FEATURES_PATH,
    UNSUPERVISED_MODEL_PATH,
    UNSUPERVISED_OVERVIEW_PATH,
    UNSUPERVISED_POINTS_PATH,
    ensure_directories,
    to_project_relative_posix,
)
from src.limpieza.extraer_rasgos_acusticos import (
    FEATURE_COLUMNS,
    extract_all_unsupervised_features,
)
from src.modelos.clustering_no_supervisado import (
    K_CANDIDATES,
    build_hdbscan_model,
    build_kmeans_model,
    build_pca_reducer,
    build_tsne_projector,
    build_ward_model,
    compute_internal_metrics,
    compute_posthoc_external_metrics,
    describe_cluster_bioacoustics,
)


def train_unsupervised_pipeline(
    features_path: Path = UNSUPERVISED_FEATURES_PATH,
    model_path: Path = UNSUPERVISED_MODEL_PATH,
    overview_path: Path = UNSUPERVISED_OVERVIEW_PATH,
    points_path: Path = UNSUPERVISED_POINTS_PATH,
    force_extract: bool = False,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de reducción dimensional y clustering."""
    ensure_directories()
    if force_extract or not features_path.exists():
        df = extract_all_unsupervised_features(output_path=features_path)
    else:
        df = pd.read_csv(features_path, dtype={"id": str})

    if len(df) < 4:
        raise ValueError(
            f"Se requieren al menos 4 grabaciones para clustering (encontradas: {len(df)})."
        )

    # Matriz pura de rasgos sin etiquetas (N x 74)
    x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    # %% [SECCIÓN 2] Reducción dimensional con PCA y proyección 2D con t-SNE
    # Retiene >= 85% de varianza (adaptado al tamaño del corpus) y genera mapa 2D.
    pca_full = build_pca_reducer(n_components=None)
    pca_full.fit(x_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    idx_85 = int(np.argmax(cum_var >= 0.85)) + 1
    max_pca = min(20, max(2, x_scaled.shape[0] - 1), x_scaled.shape[1])
    min_pca = min(8, max_pca)
    n_pca = int(np.clip(idx_85, min_pca, max_pca))

    pca = build_pca_reducer(n_components=n_pca)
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

    perplexity = min(30.0, max(2.0, (len(df) - 1) / 3.0))
    tsne = build_tsne_projector(perplexity=perplexity)
    x_tsne = tsne.fit_transform(x_pca)

    # %% [SECCIÓN 3] Barrido de K: Método del Codo (Inercia) y Silhouette Score
    # Evalúa particiones válidas de K=2 a K=39 y elige el K* óptimo en gremios acústicos [4..8].
    valid_k_candidates = [k for k in K_CANDIDATES if 2 <= k < len(df)]
    if not valid_k_candidates:
        valid_k_candidates = [2]

    k_sweep: list[dict[str, Any]] = []
    for k in valid_k_candidates:
        km = build_kmeans_model(n_clusters=k, n_init=20)
        lbls = km.fit_predict(x_pca)
        metrics = compute_internal_metrics(x_pca, lbls)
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
    if not interpretable_candidates:
        interpretable_candidates = [item for item in k_sweep if item["silhouette"] is not None]
    best_k_entry = (
        max(interpretable_candidates, key=lambda item: float(item["silhouette"]))
        if interpretable_candidates
        else k_sweep[0]
    )
    optimal_k = int(best_k_entry["k"])

    # %% [SECCIÓN 4] Comparación de algoritmos: K-Means, Ward (Jerárquico), HDBSCAN y comparativa taxonómica
    # Ajusta cada algoritmo en el espacio PCA y compara métricas internas y post-hoc.
    kmeans_opt = build_kmeans_model(n_clusters=optimal_k, n_init=20)
    labels_kmeans_opt = kmeans_opt.fit_predict(x_pca)

    ward_opt = build_ward_model(n_clusters=optimal_k)
    labels_ward_opt = ward_opt.fit_predict(x_pca)

    if len(df) < 60:
        hdb_mcs = min(12, max(2, len(df) // 6))
        hdb_ms = min(5, hdb_mcs)
    else:
        hdb_mcs = 12
        hdb_ms = 5
    hdbscan_model = build_hdbscan_model(min_cluster_size=hdb_mcs, min_samples=hdb_ms)
    labels_hdbscan = hdbscan_model.fit_predict(x_pca)

    hdb_clusters = len([c for c in set(labels_hdbscan.tolist()) if c != -1])
    hdb_noise = int(np.sum(labels_hdbscan == -1))

    algorithm_comparison = [
        {
            "id": "kmeans_opt",
            "name": f"K-Means (K = {optimal_k})",
            "family": "Particional (Centroides)",
            "clusters_found": optimal_k,
            "noise_points": 0,
            **compute_internal_metrics(x_pca, labels_kmeans_opt),
            **compute_posthoc_external_metrics(labels_kmeans_opt, df),
            "is_primary": True,
        },
        {
            "id": "ward_opt",
            "name": f"Jerárquico Ward (K = {optimal_k})",
            "family": "Aglomerativo Jerárquico",
            "clusters_found": optimal_k,
            "noise_points": 0,
            **compute_internal_metrics(x_pca, labels_ward_opt),
            **compute_posthoc_external_metrics(labels_ward_opt, df),
            "is_primary": False,
        },
        {
            "id": "hdbscan",
            "name": "HDBSCAN (Basado en Densidad)",
            "family": "Densidad Automática",
            "clusters_found": hdb_clusters,
            "noise_points": hdb_noise,
            **compute_internal_metrics(x_pca, labels_hdbscan),
            **compute_posthoc_external_metrics(labels_hdbscan, df),
            "is_primary": False,
        },
    ]

    tax_k = min(int(df["especie"].nunique()), len(df) - 1)
    if tax_k >= 2:
        kmeans_tax = build_kmeans_model(n_clusters=tax_k, n_init=20)
        labels_kmeans_tax = kmeans_tax.fit_predict(x_pca)
        algorithm_comparison.append(
            {
                "id": "kmeans_39",
                "name": f"K-Means (K = {tax_k} especies)",
                "family": "Comparativa Taxonómica",
                "clusters_found": tax_k,
                "noise_points": 0,
                **compute_internal_metrics(x_pca, labels_kmeans_tax),
                **compute_posthoc_external_metrics(labels_kmeans_tax, df),
                "is_primary": False,
            }
        )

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
        label = describe_cluster_bioacoustics(cid, sub, global_means)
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
