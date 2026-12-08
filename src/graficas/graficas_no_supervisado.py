"""Figuras estadísticas del modelo no supervisado PCA / t-SNE / Clustering (stat08–stat11)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler

from src.config import (
    RANDOM_SEED,
    UNSUPERVISED_FEATURES_PATH,
    UNSUPERVISED_OVERVIEW_PATH,
    UNSUPERVISED_POINTS_PATH,
)
from src.graficas.estilos import CLUSTER_COLORS, save_fig
from src.limpieza.extraer_rasgos_acusticos import FEATURE_COLUMNS


def generate_unsupervised_stats() -> dict[str, Any]:
    """Genera stat08 (correlación y PCA), stat09 (K y HDBSCAN), stat10 (2D) y stat11 (radar)."""
    feat_df = pd.read_csv(UNSUPERVISED_FEATURES_PATH, dtype={"id": str})
    with UNSUPERVISED_OVERVIEW_PATH.open("r", encoding="utf-8") as f:
        ov = json.load(f)
    with UNSUPERVISED_POINTS_PATH.open("r", encoding="utf-8") as f:
        pts_df = pd.DataFrame(json.load(f))

    x_raw = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x_scaled = StandardScaler().fit_transform(x_raw)
    pca_full = PCA(random_state=RANDOM_SEED).fit(x_scaled)
    x_pca = PCA(n_components=int(ov["n_pca_components"]), random_state=RANDOM_SEED).fit_transform(
        x_scaled
    )

    # ---- stat08: Matriz de correlación representativa + PCA Scree/Acumulada + Cargas ----
    rep_cols = [
        "mel_band_01_mean",
        "mel_band_04_mean",
        "mel_band_08_mean",
        "mel_band_12_mean",
        "mel_band_15_mean",
        "centroid_khz_mean",
        "bandwidth_khz_mean",
        "rolloff85_khz_mean",
        "flatness_mean",
        "flux_mean",
        "mfcc_01_mean",
        "mfcc_02_mean",
        "mfcc_03_mean",
        "mfcc_04_mean",
        "energy_db_mean",
        "dynamic_range_db",
        "active_ratio",
        "syllable_rate_hz",
        "temporal_entropy",
    ]
    corr_mat = feat_df[rep_cols].corr().to_numpy()

    fig8 = plt.figure(figsize=(15.4, 7.8))
    gs8 = fig8.add_gridspec(2, 2, width_ratios=[1.22, 1.0], hspace=0.38, wspace=0.28)

    ax_corr = fig8.add_subplot(gs8[:, 0])
    im_c = ax_corr.imshow(corr_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax_corr.set_xticks(range(len(rep_cols)))
    ax_corr.set_xticklabels(rep_cols, rotation=45, ha="right", fontsize=7.2)
    ax_corr.set_yticks(range(len(rep_cols)))
    ax_corr.set_yticklabels(rep_cols, fontsize=7.2)
    ax_corr.set_title("Colinealidad Pre-Clustering (19 Descriptores Acústicos Representativos)")
    plt.colorbar(im_c, ax=ax_corr, fraction=0.042, pad=0.03, label="Correlación de Pearson r")

    ax_pca = fig8.add_subplot(gs8[0, 1])
    pcs = np.arange(1, 26)
    ind_var = pca_full.explained_variance_ratio_[:25] * 100.0
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)[:25] * 100.0
    ax_pca.bar(pcs, ind_var, color="#0284c7", alpha=0.80, label="Varianza individual (%)")
    ax_pca2 = ax_pca.twinx()
    ax_pca2.plot(pcs, cum_var, color="#1b4332", marker="o", markersize=3.5, linewidth=2.0, label="Acumulada (%)")
    ax_pca2.axhline(85.0, color="#dc2626", linestyle="--", linewidth=1.2)
    ax_pca2.axvline(int(ov["n_pca_components"]), color="#dc2626", linestyle=":", linewidth=1.4)
    ax_pca.set_title(
        f"Scree Plot PCA: {ov['n_pca_components']} Componentes = {ov['pca_cumulative_variance_pct']}% Varianza"
    )
    ax_pca.set_xlabel("Componente Principal")
    ax_pca.set_ylabel("Individual (%)")
    ax_pca2.set_ylabel("Acumulada (%)")
    ax_pca.grid(axis="y", alpha=0.25)

    ax_load = fig8.add_subplot(gs8[1, 1])
    load_pc1 = (
        pd.Series(np.abs(pca_full.components_[0]), index=FEATURE_COLUMNS)
        .sort_values(ascending=False)
        .head(8)
    )
    ax_load.barh(load_pc1.index[::-1], load_pc1.values[::-1], color="#2d6a4f", height=0.6)
    ax_load.set_title("Top-8 Contribuciones Absolutas a PC1 (Eje Espectral Dominante: 22.91%)")
    ax_load.set_xlabel("Peso absoluto |loading| en PC1")
    ax_load.grid(axis="x", alpha=0.25)

    fig8.suptitle(
        "Justificación Empírica de Reducción Dimensional PCA ante Colinealidad del Vector 74D",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    save_fig(fig8, "stat08_correlacion_74_descriptores_y_cargas_pca.png")

    # ---- stat09: Barrido K (4 métricas) + Sensibilidad HDBSCAN real + Dendrograma Ward ----
    k_df = pd.DataFrame(ov["k_sweep"])
    tsne_arr = pts_df[["tsne1", "tsne2"]].to_numpy()
    subspaces = {
        "PCA 16D": x_pca,
        "PCA 6D": x_pca[:, :6],
        "PCA 4D": x_pca[:, :4],
        "t-SNE 2D": tsne_arr,
    }
    mcs_grid = [6, 10, 12, 15, 20]
    noise_pct_mat = np.zeros((len(subspaces), len(mcs_grid)))
    clust_cnt_mat = np.zeros((len(subspaces), len(mcs_grid)), dtype=int)
    hdb_records = []
    for i, (sname, arr) in enumerate(subspaces.items()):
        for j, mcs in enumerate(mcs_grid):
            lbl = HDBSCAN(
                min_cluster_size=mcs,
                min_samples=max(3, mcs // 3),
                copy=True,
            ).fit_predict(arr)
            n_cl = len([c for c in set(lbl.tolist()) if c != -1])
            pct_noise = 100.0 * float(np.sum(lbl == -1)) / len(lbl)
            clust_cnt_mat[i, j] = n_cl
            noise_pct_mat[i, j] = pct_noise
            hdb_records.append(
                {
                    "subspace": sname,
                    "min_cluster_size": mcs,
                    "clusters": n_cl,
                    "noise_pct": round(pct_noise, 1),
                }
            )

    fig9, axes9 = plt.subplots(2, 2, figsize=(15.0, 9.2))
    ax_k1 = axes9[0, 0]
    ax_k1.plot(k_df["k"], k_df["inertia"], marker="o", color="#0f766e", linewidth=2.0, label="Inercia (Codo)")
    ax_k1.axvline(ov["optimal_k"], color="#dc2626", linestyle="--", label=f"K*={ov['optimal_k']} elegido")
    ax_k1_r = ax_k1.twinx()
    ax_k1_r.plot(
        k_df["k"],
        k_df["calinski_harabasz"],
        marker="^",
        color="#d97706",
        linestyle="-.",
        linewidth=1.8,
        label="Calinski-Harabasz",
    )
    ax_k1.set_title("Barrido de K: Método del Codo (Inercia) y Calinski-Harabasz")
    ax_k1.set_xlabel("Número de clústeres K")
    ax_k1.set_ylabel("Inercia")
    ax_k1_r.set_ylabel("Calinski-Harabasz (↑)")
    ax_k1.legend(loc="upper right", fontsize=8)
    ax_k1.grid(alpha=0.25)

    ax_k2 = axes9[0, 1]
    ax_k2.plot(
        k_df["k"],
        k_df["silhouette"],
        marker="s",
        color="#2d6a4f",
        linewidth=2.1,
        label="Silhouette Score (↑)",
    )
    ax_k2.axvline(
        ov["optimal_k"],
        color="#dc2626",
        linestyle="--",
        label=f"K*={ov['optimal_k']} (Sil={ov['primary_metrics']['silhouette']:.4f})",
    )
    ax_k2_r = ax_k2.twinx()
    ax_k2_r.plot(
        k_df["k"],
        k_df["davies_bouldin"],
        marker="d",
        color="#0284c7",
        linestyle="--",
        linewidth=1.8,
        label="Davies-Bouldin (↓)",
    )
    ax_k2.set_title("Validación Interna: Coeficiente de Silueta vs. Davies-Bouldin")
    ax_k2.set_xlabel("Número de clústeres K")
    ax_k2.set_ylabel("Silhouette Score (↑)")
    ax_k2_r.set_ylabel("Davies-Bouldin (↓)")
    ax_k2.legend(loc="upper right", fontsize=8)
    ax_k2.grid(alpha=0.25)

    ax_hdb = axes9[1, 0]
    im_h = ax_hdb.imshow(noise_pct_mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    ax_hdb.set_xticks(range(len(mcs_grid)))
    ax_hdb.set_xticklabels([f"mcs={m}" for m in mcs_grid])
    ax_hdb.set_yticks(range(len(subspaces)))
    ax_hdb.set_yticklabels(list(subspaces.keys()))
    ax_hdb.set_title("Experimentación Empírica HDBSCAN: % Ruido (y Clústeres Hallados)")
    ax_hdb.set_xlabel("Hiperparámetro min_cluster_size")
    for i in range(len(subspaces)):
        for j in range(len(mcs_grid)):
            txt_col = "white" if noise_pct_mat[i, j] > 60 else "#0f172a"
            ax_hdb.text(
                j,
                i,
                f"{noise_pct_mat[i, j]:.1f}% ruido\n({clust_cnt_mat[i, j]} cl.)",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=txt_col,
            )
    plt.colorbar(im_h, ax=ax_hdb, fraction=0.045, pad=0.03, label="% puntos en ruido (-1)")

    ax_den = axes9[1, 1]
    z_link = linkage(x_pca, method="ward")
    dendrogram(
        z_link,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=45,
        leaf_font_size=7.5,
        ax=ax_den,
        color_threshold=float(z_link[-3, 2]),
    )
    cut_height = float((z_link[-3, 2] + z_link[-4, 2]) / 2.0)
    ax_den.axhline(cut_height, color="#dc2626", linestyle="--", linewidth=1.5, label="Corte K = 4 ramas")
    ax_den.set_title("Dendrograma Jerárquico Aglomerativo Ward (Últimas 24 Fusiones)")
    ax_den.set_xlabel("Nodos / Tamaño de sub-rama")
    ax_den.set_ylabel("Distancia de fusión (Ward)")
    ax_den.legend(fontsize=8.2)
    ax_den.grid(axis="y", alpha=0.25)

    fig9.suptitle(
        "Experimentación Empírica y Selección de Hiperparámetros en Clustering No Supervisado",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig9.tight_layout()
    save_fig(fig9, "stat09_experimentacion_empirica_k_y_sensibilidad_hdbscan.png")

    # ---- stat10: Comparativa PCA / t-SNE (K-Means vs Ward) + Gráfico de Silueta por muestra ----
    fig10, axes10 = plt.subplots(2, 2, figsize=(14.4, 10.2))

    for cid in range(4):
        sub = pts_df[pts_df["cluster_kmeans"] == cid]
        axes10[0, 0].scatter(
            sub["pc1"],
            sub["pc2"],
            s=14,
            alpha=0.72,
            color=CLUSTER_COLORS[cid],
            label=f"Clúster {cid} (n={len(sub)})",
        )
        axes10[0, 0].scatter(
            sub["pc1"].mean(),
            sub["pc2"].mean(),
            s=130,
            marker="X",
            color="black",
            edgecolor="white",
            linewidth=1.0,
            zorder=5,
        )
    axes10[0, 0].set_title("Proyección Lineal PCA (PC1 22.9% vs PC2 14.7%) · K-Means K=4")
    axes10[0, 0].set_xlabel("PC1")
    axes10[0, 0].set_ylabel("PC2")
    axes10[0, 0].legend(fontsize=8)
    axes10[0, 0].grid(alpha=0.22)

    for cid in range(4):
        sub = pts_df[pts_df["cluster_kmeans"] == cid]
        axes10[0, 1].scatter(
            sub["tsne1"],
            sub["tsne2"],
            s=14,
            alpha=0.72,
            color=CLUSTER_COLORS[cid],
            label=f"Clúster {cid}",
        )
    for prof in ov["cluster_profiles"]:
        proto = prof["prototypes"][0]
        row_p = pts_df[pts_df["id"] == str(proto["id"])].iloc[0]
        axes10[0, 1].scatter(
            row_p["tsne1"],
            row_p["tsne2"],
            s=95,
            marker="*",
            color="gold",
            edgecolor="black",
            zorder=6,
        )
        axes10[0, 1].annotate(
            f"XC{proto['id']}",
            (row_p["tsne1"], row_p["tsne2"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
        )
    axes10[0, 1].set_title("Proyección No Lineal t-SNE 2D · K-Means K=4 y Prototipos Centrales")
    axes10[0, 1].set_xlabel("t-SNE 1")
    axes10[0, 1].set_ylabel("t-SNE 2")
    axes10[0, 1].legend(fontsize=8)
    axes10[0, 1].grid(alpha=0.22)

    ward_palette = ["#1d4ed8", "#15803d", "#b45309", "#7c3aed"]
    for wid in sorted(pts_df["cluster_ward"].unique()):
        sub = pts_df[pts_df["cluster_ward"] == wid]
        axes10[1, 0].scatter(
            sub["tsne1"],
            sub["tsne2"],
            s=14,
            alpha=0.72,
            color=ward_palette[wid % 4],
            label=f"Rama Ward {wid} (n={len(sub)})",
        )
    axes10[1, 0].set_title("Proyección t-SNE 2D · Agrupamiento Jerárquico Ward (K=4)")
    axes10[1, 0].set_xlabel("t-SNE 1")
    axes10[1, 0].set_ylabel("t-SNE 2")
    axes10[1, 0].legend(fontsize=8)
    axes10[1, 0].grid(alpha=0.22)

    sil_vals = silhouette_samples(x_pca, pts_df["cluster_kmeans"].to_numpy())
    y_lower = 10
    for cid in range(4):
        c_sil = np.sort(sil_vals[pts_df["cluster_kmeans"].to_numpy() == cid])
        y_upper = y_lower + len(c_sil)
        axes10[1, 1].fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            c_sil,
            facecolor=CLUSTER_COLORS[cid],
            alpha=0.80,
        )
        axes10[1, 1].text(
            -0.08,
            y_lower + 0.5 * len(c_sil),
            f"C{cid}\n({np.mean(c_sil):.3f})",
            fontsize=8,
            fontweight="bold",
            va="center",
        )
        y_lower = y_upper + 15
    axes10[1, 1].axvline(
        ov["primary_metrics"]["silhouette"],
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Media global = {ov['primary_metrics']['silhouette']:.4f}",
    )
    axes10[1, 1].set_title("Diagrama de Silueta por Muestra en Espacio PCA 16D (K=4)")
    axes10[1, 1].set_xlabel("Coeficiente de Silueta individual s(i)")
    axes10[1, 1].set_yticks([])
    axes10[1, 1].set_xlim(-0.18, 0.48)
    axes10[1, 1].legend(loc="lower right", fontsize=8.5)
    axes10[1, 1].grid(axis="x", alpha=0.25)

    fig10.suptitle(
        "Visualización Comparativa PCA vs. t-SNE y Cohesión Individual de Clústeres",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig10.tight_layout()
    save_fig(fig10, "stat10_proyeccion_comparativa_pca_tsne_algoritmos.png")

    # ---- stat11: Boxplots físicos por clúster + Radar normalizado ----
    merged_feat = feat_df.merge(pts_df[["id", "cluster_kmeans"]], on="id", how="inner")
    fig11 = plt.figure(figsize=(15.0, 7.2))
    gs11 = fig11.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], hspace=0.36, wspace=0.28)

    phys_vars = [
        ("centroid_khz_mean", "Centroide Espectral (kHz)"),
        ("flatness_mean", "Planitud Espectral (Tonalidad)"),
        ("syllable_rate_hz", "Tasa Silábica Estimada (Hz)"),
        ("dynamic_range_db", "Rango Dinámico Vocal (dB)"),
    ]
    for idx_v, (col, title_v) in enumerate(phys_vars):
        ax = fig11.add_subplot(gs11[idx_v // 2, idx_v % 2])
        groups = [
            merged_feat[merged_feat["cluster_kmeans"] == c][col].to_numpy()
            for c in range(4)
        ]
        bp = ax.boxplot(
            groups,
            patch_artist=True,
            tick_labels=[f"C{c}" for c in range(4)],
            showfliers=False,
        )
        for c, box in enumerate(bp["boxes"]):
            box.set_facecolor(CLUSTER_COLORS[c])
            box.set_alpha(0.75)
        ax.set_title(title_v, fontsize=9.8)
        ax.grid(axis="y", alpha=0.25)

    ax_rad = fig11.add_subplot(gs11[:, 2], polar=True)
    radar_cats = [
        "Centroide\n(kHz)",
        "Ancho Banda\n(kHz)",
        "Rolloff 85%\n(kHz)",
        "Pureza Tonal\n(1 - Flat.)",
        "Tasa Silábica\n(Hz)",
        "Rango Dinám.\n(dB)",
    ]
    raw_means = []
    for p in ov["cluster_profiles"]:
        m = p["acoustic_means"]
        raw_means.append(
            [
                m["centroid_khz"],
                m["bandwidth_khz"],
                m["rolloff85_khz"],
                1.0 - m["flatness"],
                m["syllable_rate_hz"],
                m["dynamic_range_db"],
            ]
        )
    raw_arr = np.array(raw_means, dtype=float)
    min_v = raw_arr.min(axis=0)
    max_v = raw_arr.max(axis=0)
    norm_arr = 0.15 + 0.85 * (raw_arr - min_v) / np.maximum(max_v - min_v, 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(radar_cats), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    for cid in range(4):
        vals_closed = norm_arr[cid].tolist() + [norm_arr[cid, 0]]
        ax_rad.plot(
            angles_closed,
            vals_closed,
            color=CLUSTER_COLORS[cid],
            linewidth=2.2,
            label=f"Clúster {cid} (n={ov['cluster_profiles'][cid]['size']})",
        )
        ax_rad.fill(angles_closed, vals_closed, color=CLUSTER_COLORS[cid], alpha=0.14)
    ax_rad.set_xticks(angles)
    ax_rad.set_xticklabels(radar_cats, fontsize=8.2)
    ax_rad.set_ylim(0, 1.08)
    ax_rad.set_title("Huella Normalizada de los 4 Morfotipos", y=1.08)
    ax_rad.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)

    fig11.suptitle(
        "Diferenciación Física y Perfil Bioacústico de los Clústeres Descubiertos (K=4)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    save_fig(fig11, "stat11_distribuciones_fisicas_y_radar_morfotipos.png")

    return {"hdbscan_grid": hdb_records}
