"""Figura estadística de auditoría cruzada Supervisado vs No Supervisado (stat12)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRICS_DIR, UNSUPERVISED_POINTS_PATH
from src.graficas.estilos import QUALITY_COLORS, save_fig


def generate_stat12_cross_audit() -> dict[str, Any]:
    """Genera stat12: contingencia especies x clústeres, calidad y rendimiento CNN por clúster."""
    with UNSUPERVISED_POINTS_PATH.open("r", encoding="utf-8") as f:
        pts_df = pd.DataFrame(json.load(f))
    with (METRICS_DIR / "quality_error_analysis.json").open("r", encoding="utf-8") as f:
        qa = json.load(f)

    top15_sp = pts_df["especie"].value_counts().head(15).index.tolist()
    ctab = pd.crosstab(
        pts_df[pts_df["especie"].isin(top15_sp)]["especie"],
        pts_df[pts_df["especie"].isin(top15_sp)]["cluster_kmeans"],
    )
    ctab = ctab.reindex(index=top15_sp, columns=[0, 1, 2, 3], fill_value=0)

    fig12 = plt.figure(figsize=(15.4, 7.6))
    gs12 = fig12.add_gridspec(2, 2, width_ratios=[1.2, 1.0], hspace=0.38, wspace=0.26)

    ax_hm = fig12.add_subplot(gs12[:, 0])
    im_ct = ax_hm.imshow(ctab.to_numpy(), cmap="Greens", aspect="auto")
    ax_hm.set_xticks([0, 1, 2, 3])
    ax_hm.set_xticklabels(
        [
            "Clúster 0\n(Agudo)",
            "Clúster 1\n(Medio-Pausado)",
            "Clúster 2\n(Campo/Mix)",
            "Clúster 3\n(Tonal Rápido)",
        ]
    )
    ax_hm.set_yticks(range(len(ctab.index)))
    ax_hm.set_yticklabels(ctab.index, style="italic", fontsize=8.5)
    for i in range(ctab.shape[0]):
        for j in range(ctab.shape[1]):
            val = int(ctab.iloc[i, j])
            ax_hm.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white" if val > 10 else "#0f172a",
            )
    ax_hm.set_title("Contingencia Post-Hoc: Top-15 Especies vs. Clústeres (NMI = 0.1454)")
    plt.colorbar(im_ct, ax=ax_hm, fraction=0.045, pad=0.03, label="Grabaciones")

    ax_q = fig12.add_subplot(gs12[0, 1])
    q_tab = pd.crosstab(pts_df["cluster_kmeans"], pts_df["calidad"], normalize="index") * 100.0
    q_tab = q_tab.reindex(index=[0, 1, 2, 3], columns=["A", "B", "C"], fill_value=0.0)
    x_c = np.arange(4)
    a_p, b_p, c_p = q_tab["A"].to_numpy(), q_tab["B"].to_numpy(), q_tab["C"].to_numpy()
    ax_q.bar(x_c, a_p, color=QUALITY_COLORS["A"], label="Calidad A (%)")
    ax_q.bar(x_c, b_p, bottom=a_p, color=QUALITY_COLORS["B"], label="Calidad B (%)")
    ax_q.bar(x_c, c_p, bottom=a_p + b_p, color=QUALITY_COLORS["C"], label="Calidad C (%)")
    ax_q.set_xticks(x_c)
    ax_q.set_xticklabels([f"C{c}" for c in range(4)])
    ax_q.set_ylabel("Proporción (%)")
    ax_q.set_title("Composición de Calidad (A/B/C) dentro de cada Clúster")
    ax_q.legend(fontsize=8, loc="upper right", ncol=3)
    ax_q.set_ylim(0, 118)
    ax_q.grid(axis="y", alpha=0.25)

    test_preds = pd.DataFrame(qa["test_predictions"])
    test_preds["id"] = test_preds["id"].astype(str)
    cross_df = test_preds.merge(pts_df[["id", "cluster_kmeans"]], on="id", how="inner")

    cross_stats = []
    for cid in range(4):
        sub = cross_df[cross_df["cluster_kmeans"] == cid]
        cross_stats.append(
            {
                "cluster_id": cid,
                "n_test": int(len(sub)),
                "cnn_acc_pct": round(float(sub["correct"].mean() * 100.0), 2) if len(sub) else 0.0,
                "cnn_conf_pct": round(float(sub["confidence"].mean() * 100.0), 2) if len(sub) else 0.0,
            }
        )

    ax_x = fig12.add_subplot(gs12[1, 1])
    w = 0.35
    accs_c = [s["cnn_acc_pct"] for s in cross_stats]
    confs_c = [s["cnn_conf_pct"] for s in cross_stats]
    ax_x.bar(x_c - w / 2, accs_c, width=w, color="#1b4332", label="Accuracy BirdCNN2D (%)")
    ax_x.bar(x_c + w / 2, confs_c, width=w, color="#0284c7", label="Confianza Media (%)")
    ax_x.set_xticks(x_c)
    ax_x.set_xticklabels([f"C{s['cluster_id']}\n(n={s['n_test']})" for s in cross_stats])
    ax_x.set_ylim(0, 92)
    ax_x.set_ylabel("Porcentaje (%)")
    ax_x.set_title("Evaluación Cruzada: Desempeño de BirdCNN2D por Morfotipo (Test=145)")
    ax_x.legend(fontsize=8)
    ax_x.grid(axis="y", alpha=0.25)
    for idx_s, s in enumerate(cross_stats):
        ax_x.text(
            idx_s - w / 2,
            s["cnn_acc_pct"] + 1.5,
            f"{s['cnn_acc_pct']:.1f}%",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
        )
        ax_x.text(
            idx_s + w / 2,
            s["cnn_conf_pct"] + 1.5,
            f"{s['cnn_conf_pct']:.1f}%",
            ha="center",
            fontsize=7.8,
        )

    fig12.suptitle(
        "Auditoría Cruzada Post-Hoc: Clústeres No Supervisados vs. Taxonomía, Calidad y CNN 2D",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    save_fig(fig12, "stat12_auditoria_cruzada_clusters_especies_calidad_cnn.png")

    return {"cross_paradigm_test_by_cluster": cross_stats}
