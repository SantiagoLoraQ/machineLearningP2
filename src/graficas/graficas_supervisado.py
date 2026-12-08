"""Figuras estadísticas post-entrenamiento del modelo supervisado BirdCNN2D (stat05–stat07)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.config import (
    BEST_MODEL_PATH,
    CLASS_MAPPING_PATH,
    METRICS_DIR,
    PROJECT_ROOT,
    SPEC_INDEX_PATH,
    TEST_METRICS_PATH,
    TRAINING_HISTORY_PATH,
)
from src.graficas.estilos import save_fig
from src.modelos.cnn_supervisado import BirdCNN2D
from src.modelos.dataset_pytorch import normalize_spectrogram


def generate_supervised_stats() -> dict[str, Any]:
    """Genera stat05 (convergencia), stat06 (matriz 39x39) y stat07 (F1, Top-k y calibración)."""
    with TRAINING_HISTORY_PATH.open("r", encoding="utf-8") as f:
        hist_json = json.load(f)
    with TEST_METRICS_PATH.open("r", encoding="utf-8") as f:
        tm = json.load(f)
    with (METRICS_DIR / "confusion_matrix.json").open("r", encoding="utf-8") as f:
        cm_json = json.load(f)
    with (METRICS_DIR / "classification_report.json").open("r", encoding="utf-8") as f:
        rep_json = json.load(f)
    with (METRICS_DIR / "quality_error_analysis.json").open("r", encoding="utf-8") as f:
        qa_json = json.load(f)

    # ---- stat05: Dinámica de convergencia (loss, accuracy y ganancia multi-ventana en val) ----
    hdf = pd.DataFrame(hist_json["history"])
    best_ep = int(hist_json["best_epoch"])

    fig5, axes5 = plt.subplots(1, 2, figsize=(14.2, 5.2))
    axes5[0].plot(hdf["epoch"], hdf["train_loss"], label="Train Loss (ventana)", color="#475569", linewidth=1.8)
    axes5[0].plot(
        hdf["epoch"],
        hdf["val_window_loss"],
        label="Val Loss (ventana individual)",
        color="#d97706",
        linestyle="--",
        linewidth=1.6,
    )
    axes5[0].plot(
        hdf["epoch"],
        hdf["val_loss"],
        label="Val Loss (agregada por grabación)",
        color="#1b4332",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
    )
    axes5[0].axvline(
        best_ep,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Mejor Checkpoint (Época {best_ep}: {hist_json['best_val_loss']:.4f})",
    )
    axes5[0].set_title("Evolución de Pérdida (Cross-Entropy + Label Smoothing 0.05)")
    axes5[0].set_xlabel("Época")
    axes5[0].set_ylabel("Pérdida (Loss)")
    axes5[0].legend(fontsize=8)
    axes5[0].grid(alpha=0.25)

    axes5[1].plot(hdf["epoch"], hdf["train_accuracy"] * 100, label="Train Acc (%)", color="#475569", linewidth=1.8)
    axes5[1].plot(
        hdf["epoch"],
        hdf["val_window_accuracy"] * 100,
        label="Val Acc por ventana (%)",
        color="#0284c7",
        linestyle="--",
        linewidth=1.6,
    )
    axes5[1].plot(
        hdf["epoch"],
        hdf["val_accuracy"] * 100,
        label="Val Acc por grabación (%)",
        color="#2d6a4f",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
    )
    axes5[1].axvline(
        best_ep,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Época {best_ep}: Val={hist_json['best_val_accuracy']*100:.2f}% | Test={tm['accuracy']*100:.2f}%",
    )
    axes5[1].set_title("Curvas de Exactitud y Efecto de Agregación Multi-Ventana")
    axes5[1].set_xlabel("Época")
    axes5[1].set_ylabel("Exactitud (%)")
    axes5[1].set_ylim(0, 75)
    axes5[1].legend(fontsize=8, loc="lower right")
    axes5[1].grid(alpha=0.25)

    fig5.suptitle(
        f"Convergencia Empírica de BirdCNN2D (248,911 parámetros · {hist_json['total_training_time_sec']:.1f} s en CPU)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig5.tight_layout()
    save_fig(fig5, "stat05_dinamica_convergencia_y_brecha_generalizacion.png")

    # ---- stat06: Matriz de confusión 39x39 + top pares confundidos ----
    labels = cm_json["labels"]
    mat = np.array(cm_json["matrix"], dtype=int)
    top_conf = cm_json["top_confusions"][:12]

    fig6, axes6 = plt.subplots(1, 2, figsize=(15.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    im_cm = axes6[0].imshow(mat, cmap="YlGn", aspect="equal")
    axes6[0].set_title("Matriz de Confusión 39×39 (145 Grabaciones en Prueba)")
    axes6[0].set_xlabel("Especie Predicha (índice 0–38)")
    axes6[0].set_ylabel("Especie Real (índice 0–38)")
    short_names = [f"{i}: {lbl.split()[0][:4]}.{lbl.split()[1][:4]}" for i, lbl in enumerate(labels)]
    axes6[0].set_xticks(range(len(labels)))
    axes6[0].set_xticklabels(short_names, rotation=90, fontsize=6.2)
    axes6[0].set_yticks(range(len(labels)))
    axes6[0].set_yticklabels(short_names, fontsize=6.2)
    plt.colorbar(im_cm, ax=axes6[0], fraction=0.042, pad=0.03, label="Conteo")

    pair_names = [f"{p['true_species']}\n→ {p['predicted_species']}" for p in top_conf][::-1]
    pair_cnts = [p["count"] for p in top_conf][::-1]
    axes6[1].barh(range(len(pair_names)), pair_cnts, color="#b91c1c", alpha=0.82, height=0.62)
    axes6[1].set_yticks(range(len(pair_names)))
    axes6[1].set_yticklabels(pair_names, fontsize=7.5)
    axes6[1].set_xlabel("Errores observados en conjunto de prueba")
    axes6[1].set_title("Principales Pares Taxonómicos Confundidos")
    axes6[1].set_xlim(0, max(pair_cnts) + 0.8)
    axes6[1].grid(axis="x", alpha=0.25)
    for idx_p, cnt in enumerate(pair_cnts):
        axes6[1].text(cnt + 0.08, idx_p, str(cnt), va="center", fontweight="bold", fontsize=8.5)

    fig6.suptitle(
        "Análisis de Errores Multiclase en Test: Matriz de Confusión y Similitud Acústica",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig6.tight_layout()
    save_fig(fig6, "stat06_matriz_confusion_39x39_y_pares_criticos.png")

    # ---- stat07: F1 por especie + Top-k (1..10) + Calibración Softmax ----
    with CLASS_MAPPING_PATH.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    classes = mapping["classes"]
    class_to_idx = mapping.get("class_to_idx") or {sp: i for i, sp in enumerate(classes)}
    ckpt = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=False)
    dropout = float(ckpt.get("model_config", {}).get("dropout", 0.35))
    model = BirdCNN2D(num_classes=len(classes), dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    spec_idx = pd.read_csv(SPEC_INDEX_PATH, dtype={"id": str})
    test_win_df = spec_idx[spec_idx["split"] == "test"].copy()
    probs_by_rec: dict[str, list[np.ndarray]] = {}
    true_by_rec: dict[str, int] = {}
    with torch.no_grad():
        batch_tensors = []
        rec_ids_b = []
        for _, row in test_win_df.iterrows():
            arr = normalize_spectrogram(np.load(PROJECT_ROOT / str(row["spec_rel_path"])))
            batch_tensors.append(torch.from_numpy(arr).unsqueeze(0))
            rid = str(row["id"])
            rec_ids_b.append(rid)
            true_by_rec[rid] = int(class_to_idx[str(row["especie"])])
        xb = torch.stack(batch_tensors, dim=0)
        p_all = F.softmax(model(xb), dim=-1).numpy()
        for rid, pv in zip(rec_ids_b, p_all):
            probs_by_rec.setdefault(rid, []).append(pv)

    topk_curve = {}
    rec_mean_probs = {rid: np.mean(plist, axis=0) for rid, plist in probs_by_rec.items()}
    for k in range(1, 11):
        hits = 0
        for rid, pv in rec_mean_probs.items():
            top_idx = np.argsort(pv)[::-1][:k]
            if true_by_rec[rid] in top_idx:
                hits += 1
        topk_curve[k] = round(100.0 * hits / len(rec_mean_probs), 2)

    rep_df = pd.DataFrame(rep_json).sort_values(["f1_score", "precision"], ascending=[True, True])
    preds_df = pd.DataFrame(qa_json["test_predictions"])

    fig7 = plt.figure(figsize=(15.2, 7.8))
    gs7 = fig7.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.35, wspace=0.25)

    ax_f1 = fig7.add_subplot(gs7[:, 0])
    f1_colors = [
        "#dc2626" if v < 0.35 else ("#d97706" if v < 0.70 else "#2d6a4f")
        for v in rep_df["f1_score"]
    ]
    ax_f1.barh(range(len(rep_df)), rep_df["f1_score"], color=f1_colors, height=0.72)
    ax_f1.axvline(
        tm["f1_macro"],
        color="#0f172a",
        linestyle="--",
        linewidth=1.4,
        label=f"F1 Macro ({tm['f1_macro']:.4f})",
    )
    ax_f1.set_yticks(range(len(rep_df)))
    ax_f1.set_yticklabels(
        [f"{r['especie']} (n={r['support']})" for _, r in rep_df.iterrows()],
        fontsize=7.4,
        style="italic",
    )
    ax_f1.set_xlim(0, 1.12)
    ax_f1.set_title("F1-Score por Especie en Conjunto de Prueba (39 Especies)")
    ax_f1.set_xlabel("F1-Score")
    ax_f1.legend(loc="lower right", fontsize=8.5)
    ax_f1.grid(axis="x", alpha=0.25)

    ax_tk = fig7.add_subplot(gs7[0, 1])
    ks = list(topk_curve.keys())
    accs = list(topk_curve.values())
    rand_base = [100.0 * k / 39.0 for k in ks]
    ax_tk.plot(ks, accs, marker="o", linewidth=2.3, color="#1b4332", label="BirdCNN2D (Test real)")
    ax_tk.plot(ks, rand_base, linestyle="--", color="#94a3b8", linewidth=1.6, label="Azar uniforme (k / 39)")
    for k_mark in [1, 3, 5, 10]:
        ax_tk.annotate(
            f"{topk_curve[k_mark]:.1f}%",
            (k_mark, topk_curve[k_mark]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    ax_tk.set_title("Curva de Recuperación Top-k en Prueba (145 Grabaciones)")
    ax_tk.set_xlabel("k (Primeras k especies sugeridas)")
    ax_tk.set_ylabel("Exactitud Top-k (%)")
    ax_tk.set_xticks(ks)
    ax_tk.set_ylim(0, 105)
    ax_tk.legend(fontsize=8.2, loc="lower right")
    ax_tk.grid(alpha=0.25)

    ax_cal = fig7.add_subplot(gs7[1, 1])
    correct_conf = preds_df[preds_df["correct"]]["confidence"].to_numpy() * 100.0
    wrong_conf = preds_df[~preds_df["correct"]]["confidence"].to_numpy() * 100.0
    qual_groups = []
    qual_labels = []
    for q in ["A", "B", "C"]:
        sub_c = (
            preds_df[(preds_df["calidad"] == q) & (preds_df["correct"])]["confidence"].to_numpy()
            * 100.0
        )
        sub_w = (
            preds_df[(preds_df["calidad"] == q) & (~preds_df["correct"])]["confidence"].to_numpy()
            * 100.0
        )
        qual_groups.extend([sub_c, sub_w])
        qual_labels.extend([f"{q}-OK\n(n={len(sub_c)})", f"{q}-Err\n(n={len(sub_w)})"])
    bp = ax_cal.boxplot(qual_groups, patch_artist=True, tick_labels=qual_labels, showmeans=True)
    for idx_b, box in enumerate(bp["boxes"]):
        box.set_facecolor("#2d6a4f" if idx_b % 2 == 0 else "#dc2626")
        box.set_alpha(0.65)
    ax_cal.set_title("Calibración de Confianza Softmax: Aciertos vs. Errores por Calidad")
    ax_cal.set_ylabel("Confianza Top-1 (%)")
    ax_cal.grid(axis="y", alpha=0.25)

    fig7.suptitle(
        "Desempeño Taxonómico por Especie, Curva Top-k y Calibración de Confianza",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    save_fig(fig7, "stat07_f1_por_especie_calibracion_y_topk.png")

    return {
        "topk_curve": topk_curve,
        "correct_mean_conf_pct": round(float(np.mean(correct_conf)), 2),
        "wrong_mean_conf_pct": round(float(np.mean(wrong_conf)), 2),
    }
