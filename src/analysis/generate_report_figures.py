"""Generador reproducible de 12 figuras estadísticas y análisis empírico (300 DPI).

Cubre todas las etapas experimentales del proyecto para el informe LaTeX (Overleaf):
  - Pre-limpieza y Análisis Exploratorio de Datos (EDA): stat01, stat02
  - Cadena de procesamiento de señales y SpecAugment: stat03, stat04
  - Post-entrenamiento Supervisado (BirdCNN2D): stat05, stat06, stat07
  - Análisis pre-clustering y experimentación No Supervisada: stat08, stat09, stat10, stat11
  - Auditoría cruzada entre paradigmas (CNN 2D x Clústeres): stat12

Uso:
    python -m src.analysis.generate_report_figures
"""

from __future__ import annotations

# %% [SECCIÓN 1] Importaciones, estilos tipográficos y rutas portables
import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.signal import stft
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler

from src.config import (
    AUDIT_JSON_PATH,
    BEST_MODEL_PATH,
    CLASS_MAPPING_PATH,
    CLEAN_CSV_PATH,
    CLIP_SAMPLES,
    DATASET_STATS_PATH,
    FMAX,
    FMIN,
    HOP_LENGTH,
    METRICS_DIR,
    N_FFT,
    N_MELS,
    PROJECT_ROOT,
    RANDOM_SEED,
    RAW_CSV_PATH,
    SAMPLE_RATE,
    SPEC_ERRORS_PATH,
    SPEC_INDEX_PATH,
    SPLITS_CSV_PATH,
    TEST_METRICS_PATH,
    TRAINING_HISTORY_PATH,
    UNSUPERVISED_FEATURES_PATH,
    UNSUPERVISED_OVERVIEW_PATH,
    UNSUPERVISED_POINTS_PATH,
    WINDOW_HOP_SEC,
)
from src.data.extract_spectrograms import (
    compute_mel_spectrogram_db,
    load_and_standardize_audio,
    select_energetic_windows,
)
from src.model.cnn2d import BirdCNN2D
from src.model.dataset import normalize_spectrogram
from src.unsupervised.features import FEATURE_COLUMNS

FIGURES_DIR = PROJECT_ROOT / "documentacion" / "figuras_overleaf"
SUMMARY_PATH = METRICS_DIR / "empirical_analysis_summary.json"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfdfb",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)

CLUSTER_COLORS = {0: "#1b4332", 1: "#2d6a4f", 2: "#d97706", 3: "#0284c7"}
QUALITY_COLORS = {"A": "#2d6a4f", "B": "#74a988", "C": "#d97706"}


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# %% [SECCIÓN 2] Figuras Pre-Limpieza y EDA del Corpus (stat01 y stat02)
def generate_stat01_and_stat02() -> dict[str, Any]:
    clean_df = pd.read_csv(CLEAN_CSV_PATH, dtype={"id": str})
    spec_idx = pd.read_csv(SPEC_INDEX_PATH, dtype={"id": str})
    with AUDIT_JSON_PATH.open("r", encoding="utf-8") as f:
        audit = json.load(f)
    with DATASET_STATS_PATH.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    with SPEC_ERRORS_PATH.open("r", encoding="utf-8") as f:
        ext_err = json.load(f)

    # ---- stat01: Embudo de auditoría + desbalance por especie y calidad ----
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

    stages = [
        "1. Manifiesto\ninicial",
        "2. Excluidos\n'Mystery mystery'",
        "3. Faltante en\ndisco (XC1630)",
        "4. Dataset limpio\n(39 especies)",
        "5. MP3 corruptos\naislados",
        "6. Corpus efectivo\n(2,813 ventanas)",
    ]
    n_raw = int(audit["raw_total_rows"])
    n_mystery = int(audit["exclusion_summary"]["mystery_mystery"])
    n_missing = int(audit["exclusion_summary"]["missing_file"])
    n_clean = int(audit["clean_total_rows"])
    n_err = int(ext_err["error_count"])
    n_ok = int(ext_err["successful_recordings"])

    bar_vals = [n_raw, -n_mystery, -n_missing, n_clean, -n_err, n_ok]
    bar_colors = ["#475569", "#dc2626", "#f59e0b", "#2d6a4f", "#ea580c", "#1b4332"]
    bars = axes[0].barh(stages[::-1], bar_vals[::-1], color=bar_colors[::-1], height=0.58)
    axes[0].axvline(0, color="#64748b", linewidth=0.9)
    axes[0].set_title("Embudo de Auditoría y Depuración Pre-Entrenamiento")
    axes[0].set_xlabel("Cantidad de grabaciones (saldos y exclusiones)")
    axes[0].set_xlim(-140, 1160)
    axes[0].grid(axis="x", alpha=0.25)
    for bar, val in zip(bars, bar_vals[::-1]):
        x_pos = val + 18 if val >= 0 else val - 18
        ha = "left" if val >= 0 else "right"
        axes[0].text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:+d}" if val < 0 else f"{val}", va="center", ha=ha, fontweight="bold", fontsize=9)

    sp_df = pd.DataFrame(stats["species_breakdown"]).sort_values(["total", "quality_a"], ascending=[True, True])
    y_pos = np.arange(len(sp_df))
    a_vals = sp_df["quality_a"].to_numpy()
    b_vals = sp_df["quality_b"].to_numpy()
    c_vals = sp_df["quality_c"].to_numpy()

    axes[1].barh(y_pos, a_vals, color=QUALITY_COLORS["A"], label=f"Calidad A ({stats['quality_distribution']['A']})", height=0.72)
    axes[1].barh(y_pos, b_vals, left=a_vals, color=QUALITY_COLORS["B"], label=f"Calidad B ({stats['quality_distribution']['B']})", height=0.72)
    axes[1].barh(y_pos, c_vals, left=a_vals + b_vals, color=QUALITY_COLORS["C"], label=f"Calidad C ({stats['quality_distribution']['C']})", height=0.72)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sp_df["especie"], fontsize=7.5, style="italic")
    axes[1].set_xlabel("Número de grabaciones limpias (rango: 21 a 27 por especie)")
    axes[1].set_title("Composición de las 39 Especies por Calidad Acústica (A / B / C)")
    axes[1].set_xlim(0, 31)
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    for idx_y, tot in enumerate(sp_df["total"].to_numpy()):
        axes[1].text(tot + 0.35, idx_y, str(tot), va="center", fontsize=7.2, color="#334155")

    fig.suptitle("Auditoría de Limpieza y Asimetría de Clases/Calidad Pre-Entrenamiento", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    _save_fig(fig, "stat01_auditoria_y_desbalance_pre_limpieza.png")

    # ---- stat02: Distribución de duraciones, vocalizaciones y formatos ----
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.0, 4.6))
    durations = clean_df["duracion_seg"].to_numpy(dtype=float)

    bins = np.logspace(np.log10(2.0), np.log10(800.0), 28)
    axes2[0].hist(durations, bins=bins, color="#2d6a4f", alpha=0.85, edgecolor="white")
    axes2[0].set_xscale("log")
    axes2[0].axvline(4.0, color="#0284c7", linestyle="--", linewidth=1.6, label="Ventana fija (4.0 s)")
    axes2[0].axvline(float(np.median(durations)), color="#dc2626", linestyle="-.", linewidth=1.6, label=f"Mediana ({np.median(durations):.2f} s)")
    axes2[0].axvline(60.0, color="#d97706", linestyle=":", linewidth=1.8, label="Tope de lectura (60.0 s)")
    axes2[0].set_title("Distribución Logarítmica de Duraciones (n = 972)")
    axes2[0].set_xlabel("Duración del audio en segundos (escala log)")
    axes2[0].set_ylabel("Frecuencia (grabaciones)")
    axes2[0].legend(fontsize=7.8, loc="upper right")
    axes2[0].grid(alpha=0.25)

    voc_counts = clean_df["tipo_vocalizacion_principal"].value_counts()
    top_voc = pd.Series(
        {
            "song": int(voc_counts.get("song", 0)),
            "call": int(voc_counts.get("call", 0)),
            "duet": int(voc_counts.get("duet", 0)),
            "subsong": int(voc_counts.get("subsong", 0)),
            "otras variantes (9)": int(voc_counts.iloc[4:].sum()) if len(voc_counts) > 4 else 0,
        }
    )
    bars_v = axes2[1].barh(top_voc.index[::-1], top_voc.values[::-1], color=["#94a3b8", "#74a988", "#529471", "#3d7f5e", "#1b4332"], height=0.55)
    axes2[1].set_title("Distribución por Tipo de Vocalización")
    axes2[1].set_xlabel("Cantidad de grabaciones")
    axes2[1].set_xlim(0, 720)
    axes2[1].grid(axis="x", alpha=0.25)
    for b, v in zip(bars_v, top_voc.values[::-1]):
        pct = 100.0 * v / len(clean_df)
        axes2[1].text(v + 12, b.get_y() + b.get_height() / 2, f"{v} ({pct:.1f}%)", va="center", fontsize=8.2, fontweight="bold")

    sr_counts = clean_df["sample_rate"].value_counts()
    fmt_counts = stats["audio_format_distribution"]
    cat_labels = ["MP3 (44.1/48 kHz)", "WAV (sin pérdida)", "Orig. 44,100 Hz", "Orig. 48,000 Hz", "Estándar 22,050 Hz"]
    sr_441 = int(sr_counts.get(44100, 0))
    sr_480 = int(sr_counts.get(48000, 0))
    cat_vals = [fmt_counts["mp3"], fmt_counts["wav"], sr_441, sr_480, len(clean_df)]
    bars_f = axes2[2].bar(range(len(cat_labels)), cat_vals, color=["#2d6a4f", "#0284c7", "#64748b", "#94a3b8", "#15803d"], width=0.58)
    axes2[2].set_xticks(range(len(cat_labels)))
    axes2[2].set_xticklabels(cat_labels, rotation=22, ha="right", fontsize=8)
    axes2[2].set_title("Heterogeneidad de Formato y Muestreo")
    axes2[2].set_ylabel("Número de archivos")
    axes2[2].set_ylim(0, 1120)
    axes2[2].grid(axis="y", alpha=0.25)
    for b, v in zip(bars_f, cat_vals):
        axes2[2].text(b.get_x() + b.get_width() / 2, v + 18, str(v), ha="center", fontsize=8.2, fontweight="bold")

    fig2.suptitle("Análisis Exploratorio Pre-Entrenamiento: Duraciones, Repertorio y Heterogeneidad Técnica", fontsize=12, fontweight="bold", y=1.02)
    fig2.tight_layout()
    _save_fig(fig2, "stat02_distribucion_duraciones_y_vocalizaciones.png")

    return {
        "raw_rows": n_raw,
        "clean_rows": n_clean,
        "extracted_recordings": n_ok,
        "total_windows": int(len(spec_idx)),
        "min_dur": round(float(np.min(durations)), 2),
        "median_dur": round(float(np.median(durations)), 2),
        "max_dur": round(float(np.max(durations)), 2),
        "orig_44100": sr_441,
        "orig_48000": sr_480,
    }


# %% [SECCIÓN 3] Procesamiento de Señal 1D -> Ventanas -> Mel + SpecAugment (stat03 y stat04)
def generate_stat03_and_stat04() -> dict[str, Any]:
    clean_df = pd.read_csv(CLEAN_CSV_PATH, dtype={"id": str})
    spec_idx = pd.read_csv(SPEC_INDEX_PATH, dtype={"id": str})

    # Elegir grabación Calidad A con duración entre 16 y 35 s para mostrar selección de hasta 3 ventanas
    cand = clean_df[(clean_df["calidad"] == "A") & (clean_df["duracion_seg"] >= 18.0) & (clean_df["duracion_seg"] <= 35.0)]
    rec = cand.iloc[0] if not cand.empty else clean_df.iloc[0]
    audio_path = PROJECT_ROOT / str(rec["ruta_relativa"])
    y, meta = load_and_standardize_audio(audio_path)

    # Reproducir evaluación de ventanas con pre-énfasis exacta
    n = len(y)
    hop_samples = int(WINDOW_HOP_SEC * SAMPLE_RATE)
    starts = list(range(0, n - CLIP_SAMPLES + 1, hop_samples))
    if starts[-1] != n - CLIP_SAMPLES:
        starts.append(n - CLIP_SAMPLES)

    y_pe = np.empty_like(y)
    y_pe[0] = y[0]
    y_pe[1:] = y[1:] - 0.95 * y[:-1]

    rms_scores = [float(np.sqrt(np.mean(y_pe[st : st + CLIP_SAMPLES] ** 2))) for st in starts]
    ranked = sorted(zip(rms_scores, starts), key=lambda x: x[0], reverse=True)
    min_sep = CLIP_SAMPLES // 2
    chosen: list[int] = []
    for _, st in ranked:
        if all(abs(st - prev) >= min_sep for prev in chosen):
            chosen.append(st)
            if len(chosen) >= 3:
                break
    chosen.sort()

    # ---- stat03: Cadena de procesamiento de señal ----
    fig = plt.figure(figsize=(14.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.22)

    ax_wave = fig.add_subplot(gs[0, 0])
    t_axis = np.arange(len(y)) / SAMPLE_RATE
    step_ds = max(1, len(y) // 4500)
    ax_wave.plot(t_axis[::step_ds], y[::step_ds], color="#334155", linewidth=0.65, label="Forma de onda y[n]")
    for idx_w, st in enumerate(chosen):
        t0, t1 = st / SAMPLE_RATE, (st + CLIP_SAMPLES) / SAMPLE_RATE
        ax_wave.axvspan(t0, t1, color="#2d6a4f", alpha=0.22, label="Ventanas seleccionadas (4.0 s)" if idx_w == 0 else None)
    ax_wave.set_title(f"1. Onda Estandarizada 22,050 Hz ({rec['especie']} · XC{rec['id']})")
    ax_wave.set_xlabel("Tiempo (s)")
    ax_wave.set_ylabel("Amplitud normalizada")
    ax_wave.legend(fontsize=8, loc="upper right")
    ax_wave.grid(alpha=0.25)

    ax_rms = fig.add_subplot(gs[0, 1])
    t_centers = [(st + CLIP_SAMPLES / 2) / SAMPLE_RATE for st in starts]
    chosen_set = set(chosen)
    bar_c = ["#2d6a4f" if st in chosen_set else "#94a3b8" for st in starts]
    ax_rms.bar(t_centers, rms_scores, width=1.4, color=bar_c, edgecolor="white")
    ax_rms.set_title("2. Puntuación RMS tras Pre-énfasis (y[n] - 0.95 y[n-1])")
    ax_rms.set_xlabel("Centro de ventana candidata (s, paso 2.0 s)")
    ax_rms.set_ylabel("Energía RMS pre-enfatizada")
    ax_rms.grid(axis="y", alpha=0.25)

    best_win = y[chosen[0] : chosen[0] + CLIP_SAMPLES]
    f_stft, t_stft, zxx = stft(best_win, fs=SAMPLE_RATE, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, nfft=N_FFT, boundary="zeros", padded=True)
    pwr = np.abs(zxx) ** 2
    stft_db = np.clip(10.0 * np.log10(np.maximum(pwr, 1e-10) / max(float(np.max(pwr)), 1e-10)), -80.0, 0.0)

    ax_stft = fig.add_subplot(gs[1, 0])
    im1 = ax_stft.imshow(stft_db, aspect="auto", origin="lower", extent=[0, 4.0, 0, SAMPLE_RATE / 2000.0], cmap="magma", vmin=-80, vmax=0)
    ax_stft.set_title("3. Espectrograma STFT Lineal (0 – 11.025 kHz)")
    ax_stft.set_xlabel("Tiempo dentro de ventana (s)")
    ax_stft.set_ylabel("Frecuencia lineal (kHz)")
    plt.colorbar(im1, ax=ax_stft, fraction=0.045, pad=0.03, label="dB")

    mel_db = compute_mel_spectrogram_db(best_win)
    ax_mel = fig.add_subplot(gs[1, 1])
    im2 = ax_mel.imshow(mel_db, aspect="auto", origin="lower", extent=[0, 4.0, 0, N_MELS], cmap="viridis", vmin=-80, vmax=0)
    ax_mel.set_title(f"4. Tensor Final Mel en dB ({N_MELS} bandas × {mel_db.shape[1]} tramas | 300–11,025 Hz)")
    ax_mel.set_xlabel("Tiempo dentro de ventana (s)")
    ax_mel.set_ylabel("Banda perceptual de Mel (0 – 63)")
    plt.colorbar(im2, ax=ax_mel, fraction=0.045, pad=0.03, label="dB")

    fig.suptitle("Evidencia Empírica de Transformación Acústica 1D → Selección Energética → Tensor Mel 2D", fontsize=12, fontweight="bold", y=0.98)
    _save_fig(fig, "stat03_cadena_procesamiento_senal_y_seleccion_energetica.png")

    # ---- stat04: Mosaico 4 especies contrastantes + demostración SpecAugment ----
    target_species = [
        ("Patagioenas plumbea", "A"),
        ("Stigmatura budytoides", "A"),
        ("Saltator aurantiirostris", "A"),
        ("Asthenes dorbignyi", "C"),
    ]
    picked_rows = []
    for sp, qual in target_species:
        sub = spec_idx[(spec_idx["especie"] == sp) & (spec_idx["calidad"] == qual)]
        if sub.empty:
            sub = spec_idx[spec_idx["especie"] == sp]
        picked_rows.append(sub.iloc[0])

    fig4, axes4 = plt.subplots(2, 4, figsize=(15.2, 6.8))
    for col, row in enumerate(picked_rows):
        arr = np.load(PROJECT_ROOT / str(row["spec_rel_path"])).astype(np.float32)
        im = axes4[0, col].imshow(arr, aspect="auto", origin="lower", cmap="viridis", vmin=-80, vmax=0)
        axes4[0, col].set_title(f"{row['especie']}\n(ID {row['id']} · Calidad {row['calidad']} · {row['tipo_vocalizacion_principal']})", fontsize=8.8)
        axes4[0, col].set_xlabel("Tramas (173)")
        if col == 0:
            axes4[0, col].set_ylabel("Bandas Mel (64)")

    # Fila inferior: demostración paso a paso de SpecAugment / aumentos de dataset.py sobre una muestra base
    base_spec = normalize_spectrogram(np.load(PROJECT_ROOT / str(picked_rows[2]["spec_rel_path"])).astype(np.float32))
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    roll_spec = np.roll(base_spec, shift=28, axis=1)
    noise_spec = roll_spec * 1.12 + np.random.normal(0.0, 0.10, size=roll_spec.shape).astype(np.float32)
    aug_spec = noise_spec.copy()
    aug_spec[18:25, :] = 0.0
    aug_spec[42:47, :] = 0.0
    aug_spec[:, 34:54] = 0.0
    aug_spec[:, 118:134] = 0.0

    aug_stages = [
        (base_spec, "Aumento 0: Tensor normalizado\n(mu=0, std=1 en eval/infer)"),
        (roll_spec, "Aumento 1: Desplazamiento circular\n(Time Roll = +28 tramas)"),
        (noise_spec, "Aumento 2: Ganancia (1.12x) +\nRuido Gaussiano (sigma=0.10)"),
        (aug_spec, "Aumento 3: SpecAugment completo\n(2 máscaras frec. + 2 temporales)"),
    ]
    for col, (mat, ttl) in enumerate(aug_stages):
        axes4[1, col].imshow(mat, aspect="auto", origin="lower", cmap="magma", vmin=-2.5, vmax=2.5)
        axes4[1, col].set_title(ttl, fontsize=8.8)
        axes4[1, col].set_xlabel("Tramas (173)")
        if col == 0:
            axes4[1, col].set_ylabel("Bandas Mel (64)")

    fig4.suptitle("Comparativa Espectral entre Especies Contrastantes y Regularización Mediante SpecAugment", fontsize=12, fontweight="bold", y=0.99)
    fig4.tight_layout()
    _save_fig(fig4, "stat04_mosaico_comparativo_especies_y_specaugment.png")
    return {"example_recording_id": str(rec["id"]), "example_species": str(rec["especie"]), "windows_chosen": len(chosen)}


# %% [SECCIÓN 4] Diagnóstico Post-Entrenamiento del Modelo Supervisado (stat05, stat06, stat07)
def generate_supervised_stats() -> dict[str, Any]:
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
    axes5[0].plot(hdf["epoch"], hdf["val_window_loss"], label="Val Loss (ventana individual)", color="#d97706", linestyle="--", linewidth=1.6)
    axes5[0].plot(hdf["epoch"], hdf["val_loss"], label="Val Loss (agregada por grabación)", color="#1b4332", linewidth=2.3, marker="o", markersize=3.5)
    axes5[0].axvline(best_ep, color="#dc2626", linestyle=":", linewidth=1.6, label=f"Mejor Checkpoint (Época {best_ep}: {hist_json['best_val_loss']:.4f})")
    axes5[0].set_title("Evolución de Pérdida (Cross-Entropy + Label Smoothing 0.05)")
    axes5[0].set_xlabel("Época")
    axes5[0].set_ylabel("Pérdida (Loss)")
    axes5[0].legend(fontsize=8)
    axes5[0].grid(alpha=0.25)

    axes5[1].plot(hdf["epoch"], hdf["train_accuracy"] * 100, label="Train Acc (%)", color="#475569", linewidth=1.8)
    axes5[1].plot(hdf["epoch"], hdf["val_window_accuracy"] * 100, label="Val Acc por ventana (%)", color="#0284c7", linestyle="--", linewidth=1.6)
    axes5[1].plot(hdf["epoch"], hdf["val_accuracy"] * 100, label="Val Acc por grabación (%)", color="#2d6a4f", linewidth=2.3, marker="o", markersize=3.5)
    axes5[1].axvline(best_ep, color="#dc2626", linestyle=":", linewidth=1.6, label=f"Época {best_ep}: Val={hist_json['best_val_accuracy']*100:.2f}% | Test={tm['accuracy']*100:.2f}%")
    axes5[1].set_title("Curvas de Exactitud y Efecto de Agregación Multi-Ventana")
    axes5[1].set_xlabel("Época")
    axes5[1].set_ylabel("Exactitud (%)")
    axes5[1].set_ylim(0, 75)
    axes5[1].legend(fontsize=8, loc="lower right")
    axes5[1].grid(alpha=0.25)

    fig5.suptitle(f"Convergencia Empírica de BirdCNN2D (248,911 parámetros · {hist_json['total_training_time_sec']:.1f} s en CPU)", fontsize=12, fontweight="bold", y=1.01)
    fig5.tight_layout()
    _save_fig(fig5, "stat05_dinamica_convergencia_y_brecha_generalizacion.png")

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

    fig6.suptitle("Análisis de Errores Multiclase en Test: Matriz de Confusión y Similitud Acústica", fontsize=12, fontweight="bold", y=0.99)
    fig6.tight_layout()
    _save_fig(fig6, "stat06_matriz_confusion_39x39_y_pares_criticos.png")

    # ---- stat07: F1 por especie + Top-k (1..10) + Calibración Softmax ----
    # Evaluar best_bird_cnn.pt sobre las 429 ventanas de prueba para obtener la curva exacta Top-1..Top-10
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
    f1_colors = ["#dc2626" if v < 0.35 else ("#d97706" if v < 0.70 else "#2d6a4f") for v in rep_df["f1_score"]]
    ax_f1.barh(range(len(rep_df)), rep_df["f1_score"], color=f1_colors, height=0.72)
    ax_f1.axvline(tm["f1_macro"], color="#0f172a", linestyle="--", linewidth=1.4, label=f"F1 Macro ({tm['f1_macro']:.4f})")
    ax_f1.set_yticks(range(len(rep_df)))
    ax_f1.set_yticklabels([f"{r['especie']} (n={r['support']})" for _, r in rep_df.iterrows()], fontsize=7.4, style="italic")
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
        ax_tk.annotate(f"{topk_curve[k_mark]:.1f}%", (k_mark, topk_curve[k_mark]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold")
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
        sub_c = preds_df[(preds_df["calidad"] == q) & (preds_df["correct"])]["confidence"].to_numpy() * 100.0
        sub_w = preds_df[(preds_df["calidad"] == q) & (~preds_df["correct"])]["confidence"].to_numpy() * 100.0
        qual_groups.extend([sub_c, sub_w])
        qual_labels.extend([f"{q}-OK\n(n={len(sub_c)})", f"{q}-Err\n(n={len(sub_w)})"])
    bp = ax_cal.boxplot(qual_groups, patch_artist=True, tick_labels=qual_labels, showmeans=True)
    for idx_b, box in enumerate(bp["boxes"]):
        box.set_facecolor("#2d6a4f" if idx_b % 2 == 0 else "#dc2626")
        box.set_alpha(0.65)
    ax_cal.set_title("Calibración de Confianza Softmax: Aciertos vs. Errores por Calidad")
    ax_cal.set_ylabel("Confianza Top-1 (%)")
    ax_cal.grid(axis="y", alpha=0.25)

    fig7.suptitle("Desempeño Taxonómico por Especie, Curva Top-k y Calibración de Confianza", fontsize=12, fontweight="bold", y=0.99)
    _save_fig(fig7, "stat07_f1_por_especie_calibracion_y_topk.png")

    return {
        "topk_curve": topk_curve,
        "correct_mean_conf_pct": round(float(np.mean(correct_conf)), 2),
        "wrong_mean_conf_pct": round(float(np.mean(wrong_conf)), 2),
    }


# %% [SECCIÓN 5] Análisis Pre-Clustering, Experimentación HDBSCAN/Ward y Perfilamiento (stat08–stat11)
def generate_unsupervised_stats() -> dict[str, Any]:
    feat_df = pd.read_csv(UNSUPERVISED_FEATURES_PATH, dtype={"id": str})
    with UNSUPERVISED_OVERVIEW_PATH.open("r", encoding="utf-8") as f:
        ov = json.load(f)
    with UNSUPERVISED_POINTS_PATH.open("r", encoding="utf-8") as f:
        pts_df = pd.DataFrame(json.load(f))

    x_raw = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x_scaled = StandardScaler().fit_transform(x_raw)
    pca_full = PCA(random_state=RANDOM_SEED).fit(x_scaled)
    x_pca = PCA(n_components=int(ov["n_pca_components"]), random_state=RANDOM_SEED).fit_transform(x_scaled)

    # ---- stat08: Matriz de correlación representativa + PCA Scree/Acumulada + Cargas ----
    rep_cols = [
        "mel_band_01_mean", "mel_band_04_mean", "mel_band_08_mean", "mel_band_12_mean", "mel_band_15_mean",
        "centroid_khz_mean", "bandwidth_khz_mean", "rolloff85_khz_mean", "flatness_mean", "flux_mean",
        "mfcc_01_mean", "mfcc_02_mean", "mfcc_03_mean", "mfcc_04_mean",
        "energy_db_mean", "dynamic_range_db", "active_ratio", "syllable_rate_hz", "temporal_entropy",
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
    ax_pca.set_title(f"Scree Plot PCA: {ov['n_pca_components']} Componentes = {ov['pca_cumulative_variance_pct']}% Varianza")
    ax_pca.set_xlabel("Componente Principal")
    ax_pca.set_ylabel("Individual (%)")
    ax_pca2.set_ylabel("Acumulada (%)")
    ax_pca.grid(axis="y", alpha=0.25)

    ax_load = fig8.add_subplot(gs8[1, 1])
    load_pc1 = pd.Series(np.abs(pca_full.components_[0]), index=FEATURE_COLUMNS).sort_values(ascending=False).head(8)
    ax_load.barh(load_pc1.index[::-1], load_pc1.values[::-1], color="#2d6a4f", height=0.6)
    ax_load.set_title("Top-8 Contribuciones Absolutas a PC1 (Eje Espectral Dominante: 22.91%)")
    ax_load.set_xlabel("Peso absoluto |loading| en PC1")
    ax_load.grid(axis="x", alpha=0.25)

    fig8.suptitle("Justificación Empírica de Reducción Dimensional PCA ante Colinealidad del Vector 74D", fontsize=12, fontweight="bold", y=0.99)
    _save_fig(fig8, "stat08_correlacion_74_descriptores_y_cargas_pca.png")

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
            lbl = HDBSCAN(min_cluster_size=mcs, min_samples=max(3, mcs // 3), copy=True).fit_predict(arr)
            n_cl = len([c for c in set(lbl.tolist()) if c != -1])
            pct_noise = 100.0 * float(np.sum(lbl == -1)) / len(lbl)
            clust_cnt_mat[i, j] = n_cl
            noise_pct_mat[i, j] = pct_noise
            hdb_records.append({"subspace": sname, "min_cluster_size": mcs, "clusters": n_cl, "noise_pct": round(pct_noise, 1)})

    fig9, axes9 = plt.subplots(2, 2, figsize=(15.0, 9.2))
    ax_k1 = axes9[0, 0]
    ax_k1.plot(k_df["k"], k_df["inertia"], marker="o", color="#0f766e", linewidth=2.0, label="Inercia (Codo)")
    ax_k1.axvline(ov["optimal_k"], color="#dc2626", linestyle="--", label=f"K*={ov['optimal_k']} elegido")
    ax_k1_r = ax_k1.twinx()
    ax_k1_r.plot(k_df["k"], k_df["calinski_harabasz"], marker="^", color="#d97706", linestyle="-.", linewidth=1.8, label="Calinski-Harabasz")
    ax_k1.set_title("Barrido de K: Método del Codo (Inercia) y Calinski-Harabasz")
    ax_k1.set_xlabel("Número de clústeres K")
    ax_k1.set_ylabel("Inercia")
    ax_k1_r.set_ylabel("Calinski-Harabasz (↑)")
    ax_k1.legend(loc="upper right", fontsize=8)
    ax_k1.grid(alpha=0.25)

    ax_k2 = axes9[0, 1]
    ax_k2.plot(k_df["k"], k_df["silhouette"], marker="s", color="#2d6a4f", linewidth=2.1, label="Silhouette Score (↑)")
    ax_k2.axvline(ov["optimal_k"], color="#dc2626", linestyle="--", label=f"K*={ov['optimal_k']} (Sil={ov['primary_metrics']['silhouette']:.4f})")
    ax_k2_r = ax_k2.twinx()
    ax_k2_r.plot(k_df["k"], k_df["davies_bouldin"], marker="d", color="#0284c7", linestyle="--", linewidth=1.8, label="Davies-Bouldin (↓)")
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
            ax_hdb.text(j, i, f"{noise_pct_mat[i, j]:.1f}% ruido\n({clust_cnt_mat[i, j]} cl.)", ha="center", va="center", fontsize=8, fontweight="bold", color=txt_col)
    plt.colorbar(im_h, ax=ax_hdb, fraction=0.045, pad=0.03, label="% puntos en ruido (-1)")

    ax_den = axes9[1, 1]
    z_link = linkage(x_pca, method="ward")
    dendrogram(z_link, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=7.5, ax=ax_den, color_threshold=float(z_link[-3, 2]))
    cut_height = float((z_link[-3, 2] + z_link[-4, 2]) / 2.0)
    ax_den.axhline(cut_height, color="#dc2626", linestyle="--", linewidth=1.5, label="Corte K = 4 ramas")
    ax_den.set_title("Dendrograma Jerárquico Aglomerativo Ward (Últimas 24 Fusiones)")
    ax_den.set_xlabel("Nodos / Tamaño de sub-rama")
    ax_den.set_ylabel("Distancia de fusión (Ward)")
    ax_den.legend(fontsize=8.2)
    ax_den.grid(axis="y", alpha=0.25)

    fig9.suptitle("Experimentación Empírica y Selección de Hiperparámetros en Clustering No Supervisado", fontsize=12, fontweight="bold", y=0.99)
    fig9.tight_layout()
    _save_fig(fig9, "stat09_experimentacion_empirica_k_y_sensibilidad_hdbscan.png")

    # ---- stat10: Comparativa PCA / t-SNE (K-Means vs Ward) + Gráfico de Silueta por muestra ----
    fig10, axes10 = plt.subplots(2, 2, figsize=(14.4, 10.2))

    for cid in range(4):
        sub = pts_df[pts_df["cluster_kmeans"] == cid]
        axes10[0, 0].scatter(sub["pc1"], sub["pc2"], s=14, alpha=0.72, color=CLUSTER_COLORS[cid], label=f"Clúster {cid} (n={len(sub)})")
        axes10[0, 0].scatter(sub["pc1"].mean(), sub["pc2"].mean(), s=130, marker="X", color="black", edgecolor="white", linewidth=1.0, zorder=5)
    axes10[0, 0].set_title("Proyección Lineal PCA (PC1 22.9% vs PC2 14.7%) · K-Means K=4")
    axes10[0, 0].set_xlabel("PC1")
    axes10[0, 0].set_ylabel("PC2")
    axes10[0, 0].legend(fontsize=8)
    axes10[0, 0].grid(alpha=0.22)

    for cid in range(4):
        sub = pts_df[pts_df["cluster_kmeans"] == cid]
        axes10[0, 1].scatter(sub["tsne1"], sub["tsne2"], s=14, alpha=0.72, color=CLUSTER_COLORS[cid], label=f"Clúster {cid}")
    # Anotar prototipo más cercano al centroide de cada clúster
    for prof in ov["cluster_profiles"]:
        proto = prof["prototypes"][0]
        row_p = pts_df[pts_df["id"] == str(proto["id"])].iloc[0]
        axes10[0, 1].scatter(row_p["tsne1"], row_p["tsne2"], s=95, marker="*", color="gold", edgecolor="black", zorder=6)
        axes10[0, 1].annotate(f"XC{proto['id']}", (row_p["tsne1"], row_p["tsne2"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")
    axes10[0, 1].set_title("Proyección No Lineal t-SNE 2D · K-Means K=4 y Prototipos Centrales")
    axes10[0, 1].set_xlabel("t-SNE 1")
    axes10[0, 1].set_ylabel("t-SNE 2")
    axes10[0, 1].legend(fontsize=8)
    axes10[0, 1].grid(alpha=0.22)

    ward_palette = ["#1d4ed8", "#15803d", "#b45309", "#7c3aed"]
    for wid in sorted(pts_df["cluster_ward"].unique()):
        sub = pts_df[pts_df["cluster_ward"] == wid]
        axes10[1, 0].scatter(sub["tsne1"], sub["tsne2"], s=14, alpha=0.72, color=ward_palette[wid % 4], label=f"Rama Ward {wid} (n={len(sub)})")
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
        axes10[1, 1].fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil, facecolor=CLUSTER_COLORS[cid], alpha=0.80)
        axes10[1, 1].text(-0.08, y_lower + 0.5 * len(c_sil), f"C{cid}\n({np.mean(c_sil):.3f})", fontsize=8, fontweight="bold", va="center")
        y_lower = y_upper + 15
    axes10[1, 1].axvline(ov["primary_metrics"]["silhouette"], color="#dc2626", linestyle="--", linewidth=1.6, label=f"Media global = {ov['primary_metrics']['silhouette']:.4f}")
    axes10[1, 1].set_title("Diagrama de Silueta por Muestra en Espacio PCA 16D (K=4)")
    axes10[1, 1].set_xlabel("Coeficiente de Silueta individual s(i)")
    axes10[1, 1].set_yticks([])
    axes10[1, 1].set_xlim(-0.18, 0.48)
    axes10[1, 1].legend(loc="lower right", fontsize=8.5)
    axes10[1, 1].grid(axis="x", alpha=0.25)

    fig10.suptitle("Visualización Comparativa PCA vs. t-SNE y Cohesión Individual de Clústeres", fontsize=12, fontweight="bold", y=0.99)
    fig10.tight_layout()
    _save_fig(fig10, "stat10_proyeccion_comparativa_pca_tsne_algoritmos.png")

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
        groups = [merged_feat[merged_feat["cluster_kmeans"] == c][col].to_numpy() for c in range(4)]
        bp = ax.boxplot(groups, patch_artist=True, tick_labels=[f"C{c}" for c in range(4)], showfliers=False)
        for c, box in enumerate(bp["boxes"]):
            box.set_facecolor(CLUSTER_COLORS[c])
            box.set_alpha(0.75)
        ax.set_title(title_v, fontsize=9.8)
        ax.grid(axis="y", alpha=0.25)

    # Radar en columna derecha
    ax_rad = fig11.add_subplot(gs11[:, 2], polar=True)
    radar_cats = ["Centroide\n(kHz)", "Ancho Banda\n(kHz)", "Rolloff 85%\n(kHz)", "Pureza Tonal\n(1 - Flat.)", "Tasa Silábica\n(Hz)", "Rango Dinám.\n(dB)"]
    raw_means = []
    for p in ov["cluster_profiles"]:
        m = p["acoustic_means"]
        raw_means.append([m["centroid_khz"], m["bandwidth_khz"], m["rolloff85_khz"], 1.0 - m["flatness"], m["syllable_rate_hz"], m["dynamic_range_db"]])
    raw_arr = np.array(raw_means, dtype=float)
    min_v = raw_arr.min(axis=0)
    max_v = raw_arr.max(axis=0)
    norm_arr = 0.15 + 0.85 * (raw_arr - min_v) / np.maximum(max_v - min_v, 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(radar_cats), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    for cid in range(4):
        vals_closed = norm_arr[cid].tolist() + [norm_arr[cid, 0]]
        ax_rad.plot(angles_closed, vals_closed, color=CLUSTER_COLORS[cid], linewidth=2.2, label=f"Clúster {cid} (n={ov['cluster_profiles'][cid]['size']})")
        ax_rad.fill(angles_closed, vals_closed, color=CLUSTER_COLORS[cid], alpha=0.14)
    ax_rad.set_xticks(angles)
    ax_rad.set_xticklabels(radar_cats, fontsize=8.2)
    ax_rad.set_ylim(0, 1.08)
    ax_rad.set_title("Huella Normalizada de los 4 Morfotipos", y=1.08)
    ax_rad.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)

    fig11.suptitle("Diferenciación Física y Perfil Bioacústico de los Clústeres Descubiertos (K=4)", fontsize=12, fontweight="bold", y=0.99)
    _save_fig(fig11, "stat11_distribuciones_fisicas_y_radar_morfotipos.png")

    return {"hdbscan_grid": hdb_records}


# %% [SECCIÓN 6] Auditoría Cruzada Post-Hoc: Clústeres x Especies x Calidad x BirdCNN2D (stat12)
def generate_stat12_cross_audit() -> dict[str, Any]:
    with UNSUPERVISED_POINTS_PATH.open("r", encoding="utf-8") as f:
        pts_df = pd.DataFrame(json.load(f))
    with (METRICS_DIR / "quality_error_analysis.json").open("r", encoding="utf-8") as f:
        qa = json.load(f)

    top15_sp = pts_df["especie"].value_counts().head(15).index.tolist()
    ctab = pd.crosstab(pts_df[pts_df["especie"].isin(top15_sp)]["especie"], pts_df[pts_df["especie"].isin(top15_sp)]["cluster_kmeans"])
    ctab = ctab.reindex(index=top15_sp, columns=[0, 1, 2, 3], fill_value=0)

    fig12 = plt.figure(figsize=(15.4, 7.6))
    gs12 = fig12.add_gridspec(2, 2, width_ratios=[1.2, 1.0], hspace=0.38, wspace=0.26)

    ax_hm = fig12.add_subplot(gs12[:, 0])
    im_ct = ax_hm.imshow(ctab.to_numpy(), cmap="Greens", aspect="auto")
    ax_hm.set_xticks([0, 1, 2, 3])
    ax_hm.set_xticklabels(["Clúster 0\n(Agudo)", "Clúster 1\n(Medio-Pausado)", "Clúster 2\n(Campo/Mix)", "Clúster 3\n(Tonal Rápido)"])
    ax_hm.set_yticks(range(len(ctab.index)))
    ax_hm.set_yticklabels(ctab.index, style="italic", fontsize=8.5)
    for i in range(ctab.shape[0]):
        for j in range(ctab.shape[1]):
            val = int(ctab.iloc[i, j])
            ax_hm.text(j, i, str(val), ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if val > 10 else "#0f172a")
    ax_hm.set_title("Contingencia Post-Hoc: Top-15 Especies vs. Clústeres (NMI = 0.1454)")
    plt.colorbar(im_ct, ax=ax_hm, fraction=0.045, pad=0.03, label="Grabaciones")

    # Arriba derecha: Calidad A/B/C por clúster (%)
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

    # Abajo derecha: Desempeño de BirdCNN2D (Entrega 1) desglosado por Clúster No Supervisado (Entrega 2)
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
        ax_x.text(idx_s - w / 2, s["cnn_acc_pct"] + 1.5, f"{s['cnn_acc_pct']:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
        ax_x.text(idx_s + w / 2, s["cnn_conf_pct"] + 1.5, f"{s['cnn_conf_pct']:.1f}%", ha="center", fontsize=7.8)

    fig12.suptitle("Auditoría Cruzada Post-Hoc: Clústeres No Supervisados vs. Taxonomía, Calidad y CNN 2D", fontsize=12, fontweight="bold", y=0.99)
    _save_fig(fig12, "stat12_auditoria_cruzada_clusters_especies_calidad_cnn.png")

    return {"cross_paradigm_test_by_cluster": cross_stats}


def main() -> None:
    s12 = generate_stat01_and_stat02()
    s34 = generate_stat03_and_stat04()
    s567 = generate_supervised_stats()
    s8_11 = generate_unsupervised_stats()
    s12_cross = generate_stat12_cross_audit()

    summary = {
        "figures_dir": str(FIGURES_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "eda": s12,
        "signal_example": s34,
        "supervised_post": s567,
        "unsupervised_sensitivity": s8_11,
        "cross_audit": s12_cross,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 68)
    print("  12 FIGURAS ESTADISTICAS Y EMPIRICAS GENERADAS (300 DPI)")
    print("=" * 68)
    for p in sorted(FIGURES_DIR.glob("stat*.png")):
        print(f"  - {p.name:56s} ({p.stat().st_size / 1024:.1f} KB)")
    print("-" * 68)
    print("  Top-k Test Curve   :", s567["topk_curve"])
    print("  CNN Test x Cluster :", s12_cross["cross_paradigm_test_by_cluster"])
    print("=" * 68)


if __name__ == "__main__":
    main()
