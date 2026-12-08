"""Figuras estadísticas del dataset, limpieza, señal 1D y espectrogramas (stat01–stat04)."""

from __future__ import annotations

import json
import random
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import stft

from src.config import (
    AUDIT_JSON_PATH,
    CLEAN_CSV_PATH,
    CLIP_SAMPLES,
    DATASET_STATS_PATH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLE_RATE,
    SPEC_ERRORS_PATH,
    SPEC_INDEX_PATH,
    WINDOW_HOP_SEC,
)
from src.graficas.estilos import QUALITY_COLORS, save_fig
from src.limpieza.extraer_espectrogramas import (
    compute_mel_spectrogram_db,
    load_and_standardize_audio,
)
from src.modelos.dataset_pytorch import normalize_spectrogram


def generate_stat01_and_stat02() -> dict[str, Any]:
    """Genera stat01 (auditoría de limpieza) y stat02 (duraciones y vocalizaciones)."""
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
        axes[0].text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+d}" if val < 0 else f"{val}",
            va="center",
            ha=ha,
            fontweight="bold",
            fontsize=9,
        )

    sp_df = pd.DataFrame(stats["species_breakdown"]).sort_values(
        ["total", "quality_a"], ascending=[True, True]
    )
    y_pos = np.arange(len(sp_df))
    a_vals = sp_df["quality_a"].to_numpy()
    b_vals = sp_df["quality_b"].to_numpy()
    c_vals = sp_df["quality_c"].to_numpy()

    axes[1].barh(
        y_pos,
        a_vals,
        color=QUALITY_COLORS["A"],
        label=f"Calidad A ({stats['quality_distribution']['A']})",
        height=0.72,
    )
    axes[1].barh(
        y_pos,
        b_vals,
        left=a_vals,
        color=QUALITY_COLORS["B"],
        label=f"Calidad B ({stats['quality_distribution']['B']})",
        height=0.72,
    )
    axes[1].barh(
        y_pos,
        c_vals,
        left=a_vals + b_vals,
        color=QUALITY_COLORS["C"],
        label=f"Calidad C ({stats['quality_distribution']['C']})",
        height=0.72,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sp_df["especie"], fontsize=7.5, style="italic")
    axes[1].set_xlabel("Número de grabaciones limpias (rango: 21 a 27 por especie)")
    axes[1].set_title("Composición de las 39 Especies por Calidad Acústica (A / B / C)")
    axes[1].set_xlim(0, 31)
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    for idx_y, tot in enumerate(sp_df["total"].to_numpy()):
        axes[1].text(tot + 0.35, idx_y, str(tot), va="center", fontsize=7.2, color="#334155")

    fig.suptitle(
        "Auditoría de Limpieza y Asimetría de Clases/Calidad Pre-Entrenamiento",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    save_fig(fig, "stat01_auditoria_y_desbalance_pre_limpieza.png")

    # ---- stat02: Distribución de duraciones, vocalizaciones y formatos ----
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.0, 4.6))
    durations = clean_df["duracion_seg"].to_numpy(dtype=float)

    bins = np.logspace(np.log10(2.0), np.log10(800.0), 28)
    axes2[0].hist(durations, bins=bins, color="#2d6a4f", alpha=0.85, edgecolor="white")
    axes2[0].set_xscale("log")
    axes2[0].axvline(4.0, color="#0284c7", linestyle="--", linewidth=1.6, label="Ventana fija (4.0 s)")
    axes2[0].axvline(
        float(np.median(durations)),
        color="#dc2626",
        linestyle="-.",
        linewidth=1.6,
        label=f"Mediana ({np.median(durations):.2f} s)",
    )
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
    bars_v = axes2[1].barh(
        top_voc.index[::-1],
        top_voc.values[::-1],
        color=["#94a3b8", "#74a988", "#529471", "#3d7f5e", "#1b4332"],
        height=0.55,
    )
    axes2[1].set_title("Distribución por Tipo de Vocalización")
    axes2[1].set_xlabel("Cantidad de grabaciones")
    axes2[1].set_xlim(0, 720)
    axes2[1].grid(axis="x", alpha=0.25)
    for b, v in zip(bars_v, top_voc.values[::-1]):
        pct = 100.0 * v / len(clean_df)
        axes2[1].text(
            v + 12,
            b.get_y() + b.get_height() / 2,
            f"{v} ({pct:.1f}%)",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    sr_counts = clean_df["sample_rate"].value_counts()
    fmt_counts = stats["audio_format_distribution"]
    cat_labels = [
        "MP3 (44.1/48 kHz)",
        "WAV (sin pérdida)",
        "Orig. 44,100 Hz",
        "Orig. 48,000 Hz",
        "Estándar 22,050 Hz",
    ]
    sr_441 = int(sr_counts.get(44100, 0))
    sr_480 = int(sr_counts.get(48000, 0))
    cat_vals = [fmt_counts["mp3"], fmt_counts["wav"], sr_441, sr_480, len(clean_df)]
    bars_f = axes2[2].bar(
        range(len(cat_labels)),
        cat_vals,
        color=["#2d6a4f", "#0284c7", "#64748b", "#94a3b8", "#15803d"],
        width=0.58,
    )
    axes2[2].set_xticks(range(len(cat_labels)))
    axes2[2].set_xticklabels(cat_labels, rotation=22, ha="right", fontsize=8)
    axes2[2].set_title("Heterogeneidad de Formato y Muestreo")
    axes2[2].set_ylabel("Número de archivos")
    axes2[2].set_ylim(0, 1120)
    axes2[2].grid(axis="y", alpha=0.25)
    for b, v in zip(bars_f, cat_vals):
        axes2[2].text(
            b.get_x() + b.get_width() / 2,
            v + 18,
            str(v),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
        )

    fig2.suptitle(
        "Análisis Exploratorio Pre-Entrenamiento: Duraciones, Repertorio y Heterogeneidad Técnica",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig2.tight_layout()
    save_fig(fig2, "stat02_distribucion_duraciones_y_vocalizaciones.png")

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


def generate_stat03_and_stat04() -> dict[str, Any]:
    """Genera stat03 (cadena señal 1D -> Mel) y stat04 (mosaico especies + SpecAugment)."""
    clean_df = pd.read_csv(CLEAN_CSV_PATH, dtype={"id": str})
    spec_idx = pd.read_csv(SPEC_INDEX_PATH, dtype={"id": str})

    cand = clean_df[
        (clean_df["calidad"] == "A")
        & (clean_df["duracion_seg"] >= 18.0)
        & (clean_df["duracion_seg"] <= 35.0)
    ]
    rec = cand.iloc[0] if not cand.empty else clean_df.iloc[0]
    audio_path = PROJECT_ROOT / str(rec["ruta_relativa"])
    y, _ = load_and_standardize_audio(audio_path)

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
        ax_wave.axvspan(
            t0,
            t1,
            color="#2d6a4f",
            alpha=0.22,
            label="Ventanas seleccionadas (4.0 s)" if idx_w == 0 else None,
        )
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
    _, _, zxx = stft(
        best_win,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    pwr = np.abs(zxx) ** 2
    stft_db = np.clip(
        10.0 * np.log10(np.maximum(pwr, 1e-10) / max(float(np.max(pwr)), 1e-10)),
        -80.0,
        0.0,
    )

    ax_stft = fig.add_subplot(gs[1, 0])
    im1 = ax_stft.imshow(
        stft_db,
        aspect="auto",
        origin="lower",
        extent=[0, 4.0, 0, SAMPLE_RATE / 2000.0],
        cmap="magma",
        vmin=-80,
        vmax=0,
    )
    ax_stft.set_title("3. Espectrograma STFT Lineal (0 – 11.025 kHz)")
    ax_stft.set_xlabel("Tiempo dentro de ventana (s)")
    ax_stft.set_ylabel("Frecuencia lineal (kHz)")
    plt.colorbar(im1, ax=ax_stft, fraction=0.045, pad=0.03, label="dB")

    mel_db = compute_mel_spectrogram_db(best_win)
    ax_mel = fig.add_subplot(gs[1, 1])
    im2 = ax_mel.imshow(
        mel_db,
        aspect="auto",
        origin="lower",
        extent=[0, 4.0, 0, N_MELS],
        cmap="viridis",
        vmin=-80,
        vmax=0,
    )
    ax_mel.set_title(
        f"4. Tensor Final Mel en dB ({N_MELS} bandas × {mel_db.shape[1]} tramas | 300–11,025 Hz)"
    )
    ax_mel.set_xlabel("Tiempo dentro de ventana (s)")
    ax_mel.set_ylabel("Banda perceptual de Mel (0 – 63)")
    plt.colorbar(im2, ax=ax_mel, fraction=0.045, pad=0.03, label="dB")

    fig.suptitle(
        "Evidencia Empírica de Transformación Acústica 1D → Selección Energética → Tensor Mel 2D",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    save_fig(fig, "stat03_cadena_procesamiento_senal_y_seleccion_energetica.png")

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
        axes4[0, col].imshow(arr, aspect="auto", origin="lower", cmap="viridis", vmin=-80, vmax=0)
        axes4[0, col].set_title(
            f"{row['especie']}\n(ID {row['id']} · Calidad {row['calidad']} · {row['tipo_vocalizacion_principal']})",
            fontsize=8.8,
        )
        axes4[0, col].set_xlabel("Tramas (173)")
        if col == 0:
            axes4[0, col].set_ylabel("Bandas Mel (64)")

    base_spec = normalize_spectrogram(
        np.load(PROJECT_ROOT / str(picked_rows[2]["spec_rel_path"])).astype(np.float32)
    )
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    roll_spec = np.roll(base_spec, shift=28, axis=1)
    noise_spec = roll_spec * 1.12 + np.random.normal(
        0.0, 0.10, size=roll_spec.shape
    ).astype(np.float32)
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

    fig4.suptitle(
        "Comparativa Espectral entre Especies Contrastantes y Regularización Mediante SpecAugment",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig4.tight_layout()
    save_fig(fig4, "stat04_mosaico_comparativo_especies_y_specaugment.png")
    return {
        "example_recording_id": str(rec["id"]),
        "example_species": str(rec["especie"]),
        "windows_chosen": len(chosen),
    }
